import pytest
from ai_transcribe.evidence import read_bytes
from ai_transcribe import cli, everyday
from ai_transcribe.domain import EvidenceManifest, OpaqueId, Sha256
from ai_transcribe.evidence import verify_bundle
from support.provider_list import install_assets
from support.everyday import current, transcript
import json
from ai_transcribe.inputs import output_directory
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from ai_transcribe.cloud import HTTPResponse
from ai_transcribe.convert import verify_conversion
from ai_transcribe.domain import Processing
from support.media_stages import FakeTools
from support.provider_surface import fake_worker, records
import httpx


def test_cost_refusal_keeps_evidence_without_remote_dispatch(command, capsys):
    argv, _, _, _, tools, calls = command
    tools.duration = 600
    assert cli.main([*argv, "--model", "gpt-transcribe", "--max-cost", "0.01"]) == 4
    path, stderr = transcript(capsys)
    assert "cost-ceiling-exceeded" in stderr and not calls["http"]
    _, bundle = current(path.parent)
    assert verify_bundle(bundle) == ()


def test_keys_and_preset_commands_do_not_acquire(command, capsys, monkeypatch):
    _, _, _, _, tools, calls = command
    assert cli.main(["key", "list"]) == 0
    assert "openai" in capsys.readouterr().out
    assert cli.main(["--list-presets"]) == 0
    assert "PRESETS" in capsys.readouterr().out
    assert not tools.argv and not calls["http"]


def test_cached_corrupt_bundle_refuses_without_new_inference(command, tmp_path, capsys):
    argv, _, policy, _, tools, calls = command
    install_assets(policy, tmp_path, profile="cpu")
    assert cli.main(argv) == 0
    path, _ = transcript(capsys)
    _, bundle = current(path.parent)
    artifact = next(a for a in EvidenceManifest.from_bytes(read_bytes(bundle / "manifest.json")).files
                    if a.role == "worker-output")
    (bundle / artifact.path).write_bytes(b"corrupt")
    assert cli.main(argv) == 1
    assert "bundle-invalid" in capsys.readouterr().err
    assert len(calls["worker"]) == 1 and not calls["http"]


def test_source_lookup_never_reads_uncontained_record_artifacts(tmp_path, monkeypatch):
    from ai_transcribe.domain import Artifact, ErrorCode, EvidenceManifest, IdKind, Producer, ProviderFailure, Status
    manifest = EvidenceManifest(OpaqueId.mint(IdKind.BUNDLE), OpaqueId.mint(IdKind.JOB), Producer("example", "1"),
                                Status(), records=(Artifact("records/../../outside.json", Sha256.of(b"example"), 7, "record"),))
    monkeypatch.setattr(everyday.disk, "open_directory", lambda *args, **kwargs: pytest.fail("uncontained path was opened"))
    with pytest.raises(ProviderFailure) as failure:
        everyday._artifact_bytes(tmp_path, manifest, manifest.records[0].path)
    assert failure.value.problem.code is ErrorCode.BUNDLE_INVALID


def test_concurrent_identical_commands_execute_one_job(command, tmp_path):
    argv, _, policy, _, tools, calls = command
    install_assets(policy, tmp_path, profile="cpu")
    args = cli._parse_args(argv)
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda _: cli.run_everyday(args), range(2)))
    assert results == [0, 0] and len(calls["worker"]) == 1


def test_unattempted_submission_resumes_safely_from_output_index(command, tmp_path, capsys):
    argv, _, policy, store, tools, calls = command
    install_assets(policy, tmp_path, profile="cpu")
    from ai_transcribe.inputs import inspect_source
    from ai_transcribe.provider import submit
    args = cli._parse_args(argv)
    source, info, metadata = inspect_source(args.source, args.info_json, tools)
    directory = output_directory(args.output_dir, metadata)
    bundle = directory / "runs" / "run-example" / "evidence"
    request = everyday._request(args, source, info, bundle)
    submitted = submit(request, store=store)
    entry = {"job_id":str(submitted.job_id), "bundle":"runs/run-example/evidence",
             "request_sha256":everyday._signature(request)}
    bundle.parent.mkdir(parents=True)
    (directory / "current.json").write_text(json.dumps(entry))
    assert cli.main(argv) == 0
    path, _ = transcript(capsys)
    assert current(path.parent)[0]["job_id"] == str(submitted.job_id)
    assert len(calls["worker"]) == 1 and verify_bundle(bundle) == ()


def test_local_worker_that_exits_without_output_reports_its_typed_problem(context, tmp_path, monkeypatch, capsys):
    # Rejects a render that derives suppliers from the failed pass's missing route and ends in a traceback.
    request, policy, store = context
    install_assets(policy, tmp_path, profile="cpu")
    monkeypatch.setattr(cli, "run_everyday", lambda args: everyday.run(
        args, store=store, policy=policy, runner=FakeTools(duration=1), worker=lambda *args, **options: 1))
    assert cli.main([request.source, "--output-dir", str(tmp_path / "output"), "--backend", "local"]) == 4
    assert "ai-transcribe: worker-start-failed: Local worker produced no start evidence" in capsys.readouterr().err


def test_use_case_runs_its_designated_cloud_model_instead_of_the_local_route(command, tmp_path, capsys):
    # Rejects `--for tech` that still transcribes with the eligible local route first.
    argv, _, policy, store, tools, calls = command
    install_assets(policy, tmp_path, profile="cpu")
    assert cli.main([*argv, "--preset", "cheap", "--for", "tech"]) == 0
    path, _ = transcript(capsys)
    assert calls["http"] and not calls["worker"]
    entry, bundle = current(path.parent)
    request = store.job_status(OpaqueId.parse(entry["job_id"])).submission.request
    assert request["use_case"] == "technical" and request["preset"] is None
    plan = next(r for r in records(bundle) if r.kind == "route-plan").data
    assert [route["route"]["id"] for route in plan["routes"]] == ["openrouter:microsoft/mai-transcribe-2"]


def test_everyday_reports_retries_fallback_exact_cost_and_reuse(context, tmp_path, monkeypatch, capsys):
    from ai_transcribe import catalog
    request, policy, store = context
    models = ("microsoft/mai-transcribe-2", "example/steady")
    rows = tuple(next(row for row in catalog.cloud_candidates() if row.model == model) for model in models)
    monkeypatch.setattr(catalog, "PRESETS", {**catalog.PRESETS,
        "balanced": replace(catalog.PRESETS["balanced"], candidates=rows)})
    monkeypatch.setattr("ai_transcribe.cloud.time.sleep", lambda _: None)
    calls = []
    def transport(payload):
        model = json.loads(payload.body)["model"]
        calls.append(model)
        if model == models[0]:
            return HTTPResponse(429, b'{"error":{"message":"unavailable"}}', headers={"Retry-After": "2"})
        return HTTPResponse(200, b'{"text":"Example", "usage":{"cost":0.000123456789}}')
    def execute(args):
        return everyday.run(args, store=store, policy=policy, runner=FakeTools(duration=1), http_transport=transport)
    monkeypatch.setattr(cli, "run_everyday", execute)
    argv = [request.source, "--output-dir", str(tmp_path / "output"), "--prefer", "cloud", "--no-fallback",
            "--cloud-retry-rate-limit-max-attempts", "3", "--cloud-pacing-max-interval-seconds", "0"]
    assert cli.main(argv) == 0
    path, stderr = transcript(capsys)
    assert calls == [models[0]] * 3 + [models[1]]
    assert f"Routes tried: openrouter:{models[0]} -> openrouter:{models[1]}" in stderr
    assert f"Final routes: openrouter:{models[1]}" in stderr
    assert "Cloud retries: 2; recorded waits: 4s" in stderr and "2s (retry-after)" in stderr
    assert "Reported cost subtotal: $0.000123456789 (incomplete)" in stderr and "3 failed requests assumed unbilled; reservations retained" in stderr
    usage = json.loads(read_bytes(path.parent / "usage.json"))
    report = usage["route_report"]
    assert report["routes_tried"] == [f"openrouter:{model}" for model in models]
    assert report["final_routes"] == [f"openrouter:{models[1]}"]
    assert report["retry_count"] == 2 and report["wait_seconds"] == 4
    assert report["actual_cost_usd"] is usage["total_cost"] is None
    assert report["reported_cost_subtotal_usd"] == .000123456789
    assert report["reserved_unconfirmed_cost_usd"] > 0
    assert len(report["waits"]) == 2 and report["waits"][0]["chunk"] == "chunk-1"
    _, bundle = current(path.parent)
    assert verify_bundle(bundle) == ()
    assert cli.main(argv) == 0
    _, stderr = transcript(capsys)
    assert len(calls) == 4
    assert "Recorded job cost: unavailable" in stderr and "Task cost: $0 (reused job)" in stderr
    assert "Cloud retries: 2; recorded waits: 4s" in stderr


@pytest.mark.landing_cases("429")
@pytest.mark.parametrize("http_status", [429, 503])
def test_retry_wait_interrupt_preserves_cancelled_job_and_exports(context, tmp_path, monkeypatch, capsys, http_status):
    request, policy, store = context
    calls = []
    def transport(payload):
        calls.append(payload)
        return HTTPResponse(http_status, b'{"error":{}}', headers={"retry-after": "2"})
    def interrupt(_):
        raise KeyboardInterrupt
    monkeypatch.setattr("ai_transcribe.cloud.time.sleep", interrupt)
    def execute(args):
        return everyday.run(args, store=store, policy=policy, runner=FakeTools(duration=1), http_transport=transport)
    monkeypatch.setattr(cli, "run_everyday", execute)
    assert cli.main([request.source, "--output-dir", str(tmp_path / "output"), "--model", "openrouter:microsoft/mai-transcribe-2"]) != 0
    output, stderr = transcript(capsys)
    entry, bundle = current(output.parent)
    assert len(calls) == 1 and store.job_status(OpaqueId.parse(entry["job_id"])).status.processing is Processing.CANCELLED
    evidence = records(bundle)
    inference = next(r for r in evidence if r.kind == "inference")
    assert inference.status.processing is Processing.CANCELLED
    attempt = next(r for r in evidence if r.kind == "cloud-request")
    assert attempt.status.processing is Processing.CANCELLED
    assert attempt.data["wait_state"] == "cancelled" and not attempt.data["retry_scheduled"]
    assert attempt.data["status"] == "cancelled" and attempt.data["problems"] == []
    dispatch = next(a for a in store.job_status(OpaqueId.parse(entry["job_id"])).attempts
                    if str(a.id) == attempt.data["attempt_id"])
    assert dispatch.outcome.status.processing is Processing.UNAVAILABLE
    assert attempt.data["dispatch_failure"] == {
        "status": dispatch.outcome.status.processing.value,
        "problems": [p.to_dict() for p in dispatch.outcome.problems]}
    assert attempt.data["http_status"] == http_status
    assert dispatch.outcome.problems[0].recovery[0].arguments["http_status"] == http_status
    assert inference.data["requests"][0]["dispatch_failure"] == attempt.data["dispatch_failure"]
    report = json.loads(read_bytes(output.parent / "usage.json"))["route_report"]
    assert report["cancelled"] and report["waits"][0]["state"] == "cancelled"
    assert report["routes_tried"] == ["openrouter:microsoft/mai-transcribe-2"]
    assert report["retry_count"] == 0 and report["reserved_unconfirmed_cost_usd"] > 0
    assert "Job cancelled" in stderr and "; cancelled" in stderr
    assert verify_bundle(bundle) == ()


def test_pcm_retention_change_reuses_job_and_retains_only_reference_pcm(command, capsys):
    argv, _, _, store, _, calls = command
    args = [*argv, "--model", "openai:gpt-transcribe"]
    assert cli.main(args) == 0
    output, _ = transcript(capsys)
    first, _ = current(output.parent)
    assert cli.main([*args, "--keep-temp-media"]) == 0
    output, report = transcript(capsys)
    assert current(output.parent)[0]["job_id"] == first["job_id"] and len(calls["http"]) == 1
    result = everyday.job_result(first["job_id"], store=store)
    from ai_transcribe.everyday import _records
    manifest, _ = _records(Path(result.data["custody_evidence"][-1]["bundle_dir"]))
    assert "reference-pcm" in {a.role for a in manifest.files}
    assert not {"acquired-media", "retained-audio"} & {a.role for a in manifest.files}
    assert "Task cost: $0 (reused job)" in report


@pytest.mark.parametrize("kind", ["deleted", "failed"])
def test_optional_custody_failure_warns_without_breaking_paid_job_reuse(command, tmp_path, monkeypatch, capsys, kind):
    from support.hold_deposit import HoldCLI
    from ai_transcribe.custody import deposit_bundle, unregister_attachment
    from ai_transcribe.domain import ReferenceIntegrity
    argv, _, _, store, _, calls = command
    args = [*argv, "--model", "openai:gpt-transcribe"]
    assert cli.main(args) == 0
    output, _ = transcript(capsys)
    first, bundle = current(output.parent)
    before = store.job_status(OpaqueId.parse(first["job_id"]))
    hold = HoldCLI(tmp_path / "hold")
    if kind == "failed":
        hold.exit = ("deposit", 5)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    deposited = deposit_bundle(bundle, custody=hold.config, custodian_runner=hold, store=store)
    directory = Path(deposited.data["bundle_dir"])
    if kind == "deleted":
        import shutil
        shutil.rmtree(directory)
    found = everyday.job_result(first["job_id"], store=store)
    assert found.status.reference_integrity is ReferenceIntegrity.INTACT and not found.problems
    assert found.data["custody_warnings"] and found.data["custody_evidence"] == []
    assert cli.main(args) == 0
    output, report = transcript(capsys)
    assert "Custody warning:" in report and "Task cost: $0 (reused job)" in report
    assert current(output.parent)[0]["job_id"] == first["job_id"] and len(calls["http"]) == 1
    assert store.job_status(OpaqueId.parse(first["job_id"])) == before
    assert unregister_attachment(first["job_id"], directory, store=store).data["unregistered"] == 1
    assert not everyday.job_result(first["job_id"], store=store).data["custody_warnings"]


def test_cloud_fallback_uses_mock_http_and_reports_job_cost(command, capsys, monkeypatch):
    argv, request, policy, store, tools, calls = command
    requests = []
    monkeypatch.setenv("AI_TRANSCRIBE_OPENROUTER_API_KEY", "example-test-key")
    from ai_transcribe.cloud import HTTPTransport
    monkeypatch.setattr("ai_transcribe.surface.HTTPTransport", HTTPTransport)
    real_client = httpx.Client
    def handler(request):
        requests.append(request)
        assert request.headers["Authorization"] == "Bearer example-test-key"
        assert json.loads(request.content)["model"] == "microsoft/mai-transcribe-2"
        return httpx.Response(200, stream=httpx.ByteStream(b'{"text":"HTTP example","usage":{"cost":0.003}}'))
    monkeypatch.setattr(httpx, "Client", lambda **kwargs: real_client(transport=httpx.MockTransport(handler), **kwargs))
    monkeypatch.setattr(cli, "run_everyday", lambda args: everyday.run(args, store=store, policy=policy, runner=tools,
                                                                    worker=fake_worker))
    assert cli.main(argv) == 0
    path, stderr = transcript(capsys)
    _, bundle = current(path.parent)
    manifest = EvidenceManifest.from_bytes(read_bytes(bundle / "manifest.json"))
    assert len(requests) == 1 and "$0.003000" in stderr
    assert manifest.fallbacks[0].reason.code.value == "engine-not-installed"
    assert verify_conversion(bundle, path) == ()


def test_everyday_reports_unknown_cost_without_presenting_estimate_as_reported(context, tmp_path, monkeypatch, capsys):
    request, policy, store = context
    def execute(args):
        return everyday.run(args, store=store, policy=policy, runner=FakeTools(duration=1),
                            http_transport=lambda _: HTTPResponse(200, b'{"text":"Example"}'))
    monkeypatch.setattr(cli, "run_everyday", execute)
    assert cli.main([request.source, "--output-dir", str(tmp_path / "output"), "--model", "openai:gpt-transcribe"]) == 0
    path, stderr = transcript(capsys)
    assert "reported cost unavailable" in stderr
    report = json.loads(read_bytes(path.parent / "usage.json"))["route_report"]
    assert report["actual_cost_usd"] is None and report["retry_count"] == 0
    assert report["routes_tried"] == report["final_routes"] == ["openai:gpt-transcribe"]
