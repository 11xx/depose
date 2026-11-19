import pytest
from ai_transcribe.evidence import read_bytes
from ai_transcribe import cli, everyday
from ai_transcribe.domain import EvidenceManifest, OpaqueId, Sha256
from ai_transcribe.evidence import verify_bundle
from support.provider_list import install_assets
from ai_transcribe.setups import resolve
from support.everyday import run_with
from support.everyday import current, transcript, tree
import json
import tarfile
import wave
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
    captured = capsys.readouterr()
    assert not captured.out
    assert "cost-ceiling-exceeded" in captured.err and not calls["http"] and not calls["worker"]
    assert "Task cost: $0 (no inference ran)" in captured.err
    manifest, = Path(argv[2]).rglob("manifest.json")
    assert verify_bundle(manifest.parent) == ()


def test_keys_and_preset_commands_do_not_acquire(command, capsys, monkeypatch):
    _, _, _, _, tools, calls = command
    assert cli.main(["key", "list"]) == 0
    assert "openai" in capsys.readouterr().out
    assert cli.main(["model", "compare"]) == 0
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
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda _: cli.main(argv), range(2)))
    assert results == [0, 0] and len(calls["worker"]) == 1


def test_unattempted_submission_resumes_safely_from_output_index(command, tmp_path, capsys):
    argv, _, policy, store, tools, calls = command
    install_assets(policy, tmp_path, profile="cpu")
    from ai_transcribe.inputs import inspect_source
    from ai_transcribe.surface import admit, submit
    source, info, metadata = inspect_source(argv[0], None, tools)
    directory = output_directory(Path(argv[2]), metadata)
    bundle = directory / "runs" / "run-example" / "evidence"
    request = admit(resolve(setup="cli", call={"source.location": source, "source.info_json": info, "output.dir": argv[2]}))
    submitted = submit(request, bundle_dir=bundle, store=store)
    entry = {"job_id":str(submitted.job_id), "bundle":"runs/run-example/evidence",
             "request_sha256":everyday._signature(request)}
    bundle.parent.mkdir(parents=True)
    (directory / "current.json").write_text(json.dumps(entry))
    assert cli.main(argv) == 0
    path, _ = transcript(capsys)
    assert current(path.parent)[0]["job_id"] == str(submitted.job_id)
    assert len(calls["worker"]) == 1 and verify_bundle(bundle) == ()


def test_finished_checkpoint_job_reuses_verified_evidence_before_dispatch(context, tmp_path, monkeypatch, capsys):
    """Replay a finished checkpoint job, but dispatch anew for changed media or a changed request."""
    from shutil import move
    from ai_transcribe.domain import IdKind, json_bytes
    from ai_transcribe.inputs import inspect_source
    from ai_transcribe.jobs import AttemptOutcome
    from ai_transcribe.provider import job_status
    from support import FIXTURES

    _, policy, store = context
    captured = tmp_path / "checkpoint"
    with tarfile.open(FIXTURES / "checkpoint-6c685d7.tar.gz") as archive:
        archive.extractall(captured, filter="data")
    snapshot = json.loads((captured / "snapshot.json").read_text())
    index, saved, signed = (snapshot[key] for key in ("current", "submission", "signature_input"))
    assert str(Sha256.of(json_bytes(signed))) == index["request_sha256"]
    job_id = OpaqueId.parse(index["job_id"])
    source = tmp_path / "input" / "example.wav"
    source.parent.mkdir()
    with wave.open(str(source), "wb") as audio:
        audio.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        audio.writeframes(b"\0\0" * 16000)
    assert str(Sha256.of(source.read_bytes())) == signed["source_sha256"]

    tools = FakeTools(duration=1)
    output = tmp_path / "output"
    _, _, metadata = inspect_source(str(source), None, tools)
    directory = output_directory(output, metadata)
    bundle = directory / index["bundle"]
    bundle.parent.mkdir(parents=True)
    move(captured / "evidence", bundle)
    assert verify_bundle(bundle) == ()
    # Relocate the checkpoint inputs without changing the immutable evidence.
    saved.update(source=str(source), bundle_dir=str(bundle))
    signed["source"] = str(source)
    index["request_sha256"] = str(Sha256.of(json_bytes(signed)))
    index_path = directory / "current.json"
    index_path.write_bytes(json_bytes(index))
    mint = OpaqueId.mint
    with monkeypatch.context() as patch:
        patch.setattr(OpaqueId, "mint", lambda kind: job_id if kind is IdKind.JOB else mint(kind))
        receipt = store.submit(saved)
    assert receipt.job_id == job_id
    store.dispatch(job_id, route="provider-pipeline", request=saved,
                   executor=lambda _: AttemptOutcome.from_dict(snapshot["outcome"]))

    run_with(monkeypatch, store=store, policy=policy, runner=tools,
             http_transport=lambda _: pytest.fail("unexpected cloud dispatch"))
    argv = [str(source), "--output-dir", str(output)]
    with monkeypatch.context() as patch:
        patch.setattr(everyday, "run_job", lambda *args, **kwargs: pytest.fail("checkpoint job redispatched"))
        assert cli.main(argv) == 0
        rendered, report = transcript(capsys)
        assert current(rendered.parent)[0] == index
        assert "Task cost: $0 (reused job)" in report and "Example" in rendered.read_text()

        index_path.write_bytes(json_bytes({**index, "request_sha256": "0" * 64}))
        assert cli.main(argv) == 2
        assert "job-outdated" in capsys.readouterr().err

    dispatched = []

    def observe_dispatch(identifier, *, store, **options):
        assert identifier != str(job_id)
        dispatched.append(identifier)
        return job_status(identifier, store=store)

    monkeypatch.setattr(everyday, "run_job", observe_dispatch)
    cli.main([*argv, "--chunk-seconds", "2"])
    assert json.loads(index_path.read_text())["job_id"] == dispatched[-1]

    index_path.write_bytes(json_bytes(index))
    with source.open("r+b") as audio:
        audio.seek(44)
        audio.write(b"\x01")
    cli.main(argv)
    assert json.loads(index_path.read_text())["job_id"] == dispatched[-1]
    assert len(set(dispatched)) == 2


def test_modern_directory_reuses_pre_layer_signature(context, tmp_path):
    """A finished paid job survives absent planning fields in its original directory signature."""
    from ai_transcribe import engine
    from ai_transcribe.domain import json_bytes
    from support.cloud import TransportTools

    request, policy, store = context
    request = resolve(setup="cli", call={"source.location": request["source.location"],
                      "output.dir": str(tmp_path / "output"), "regions.mode": "off",
                      "routing.model": "openrouter:microsoft/mai-transcribe-2"})
    source = Path(request["source.location"])
    posts = []

    def transport(payload):
        posts.append(payload)
        return HTTPResponse(200, b'{"text":"Finished paid job","usage":{"cost":0.0001}}')

    def execute(value):
        outcome = engine.execute(value, store=store, policy=policy, runner=TransportTools(duration=2),
                                 http_transport=transport)
        return outcome, engine.result("run", outcome)

    initial, paid = execute(request.with_values({"routing.setup_order": None}))
    assert paid.status == "succeeded" and len(posts) == 1
    index_path = initial.transcript.parent / everyday.CURRENT
    index = json.loads(index_path.read_bytes())
    old = initial.request.document()
    del old["output"], old["custody"], old["evidence"]["reference_pcm"]
    del old["layers"], old["readings"], old["source"]["observations"], old["source"]["observations_sha256"]
    del old["routing"]["setup_order"]
    for key in everyday.cloud_retry.OPTIONS:
        del old["cloud"][key]
    old["source"]["sha256"] = str(Sha256.of(source.read_bytes()))
    if info := initial.request["source.info_json"]:
        old["source"]["info_sha256"] = str(Sha256.of(Path(info).read_bytes()))
    index["request_sha256"] = str(Sha256.of(json_bytes(old)))
    index_path.write_bytes(json_bytes(index))

    reused, result = execute(request)
    assert reused.reused and result.bundle == paid.bundle and result.text == paid.text
    assert len(posts) == 1
    changed, result = execute(request.with_values({"layers": {"text": "require"}}))
    assert not changed.reused and result.bundle.job_id != paid.bundle.job_id and len(posts) == 2
    index_path.write_bytes(json_bytes(index))
    source.write_bytes(b"different synthetic audio")
    changed, result = execute(request)
    assert not changed.reused and result.bundle.job_id != paid.bundle.job_id and len(posts) == 3


def test_local_worker_that_exits_without_output_reports_its_typed_problem(context, tmp_path, monkeypatch, capsys):
    # Rejects a render that derives suppliers from the failed pass's missing route and ends in a traceback.
    request, policy, store = context
    install_assets(policy, tmp_path, profile="cpu")
    run_with(monkeypatch, store=store, policy=policy, runner=FakeTools(duration=1), worker=lambda *args, **options: 1)
    assert cli.main([request["source.location"], "--output-dir", str(tmp_path / "output"), "--backend", "local"]) == 4
    assert "ai-transcribe: worker-start-failed: Local worker produced no start evidence" in capsys.readouterr().err


def test_use_case_runs_its_designated_cloud_model_instead_of_the_local_route(command, tmp_path, capsys):
    # Rejects `--for tech` that still transcribes with the eligible local route first.
    argv, _, policy, store, tools, calls = command
    install_assets(policy, tmp_path, profile="cpu")
    assert cli.main([*argv, "--preset", "cheap", "--for", "tech"]) == 0
    path, _ = transcript(capsys)
    assert calls["http"] and not calls["worker"]
    entry, bundle = current(path.parent)
    request = store.job_status(OpaqueId.parse(entry["job_id"])).submission.request["request"]
    assert request["routing"]["for"] == "technical" and request["routing"]["preset"] == "cheap"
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
    run_with(monkeypatch, store=store, policy=policy, runner=FakeTools(duration=1), http_transport=transport)
    argv = [request["source.location"], "--output-dir", str(tmp_path / "output"), "--prefer", "cloud", "--no-fallback",
            "--set", "cloud.retry_rate_limit_max_attempts=3", "--set", "cloud.pacing_max_interval_seconds=0"]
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
    run_with(monkeypatch, store=store, policy=policy, runner=FakeTools(duration=1), http_transport=transport)
    assert cli.main([request["source.location"], "--output-dir", str(tmp_path / "output"), "--model", "openrouter:microsoft/mai-transcribe-2"]) != 0
    captured = capsys.readouterr()
    assert not captured.out
    stderr = captured.err
    index, = (tmp_path / "output").rglob("current.json")
    entry, bundle = current(index.parent)
    output = index.parent / "transcript.md"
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
    run_with(monkeypatch, store=store, policy=policy, runner=tools, worker=fake_worker)
    assert cli.main(argv) == 0
    path, stderr = transcript(capsys)
    _, bundle = current(path.parent)
    manifest = EvidenceManifest.from_bytes(read_bytes(bundle / "manifest.json"))
    assert len(requests) == 1 and "$0.003000" in stderr
    assert manifest.fallbacks[0].reason.code.value == "engine-not-installed"
    assert verify_conversion(bundle, path) == ()


def test_everyday_reports_unknown_cost_without_presenting_estimate_as_reported(context, tmp_path, monkeypatch, capsys):
    request, policy, store = context
    run_with(monkeypatch, store=store, policy=policy, runner=FakeTools(duration=1), http_transport=lambda _: HTTPResponse(200, b'{"text":"Example"}'))
    assert cli.main([request["source.location"], "--output-dir", str(tmp_path / "output"), "--model", "openai:gpt-transcribe"]) == 0
    path, stderr = transcript(capsys)
    assert "reported cost unavailable" in stderr
    report = json.loads(read_bytes(path.parent / "usage.json"))["route_report"]
    assert report["actual_cost_usd"] is None and report["retry_count"] == 0
    assert report["routes_tried"] == report["final_routes"] == ["openai:gpt-transcribe"]


def test_default_root_avoids_v1_directories_and_preserves_explicit_root(command, tmp_path, capsys, monkeypatch):
    argv, request, policy, _, tools, calls = command
    install_assets(policy, tmp_path, profile="cpu")
    data = tmp_path / "xdg-data"
    monkeypatch.setenv("XDG_DATA_HOME", str(data))
    metadata = json.loads(read_bytes(Path(request["source.info_json"])))
    metadata["timestamp"] = Path(request["source.location"]).stat().st_mtime
    old_directory = output_directory(data / "ai-transcribe", metadata)
    old_directory.mkdir(parents=True)
    (old_directory / "transcript.bundle.json").write_bytes(b"unread v1 bundle")
    (old_directory / "transcript.md").write_bytes(b"retained v1 transcript")
    original = tree(old_directory)
    assert cli.main([request["source.location"]]) == 0
    path, _ = transcript(capsys)
    assert path.parent == output_directory(data / "ai-transcribe" / "transcripts", metadata)
    assert tree(old_directory) == original
    assert len(calls["worker"]) == 1 and not calls["http"]
    assert cli.main(["evidence", "export", request["source.location"]]) == 0
    assert transcript(capsys)[0] == path
    assert tree(old_directory) == original and len(calls["worker"]) == 1
    assert cli.main(argv) == 0
    explicit_path, _ = transcript(capsys)
    assert explicit_path.parent == output_directory(Path(argv[-1]), metadata)
    assert tree(old_directory) == original


def test_render_only_source_reports_ambiguous_and_missing_candidates(command, tmp_path, capsys, monkeypatch):
    import shutil
    from ai_transcribe.domain import ErrorCode, ProviderFailure
    argv, request, policy, _, tools, calls = command
    install_assets(policy, tmp_path, profile="cpu")
    assert cli.main(argv) == 0
    path, _ = transcript(capsys)
    root = Path(argv[-1])
    duplicate = path.parent.with_name("Another title [example-video]")
    shutil.copytree(path.parent, duplicate)
    before = tree(root)
    tools.argv.clear()
    with pytest.raises(ProviderFailure) as failure:
        everyday._resolve_render_source(request["source.location"], root, None)
    problem = failure.value.problem
    assert problem.code is ErrorCode.INVALID_REQUEST
    assert problem.recovery[0].operation == "evidence export"
    assert set(problem.recovery[0].arguments["candidates"]) == {str(path.parent), str(duplicate)}
    assert cli.main(["evidence", "export", request["source.location"], *argv[1:]]) == 2
    stderr = capsys.readouterr().err
    assert "invalid-request" in stderr and str(path.parent) in stderr and str(duplicate) in stderr
    assert cli.main(["evidence", "export", "https://youtu.be/MISSING_ID", *argv[1:]]) == 2
    stderr = capsys.readouterr().err
    assert "Candidates: none" in stderr and str(path.parent) in stderr and str(duplicate) in stderr
    assert tree(root) == before and not tools.argv and len(calls["worker"]) == 1


def test_route_report_distinguishes_planned_attempted_and_final_outcomes():
    from ai_transcribe.domain import CostEstimate, ErrorCode, EvidenceRecord, Fallback, IdKind, OpaqueId, Problem, Producer, Status
    from ai_transcribe.everyday import _route_report, run_report

    def evidence(kind, data, *, options=None, status=Processing.SUCCEEDED, fallbacks=()):
        return EvidenceRecord(OpaqueId.mint(IdKind.RECORD), kind, Producer("example", "1"),
                              options or {}, Status(status), (), data, fallbacks)

    cloud = "openrouter:example/model"
    local = "local:cpu:example"
    unspent = "openrouter:example/unspent"
    fallback = "local:cuda:example"
    skipped = "openai:example/unused"
    unrelated = "openai:example/other"
    choices = (
        ("wrong-engine", "other", "example", "local", "cpu"),
        ("wrong-model", "whisper", "different", "local", "cpu"),
        ("wrong-profile", "whisper", "example", "local", "cuda"),
        (local, "whisper", "example", "local", "cpu"),
        (unspent, "openrouter", "example/unspent", "openrouter", None),
        (cloud, "openrouter", "example/model", "openrouter", None),
    )
    plan = evidence("route-plan", {"routes": [{"route": {"id": choice, "engine": engine, "model": model,
        "backend": backend, "profile": profile}} for choice, engine, model, backend, profile in choices]})
    reason = Problem.make(ErrorCode.ENGINE_NOT_INSTALLED, "synthetic local availability")
    cost = CostEstimate(0, 0, 0, None)
    outcome = evidence("provider-outcome", {"pacing_allowance_seconds": 8, "actual_cost_usd": .03},
                       fallbacks=(Fallback(fallback, local, reason, cost), Fallback(cloud, skipped, reason, cost)))
    paced = {"interval": {"id": "chunk-b"}, "attempt_number": 2, "wait_seconds": 3,
             "wait_reason": "route-pacing", "wait_state": "completed", "wait_elapsed_seconds": 2.5,
             "route": cloud}
    failed = {"attempt_id": "a", "interval": {"id": "chunk-a"}, "attempt_number": 1,
              "http_status": 429, "wait_seconds": 2, "wait_reason": "retry-after", "wait_state": "cancelled",
              "wait_elapsed_seconds": 1, "retried": False, "provider_reported_cost_usd": .01}
    dispatched = {"attempt_id": "b", "interval": {"id": "chunk-b"}, "attempt_number": 2,
                  "http_status": 200, "retried": True, "billing": "documented-unbilled",
                  "provider_reported_cost_usd": .02, "reported_model": "example/upstream",
                  "reported_provider": "Example", "pacing_wait": paced}
    cloud_read = evidence("inference", {"route_kind": "cloud", "engine": "openrouter", "model": "example/model",
                                      "started_at": 3, "requests": [failed, dispatched], "speaker_scope": "chunk-local"})
    local_read = evidence("inference", {"route_kind": "local", "engine": "whisper", "model": "example",
                                      "started_at": 1}, options={"requested_device": "cpu"})
    refused = evidence("inference", {"route_kind": "cloud", "engine": "openrouter", "model": "example/unspent",
                                    "started_at": 2, "requests": [{"attempt_id": "c"}]})
    passes = evidence("transcription-passes", {"passes": [
        {"kind": "transcribe", "projection_id": "projection", "route": cloud,
         "chunk_routes": {"chunk-a": local, "chunk-b": cloud}},
        {"kind": "transcribe", "projection_id": None, "route": unspent},
        {"kind": "align", "projection_id": "other", "route": unrelated},
    ]})
    records = [plan, cloud_read, local_read, refused, outcome, passes]
    report = _route_report(records)
    assert report["routes_tried"] == [fallback, local, unspent, cloud, skipped]
    assert report["attempted_routes"] == [local, cloud]
    assert report["final_routes"] == [local, cloud]
    assert report["chunk_routes"] == [
        {"projection_id": "projection", "chunk": "chunk-a", "route": local},
        {"projection_id": "projection", "chunk": "chunk-b", "route": cloud},
    ]
    assert report["route_suppliers"] == [{"route": cloud, "backend": "openrouter", "model": "example/model",
                                         "reported_models": ["example/upstream"], "reported_providers": ["Example"]}]
    assert report["speaker_scope"] == "chunk-local" and report["cost_basis"] == "provider-reported"
    assert report["waits"] == [
        {"route": cloud, "chunk": "chunk-a", "attempt": 1, "seconds": 2,
         "reason": "retry-after", "state": "cancelled", "elapsed_seconds": 1},
        {"route": cloud, "chunk": "chunk-b", "attempt": 2, "seconds": 3,
         "reason": "route-pacing", "state": "completed", "elapsed_seconds": 2.5},
    ]
    assert (report["retry_wait_seconds"], report["pacing_wait_seconds"], report["wait_seconds"]) == (2, 3, 5)
    assert report["retry_count"] == report["unbilled_error_count"] == 1
    assert report["pacing_allowance_seconds"] == 8 and not report["cancelled"]
    assert report["reported_cost_subtotal_usd"] == report["actual_cost_usd"] == .03
    public = run_report(records)
    assert public["final_routes"] == [local, cloud] and public["has_cloud_requests"]
    assert [entry["from"] for entry in public["fallbacks"]] == [fallback, cloud]

    requirement = evidence("request", {"features": {"speakers": "require"}})
    assert _route_report([requirement])["speaker_scope"] is None
    assert _route_report([requirement, local_read])["speaker_scope"] == "chunk-local"
    only_local = _route_report([plan, local_read])
    assert only_local["cost_basis"] == "local" and only_local["speaker_scope"] is None
    cancelled = evidence("provider-outcome", {}, status=Processing.CANCELLED)
    assert run_report([cancelled])["cancelled"] is True


def test_export_names_disambiguate_route_tails_and_stable_projection_identity():
    from ai_transcribe.everyday import _names

    def names(*routes):
        ids = [f"projection-{index:032x}" for index in range(len(routes))]
        rows = [{"projection_id": identifier, "route": route} for identifier, route in zip(ids, routes, strict=True)]
        try:
            result = _names(rows)
        except AttributeError as error:
            pytest.fail(f"An unavailable route did not receive its export name: {error}")
        return tuple(result[identifier] for identifier in ids)

    assert names("openai:family/EXAMPLE 1.2", "openrouter:./-.", None) == ("example-1.2", "model", "unavailable")
    assert names("openai:one/shared", "openrouter:two/shared") == ("openai-one-shared", "openrouter-two-shared")
    assert names("openai:one/shared", "openai:one/shared") == (
        "openai-one-shared-00000000", "openai-one-shared-00000001",
    )
    assert names(None, None, "openai:unavailable") == (
        "projection-00000000000000000000000000000000",
        "projection-00000000000000000000000000000001", "openai-unavailable",
    )


def test_export_index_preserves_split_ownership_and_reads_retained_legacy_mapping(tmp_path):
    from ai_transcribe.domain import ErrorCode, ProviderFailure
    from ai_transcribe.everyday import _exports

    def read_index():
        try:
            return _exports(tmp_path)
        except (ProviderFailure, TypeError, KeyError) as error:
            pytest.fail(f"A valid export index did not preserve its ownership: {error}")

    path = tmp_path / "exports.json"
    assert read_index() == {"sources": {}, "primary": None}
    files = ["transcript.md", "segments.json", "meta.json", "usage.json"]
    path.write_text(json.dumps({"bundle": "older", "files": files}))
    assert read_index() == {"sources": dict.fromkeys(files, "older"),
                                  "primary": {"bundle": "older", "projection_id": None}}
    path.write_text(json.dumps({"bundle": "older", "files": ["segments.json"]}))
    assert read_index() == {"sources": {"segments.json": "older"}, "primary": None}
    sources = {**dict.fromkeys(files, "older"), "transcript-revision.md": "newer"}
    primary = {"bundle": "older", "projection_id": "projection-" + "a" * 32}
    path.write_text(json.dumps({"bundle": "newer", "sources": sources, "files": list(sources), "primary": primary}))
    assert read_index() == {"sources": sources, "primary": primary}
    for not_derived in ("transcript/archive.md", "unrelated.md"):
        path.write_text(json.dumps({"sources": {not_derived: "older"}}))
        with pytest.raises(ProviderFailure) as refusal:
            _exports(tmp_path)
        assert refusal.value.problem.code is ErrorCode.INVALID_REQUEST
        assert refusal.value.problem.field == "exports.json"


def test_usage_report_keeps_primary_supplier_authority_and_exact_cost_fields(tmp_path):
    from types import SimpleNamespace
    from ai_transcribe.domain import EvidenceRecord, IdKind, Producer, Status
    from ai_transcribe.everyday import _reports

    def record(kind, data):
        return EvidenceRecord(OpaqueId.mint(IdKind.RECORD), kind, Producer("example", "1"), {}, Status(), (), data)

    job = OpaqueId.mint(IdKind.JOB)
    bundle = OpaqueId.mint(IdKind.BUNDLE)
    manifest = SimpleNamespace(job_id=job, id=bundle)
    cloud, direct, local = "openrouter:example/model", "openai:example/direct", "local:cpu:example"
    summary = record("transcription-summary", {"acquisition": {"info_json": None}, "source": {"title": "Owned metadata"}})
    costs = {"actual_cost_usd": .03, "estimated_cost_usd": .06, "reserved_unconfirmed_cost_usd": .02,
             "confirmed_cost_usd": .03, "conservative_cost_usd": .05,
             "no_generation_created_unconfirmed_cost_usd": .01, "no_generation_created_unconfirmed_count": 1}
    outcome = record("provider-outcome", costs)
    provider_rows = [{"route": cloud, "reported_provider": "retained cloud"},
                     {"route": direct, "reported_provider": "retained direct"}]
    selected = record("inference", {"route_kind": "cloud", "model": "example/model", "engine": "openrouter",
                                    "requests": provider_rows, "usage": [{"seconds": 1}]})
    unrelated = record("inference", {"route_kind": "local", "model": "wrong", "engine": "local",
                                     "usage": [{"seconds": 99}]})
    passes = [
        {"projection_id": "other", "route": local, "inference": {"path": f"records/{unrelated.id}.json"}, "status": {}},
        {"projection_id": "selected", "route": cloud, "inference": {"path": f"records/{selected.id}.json"},
         "status": {}, "chunk_routes": {"c0": cloud, "c1": direct}},
    ]

    def report(*, first=selected, actual=passes, additional=()):
        try:
            meta, result = _reports(tmp_path, manifest, (outcome, unrelated, first, *additional), summary, actual,
                                    "selected", tmp_path)
        except (AttributeError, TypeError) as error:
            pytest.fail(f"A qualified primary report did not retain its usage evidence: {error}")
        assert json.loads(meta.read_bytes()) == {"title": "Owned metadata"}
        usage = json.loads(result.read_bytes())
        assert costs.keys() <= usage.keys()
        assert {key: usage[key] for key in costs} == costs
        assert usage["total_cost"] == .03 and usage["job_id"] == str(job) and usage["bundle_id"] == str(bundle)
        assert usage["references"] == [{"path": f"records/{outcome.id}.json"}]
        return usage

    mixed = report()
    assert mixed["backend"] == mixed["model"] == "mixed"
    assert mixed["chunks"] == [{"seconds": 1}]
    assert [s["reported_providers"] for s in mixed["route_suppliers"]] == [["retained cloud"], ["retained direct"]]
    [reduced] = passes[1:]
    reduced = {**reduced, "chunk_routes": {}}
    single = report(actual=[passes[0], reduced])
    assert single["backend"] == "openrouter" and single["model"] == "example/model"
    assert [s["route"] for s in single["route_suppliers"]] == [cloud]

    recorded = [{"route": cloud, "backend": "openrouter", "model": "example/model",
                 "reported_models": ["pinned"], "reported_providers": ["historical"]}]
    qualified = replace(selected, data={**selected.data, "route_suppliers": recorded})
    assert report(first=qualified)["route_suppliers"] == recorded
    pass_evidence = record("transcription-passes", {"passes": [{**reduced, "kind": "transcribe"}]})
    assert report(first=qualified, additional=(pass_evidence,))["route_suppliers"][0]["reported_providers"] != ["historical"]
    no_match = report(actual=[passes[0], {**reduced, "inference": None}])
    assert no_match["backend"] == "openrouter" and no_match["model"] is None and no_match["chunks"] == []
    assert report(actual=[passes[0], {**reduced, "route": None}])["backend"] is None


def test_run_report_requires_a_supplier_generation_and_unconfirmed_cost_before_reconciliation():
    from ai_transcribe.domain import EvidenceRecord, IdKind, OpaqueId, Producer, Status
    from ai_transcribe.everyday import run_report

    def evidence(kind, data):
        return EvidenceRecord(OpaqueId.mint(IdKind.RECORD), kind, Producer("example", "1"), {}, Status(), (), data)

    def report(records):
        try:
            return run_report(records)
        except (AttributeError, KeyError, TypeError) as error:
            pytest.fail(f"Retained attempts did not produce a typed run report: {error}")

    idle = report([])
    assert idle["reconciled"] is False and idle["needs_reconciliation"] is False and idle["has_cloud_requests"] is False
    assert "requests" not in idle
    regular = evidence("provider-outcome", {})
    confirmed = evidence("cloud-cost-reconciliation", {})
    assert report([regular])["reconciled"] is False
    assert report([confirmed, regular])["reconciled"] is True

    for backend, identifier, price, cost_source, expected, subtotal in (
        ("openrouter", None, None, None, False, None),
        ("openrouter", "id", None, None, True, None),
        ("openrouter", "id", 0, None, True, None),
        ("openrouter", "id", 0, "generation-total-cost", False, 0),
        ("openrouter", "id", 1, "recognized-source", False, 1),
        ("openrouter", "id", .001, None, False, .001),
        ("openai", "legacy-id", 0, "response-usage", True, 0),
    ):
        row = {"http_status": 200, "provider_reported_cost_usd": price, "cost_source": cost_source,
               "response_headers": {"x-generation-id": identifier}}
        inference = evidence("inference", {"engine": backend, "model": "example", "route_kind": "cloud",
                                          "requests": [row]})
        actual = report([inference, regular])
        assert actual["needs_reconciliation"] is expected and actual["has_cloud_requests"] is True
        assert actual["attempted_routes"] == [f"{backend}:example"]
        assert actual["reported_cost_subtotal_usd"] == subtotal


def test_cost_lines_keep_reuse_paid_and_unconfirmed_subtotals_distinct(tmp_path):
    from ai_transcribe.everyday import cost_lines, run_report

    report = run_report([])
    idle = cost_lines(report, reused=False)
    assert "Routes tried: none" in idle and "Final routes: none" in idle
    assert idle[-1] == "Task cost: $0 (no inference ran)"
    assert not any("subtotal" in line for line in idle)

    paid = {**report, "attempted_routes": ["openrouter:example"], "final_routes": ["openrouter:example"],
            "has_cloud_requests": True, "actual_cost_usd": .002, "estimated_cost_usd": .01,
            "reported_cost_subtotal_usd": .002, "cost_basis": "provider-reported"}
    assert cost_lines(paid, reused=False)[-1] == "Task cost: $0.002000 (provider-reported)"
    assert not any("Reported cost subtotal:" in line for line in cost_lines(paid, reused=False))

    unconfirmed = {**paid, "actual_cost_usd": None, "needs_reconciliation": True, "reconciled": True}
    try:
        reused = cost_lines(unconfirmed, reused=True)
    except (AttributeError, KeyError, TypeError, ValueError) as error:
        pytest.fail(f"A reused or unconfirmed job lost its typed cost report: {error}")
    assert "Task cost: $0 (reused job)" in reused and "Recorded job cost: unavailable" in reused
    assert "Reported cost subtotal: $0.002 (incomplete)" in reused
    assert not any("Latest reconciliation bundle" in line for line in reused)
    assert reused[-1] == "Unconfirmed cost remains; run: ai-transcribe evidence reconcile <bundle>"
    route = tmp_path / "released result"
    current = cost_lines(unconfirmed, reused=True, bundle=route, include_hint=False)
    assert f"Latest reconciliation bundle: {route}" in current and current[-1] == "Task cost: $0 (reused job)"
    assert "Task cost: $0.010000 (estimated; reported cost unavailable)" in cost_lines(unconfirmed, reused=False)


def test_render_owns_primary_aliases_and_correction_by_verified_reading(tmp_path, monkeypatch):
    from ai_transcribe import everyday
    from ai_transcribe.domain import EvidenceManifest, EvidenceRecord, IdKind, OpaqueId, Producer, ProviderFailure, Status, TranscriptHeader

    directory = tmp_path / "exports-visible"
    a = tmp_path / "run-abcd1234-old" / "bundle"
    b = tmp_path / "run-7890abcd-new" / "bundle"
    producer = Producer("example", "1")
    manifest = EvidenceManifest(OpaqueId.mint(IdKind.BUNDLE), OpaqueId.mint(IdKind.JOB), producer, Status())
    route = "openrouter:family/shared"
    alternate = "openai:auxiliary"
    inferences = {key: {"path": f"records/{OpaqueId.mint(IdKind.RECORD)}.json"} for key in (route, alternate)}
    calls, summaries = [], []

    def value(kind, data, options=None):
        return EvidenceRecord(OpaqueId.mint(IdKind.RECORD), kind, producer, options or {}, Status(), (), data)

    def projection_id():
        return str(OpaqueId.mint(IdKind.PROJECTION))

    def result_summary(identifier, label):
        return value("transcription-summary", {"projection": {"id": identifier}, "label": label,
                                               "inference": {"engine": "openrouter", "model": "family/shared"}})

    def pass_for(identifier, route):
        return {"projection_id": identifier, "route": route, "inference": inferences[route],
                "status": manifest.status.to_dict()}

    def inventory(identifier, *passes):
        return value("transcription-passes", {"passes": list(passes)}, {"primary_projection_id": identifier})

    def convert(bundle, *, projection, format, output, comparisons=()):
        calls.append((bundle, projection, format, output.name, tuple(comparisons)))
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(projection + "\n")
        everyday.descriptor_path(output).write_text(format + "\n")

    def reports(bundle, manifest, records, summary, passes, primary, export):
        summaries.append((bundle, summary.data["label"], primary, passes[0]["inference"]))
        output = export / "usage.json"
        output.write_text(summary.data["label"] + "\n")
        return [output]

    def read_output(path):
        assert path is not None and path.is_file(), f"Expected retained export: {path}"
        return path.read_text()

    def render(bundle, *records, promote=False):
        try:
            return everyday._render(bundle, directory, manifest, records, promote=promote)
        except (AttributeError, KeyError, TypeError, ValueError, StopIteration, ProviderFailure) as error:
            pytest.fail(f"Verified render inputs lost their output ownership: {error}")

    monkeypatch.setattr(everyday, "convert", convert)
    monkeypatch.setattr(everyday, "_reports", reports)

    with pytest.raises((AttributeError, KeyError, TypeError, ProviderFailure)) as missing:
        everyday._render(a, directory, manifest, (), promote=False)
    assert type(missing.value) is ProviderFailure
    assert missing.value.problem.message == "Everyday rendering requires a provider transcription summary"
    assert render(a, result_summary(None, "empty")) is None and not calls

    first, extra, staged = projection_id(), projection_id(), projection_id()
    old = result_summary(first, "old")
    aliases = render(a, old)
    assert aliases == directory / "transcript.md"
    assert read_output(aliases) == first + "\n"
    assert read_output(directory / "segments.jsonl") == first + "\n"
    assert read_output(directory / "transcript-shared.md") == first + "\n"
    assert summaries and summaries[-1] == (a, "old", first, None)

    base = inventory(first, pass_for(first, route), pass_for(extra, alternate))
    assert render(a, old, base) == aliases
    diff = directory / "transcript.diff.md"
    assert read_output(diff) == first + "\n" and everyday.descriptor_path(diff).is_file()
    assert any(call[1] == first and call[-1] == (extra,) for call in calls)
    assert read_output(directory / "usage.json") == "old\n"

    standin = result_summary(staged, "staged")
    new_routes = inventory(staged, pass_for(staged, route))
    named = render(b, standin, new_routes)
    assert named == directory / "transcript-shared-7890abcd.md" and read_output(named) == staged + "\n"
    assert read_output(aliases) == first + "\n"
    assert diff.exists() and read_output(directory / "usage.json") == "old\n"
    assert everyday._exports(directory)["primary"]["projection_id"] == first

    assert render(b, standin, new_routes, promote=True) == aliases
    assert read_output(aliases) == staged + "\n" and read_output(directory / "usage.json") == "staged\n"
    assert not diff.exists() and not everyday.descriptor_path(diff).exists()
    assert read_output(directory / "transcript-auxiliary.md") == extra + "\n"
    assert everyday._exports(directory)["primary"]["projection_id"] == staged

    merged, corrected = projection_id(), projection_id()
    current = result_summary(merged, "new contribution")
    binding = f"projections/{merged}.jsonl"
    correction = value("contribution", {
        "projection": {"id": merged, "path": binding}, "summary": {"path": f"records/{current.id}.json"},
        "correction": {"projection": {"id": corrected}},
    })
    header = TranscriptHeader(OpaqueId.parse(merged), manifest.job_id, producer, (),
                              OpaqueId.mint(IdKind.SEGMENTATION), OpaqueId.mint(IdKind.PLAN), {"route": route})

    def retained(bundle, manifest, member):
        assert bundle == b and member == binding
        return header.to_bytes()

    monkeypatch.setattr(everyday, "_artifact_bytes", retained)
    assert render(b, standin, inventory(staged, pass_for(staged, route), pass_for(extra, alternate)),
                  current, correction) == aliases
    assert read_output(aliases) == merged + "\n"
    assert read_output(directory / "transcript.normalized.md") == corrected + "\n"
    assert read_output(directory / "segments.normalized.jsonl") == corrected + "\n"
    assert read_output(directory / "usage.json") == "new contribution\n"
    assert summaries[-1] == (b, "new contribution", merged, pass_for(staged, route)["inference"])
    assert any(call[1] == merged and call[-1] == (extra,) for call in calls)
    index = everyday._exports(directory)
    assert index["primary"]["projection_id"] == merged
    assert all((directory / path).exists() for path in index["sources"])


def test_everyday_run_reuses_only_verified_job_handles_and_keeps_exact_custody(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from ai_transcribe import custody
    from ai_transcribe.domain import (
        ErrorCode, EvidenceRecord, IdKind, Problem, Producer, ProviderEnvelope, ProviderFailure, Status, json_bytes,
    )

    job = OpaqueId.mint(IdKind.JOB)
    producer = Producer("synthetic", "1")
    storage_problem = Problem.make(ErrorCode.STORAGE_FAILURE, "Synthetic storage refusal")
    corrupt_problem = Problem.make(ErrorCode.BUNDLE_INVALID, "Bad evidence digest", field="manifest.json")
    attachment = EvidenceRecord(OpaqueId.mint(IdKind.RECORD), "source-custody", producer, {}, Status(), (), {})
    reading = EvidenceRecord(OpaqueId.mint(IdKind.RECORD), "inference", producer, {}, Status(), (), {})
    manifest = EvidenceManifest(OpaqueId.mint(IdKind.BUNDLE), job, producer, Status(Processing.SUCCEEDED))

    for label, source, keep, only_hold, pcm in (
        ("reuse", "/example/input.webm", False, False, False),
        ("checkpoint", "/example/input.webm", False, False, False),
        ("keep", "/example/input.webm", True, False, False),
        ("hold-http", "http://example.invalid/media", False, True, False),
        ("hold-https", "https://example.invalid/media", False, True, False),
        ("pcm", "/example/input.webm", False, False, True),
        ("custody-failed", "/example/input.webm", True, False, False),
        ("inconsistent", "/example/input.webm", False, False, False),
        ("corrupt", "/example/input.webm", False, False, False),
        ("no-export", "/example/input.webm", False, False, False),
    ):
        directory = tmp_path / label
        initial = directory / "runs" / "retained" / "evidence"
        initial.parent.mkdir(parents=True)
        rendered = directory / "transcript.md"
        request = resolve(call={"source.location": source, "custody.retain_source": keep,
                                "custody.hold_only": only_hold, "evidence.reference_pcm": pcm})
        index = {"job_id": str(job), "bundle": str(initial.relative_to(directory)),
                 "request_sha256": everyday._signature(request, {})}
        if label == "checkpoint":
            index["request_sha256"] = "0" * 64
        (directory / everyday.CURRENT).write_bytes(json_bytes(index))
        dispatches, reused, deposits, checked, published = [], [], [], [], []
        store = SimpleNamespace(has_job=lambda identifier: identifier == job,
                                custody_locations=lambda identifier: [identifier],
                                job_status=lambda identifier: identifier)
        call = SimpleNamespace(timer=lambda phase, **_: dispatches.append(phase),
                               reused=False, reuse=lambda evidence: reused.append(tuple(evidence)))
        problem = (storage_problem, corrupt_problem) if label == "corrupt" else (
            (storage_problem,) if label == "custody-failed" else ())
        saved = ProviderEnvelope("job result", job, status=Status(Processing.SUCCEEDED), problems=problem,
                                 data={"bundle_dir": str(initial if label != "inconsistent" else directory / "foreign")})

        def job_result(identifier, *, store):
            checked.append(identifier)
            return saved

        def deposit(bundle, **fields):
            assert bundle == initial and fields["store"] is store
            deposits.append((fields["source_path"], fields["keep_source"], fields["only_hold"], fields["keep_pcm"]))
            has_problem = label == "custody-failed"
            return ProviderEnvelope("evidence deposit", job,
                status=Status(Processing.UNAVAILABLE if has_problem else Processing.SUCCEEDED),
                problems=(storage_problem,) if has_problem else (), data={"reused": not has_problem})

        def records(bundle, envelope):
            assert bundle == initial and envelope.job_id == job
            return None if label == "no-export" else (manifest, [reading])

        def render(bundle, folder, trusted, files, *, promote):
            assert (bundle, folder, trusted, files, promote) == (initial, directory, manifest, [reading], False)
            published.append(bundle)
            return rendered

        def attachments(bundle, trusted, locations, *, warnings):
            assert (bundle, trusted, locations) == (initial, manifest, [job])
            warnings.append({"message": "synthetic attachment", "bundle_dir": str(initial)})
            return [(None, None, attachment)]

        def checkpoint(entry, identifier, current, hashes, folder, active_store):
            assert (entry, identifier, current, hashes, folder, active_store) == (index, job, request, {}, directory, store)
            return label == "checkpoint"

        def no_attempt(*args, **options):
            pytest.fail("A verified cached job attempted paid inference or creation")

        with monkeypatch.context() as patch:
            patch.setattr(everyday, "submit", no_attempt)
            patch.setattr(everyday, "_checkpoint_match", checkpoint)
            patch.setattr(everyday, "run_job", no_attempt)
            patch.setattr(everyday, "job_result", job_result)
            patch.setattr(everyday, "_result_records", records)
            patch.setattr(everyday, "_render", render)
            patch.setattr(custody, "deposit_bundle", deposit)
            patch.setattr(custody, "load_custody_evidence", attachments)
            if label in ("inconsistent", "corrupt"):
                with pytest.raises((ProviderFailure, StopIteration)) as refusal:
                    everyday._run(request, {}, directory, store, None, None, None, None, call)
                assert isinstance(refusal.value, ProviderFailure)
                if label == "inconsistent":
                    assert refusal.value.problem.field == everyday.CURRENT
                    assert "Job and bundle handles disagree" in refusal.value.problem.message
                else:
                    assert refusal.value.problem == corrupt_problem
                assert not published and not deposits
                continue
            try:
                outcome = everyday._run(request, {}, directory, store, None, None, None, None, call)
            except (KeyError, TypeError, ValueError, StopIteration, ProviderFailure) as error:
                pytest.fail(f"Verified cached job did not preserve its consumer outcome: {error}")

        assert outcome.reused and call.reused and json.loads((directory / everyday.CURRENT).read_text()) == index
        if keep or only_hold or pcm:
            assert deposits == [(None if only_hold else source, keep or only_hold, only_hold, pcm)], label
            assert checked == [str(job), str(job)]
        else:
            assert deposits == [] and checked == [str(job)]
        if label == "no-export":
            assert outcome.bundle is outcome.transcript is outcome.verified is None
            assert published == reused == [] and outcome.records == ()
            continue
        assert outcome.bundle == initial and outcome.transcript == rendered and published == [initial]
        assert reused == [(reading,)] and dispatches == ["export"]
        assert outcome.records == (reading, attachment) and outcome.verified == (manifest, (reading,))
        assert outcome.notes[-1].startswith("Custody warning: synthetic attachment")
        assert (len(outcome.notes) == 2) is (deposits != [] and label != "custody-failed")
        if label == "custody-failed":
            assert outcome.envelope.status.processing is Processing.UNAVAILABLE
            assert outcome.envelope.problems == (storage_problem, storage_problem)


def test_everyday_run_admits_new_or_unattempted_work_with_exact_credentials_and_durable_index(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from ai_transcribe.domain import IdKind, ProviderEnvelope, Status, json_bytes
    from ai_transcribe.provider import ProviderPolicy

    request = resolve(call={"source.location": "/example/input.webm"})
    previous, submitted = OpaqueId.mint(IdKind.JOB), OpaqueId.mint(IdKind.JOB)
    for label, changes, started, preserve, expected_credentials in (
        ("new-auto", {}, False, False, set(everyday.keys.BACKENDS)),
        ("force-settled", {"output.force": True}, True, False, set(everyday.keys.BACKENDS)),
        ("resume", {"routing.backend": "openai"}, True, True, {"openai"}),
        ("explicit", {"routing.model": "openai:gpt-transcribe"}, False, False, {"openai"}),
        ("offline", {"routing.offline": True}, False, False, set()),
        ("provided-policy", {}, False, False, None),
    ):
        folder = tmp_path / label
        effective = request.with_values(changes)
        signature = everyday._signature(effective, {})
        provisional = folder / "runs" / "retained" / "evidence"
        if started:
            provisional.parent.mkdir(parents=True)
            entry = {"job_id": str(previous), "bundle": str(provisional.relative_to(folder)), "request_sha256": signature}
            (folder / everyday.CURRENT).write_bytes(json_bytes(entry))
        timer = SimpleNamespace(timer=lambda *_, **__: None, reused=False)
        store = SimpleNamespace(has_job=lambda identifier: identifier == previous)
        policy = ProviderPolicy(effective, credentials={"openrouter": True}) if expected_credentials is None else None
        keys, creates, runs = [], [], []

        def configured(backend):
            keys.append(backend)
            return backend == "openai"

        def submit(value, *, bundle_dir, store):
            assert value == effective
            creates.append(bundle_dir)
            return SimpleNamespace(job_id=submitted)

        def persisted(identifier, *, store):
            assert identifier == str(previous)
            return ProviderEnvelope("job result", previous, status=Status(Processing.NOT_RUN if preserve else Processing.SUCCEEDED),
                                    data={"bundle_dir": str(provisional)})

        def run(identifier, *, store, policy, runner, worker, http_transport, _usage):
            route = previous if preserve else submitted
            assert identifier == str(route) and _usage is timer and not timer.reused
            if expected_credentials is None:
                assert policy.credentials == {"openrouter": True}
            else:
                assert policy.credentials == {key: key == "openai" for key in expected_credentials}
            bundle = provisional if preserve else creates[-1]
            durable = json.loads((folder / everyday.CURRENT).read_text())
            assert durable == {"job_id": str(route), "bundle": str(bundle.relative_to(folder)), "request_sha256": signature}
            if not preserve:
                assert json.loads((bundle.parent / "run.json").read_text()) == durable
            result = ProviderEnvelope("run", route, status=Status(Processing.CANCELLED))
            runs.append(result)
            return result

        with monkeypatch.context() as patch:
            patch.setattr(everyday.keys, "configured", configured)
            patch.setattr(everyday, "submit", submit)
            patch.setattr(everyday, "job_result", persisted)
            patch.setattr(everyday, "run_job", run)
            try:
                result = everyday._run(effective, {}, folder, store, policy, None, None, None, timer)
            except (AttributeError, KeyError, TypeError, ValueError, UnboundLocalError) as error:
                pytest.fail(f"New or queued job lost its durable admission decision: {error}")
        assert len(runs) == 1 and result.envelope is runs[0] and not result.reused
        assert len(creates) == int(not preserve)
        assert set(keys) == (expected_credentials or set())
        assert result.bundle is None and result.transcript is None


def test_everyday_retention_routes_only_its_own_accounting_context(monkeypatch):
    from contextlib import contextmanager
    from types import SimpleNamespace

    from ai_transcribe import engine

    qualified = resolve(call={"source.location": "/example/input.webm"})
    one = SimpleNamespace()
    dispatched, accounted = [], []

    def execute(request, **options):
        dispatched.append((request, options))
        return "private output"

    def transcribe(request, call, *options):
        assert call is one
        dispatched.append((request, options))
        return "retained output"

    @contextmanager
    def account(*args, **kwargs):
        accounted.append(args)
        pytest.fail("A supplied accounting context or private run opened a second call")
        yield

    monkeypatch.setattr(engine, "execute", execute)
    monkeypatch.setattr(everyday, "_transcribe", transcribe)
    monkeypatch.setattr(everyday.usage, "account", account)
    private = qualified.with_values({"output.retention": "none"})
    assert everyday.transcribe(private, _usage=one) == "private output"
    assert dispatched[-1][0] == private and dispatched[-1][1]["surface"] == "everyday"
    assert everyday.transcribe(qualified, _usage=one) == "retained output"
    assert dispatched[-1] == (qualified, (None, None, None, None, None))
    assert not accounted


def test_transcript_directory_scan_requires_both_name_delimiters_and_regular_index(tmp_path):
    root = tmp_path / "output"
    domain = root / "example.invalid"
    domain.mkdir(parents=True)
    expected = domain / "Correct source [2026-01-01]"
    for path in (expected, domain / "Missing delimiter]", domain / "Missing suffix [date", domain / "No index [date]"):
        path.mkdir()
        if not path.name.startswith("No index"):
            (path / everyday.CURRENT).write_text("{}")
    indirect = domain / "Indirect index [date]"
    indirect.mkdir()
    (indirect / everyday.CURRENT).symlink_to(expected / everyday.CURRENT)
    assert everyday._transcript_directories(root) == (expected,)
