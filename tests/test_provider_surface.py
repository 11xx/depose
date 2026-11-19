from __future__ import annotations
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from threading import Barrier, Lock
import pytest
from ai_transcribe.cloud import HTTPResponse
from ai_transcribe.evidence import read_bytes
from ai_transcribe.domain import ErrorCode, EvidenceManifest, Processing
from ai_transcribe.evidence import verify_bundle
from ai_transcribe.local.assets import LocalError
from ai_transcribe.provider import job_result, job_status, provide, run, submit
from support.media_stages import FakeTools
from support.provider_list import install_assets
from support.provider_surface import summary, fake_worker
from support import catalog as synthetic
from ai_transcribe.domain import ProviderFailure
from ai_transcribe.local.runtime import install_runtime
from ai_transcribe.local import admission
from support.gpu_admission import measured
from support.provider_list import fake_installer
from support.provider_surface import records
from support.provider_surface import load_failure_worker


def test_nonempty_bundle_refuses_before_acquisition_or_cloud(context):
    request, policy, store = context
    directory = Path(request["output.bundle_dir"])
    directory.mkdir()
    (directory / "crash-remnant.bin").write_bytes(b"Example")

    def forbidden(*args, **kwargs):
        pytest.fail("work dispatched into nonempty bundle")

    result = provide(request, store=store, policy=policy, runner=forbidden, http_transport=forbidden)
    assert result.problems[0].code is ErrorCode.PUBLICATION_CONFLICT
    assert list(directory.iterdir()) == [directory / "crash-remnant.bin"]


def test_provide_uses_explicit_bundle_path_over_the_request_default(context, tmp_path):
    request, _, store = context
    destination = tmp_path / "caller-bundle"
    submitted = provide(request, wait=False, bundle_dir=destination, store=store)
    status = job_status(submitted.job_id, store=store)
    assert status.status.processing is Processing.NOT_RUN
    assert status.data["bundle_dir"] == str(destination)


def test_submit_replay_and_run_are_durable_and_body_free(context, tmp_path):
    request, policy, store = context
    model = install_assets(policy, tmp_path, profile="cpu")
    calls = []

    def worker(*args, **options):
        calls.append(options)
        snapshot = store.job_status(submitted.job_id)
        assert len(snapshot.attempts) == 1 and snapshot.attempts[0].grant is not None
        return fake_worker(*args, **options)

    submitted = submit(request, operation_key="example-key", store=store)
    assert job_status(submitted.job_id, store=store).status.processing is Processing.NOT_RUN
    assert not Path(request["output.bundle_dir"]).exists()
    assert submit(request, operation_key="example-key", store=store) == submitted
    result = run(submitted.job_id, store=store, policy=policy, runner=FakeTools(duration=121), worker=worker)
    assert result.status.processing is Processing.SUCCEEDED, result.to_dict()
    assert result.counts["utterances"] == result.counts["words"] == 2
    assert len(calls) == 1 and calls[0]["model_digest"] == model["manifest_digest"]
    assert "native" not in result.to_bytes().decode()
    assert " Example" not in result.to_bytes().decode()
    assert run(submitted.job_id, store=store, worker=lambda *a, **k: pytest.fail("replayed")) == result
    assert provide(request, operation_key="example-key", store=store).receipt == submitted.receipt
    directory = Path(request["output.bundle_dir"])
    assert verify_bundle(directory) == ()
    data = summary(directory)
    assert data["source"]["video_id"] == "example-video" and data["source"]["supplier_asserted"]
    assert data["retained_audio"]["derivation"] == "native"
    assert data["inference"]["model_manifest_digest"] == model["manifest_digest"]
    manifest = EvidenceManifest.from_bytes(read_bytes(directory / "manifest.json"))
    inventory = {a.path: a for a in (*manifest.files, *manifest.records, *manifest.projections)}
    for group in ("source", "acquisition", "retained_audio", "inference", "projection", "status", "coverage"):
        assert data[group]["references"]
        for ref in data[group]["references"]:
            assert ref["path"] in inventory
    assert data["retained_audio"]["file"] is None
    for group in (data["projection"], data["acquisition"]["info_json"]):
        artifact = inventory[group["file"]]
        assert group["sha256"] == str(artifact.sha256) == hashlib.sha256(read_bytes(directory / group["file"])).hexdigest()
    assert data["acquisition"]["info_json"]["sha256"] == hashlib.sha256(read_bytes(Path(request["source.info_json"]))).hexdigest()
    assert {k: v for k, v in data["status"].items() if k != "references"} == manifest.status.to_dict()


def test_cloud_credentials_unavailable_retains_durable_fallback(context):
    request, policy, store = context
    result = provide(request, store=store, policy=policy, runner=FakeTools(duration=60),
                     worker=lambda *a, **k: pytest.fail("no local engine"))
    assert result.status.processing is Processing.UNAVAILABLE
    assert result.problems[0].code is ErrorCode.CREDENTIAL_UNAVAILABLE
    assert result.problems[0].remaining_capabilities[0].startswith("openai:")
    assert result.data["fallbacks"][0]["to_route"].startswith("openrouter:")
    assert result.data["fallbacks"][0]["reason"]["code"] == "engine-not-installed"
    data = summary(Path(request["output.bundle_dir"]))
    assert data["inference"]["route_kind"] == "cloud"
    assert data["inference"]["estimated_cost_usd"] <= .2
    assert data["inference"]["actual_cost_usd"] is None
    assert verify_bundle(Path(request["output.bundle_dir"])) == ()


@pytest.mark.parametrize("as_of,ceiling,code", [("2026-10-05", 0, ErrorCode.COST_CEILING_EXCEEDED),
                                              ("2027-02-01", .2, ErrorCode.COST_UNVERIFIABLE)])
def test_cost_refusals_are_typed(context, as_of, ceiling, code):
    request, policy, store = context
    result = provide(request.with_values({"cloud.max_cost_usd": ceiling}), store=store, policy=replace(policy, as_of=as_of),
                     runner=FakeTools(duration=60), worker=lambda *a, **k: pytest.fail("dispatch"))
    assert result.status.processing is Processing.UNAVAILABLE
    assert code in {problem.code for problem in result.problems}
    assert not result.data["fallbacks"]


@pytest.mark.parametrize("reason,expected", [("preflight-unavailable", "preflight-unavailable"),
    ("worker-start-failed", "worker-start-failed"), ("model-not-verified", "model-not-verified"),
    ("runtime-in-use", "worker-start-failed"), ("runtime-lock-invalid", "worker-start-failed"),
    ("runtime-invalid", "worker-start-failed")])
def test_local_unavailability_activates_only_guarded_remaining_routes(context, tmp_path, reason, expected):
    request, policy, store = context
    install_assets(policy, tmp_path, profile="cpu")

    def worker(request_path, output_path, **kwargs):
        if reason == "preflight-unavailable":
            output_path.write_text(json.dumps({"schema": "ai-transcribe-worker-output/1", "record": "terminal",
                                              "status": "partial", "stage": "load", "error": {"message": "example memory failure"}}) + "\n")
            return 3
        raise LocalError(reason, "example availability failure", "local status")

    result = provide(request, store=store, policy=policy, runner=FakeTools(duration=60), worker=worker)
    assert result.status.processing is Processing.UNAVAILABLE
    assert result.data["fallbacks"][0]["reason"]["code"] == expected
    assert summary(Path(request["output.bundle_dir"]))["inference"]["fallback_reason"] == expected


@pytest.mark.parametrize("missing", [False, True])
def test_result_rechecks_reference_integrity(context, tmp_path, missing):
    request, policy, store = context
    request = request.with_values({"custody.retain_source": True})
    install_assets(policy, tmp_path, profile="cpu")
    result = provide(request, store=store, policy=policy, runner=FakeTools(duration=1), worker=fake_worker)
    data = summary(Path(request["output.bundle_dir"]))
    path = Path(request["output.bundle_dir"]) / data["retained_audio"]["file"]
    if missing:
        path.unlink()
    else:
        path.write_bytes(b"corrupt")
    assert job_result(result.job_id, store=store).status.reference_integrity.value == ("missing" if missing else "corrupt")


def test_concurrent_run_starts_one_pipeline(context, tmp_path, monkeypatch):
    request, policy, store = context
    install_assets(policy, tmp_path, profile="cpu")
    submitted = submit(request, store=store)
    original = store.job_status
    barrier, lock = Barrier(2), Lock()
    observations, calls = [], []

    def observe(job_id):
        snapshot = original(job_id)
        with lock:
            observations.append(1)
            first = len(observations) <= 2
        if first:
            barrier.wait(timeout=5)
        return snapshot

    def worker(*args, **kwargs):
        calls.append(1)
        return fake_worker(*args, **kwargs)

    monkeypatch.setattr(store, "job_status", observe)
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(run, submitted.job_id, store=store, policy=policy,
                               runner=FakeTools(duration=1), worker=worker) for _ in range(2)]
        for future in futures:
            future.result(timeout=10)
    assert calls == [1]
    assert len(original(submitted.job_id).attempts) == 1
    assert job_result(submitted.job_id, store=store).status.processing is Processing.SUCCEEDED


def test_wait_false_and_indeterminate_attempt_do_not_dispatch(context):
    request, policy, store = context
    result = provide(request, wait=False, store=store)
    assert result.status.processing is Processing.NOT_RUN and not Path(request["output.bundle_dir"]).exists()
    store.register_attempt(result.job_id, route="example", request={})
    observed = run(result.job_id, store=store, worker=lambda *a, **k: pytest.fail("redispatch"))
    assert observed.problems[0].code is ErrorCode.DISPATCH_INDETERMINATE


@pytest.mark.parametrize("age,eligible", [(90, True), (91, False)])
def test_default_price_freshness_boundary(context, monkeypatch, age, eligible):
    from datetime import date, timedelta
    from ai_transcribe import catalog
    from ai_transcribe.cloud import HTTPResponse

    request, policy, store = context
    candidate = synthetic.OPENAI_GPT_TRANSCRIBE
    monkeypatch.setattr(catalog, 'PRESETS', {
        'balanced': replace(catalog.PRESETS['balanced'], candidates=(candidate,)),
    })
    as_of = (date.fromisoformat(candidate.price_observed_on) + timedelta(days=age)).isoformat()
    result = provide(request, store=store, policy=replace(policy, as_of=as_of), runner=FakeTools(duration=1),
                     http_transport=lambda _: HTTPResponse(401, b'{}'))
    assert result.status.processing is Processing.UNAVAILABLE
    assert bool(result.data["fallbacks"]) is eligible
    assert (ErrorCode.COST_UNVERIFIABLE in {p.code for p in result.problems}) is not eligible


def test_local_start_failure_cannot_bypass_cost_ceiling(context, tmp_path):
    request, policy, store = context
    install_assets(policy, tmp_path, profile="cpu")

    def worker(*args, **kwargs):
        raise OSError("example launch failure")

    result = provide(request.with_values({"cloud.max_cost_usd": 0}), store=store, policy=policy,
                     runner=FakeTools(duration=60), worker=worker)
    assert result.status.processing is Processing.UNAVAILABLE and not result.data["fallbacks"]
    assert ErrorCode.COST_CEILING_EXCEEDED in {p.code for p in result.problems}


def test_failure_during_acquisition_has_one_referenced_summary(context):
    request, policy, store = context
    tools = FakeTools()
    tools.failed_tool = "ffprobe"
    result = provide(request, store=store, policy=policy, runner=tools)
    assert result.status.processing is Processing.FAILED
    directory = Path(request["output.bundle_dir"])
    assert verify_bundle(directory) == ()
    data = summary(directory)
    assert data["acquisition"]["acquired_at"] is None
    assert all(data[group]["references"] for group in
               ("source", "acquisition", "retained_audio", "inference", "projection", "status", "coverage"))


def test_cost_estimate_uses_acquired_media_duration(context):
    request, policy, store = context

    class Tools(FakeTools):
        def __call__(self, argv):
            if argv[0] == "ffmpeg" and argv[-1].endswith(".wav"):
                self.duration = 120
            return super().__call__(argv)

    result = provide(request, store=store, policy=policy, runner=Tools(duration=121))
    assert result.data["fallbacks"][0]["estimate"]["duration_seconds"] == 121
    assert summary(Path(request["output.bundle_dir"]))["coverage"]["missing"] == [[0, 120]]


def test_provide_and_job_result_under_symlinked_ancestor(context, tmp_path):
    from ai_transcribe.cloud import HTTPResponse
    from ai_transcribe.cli import main

    request, policy, store = context
    alias = tmp_path / "alias"
    alias.symlink_to(tmp_path, target_is_directory=True)
    request = request.with_values({"source.location": str(alias / "example.webm"), "source.info_json": str(alias / "example.info.json"), "output.bundle_dir": str(alias / "bundle"), "routing.model": "openai:gpt-transcribe"})
    result = provide(request, store=store, policy=policy, runner=FakeTools(duration=2),
                     http_transport=lambda payload: HTTPResponse(200, b'{"text":"Example"}'))
    assert result.status.processing is Processing.SUCCEEDED, result.to_dict()
    assert job_result(result.job_id, store=store).status.processing is Processing.SUCCEEDED
    directory = Path(request["output.bundle_dir"])
    assert verify_bundle(directory) == ()
    assert summary(directory)["source"]["title"] == "Example"
    assert main(["evidence", "verify", str(directory)]) == 0


def test_explicit_model_does_not_expand_to_cloud_and_request_conflict_is_invalid(context, tmp_path):
    request, policy, store = context
    result = provide(request.with_values({"routing.model": "faster-whisper:large-v3"}), store=store,
                     policy=policy, runner=FakeTools(duration=60))
    assert result.status.processing is Processing.UNAVAILABLE and not result.data["fallbacks"]
    submit(request, operation_key="conflict", store=store)
    with pytest.raises(ProviderFailure) as error:
        submit(request.with_values({"cloud.max_cost_usd": .3}), operation_key="conflict", store=store)
    assert error.value.problem.code is ErrorCode.OPERATION_KEY_CONFLICT


@pytest.mark.landing_cases("cpu")
@pytest.mark.parametrize("target", ["cuda", "cpu"])
def test_resource_recoveries_are_executable_new_submissions(context, tmp_path, target):
    from support.provider_list import fake_installer
    request, policy, store = context
    model = install_assets(policy, tmp_path, profile="cuda")
    install_runtime("cpu", paths=policy.paths, installer=fake_installer)
    request = request.with_values({"routing.model": "faster-whisper:large-v3", "routing.profile": "cuda"})
    result = provide(request, store=store, policy=policy, runner=FakeTools(duration=60),
                     worker=load_failure_worker("CUDA failed with error out of memory"))
    problem = result.problems[0]
    recovery = next(r for r in problem.recovery if r.operation == "submit" and r.arguments["request_changes"].get("routing.profile") == target)
    assert recovery.arguments["bundle_dir"] == "fresh" and recovery.arguments["operation_key"] == "mint"
    changed = request.with_values({**recovery.arguments["request_changes"], "output.bundle_dir": str(tmp_path / "retry-bundle")})
    calls = []
    def worker(*args, **options):
        calls.append(options)
        return fake_worker(*args, **options)
    recovered = provide(changed, store=store, policy=policy, runner=FakeTools(duration=60), worker=worker)
    assert recovered.status.processing is Processing.SUCCEEDED, recovered.to_dict()
    assert recovered.job_id != result.job_id
    assert calls[0]["profile"] == target
    assert calls[0]["compute_type"] == ("int8_float16" if target == "cuda" else "int8")
    assert calls[0]["model_digest"] == model["manifest_digest"]
    assert verify_bundle(Path(changed["output.bundle_dir"])) == ()


def test_native_load_error_takes_precedence_over_generic_terminal_message(context, tmp_path):
    request, policy, store = context
    install_assets(policy, tmp_path, profile="cuda")
    request = request.with_values({"routing.model": "faster-whisper:large-v3", "routing.profile": "cuda"})
    raw_worker = load_failure_worker("CUDA failed with error out of memory")
    def worker(request_path, output_path, **options):
        code = raw_worker(request_path, output_path, **options)
        rows = [json.loads(line) for line in read_bytes(output_path).splitlines()]
        rows[-1]["error"] = {"message":"Model load failed"}
        output_path.write_bytes(b"".join(json.dumps(r).encode() + b"\n" for r in rows))
        return code
    result = provide(request, store=store, policy=policy, runner=FakeTools(duration=60), worker=worker)
    assert result.problems[0].code is ErrorCode.LOCAL_RESOURCES_UNAVAILABLE
    assert result.problems[0].message == "CUDA failed with error out of memory"


@pytest.mark.parametrize("fallback", [True, False])
def test_gpu_refusal_never_starts_worker_or_silently_switches_cpu(context, tmp_path, monkeypatch, fallback):
    request, policy, store = context
    install_assets(policy, tmp_path)
    install_runtime("cpu", paths=policy.paths, installer=fake_installer)
    monkeypatch.setattr(admission, "measure_gpu", lambda: measured(2700))
    clouds = []
    def transport(payload):
        clouds.append(payload)
        return HTTPResponse(200, b'{"text":"Example", "usage":{"cost":0.001}}')
    result = provide(request.with_values({"routing.fallback": fallback}), store=store, policy=policy, runner=FakeTools(duration=60),
                     worker=lambda *a, **k: pytest.fail("worker started despite admission refusal"), http_transport=transport)
    assert bool(clouds) == fallback
    assert result.status.processing is (Processing.SUCCEEDED if fallback else Processing.UNAVAILABLE)
    evidence = next(r for r in records(Path(request["output.bundle_dir"])) if r.kind == "inference" and r.data["route_kind"] == "local")
    assert evidence.data["gpu_admission"]["status"] == "refused"
    assert evidence.data["gpu_admission"]["required_mb"] == 4712
    assert evidence.data["gpu_admission"]["free_mb"] == 2700
    assert evidence.options["requested_device"] == "cuda"
    if fallback:
        assert result.data["fallbacks"][-1]["reason"]["code"] == "local-resources-unavailable"
    else:
        problem = next(p for p in result.problems if p.code is ErrorCode.LOCAL_RESOURCES_UNAVAILABLE)
        changes = [r.arguments.get("request_changes", {}) for r in problem.recovery]
        assert any(c.get("routing.compute_type") == "int8_float16" for c in changes)
        assert any(c.get("routing.profile") == "cpu" for c in changes)
        assert any(c.get("routing.prefer") == "cloud" for c in changes)
        assert any(c.get("routing.fallback") is True for c in changes)
    assert verify_bundle(Path(request["output.bundle_dir"])) == ()


def test_empty_primary_with_nonempty_extra_is_a_nonempty_job_without_fallback(context, tmp_path):
    from ai_transcribe.domain import ResultKind
    request, policy, store = context
    install_assets(policy, tmp_path, profile="cpu")
    result = provide(request.with_values({"routing.also": ("openai:gpt-transcribe",)}), store=store, policy=policy,
        runner=FakeTools(duration=1), worker=lambda *args, **kwargs: fake_worker(*args, text=None, **kwargs),
        http_transport=lambda payload: HTTPResponse(200, b'{"text":"Extra reading"}'))
    assert result.status.result_kind is ResultKind.NONEMPTY
    assert not result.data["fallbacks"]
    assert verify_bundle(Path(request["output.bundle_dir"])) == ()


@pytest.mark.parametrize("completed", [0, 1])
def test_boundary_yield_retains_partial_bundle_and_never_resubmits_audio(context, tmp_path, monkeypatch, completed):
    import json
    from ai_transcribe.evidence import read_bytes
    request, policy, store = context
    install_assets(policy, tmp_path)
    monkeypatch.setattr(admission, "measure_gpu", lambda: measured(8192))
    def yielded(request_path, output_path, **options):
        fake_worker(request_path, output_path, **options)
        rows = [json.loads(line) for line in read_bytes(output_path).splitlines()]
        chunks = json.loads(read_bytes(request_path))["chunks"]
        keep = {c["id"] for c in chunks[:completed]}
        rows = [r for r in rows if r["record"] != "terminal" and
                ("chunk" not in r or r["chunk"]["id"] in keep)]
        rows.append({"schema": "ai-transcribe-worker-output/1", "record": "terminal", "status": "partial",
            "stage": "between-chunks", "completed_chunks": completed,
            "error": {"code": "local-resources-unavailable", "detail": "CUDA chunk boundary: free 127 MiB below 512 MiB"}})
        output_path.write_bytes(b"".join(json.dumps(r).encode() + b"\n" for r in rows))
        return 3
    result = provide(request.with_values({"routing.prefer": "local", "routing.fallback": True, "audio.chunk_seconds": 2}), store=store, policy=policy,
        runner=FakeTools(duration=6), worker=yielded,
        http_transport=lambda *a, **k: pytest.fail("yielded audio was resubmitted"))
    assert result.status.processing is Processing.FAILED
    assert any(p.code is ErrorCode.LOCAL_RESOURCES_UNAVAILABLE for p in result.problems)
    assert result.data["fallbacks"] == []
    directory = Path(request["output.bundle_dir"])
    assert verify_bundle(directory) == ()
    projections = list((directory / "projections").glob("*.jsonl"))
    utterances = [json.loads(line) for path in projections for line in read_bytes(path).splitlines()
                  if json.loads(line).get("kind") == "utterance"]
    assert len(utterances) == completed


@pytest.mark.parametrize("offline,allow_cloud", [(True, True), (False, False)])
def test_resource_failure_respects_cloud_recovery_policy(context, tmp_path, offline, allow_cloud):
    request, policy, store = context
    install_assets(policy, tmp_path, profile="cuda")
    request = request.with_values({"routing.model": "faster-whisper:large-v3", "routing.profile": "cuda", "routing.compute_type": "int8_float16", "routing.offline": offline,
                                   "routing.cloud": allow_cloud})
    result = provide(request, store=store, policy=policy,
                     runner=FakeTools(duration=60), worker=load_failure_worker("CUDA failed with error out of memory"))
    problem = result.problems[0]
    assert problem.code is ErrorCode.LOCAL_RESOURCES_UNAVAILABLE
    assert all(r.arguments["requested_compute_type"] == "int8_float16" for r in problem.recovery)
    assert not any(r.operation == "submit" for r in problem.recovery)
    assert problem.recovery[0].operation == "manual"


def test_price_evidence_uses_snapshot_date_and_refuses_unbounded_estimates():
    from fractions import Fraction
    from ai_transcribe.domain import Sha256
    from ai_transcribe.provider import Audio, ProviderPolicy, _price
    from ai_transcribe.setups import resolve

    digest = Sha256.of(b"catalog snapshot")
    policy = ProviderPolicy(resolve(call={"cloud.max_cost_usd": .1, "cloud.price_max_age_days": 2}),
                            as_of="2026-09-03")
    sources = ("https://example.invalid/tariffs",)

    def quote(rate, *, date=None, seconds=60, local=False, reservation=None):
        try:
            return _price(rate, "qualified unit rate", local, Audio(seconds), policy,
                          {"date": "2026-09-01"}, digest, observed_on=date, sources=sources,
                          reservation=reservation)
        except (TypeError, ValueError, OverflowError) as error:
            pytest.fail(f"An unqualified rate did not retain a typed price refusal: {error}")

    evidence, cost, check = quote(.1)
    assert evidence == {"observed_on": "2026-09-01", "catalog_sha256": str(digest),
                        "description": "qualified unit rate", "sources": list(sources),
                        "usd_per_minute": .1, "freshness": "fresh"}
    assert (cost.duration_seconds, cost.usd_per_minute, cost.estimated_usd, cost.ceiling_usd) == (60, .1, .1, .1)
    assert check.passed and check.reason is None

    for rate in (None, -.5, float("inf"), float("-inf"), float("nan")):
        evidence, cost, check = quote(rate)
        assert evidence["freshness"] == "unknown"
        assert cost.usd_per_minute is None and cost.estimated_usd is None
        assert not check.passed and check.reason == "cost-unverifiable"

    for date, freshness in (("2026-09-03", "fresh"), ("2026-09-04", "stale"), ("2026-08-31", "stale")):
        evidence, cost, check = quote(.1, date=date)
        assert evidence["observed_on"] == date and evidence["freshness"] == freshness
        assert check.passed is (freshness == "fresh")
    _, cost, check = quote(.15)
    assert cost.estimated_usd == .15 and check.reason == "cost-ceiling-exceeded"
    _, cost, check = quote(.1, reservation=Fraction(10**400))
    assert cost.usd_per_minute is None and cost.estimated_usd is None
    assert check.reason == "cost-unverifiable"
    evidence, _, check = quote(0, date="unspecified", local=True)
    assert evidence["freshness"] == "invariant" and check.passed


def test_job_result_counts_selected_rows_only_after_verified_publication(tmp_path, monkeypatch):
    from ai_transcribe.domain import (
        Coverage, CoverageState, EvidenceRecord, IdKind, OpaqueId, Producer, Reference, ReferenceIntegrity,
        ResultKind, ReviewFlag, Sha256, Status, TimingOrigin, TranscriptHeader, TranscriptWord, Utterance,
    )
    from ai_transcribe.evidence import EvidenceWriter
    from ai_transcribe.jobs import AttemptOutcome, JobStore

    producer = Producer("example", "1")
    success = Status(Processing.SUCCEEDED, ResultKind.NONEMPTY, ReferenceIntegrity.INTACT)
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    selected_reference = Reference("manifest.json")

    def result(identifier, store=None):
        try:
            return job_result(identifier, store=store)
        except (AttributeError, KeyError, TypeError, RecursionError, ProviderFailure) as error:
            pytest.fail(f"Verified job input did not produce a typed result: {error}")

    def record(writer, kind, data=None, *, identifier=IdKind.RECORD, references=()):
        value = EvidenceRecord(OpaqueId.mint(identifier), kind, producer, {}, success, references, data or {})
        writer.add_record(value)
        return value

    def publish(writer, inventories):
        segmentation = record(writer, "segmentation", identifier=IdKind.SEGMENTATION)
        plan = record(writer, "chunk-plan", identifier=IdKind.PLAN)
        header = TranscriptHeader(OpaqueId.mint(IdKind.PROJECTION), writer.manifest.job_id, producer, (),
                                  segmentation.id, plan.id, {})
        text = Utterance(OpaqueId.mint(IdKind.RECORD), "selected text", 0, 1, TimingOrigin.ENGINE, (), (),
                        (TranscriptWord("selected", 0, 1, TimingOrigin.ENGINE),))
        gap = Coverage(OpaqueId.mint(IdKind.RECORD), 1, 2, CoverageState.NOT_ATTEMPTED, (), "synthetic gap")
        review = ReviewFlag(OpaqueId.mint(IdKind.RECORD), text.id, producer, "synthetic review", ())
        selected = writer.add_projection(header, (text, gap, review))
        other_header = replace(header, id=OpaqueId.mint(IdKind.PROJECTION))
        extra = writer.add_projection(other_header, (replace(text, id=OpaqueId.mint(IdKind.RECORD),
            words=(TranscriptWord("first", 0, .5, TimingOrigin.ENGINE),
                   TranscriptWord("second", .5, 1, TimingOrigin.ENGINE))),))
        record(writer, "provider-outcome", {"source_recovery_directory": "original-recovery"})
        record(writer, "source-custody", {"disposition": "retained-locally", "audit": "first"})
        record(writer, "source-custody", {"disposition": "retained-locally", "audit": "current"})
        record(writer, "provider-outcome", {"source_recovery_directory": "current-recovery"})
        if inventories:
            record(writer, "transcription-passes", {"passes": [{"projection": extra.to_dict()}]}, references=(extra,))
            record(writer, "transcription-passes", {"passes": [
                {"projection": selected.to_dict()}, {"projection": None},
            ]}, references=(selected,))
        return header, selected, other_header, extra

    def submit(store, label, *, expected=None, **options):
        directory = tmp_path / label
        entry = {"bundle_dir": str(directory), **options}
        if expected is not None:
            entry["source_job_id"] = str(expected)
        receipt = store.submit(entry)
        return receipt, entry, directory

    def complete(store, receipt, entry, *, handles=(selected_reference,)):
        store.dispatch(receipt.job_id, route="synthetic publication", request=entry,
                       executor=lambda _: AttemptOutcome(success, handles))

    low = OpaqueId.parse("job-" + "0" * 32)
    high = OpaqueId.parse("job-" + "f" * 32)
    with JobStore() as store:
        queued, _, empty = submit(store, "queued")
        envelope = result(queued.job_id, store)
        assert envelope.operation == "job result" and envelope.status.processing is Processing.NOT_RUN
        assert not envelope.problems and not envelope.handles and not empty.exists()

        for inventory in (False, True):
            receipt, entry, directory = submit(store, f"publication-{inventory}")
            with EvidenceWriter(directory, job_id=receipt.job_id, producer=producer, status=success) as writer:
                retained = writer.add_bytes(b"original media", extension="bin", role="example")
                publish(writer, inventory)
                manifest = writer.finish()
            complete(store, receipt, entry)
            envelope = result(receipt.job_id, store)
            assert result(str(receipt.job_id)) == envelope
            assert not envelope.problems and envelope.status == manifest.status and envelope.operation == "job result"
            assert envelope.data.get("bundle_id") == str(manifest.id)
            assert envelope.data["manifest_sha256"] == str(Sha256.of(read_bytes(directory / "manifest.json")))
            assert envelope.data["content_job_id"] == str(receipt.job_id)
            assert envelope.data["source_recovery_directory"] == "current-recovery"
            assert envelope.data["source_custody"] == {"disposition": "retained-locally", "audit": "current"}
            assert envelope.data["artifacts"] == [a.to_dict() for a in (*manifest.files, *manifest.records, *manifest.projections)]
            assert "projection_id" not in envelope.data and "corrected_projection_id" not in envelope.data
            assert envelope.counts == {
                "files": 1, "records": 8 if inventory else 6, "projections": 2, "gaps": 0,
                "utterances": 1 if inventory else 2, "words": 1 if inventory else 3,
                "coverage": 1, "review_flags": 1,
            }
            member = directory / retained.path
            member.write_bytes(b"corrupt media!")
            damaged = result(receipt.job_id, store)
            assert damaged.status.reference_integrity is ReferenceIntegrity.CORRUPT
            assert damaged.problems and all(problem.code is ErrorCode.BUNDLE_INVALID for problem in damaged.problems)
            member.unlink()
            missing = result(receipt.job_id, store)
            assert missing.status.reference_integrity is ReferenceIntegrity.MISSING
            assert missing.problems and all("missing" in problem.message.lower() for problem in missing.problems)

        for index, (expected, observed) in enumerate(((low, high), (high, low))):
            receipt, entry, directory = submit(store, f"wrong-job-{index}", expected=expected)
            with EvidenceWriter(directory, job_id=observed, producer=producer, status=success) as writer:
                writer.finish()
            complete(store, receipt, entry)
            envelope = result(receipt.job_id, store)
            assert envelope.status.reference_integrity is ReferenceIntegrity.CORRUPT
            [problem] = envelope.problems
            assert problem.code is ErrorCode.BUNDLE_INVALID and problem.field == "manifest.job_id"

        source_dir = tmp_path / "source"
        with EvidenceWriter(source_dir, job_id=low, producer=producer, status=success) as writer:
            writer.add_bytes(b"original media", extension="bin", role="example")
            source_manifest = writer.finish()
        source_bytes = read_bytes(source_dir / "manifest.json")
        source_digest = Sha256.of(source_bytes)
        for operation, mismatch in (("enrich", None), ("correct", None), ("enrich", "source"),
                                    ("correct", "request"), ("correct", "operation-job"), ("enrich", "missing")):
            expected = Sha256.of(b"independently authorized source") if mismatch == "source" else source_digest
            receipt, entry, directory = submit(store, f"{operation}-{mismatch}", expected=low,
                                               operation=operation, source_manifest_sha256=str(expected))
            with EvidenceWriter(directory, job_id=low, producer=producer, status=success) as writer:
                writer.add_bytes(b"original media", extension="bin", role="example")
                source_ref = writer.add_bytes(source_bytes, extension="json", role="source-manifest")
                primary, selected, corrected, extra = publish(writer, True)
                summary_ref = Reference(f"records/{record(writer, 'summary').id}.json")
                data = {
                    "schema": "ai-transcribe-contribution/1",
                    "operation_job_id": str(high if mismatch == "operation-job" else receipt.job_id),
                    "request_sha256": str(Sha256.of(b"other request") if mismatch == "request" else receipt.request_sha256),
                    "source": {"manifest": source_ref.to_dict(), "manifest_sha256": str(source_digest),
                               "bundle_id": str(source_manifest.id), "job_id": str(low)},
                    "consumed": [source_manifest.files[0].to_dict()],
                    "projection": {"path": selected.path, "id": str(primary.id)}, "summary": summary_ref.to_dict(),
                }
                references = (source_ref, selected, summary_ref)
                if operation == "correct":
                    transform = writer.add_bytes(b"{}", extension="json", role="text-transformation")
                    artifact = next(a for a in writer.manifest.projections if a.path == extra.path)
                    data["correction"] = {"transformation": transform.to_dict(),
                                          "projection": {**artifact.to_dict(), "id": str(corrected.id)}}
                    references += (transform, extra)
                if mismatch != "missing":
                    record(writer, "contribution", data, references=references)
                writer.finish()
            complete(store, receipt, entry)
            envelope = result(receipt.job_id, store)
            if mismatch is None:
                assert not envelope.problems and envelope.counts["words"] == 3
                assert envelope.data.get("projection_id") == str(primary.id)
                assert envelope.data.get("corrected_projection_id") == (str(corrected.id) if operation == "correct" else None)
            else:
                assert envelope.status.reference_integrity is ReferenceIntegrity.CORRUPT
                [problem] = envelope.problems
                assert problem.code is ErrorCode.BUNDLE_INVALID and problem.field == "contribution"


def test_submit_provide_and_job_status_preserve_public_admission_and_root_evidence(tmp_path, monkeypatch):
    from contextlib import contextmanager

    from ai_transcribe import surface
    from ai_transcribe.domain import CostEstimate, Fallback, IdKind, OpaqueId, Problem, Reference, ResultKind, Sha256, Status
    from ai_transcribe.jobs import AttemptOutcome, CustodyLocation, JobStore
    from ai_transcribe.setups import resolve

    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    source = tmp_path / "source.webm"
    source.write_bytes(b"sample audio bytes")
    bundle = tmp_path / "original-bundle"
    alternate = tmp_path / "overridden-bundle"
    request = resolve(call={"source.location": str(source), "output.bundle_dir": str(bundle)})

    def refused(call, argument, *, field):
        with pytest.raises((ProviderFailure, AttributeError, IndexError, KeyError, TypeError, RecursionError)) as rejected:
            call(argument)
        assert type(rejected.value) is ProviderFailure and rejected.value.problem.field == field

    for method in (surface.submit, surface.provide):
        refused(method, {"unexpected": "raw input"}, field="request")
    refused(surface.submit, request.with_values({"output.retention": "none", "output.bundle_dir": None}), field="output.retention")
    refused(surface.submit, request.with_values({"output.bundle_dir": None}), field="output.bundle_dir")

    @contextmanager
    def no_usage(*args, **kwargs):
        pytest.fail("A queued request started usage accounting")
        yield

    monkeypatch.setattr(surface.usage, "account", no_usage)
    try:
        queued = surface.provide(request, wait=False, operation_key="queued-example")
    except (AttributeError, KeyError, TypeError, RecursionError, ProviderFailure) as error:
        pytest.fail(f"A queued job lost its typed submission or status: {error}")
    assert queued.status.processing is Processing.NOT_RUN and not bundle.exists()
    measuring = object()

    def dispatched(resolved, wait, bundle_dir, operation_key, store, call, options):
        assert resolved == request and wait and call is measuring
        return queued

    with monkeypatch.context() as patch:
        patch.setattr(surface, "_provide", dispatched)
        assert surface.provide(request, _usage=measuring) is queued

    try:
        submitted = surface.submit(request, bundle_dir=alternate, operation_key="submit-direct-example")
        unsupplied = surface.job_status(str(submitted.job_id))
    except (AttributeError, KeyError, TypeError, RecursionError, ProviderFailure) as error:
        pytest.fail(f"A queued job lost its typed submission or status: {error}")
    assert unsupplied.status.processing is Processing.NOT_RUN and unsupplied.handles == ()
    assert unsupplied.counts == {"attempts": 0}
    assert unsupplied.data == {"request_sha256": str(submitted.receipt.request_sha256),
                               "bundle_dir": str(alternate), "custody_evidence": [], "fallbacks": []}
    assert not alternate.exists()

    with JobStore() as store:
        direct = surface.submit(request, operation_key="submit-default-example", store=store)
        assert surface.job_status(direct.job_id, store=store).data.get("bundle_dir") == str(bundle)
        assert surface.submit(request, operation_key="submit-default-example", store=store) == direct
        custody = CustodyLocation(str(tmp_path / "retained-attachment"), Sha256.of(b"manifest"), Sha256.of(b"source"),
                                  OpaqueId.mint(IdKind.BUNDLE), OpaqueId.mint(IdKind.ACQUISITION))
        store.register_custody(direct.job_id, custody)
        reason = Problem.make(ErrorCode.CLOUD_UNAVAILABLE, "Synthetic retry exhausted")
        fallback = Fallback("openrouter:first", "openai:second", reason, CostEstimate(1, .1, .01))
        ready = Status(Processing.SUCCEEDED, ResultKind.NONEMPTY)

        def actual():
            try:
                return surface.job_status(direct.job_id, store=store)
            except (AttributeError, TypeError, KeyError, ProviderFailure) as error:
                pytest.fail(f"A queued job lost its typed submission or status: {error}")

        def complete(root):
            active = actual()
            assert active.status.processing is Processing.INDETERMINATE and not active.handles
            store.record_fallbacks(root.id, (fallback,))
            store.dispatch(direct.job_id, route="child", request={}, parent_id=root.id,
                           executor=lambda _: AttemptOutcome(ready, (Reference("records/child-result.json"),)))
            if actual().handles:
                pytest.fail("An active root exposed its child attempt's handles")
            return AttemptOutcome(ready, (Reference("manifest.json"),))

        store.dispatch(direct.job_id, route="synthetic root", request={}, executor=complete)
        result = actual()
        assert result.handles == (Reference("manifest.json"),)
        assert result.counts == {"attempts": 2}
        assert result.data == {"request_sha256": str(direct.receipt.request_sha256), "bundle_dir": str(bundle),
                               "custody_evidence": [custody.to_dict()], "fallbacks": [fallback.to_dict()]}


def test_job_run_dispatches_each_operation_once_and_replays_historical_state(tmp_path, monkeypatch):
    from contextlib import contextmanager
    from types import SimpleNamespace

    from ai_transcribe import correct, enrich, surface
    from ai_transcribe.domain import ProviderEnvelope, ResultKind, Status
    from ai_transcribe.jobs import AttemptOutcome, JobStore
    from ai_transcribe.setups import resolve

    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "audit-state"))
    pinned = Status(Processing.SUCCEEDED, ResultKind.SUCCESSFUL_EMPTY)
    operations = []
    source = tmp_path / "media.webm"
    source.write_bytes(b"sample audio bytes")
    bundle = tmp_path / "bundle"
    request = resolve(call={"source.location": str(source), "output.bundle_dir": str(bundle)})
    explicit_usage = object()
    default_usage = SimpleNamespace(envelope=lambda value: value)

    def derivative(operation):
        def execute(identifier, snapshot, *, store, **options):
            assert snapshot.submission.job_id == identifier and snapshot.attempts == ()
            operations.append((operation, identifier))
            store.dispatch(identifier, route=operation, request=snapshot.submission.request,
                           executor=lambda _: AttemptOutcome(pinned))
            return ProviderEnvelope(operation, identifier, status=pinned)
        return execute

    def transcription(resolved, snapshot, store, usage, *options):
        operations.append(("transcription", snapshot.submission.job_id, usage))
        assert resolved == request
        return ProviderEnvelope("transcribe", snapshot.submission.job_id, status=pinned)

    @contextmanager
    def usage_account(resolved, operation, progress, setup):
        assert resolved == request and operation == "job run"
        yield default_usage

    def replay(identifier, store, progress, measurement):
        operations.append(("legacy-checkpoint", identifier))
        return ProviderEnvelope("run", identifier, status=pinned)

    def run(identifier, *, store=None, usage=None):
        try:
            return surface.run(identifier, store=store, _usage=usage)
        except (AttributeError, TypeError, KeyError, RecursionError, ProviderFailure) as error:
            pytest.fail(f"A retained job did not preserve its exact run operation: {error}")

    monkeypatch.setattr(enrich, "run_enrichment", derivative("enrich"))
    monkeypatch.setattr(correct, "run_correction", derivative("correct"))
    monkeypatch.setattr(surface, "_run_transcription", transcription)
    monkeypatch.setattr(surface.usage, "account", usage_account)
    monkeypatch.setattr(surface, "_replay_checkpoint", replay)
    with JobStore() as store:
        for operation in ("enrich", "correct"):
            entry = {"operation": operation, "bundle_dir": str(bundle)}
            identifier = store.submit(entry).job_id
            assert run(identifier).operation == operation
            assert run(identifier, store=store).operation == "run"
            assert len(store.job_status(identifier).attempts) == 1
            assert operations.count((operation, identifier)) == 1

        historical = {"bundle_dir": str(bundle), "schema": "retired request schema"}
        identifier = store.submit(historical).job_id
        store.dispatch(identifier, route="legacy", request=historical, executor=lambda _: AttemptOutcome(pinned))
        assert run(identifier, store=store).operation == "run"
        assert operations[-1] == ("legacy-checkpoint", identifier)

        modern = surface.submit(request, store=store)
        assert run(modern.job_id, store=store).operation == "transcribe"
        assert operations[-1] == ("transcription", modern.job_id, default_usage)
        store.dispatch(modern.job_id, route="original", request={}, executor=lambda _: AttemptOutcome(pinned))
        assert run(modern.job_id, store=store, usage=explicit_usage).operation == "transcribe"
        assert operations[-1] == ("transcription", modern.job_id, explicit_usage)
