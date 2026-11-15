from __future__ import annotations
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from threading import Barrier, Lock
import pytest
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
from support.provider_surface import load_failure_worker


def test_nonempty_bundle_refuses_before_acquisition_or_cloud(context):
    request, policy, store = context
    directory = Path(request.bundle_dir)
    directory.mkdir()
    (directory / "crash-remnant.bin").write_bytes(b"Example")

    def forbidden(*args, **kwargs):
        pytest.fail("work dispatched into nonempty bundle")

    result = provide(request, store=store, policy=policy, runner=forbidden, http_transport=forbidden)
    assert result.problems[0].code is ErrorCode.PUBLICATION_CONFLICT
    assert list(directory.iterdir()) == [directory / "crash-remnant.bin"]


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
    assert not Path(request.bundle_dir).exists()
    assert submit(request, operation_key="example-key", store=store) == submitted
    result = run(submitted.job_id, store=store, policy=policy, runner=FakeTools(duration=121), worker=worker)
    assert result.status.processing is Processing.SUCCEEDED, result.to_dict()
    assert result.counts["utterances"] == result.counts["words"] == 2
    assert len(calls) == 1 and calls[0]["model_digest"] == model["manifest_digest"]
    assert "native" not in result.to_bytes().decode()
    assert " Example" not in result.to_bytes().decode()
    assert run(submitted.job_id, store=store, worker=lambda *a, **k: pytest.fail("replayed")) == result
    assert provide(request, operation_key="example-key", store=store).receipt == submitted.receipt
    directory = Path(request.bundle_dir)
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
    assert data["acquisition"]["info_json"]["sha256"] == hashlib.sha256(read_bytes(Path(request.info_json))).hexdigest()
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
    data = summary(Path(request.bundle_dir))
    assert data["inference"]["route_kind"] == "cloud"
    assert data["inference"]["estimated_cost_usd"] <= .2
    assert data["inference"]["actual_cost_usd"] is None
    assert verify_bundle(Path(request.bundle_dir)) == ()


@pytest.mark.parametrize("as_of,ceiling,code", [("2026-10-05", 0, ErrorCode.COST_CEILING_EXCEEDED),
                                              ("2027-02-01", .2, ErrorCode.COST_UNVERIFIABLE)])
def test_cost_refusals_are_typed(context, as_of, ceiling, code):
    request, policy, store = context
    result = provide(replace(request, max_cost_usd=ceiling), store=store, policy=replace(policy, as_of=as_of),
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
    assert summary(Path(request.bundle_dir))["inference"]["fallback_reason"] == expected


@pytest.mark.parametrize("missing", [False, True])
def test_result_rechecks_reference_integrity(context, tmp_path, missing):
    request, policy, store = context
    request = replace(request, retain_source=True)
    install_assets(policy, tmp_path, profile="cpu")
    result = provide(request, store=store, policy=policy, runner=FakeTools(duration=1), worker=fake_worker)
    data = summary(Path(request.bundle_dir))
    path = Path(request.bundle_dir) / data["retained_audio"]["file"]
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
    assert result.status.processing is Processing.NOT_RUN and not Path(request.bundle_dir).exists()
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

    result = provide(replace(request, max_cost_usd=0), store=store, policy=policy,
                     runner=FakeTools(duration=60), worker=worker)
    assert result.status.processing is Processing.UNAVAILABLE and not result.data["fallbacks"]
    assert ErrorCode.COST_CEILING_EXCEEDED in {p.code for p in result.problems}


def test_failure_during_acquisition_has_one_referenced_summary(context):
    request, policy, store = context
    tools = FakeTools()
    tools.failed_tool = "ffprobe"
    result = provide(request, store=store, policy=policy, runner=tools)
    assert result.status.processing is Processing.FAILED
    directory = Path(request.bundle_dir)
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
    assert summary(Path(request.bundle_dir))["coverage"]["missing"] == [[0, 120]]


def test_new_local_options_preserve_existing_submission_receipts(context):
    request, _, store = context
    legacy = request.to_dict()
    assert "profile" not in legacy and "compute_type" not in legacy
    receipt = store.submit(legacy, operation_key="legacy-receipt")
    assert submit(request, store=store, operation_key="legacy-receipt").receipt == receipt


def test_provide_and_job_result_under_symlinked_ancestor(context, tmp_path):
    from ai_transcribe.cloud import HTTPResponse
    from ai_transcribe.cli import main

    request, policy, store = context
    alias = tmp_path / "alias"
    alias.symlink_to(tmp_path, target_is_directory=True)
    request = replace(request, source=str(alias / "example.webm"), info_json=str(alias / "example.info.json"),
                      bundle_dir=str(alias / "bundle"), engine="openai", model="gpt-transcribe")
    result = provide(request, store=store, policy=policy, runner=FakeTools(duration=2),
                     http_transport=lambda payload: HTTPResponse(200, b'{"text":"Example"}'))
    assert result.status.processing is Processing.SUCCEEDED, result.to_dict()
    assert job_result(result.job_id, store=store).status.processing is Processing.SUCCEEDED
    directory = Path(request.bundle_dir)
    assert verify_bundle(directory) == ()
    assert summary(directory)["source"]["title"] == "Example"
    assert main(["evidence", "verify", str(directory)]) == 0


def test_explicit_model_does_not_expand_to_cloud_and_request_conflict_is_invalid(context, tmp_path):
    request, policy, store = context
    result = provide(replace(request, engine="faster-whisper", model="large-v3"), store=store,
                     policy=policy, runner=FakeTools(duration=60))
    assert result.status.processing is Processing.UNAVAILABLE and not result.data["fallbacks"]
    submit(request, operation_key="conflict", store=store)
    with pytest.raises(ProviderFailure) as error:
        submit(replace(request, max_cost_usd=.3), operation_key="conflict", store=store)
    assert error.value.problem.code is ErrorCode.OPERATION_KEY_CONFLICT


@pytest.mark.landing_cases("cpu")
@pytest.mark.parametrize("target", ["cuda", "cpu"])
def test_resource_recoveries_are_executable_new_submissions(context, tmp_path, target):
    from support.provider_list import fake_installer
    request, policy, store = context
    model = install_assets(policy, tmp_path, profile="cuda")
    install_runtime("cpu", paths=policy.paths, installer=fake_installer)
    request = replace(request, engine="faster-whisper", model="large-v3", profile="cuda")
    result = provide(request, store=store, policy=policy, runner=FakeTools(duration=60),
                     worker=load_failure_worker("CUDA failed with error out of memory"))
    problem = result.problems[0]
    recovery = next(r for r in problem.recovery if r.operation == "submit" and r.arguments["request_changes"].get("profile") == target)
    assert recovery.arguments["bundle_dir"] == "fresh" and recovery.arguments["operation_key"] == "mint"
    changed = replace(request, **recovery.arguments["request_changes"], bundle_dir=str(tmp_path / "retry-bundle"))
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
    assert verify_bundle(Path(changed.bundle_dir)) == ()
