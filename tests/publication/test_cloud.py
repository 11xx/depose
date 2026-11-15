import base64
import json
from dataclasses import replace
from pathlib import Path
import httpx
import pytest
from ai_transcribe.evidence import read_bytes
from ai_transcribe.cloud import HTTPResponse, RESPONSE_MAX_BYTES
from ai_transcribe.domain import EvidenceManifest, ErrorCode, Processing, Sha256
from ai_transcribe.evidence import verify_bundle
from ai_transcribe.jobs import AttemptState
from ai_transcribe.provider import provide, run
from support.media_stages import FakeTools
from support.provider_surface import records, summary
from support.cloud import TransportTools
from support.cloud import cloud_request


@pytest.mark.parametrize("backend", ["openai", "openrouter"])
@pytest.mark.parametrize("status", [400, 401, 404, 413, 422, 500, 503])
def test_http_error_bodies_are_retained_verbatim(context, status, backend):
    request, policy, store = context
    request = cloud_request(request) if backend == "openai" else replace(
        request, engine="openrouter", model="microsoft/mai-transcribe-2")
    body = b'  <error>Example upstream failure\x00\xff</error>\n'
    result = provide(request, store=store, policy=policy, runner=FakeTools(duration=1),
                     http_transport=lambda r: HTTPResponse(status, body))
    assert result.status.processing is (Processing.UNAVAILABLE if status in (401, 404, 500, 503) else Processing.FAILED)
    directory = Path(request.bundle_dir)
    native = next(r for r in records(directory) if r.kind == "cloud-request")
    assert read_bytes(directory / native.data["response"]["path"]) == body
    assert store.job_status(result.job_id).attempts[-1].state is AttemptState.COMPLETED
    assert verify_bundle(directory) == ()


@pytest.mark.parametrize("interrupted", [False, True])
def test_bounded_or_interrupted_response_declares_gap(context, interrupted):
    request, policy, store = context
    body = b'x' * (RESPONSE_MAX_BYTES + 5) if not interrupted else b'{"text":"torn'
    result = provide(cloud_request(request), store=store, policy=policy, runner=FakeTools(duration=1),
                     http_transport=lambda r: HTTPResponse(200, body, interrupted=interrupted))
    assert result.status.processing is Processing.FAILED
    assert result.status.reference_integrity.value == "missing"
    directory = Path(request.bundle_dir)
    native = next(r for r in records(directory) if r.kind == "cloud-request")
    assert read_bytes(directory / native.data["response"]["path"]) == body[:RESPONSE_MAX_BYTES]
    assert native.data["response_interrupted"] is interrupted
    assert verify_bundle(directory) == ()


@pytest.mark.parametrize("native,origin,words", [
    ({"text":"Example", "segments":[{"text":"Example", "start":.25,"end":.75,"speaker":"A"}]}, "engine", 0),
    ({"text":"Example", "words":[{"word":"Example", "start":.25,"end":.75}]}, "engine", 1),
    ({"text":"Example"}, "chunk-only", 0),
    ({"text":""}, None, 0),
])
def test_cloud_projection_preserves_available_timing(context, native, origin, words):
    request, policy, store = context
    request = cloud_request(request, "example-timed")
    tools = FakeTools(duration=1)
    tools.decode_offset = 4
    result = provide(request, store=store, policy=policy, runner=tools,
                     http_transport=lambda r: HTTPResponse(200, json.dumps(native).encode()))
    assert result.status.processing is Processing.SUCCEEDED
    assert result.counts["words"] == words
    directory = Path(request.bundle_dir)
    data = summary(directory)
    assert data["projection"]["timing_origins"] == ([origin] if origin else [])
    rows = [json.loads(line) for line in read_bytes(directory / data["projection"]["file"]).splitlines()]
    if origin:
        utterance = next(r for r in rows if r["kind"] == "utterance")
        assert utterance["start"] == (4.25 if origin == "engine" else 4)
        assert utterance["speaker"] is None
    assert verify_bundle(directory) == ()


@pytest.mark.parametrize("model,extension,cap", [
    ("microsoft/mai-transcribe-2", "ogg", 10 * 1024 * 1024),
    ("example/needs-hint-small", "ogg", 10 * 1024 * 1024),
    ("example/wave-only", "wav", 7 * 1024 * 1024 // 2),
    ("example/wave-open", "wav", 10 * 1024 * 1024),
])
def test_openrouter_uses_measured_catalog_contract(context, model, extension, cap):
    request, policy, store = context
    request = replace(request, engine="openrouter", model=model)
    calls = []
    def transport(payload):
        data = json.loads(payload.body)
        assert payload.backend == "openrouter" and payload.content_type == "application/json"
        assert set(data) == {"model", "input_audio", "temperature"} | (
            {"response_format", "timestamp_granularities", "provider"} if model == "microsoft/mai-transcribe-2" else set())
        assert data["model"] == model and data["temperature"] == 0
        assert data["input_audio"]["format"] == extension
        assert len(base64.b64decode(data["input_audio"]["data"])) <= cap
        calls.append(payload)
        return HTTPResponse(200, b'{"text":"Example", "model":"reported-model", "usage":{"cost":0.003}}\n')
    tools = TransportTools(duration=62)
    result = provide(request, store=store, policy=policy, runner=tools, http_transport=transport)
    assert result.status.processing is Processing.SUCCEEDED, result.to_dict()
    assert len(calls) == 2
    directory = Path(request.bundle_dir)
    data = summary(directory)
    assert data["inference"]["actual_cost_usd"] == .006
    assert data["projection"]["timing_origins"] == ["chunk-only"]
    plan_record = next(r for r in records(directory) if r.kind == "transport-plan")
    assert all(a["max_upload_bytes"] == cap and a["format"] == extension for a in plan_record.data["adaptations"])
    assert all("-f" not in argv and "asetpts=PTS-STARTPTS" in argv[argv.index("-af") + 1]
               for argv in tools.argv if "-af" in argv and "atrim=" in argv[argv.index("-af") + 1])
    assert verify_bundle(directory) == ()


def test_upload_subdivision_retains_parent_intervals_and_projection_lineage(context, monkeypatch):
    from ai_transcribe import catalog
    request, policy, store = context
    model = "example/wave-only"
    original = catalog.cloud_candidates
    monkeypatch.setattr(catalog, "cloud_candidates", lambda: tuple(replace(c,
        media_policy=replace(c.media_policy, max_chunk_bytes=70000)) if c.model == model else c for c in original()))
    calls = []
    def transport(payload):
        calls.append(json.loads(payload.body))
        return HTTPResponse(200, b'{"text":"Example", "words":[{"word":"Example", "start":0.1,"end":0.2}]}')
    result = provide(replace(request, engine="openrouter", model=model), store=store, policy=policy,
                     runner=TransportTools(duration=4), http_transport=transport)
    assert result.status.processing is Processing.SUCCEEDED, result.to_dict()
    assert len(calls) == 2 and result.counts["words"] == 0
    directory = Path(request.bundle_dir)
    plan_record = next(r for r in records(directory) if r.kind == "transport-plan")
    plan = plan_record.data["plan"]
    assert [(c["core_start"], c["core_end"]) for c in plan["chunks"]] == [(0, 2), (2, 4)]
    assert plan["parents"][0]["id"] == "chunk-1"
    assert plan_record.data["rejected_adaptations"][0]["bytes"] > 70000
    assert all(c["parent_id"] == "chunk-1" for c in plan["chunks"])
    assert summary(directory)["projection"]["plan_id"] == plan["id"]
    assert all(len(base64.b64decode(c["input_audio"]["data"])) <= 70000 for c in calls)
    assert verify_bundle(directory) == ()


@pytest.mark.parametrize("reason", ["engine-not-installed", "model-not-verified", "preflight-unavailable", "worker-start-failed"])
def test_local_unavailability_executes_cloud_and_fills_summary(context, tmp_path, reason):
    from support.provider_list import install_assets
    from ai_transcribe.local.assets import LocalError
    request, policy, store = context
    if reason != "engine-not-installed":
        model = install_assets(policy, tmp_path, profile="cpu")
        if reason == "model-not-verified":
            from ai_transcribe.local.runtime import install_runtime
            from support.provider_list import fake_installer
            install_runtime("cuda", paths=policy.paths, installer=fake_installer)
            (policy.paths.models / model["manifest_digest"] / "model.bin").write_bytes(b"corrupt")
    def worker(*args, **kwargs):
        raise LocalError(reason, "example unavailable", "local status")
    calls = []
    def transport(payload):
        calls.append(json.loads(payload.body)["model"])
        return HTTPResponse(200, b'{"text":"Example", "usage":{"cost":0.001}}')
    result = provide(request, store=store, policy=policy, runner=TransportTools(duration=60), worker=worker, http_transport=transport)
    assert result.status.processing is Processing.SUCCEEDED, result.to_dict()
    assert calls == ["microsoft/mai-transcribe-2"]
    data = summary(Path(request.bundle_dir))
    assert data["inference"]["route_kind"] == "cloud" and data["inference"]["fallback_reason"] == reason
    assert data["inference"]["estimated_cost_usd"] == pytest.approx(.1 / 60)
    assert data["inference"]["actual_cost_usd"] == .001
    assert result.data["fallbacks"][0]["reason"]["code"] == reason
    assert verify_bundle(Path(request.bundle_dir)) == ()


@pytest.mark.parametrize("status,expected_calls,processing", [(404, 2, Processing.SUCCEEDED),
    (500, 2, Processing.SUCCEEDED), (200, 1, Processing.SUCCEEDED), (None, 1, Processing.FAILED)])
def test_cloud_fallback_order_and_terminal_results(context, status, expected_calls, processing):
    request, policy, store = context
    calls = []
    def transport(payload):
        calls.append(json.loads(payload.body)["model"])
        if status is None:
            raise httpx.ReadTimeout("example timeout")
        return HTTPResponse(status if len(calls) == 1 else 200,
                            b'{"error":{}, "usage":{"cost":0}}' if status == 500 and len(calls) == 1 else b'{"text":"", "usage":{"cost":0}}')
    result = provide(request, store=store, policy=policy, runner=TransportTools(duration=60), http_transport=transport)
    assert result.status.processing is processing, result.to_dict()
    expected = ["microsoft/mai-transcribe-2", "microsoft/mai-transcribe-2" if status == 500
                else "example/steady"]
    assert calls == expected[:expected_calls]
    assert summary(Path(request.bundle_dir))["inference"]["fallback_reason"] == "engine-not-installed"
    if status in (404, 500):
        assert not result.problems
        assert len(result.data["fallbacks"]) == (1 if status == 500 else 2)
    if status is None:
        run(result.job_id, store=store, http_transport=transport)
        assert len(calls) == 1


def test_cloud_word_ownership_keeps_token_separation(context):
    request, policy, store = context
    calls = []
    def transport(payload):
        calls.append(payload)
        raw = {"text":"Before Example Next", "words":[
            {"word":"Before", "start":0, "end":.5},
            {"word":"Example", "start":1.1, "end":1.4},
            {"word":"Next", "start":1.5, "end":1.8}]}
        return HTTPResponse(200, json.dumps(raw).encode())
    provide(cloud_request(request, "example-timed"), store=store, policy=policy,
                     runner=TransportTools(duration=62), http_transport=transport)
    data = summary(Path(request.bundle_dir))
    rows = [json.loads(line) for line in read_bytes(Path(request.bundle_dir) / data["projection"]["file"]).splitlines()]
    utterances = [r for r in rows if r["kind"] == "utterance"]
    assert utterances[1]["text"] == "Example Next"
    assert utterances[1]["start"] == 60.1


@pytest.mark.parametrize("backend,model,extension", [("openai", "example-timed", "m4a"),
    ("openrouter", "microsoft/mai-transcribe-2", "ogg"),
    ("openrouter", "example/wave-only", "wav")])
def test_real_ffmpeg_transports_reference_intervals_with_fake_http(context, tmp_path, command_timeout, backend, model,
                                                                    extension):
    import shutil
    import subprocess
    import wave
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("ffmpeg and ffprobe required")
    request, policy, store = context
    source = tmp_path / "source.wav"
    with wave.open(str(source), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(16000)
        out.writeframes(b"\x00\x00" * 32000)
    request = replace(request, source=str(source), engine=backend, model=model)
    payloads = []
    def transport(request):
        payloads.append(request)
        return HTTPResponse(200, b'{"text":"Example"}')
    result = provide(request, store=store, policy=policy, http_transport=transport)
    assert result.status.processing is Processing.SUCCEEDED, result.to_dict()
    directory = Path(request.bundle_dir)
    plan = next(r for r in records(directory) if r.kind == "transport-plan")
    adaptation = plan.data["adaptations"][0]
    assert adaptation["format"] == extension
    assert "audio" not in adaptation
    assert not any(a.role == "cloud-input" for a in EvidenceManifest.from_bytes(read_bytes(directory / "manifest.json")).files)
    if backend == "openrouter":
        audio = base64.b64decode(json.loads(payloads[0].body)["input_audio"]["data"])
    else:
        audio = payloads[0].body.split(b'filename="audio.' + extension.encode() + b'"\r\n', 1)[1].split(b"\r\n\r\n", 1)[1].rsplit(b"\r\n--", 1)[0]
    assert str(Sha256.of(audio)) == adaptation["audio_sha256"]
    assert len(audio) == adaptation["bytes"]
    encoded = tmp_path / f"uploaded.{extension}"
    encoded.write_bytes(audio)
    probe = json.loads(subprocess.run(["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(encoded)],
                                     capture_output=True, check=True, timeout=command_timeout).stdout)
    assert abs(float(probe["format"]["duration"]) - 2) < .1
    assert float(probe["format"].get("start_time", 0)) == 0
    assert probe["streams"][0]["codec_name"] == adaptation["codec"]
    preparation = next(r for r in records(directory) if r.kind == "preparation")
    from ai_transcribe.custody import reference_audio
    work = tmp_path / "regenerated-reference"
    work.mkdir()
    reference = reference_audio(directory, EvidenceManifest.from_bytes(read_bytes(directory / "manifest.json")),
                                records(directory), preparation, work)
    assert str(Sha256.of(read_bytes(reference))) == preparation.data["output"]["sha256"]
    regenerated = tmp_path / f"regenerated.{extension}"
    subprocess.run(["ffmpeg", "-v", "error", "-i", str(reference), "-map", "0:a:0", "-vn",
                    "-map_metadata", "-1", "-af", adaptation["filters"], "-bitexact", "-flags:a", "+bitexact",
                    *adaptation["codec_args"], str(regenerated)], check=True, timeout=command_timeout)
    assert read_bytes(regenerated) == audio
    from ai_transcribe.request_payload import reconstruct_request, reconstruct_snapshot
    manifest = EvidenceManifest.from_bytes(read_bytes(directory / "manifest.json"))
    artifact = next(a for a in manifest.files if a.role == "http-request-recipe")
    assert reconstruct_request(directory, artifact.path) == payloads[0].body
    child = next(a for a in store.job_status(result.job_id).attempts if a.parent_id is not None)
    assert reconstruct_snapshot(directory, child.request) == payloads[0].body
    assert verify_bundle(directory) == ()


def test_transport_balances_three_children_above_the_minimum(context, monkeypatch):
    from ai_transcribe import catalog
    request, policy, store = context
    model = "example/wave-only"
    original = catalog.cloud_candidates
    monkeypatch.setattr(catalog, "cloud_candidates", lambda: tuple(replace(c,
        media_policy=replace(c.media_policy, max_chunk_bytes=70000)) if c.model == model else c for c in original()))
    intervals = []
    def transport(payload):
        attempt = store.job_status(job_id).attempts[-1]
        intervals.append(attempt.request["chunk"])
        assert len(base64.b64decode(json.loads(payload.body)["input_audio"]["data"])) <= 70000
        return HTTPResponse(200, b'{"text":"Example"}')
    request = replace(request, engine="openrouter", model=model)
    submitted = provide(request, wait=False, store=store)
    job_id = submitted.job_id
    result = run(job_id, store=store, policy=policy, runner=TransportTools(duration=6.0135), http_transport=transport)
    assert result.status.processing is Processing.SUCCEEDED, result.to_dict()
    assert len(intervals) == 3
    assert all(c["core_end"] - c["core_start"] >= 2 for c in intervals)
    assert intervals[0]["core_start"] == 0 and intervals[-1]["core_end"] == 6.0135
    assert all(left["core_end"] == right["core_start"] for left, right in zip(intervals, intervals[1:]))
    directory = Path(request.bundle_dir)
    plan = next(r for r in records(directory) if r.kind == "transport-plan")
    assert plan.options["min_region_seconds"] == 2 and plan.options["min_region_samples"] == 32000
    assert all(c["parent_id"] == "chunk-1" for c in plan.data["plan"]["chunks"])
    assert verify_bundle(directory) == ()


@pytest.mark.parametrize("duration,cap", [(1, 20000), (3.5, 100000), (4.0135, 64044)])
def test_transport_refuses_uploads_that_require_subminimum_children(context, monkeypatch, duration, cap):
    from ai_transcribe import catalog
    request, policy, store = context
    model = "example/wave-only"
    original = catalog.cloud_candidates
    monkeypatch.setattr(catalog, "cloud_candidates", lambda: tuple(replace(c,
        media_policy=replace(c.media_policy, max_chunk_bytes=cap)) if c.model == model else c for c in original()))
    result = provide(replace(request, engine="openrouter", model=model), store=store, policy=policy,
                     runner=TransportTools(duration=duration), http_transport=lambda r: pytest.fail("sub-minimum upload dispatched"))
    assert result.status.processing is Processing.FAILED
    assert len(store.job_status(result.job_id).attempts) == 1
    problem = next(p for p in result.problems if p.code is ErrorCode.INVALID_REQUEST)
    assert problem.field == "transport" and "sub-minimum" in problem.message
    directory = Path(request.bundle_dir)
    refusal = next(r for r in records(directory) if r.kind == "transport-refusal")
    assert refusal.options["min_region_seconds"] == 2 and refusal.options["min_region_samples"] == 32000
    assert refusal.data["adaptations"] == []
    rejected = refusal.data["rejected_adaptations"][0]
    assert rejected["bytes"] > cap
    assert "audio" not in rejected
    assert len(rejected["audio_sha256"]) == 64
    assert verify_bundle(directory) == ()


def test_oom_after_chunk_start_is_an_inference_failure_without_cloud_fallback(context, tmp_path):
    from support.provider_list import install_assets
    from support.provider_surface import load_failure_worker
    request, policy, store = context
    install_assets(policy, tmp_path, profile="cuda")
    result = provide(request, store=store, policy=policy, runner=TransportTools(duration=60),
                     worker=load_failure_worker("CUDA failed with error out of memory", stage="infer", started=True),
                     http_transport=lambda r: pytest.fail("inference failure activated fallback"))
    assert result.status.processing is Processing.FAILED
    assert not result.data["fallbacks"]
