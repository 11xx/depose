import base64
import json
from dataclasses import replace
from pathlib import Path
import httpx
import pytest
from ai_transcribe.evidence import read_bytes
from ai_transcribe.cloud import HTTPResponse
from ai_transcribe.domain import Processing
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
    if status == 401:  # an authentication failure's body is never retained
        assert native.data["response"] is None and native.data["response_withheld"] == "credential"
        assert native.data["response_bytes"] == len(body)
    else:
        assert read_bytes(directory / native.data["response"]["path"]) == body
    assert store.job_status(result.job_id).attempts[-1].state is AttemptState.COMPLETED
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
