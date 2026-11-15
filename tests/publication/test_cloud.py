import json
from pathlib import Path
import httpx
import pytest
from ai_transcribe.evidence import read_bytes
from ai_transcribe.cloud import HTTPResponse
from ai_transcribe.domain import Processing
from ai_transcribe.evidence import verify_bundle
from ai_transcribe.provider import provide, run
from support.provider_surface import summary
from support.cloud import TransportTools
from support.cloud import cloud_request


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
    data = summary(Path(request["output.bundle_dir"]))
    assert data["inference"]["route_kind"] == "cloud" and data["inference"]["fallback_reason"] == reason
    assert data["inference"]["estimated_cost_usd"] == pytest.approx(.1 / 60)
    assert data["inference"]["actual_cost_usd"] == .001
    assert result.data["fallbacks"][0]["reason"]["code"] == reason
    assert verify_bundle(Path(request["output.bundle_dir"])) == ()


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
    assert summary(Path(request["output.bundle_dir"]))["inference"]["fallback_reason"] == "engine-not-installed"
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
    data = summary(Path(request["output.bundle_dir"]))
    rows = [json.loads(line) for line in read_bytes(Path(request["output.bundle_dir"]) / data["projection"]["file"]).splitlines()]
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
