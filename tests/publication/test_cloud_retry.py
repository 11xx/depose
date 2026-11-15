import json
from dataclasses import replace
from pathlib import Path
import httpx
import pytest
from ai_transcribe.cloud import HTTPResponse
from ai_transcribe.domain import Processing
from ai_transcribe.evidence import verify_bundle
from ai_transcribe.provider import provide, run
from ai_transcribe.settings import settings_path
from support.media_stages import FakeTools
from support.provider_surface import records
from support.cloud_retry import cloud, two_clouds


pytestmark = pytest.mark.usefixtures("mocked_wait")


@pytest.mark.parametrize("status", [429, 500, 502, 503, 504])
def test_retry_records_each_authorized_attempt_and_reported_cost(context, mocked_wait, status):
    request, policy, store = context
    calls = []
    def transport(payload):
        calls.append(payload)
        return HTTPResponse(status, b'{"error":{"message":"unavailable"}}', headers={"Retry-After": "2", "Set-Cookie": "omit"}) if len(calls) == 1 else HTTPResponse(
            200, b'{"text":"Example", "usage":{"cost":0.001}}')
    request = cloud(request)
    result = provide(request, store=store, policy=policy, runner=FakeTools(duration=1), http_transport=transport)
    assert result.status.processing is Processing.SUCCEEDED, result.to_dict()
    assert mocked_wait == [2] and len(calls) == 2
    assert next(r.data for r in records(Path(request.bundle_dir))
                if r.kind == "provider-outcome")["actual_cost_usd"] is None
    directory = Path(request.bundle_dir)
    attempts = sorted((r.data for r in records(directory) if r.kind == "cloud-request"),
                      key=lambda r: r["attempt_number"])
    assert attempts[0]["http_status"] == status
    assert attempts[0]["response_headers"] == {"retry-after": "2"}
    assert attempts[0]["wait_reason"] == "retry-after"
    assert attempts[0]["billing"] == "documented-unbilled"
    assert attempts[1]["retried"] and attempts[1]["attempt_number"] == 2
    assert attempts[0]["attempt_id"] != attempts[1]["attempt_id"]
    assert len(store.job_status(result.job_id).attempts) == 3
    assert verify_bundle(directory) == ()
    run(result.job_id, store=store, http_transport=lambda _: pytest.fail("replay dispatched"))
    assert len(calls) == 2


@pytest.mark.parametrize("error", [httpx.ConnectError, httpx.ConnectTimeout])
def test_setup_errors_retry_but_lost_responses_remain_indeterminate(context, error):
    request, policy, store = context
    calls = []
    def transport(payload):
        calls.append(payload)
        if len(calls) == 1:
            raise error("Example setup failure")
        return HTTPResponse(200, b'{"text":"Example", "usage":{"cost":0.001}}')
    result = provide(cloud(request), store=store, policy=policy, runner=FakeTools(duration=1), http_transport=transport)
    assert result.status.processing is Processing.SUCCEEDED and len(calls) == 2


@pytest.mark.parametrize("local", [True, False])
def test_retries_then_next_cloud_then_allowed_local(context, tmp_path, monkeypatch, local):
    from support.provider_list import install_assets
    from support.provider_surface import fake_worker
    request, policy, store = context
    models = two_clouds(monkeypatch)
    install_assets(policy, tmp_path, profile="cpu")
    calls = []
    def transport(payload):
        calls.append(json.loads(payload.body)["model"])
        return HTTPResponse(429, b'{"error":{"message":"unavailable"}}', headers={"retry-after": "0"})
    def worker(*args, **kwargs):
        calls.append("local")
        return fake_worker(*args, **kwargs)
    result = provide(replace(request, prefer="cloud", fallback=local), store=store, policy=policy,
                     runner=FakeTools(duration=1), worker=worker, http_transport=transport)
    assert calls == [models[0]] * 3 + [models[1]] * 3 + (["local"] if local else [])
    assert result.status.processing is (Processing.SUCCEEDED if local else Processing.UNAVAILABLE)
    assert result.data["fallbacks"][0]["from_route"] == f"openrouter:{models[0]}"
    assert result.data["fallbacks"][0]["to_route"] == f"openrouter:{models[1]}"
    assert len(result.data["fallbacks"]) == (2 if local else 1)
    assert verify_bundle(Path(request.bundle_dir)) == ()


def test_retry_after_above_cap_advances_to_next_cloud_without_sleep(context, monkeypatch, mocked_wait):
    request, policy, store = context
    models = two_clouds(monkeypatch)
    calls = []
    def transport(payload):
        model = json.loads(payload.body)["model"]
        calls.append(model)
        return HTTPResponse(429, b'{"error":{}}', headers={"retry-after": "600"}) if model == models[0] else HTTPResponse(
            200, b'{"text":"Example", "usage":{"cost":0.001}}')
    result = provide(replace(request, prefer="cloud", fallback=False), store=store, policy=policy,
                     runner=FakeTools(duration=1), http_transport=transport)
    assert result.status.processing is Processing.SUCCEEDED
    assert calls == list(models) and not mocked_wait
    data = next(r.data for r in records(Path(request.bundle_dir))
                if r.kind == "cloud-request" and r.data["requested_model"] == models[0])
    assert data["wait_reason"] == "retry-after-exceeds-cap" and not data["retry_scheduled"]


def test_older_stored_submission_uses_frozen_builtin_defaults(context, monkeypatch):
    request, policy, store = context
    retained = cloud(request).to_dict()
    retained.pop("cloud_retry_frozen")
    for key in ("retry_rate_limit_max_attempts", "rate_limit_chunk_fallback", "pacing_wait_seconds_per_chunk"):
        retained["cloud_retry"].pop(key)
    receipt = store.submit(retained)
    path = settings_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('[cloud]\nrate_limit_chunk_fallback = false\nretry_rate_limit_max_attempts = 12\npacing_wait_seconds_per_chunk = 20')
    result = run(receipt.job_id, store=store, policy=policy, runner=FakeTools(duration=1),
                 http_transport=lambda _: HTTPResponse(200, b'{"text":"Example"}'))
    assert result.status.processing is Processing.SUCCEEDED
    data = next(r.data for r in records(Path(request.bundle_dir)) if r.kind == "inference")
    assert data["retry_policy"]["rate_limit_chunk_fallback"] is True
    assert data["retry_policy"]["retry_rate_limit_max_attempts"] == 8
    assert data["retry_policy"]["pacing_wait_seconds_per_chunk"] == 10
    assert store.job_status(receipt.job_id).submission.request == retained


@pytest.mark.parametrize("status", [520, 521, 522, 523, 524])
@pytest.mark.parametrize("body", [b"<html>Edge failure</html>", b'{"error":{}}', b"", b"{}"])
def test_edge_errors_retry_with_unverified_reserved_billing(context, mocked_wait, status, body):
    request, policy, store = context
    calls = []
    def transport(payload):
        calls.append(payload)
        return HTTPResponse(status, body, headers={"retry-after": "1"}) if len(calls) == 1 else HTTPResponse(
            200, b'{"text":"Example","cost":0.001}')
    result = provide(cloud(request), store=store, policy=policy, runner=FakeTools(duration=1), http_transport=transport)
    assert result.status.processing is Processing.SUCCEEDED and len(calls) == 2
    assert mocked_wait == [1]
    directory = Path(request.bundle_dir)
    failure = next(r.data for r in records(directory) if r.kind == "cloud-request" and r.data["http_status"] == status)
    assert failure["billing"] == "unverified" and failure["retry_scheduled"]
    outcome = next(r.data for r in records(directory) if r.kind == "provider-outcome")
    assert outcome["actual_cost_usd"] is None
    assert outcome["reserved_unconfirmed_cost_usd"] == pytest.approx(failure["estimated_cost_usd"])
    assert verify_bundle(directory) == ()


