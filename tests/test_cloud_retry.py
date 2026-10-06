import json
from dataclasses import replace
from pathlib import Path

import httpx
import pytest

from ai_transcribe.cloud import HTTPResponse
from ai_transcribe.cloud_retry import DEFAULTS, policy as retry_policy, wait
from ai_transcribe.domain import Processing
from ai_transcribe.evidence import verify_bundle
from ai_transcribe.provider import provide, run
from ai_transcribe.settings import settings_path
from ai_transcribe.surface import ProvideRequest, submit
from test_media_stages import FakeTools
from test_provider_surface import context, records


@pytest.fixture(autouse=True)
def mocked_wait(monkeypatch):
    waits = []
    clock = [0.0]
    monkeypatch.setattr("ai_transcribe.cloud.time.monotonic", lambda: clock[0])
    def sleep(seconds):
        waits.append(seconds)
        clock[0] += seconds
    monkeypatch.setattr("ai_transcribe.cloud.time.sleep", sleep)
    return waits


def cloud(request, **options):
    return replace(request, engine="openrouter", model="microsoft/mai-transcribe-2", **options)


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


@pytest.mark.parametrize("error", [httpx.ReadTimeout, httpx.WriteTimeout, httpx.ReadError, httpx.WriteError])
def test_ambiguous_transport_does_not_retry_or_fall_back(context, error):
    request, policy, store = context
    calls = []
    def transport(payload):
        calls.append(payload)
        raise error("Example ambiguous delivery")
    result = provide(replace(request, prefer="cloud"), store=store, policy=policy, runner=FakeTools(duration=1), http_transport=transport)
    assert result.status.processing is Processing.FAILED and len(calls) == 1
    assert not result.data["fallbacks"]
    data = next(r.data for r in records(Path(request.bundle_dir)) if r.kind == "cloud-request")
    assert data["billing"] == "indeterminate" and not data["retry_scheduled"]


@pytest.mark.parametrize("status,body", [(400, b'{}'), (401, b'{}'), (403, b'{}'), (404, b'{}'),
    (429, b'{"usage":{"cost":0.001}}'), (503, b'{"text":"Partial"}'),
    (503, b'{"usage":{"total_cost":0.001}}')])
def test_permanent_or_potentially_billed_response_never_retries(context, status, body):
    request, policy, store = context
    calls = []
    def transport(payload):
        calls.append(payload)
        return HTTPResponse(status, body)
    provide(cloud(request), store=store, policy=policy, runner=FakeTools(duration=1), http_transport=transport)
    assert len(calls) == 1


@pytest.mark.parametrize("limit,total,expected,reason", [(3, 30, 3, "attempt-limit"),
    (10, 5, 1, "total-wait-limit"), (10, 10, 2, "total-wait-limit"), (1, 30, 1, "attempt-limit")])
def test_attempt_and_total_wait_limits(context, mocked_wait, limit, total, expected, reason):
    request, policy, store = context
    request = cloud(request, cloud_retry={"retry_max_attempts": limit, "retry_rate_limit_max_attempts": limit, "retry_max_wait_seconds": total})
    calls = []
    def transport(payload):
        calls.append(payload)
        return HTTPResponse(429, b'{"error":{"message":"unavailable"}}', headers={"retry-after": "10"})
    result = provide(request, store=store, policy=policy, runner=FakeTools(duration=1), http_transport=transport)
    assert result.status.processing is Processing.UNAVAILABLE and len(calls) == expected
    assert sum(mocked_wait) <= total
    attempts = sorted((r.data for r in records(Path(request.bundle_dir)) if r.kind == "cloud-request"),
                      key=lambda r: r["attempt_number"])
    assert attempts[-1]["wait_reason"] == reason and not attempts[-1]["retry_scheduled"]
    if mocked_wait:
        assert attempts[0]["wait_reason"] == "retry-after"


def test_date_and_jitter_waits():
    assert wait({"retry-after": "Thu, 01 Jan 1970 00:00:08 GMT"}, 1, DEFAULTS, now=0) == (8, "retry-after")
    assert wait({"retry-after": "Thu, 01 Jan 1970 00:00:08 GMT"}, 1, DEFAULTS, now=9) == (0, "retry-after")
    assert wait({"retry-after": "invalid"}, 3, DEFAULTS, jitter=.75) == (3, "exponential-jitter")
    assert wait({}, 10, DEFAULTS, jitter=1) == (10, "exponential-jitter")


def test_settings_request_override_and_frozen_submission(context):
    request, policy, store = context
    path = settings_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('[cloud]\nretry_max_attempts = 2\nretry_max_wait_seconds = 4')
    submitted = submit(cloud(request), store=store)
    frozen = store.job_status(submitted.job_id).submission.request
    assert frozen["cloud_retry"]["retry_max_attempts"] == 2
    path.write_text('[cloud]\nretry_max_attempts = 1')
    assert ProvideRequest.from_dict(frozen).to_dict()["cloud_retry"]["retry_max_attempts"] == 2
    assert cloud(request, cloud_retry={"retry_max_attempts": 4}).to_dict()["cloud_retry"]["retry_max_attempts"] == 4


@pytest.mark.parametrize("key,value", [("retry_max_attempts", 0), ("retry_max_attempts", 11),
    ("retry_max_attempts", True), ("retry_max_wait_seconds", -1), ("retry_base_seconds", float("nan")),
    ("retry_wait_cap_seconds", 61), ("unknown", 1)])
def test_invalid_retry_policy(key, value):
    with pytest.raises(ValueError):
        retry_policy({key: value})


def two_clouds(monkeypatch):
    from ai_transcribe import catalog
    models = ("microsoft/mai-transcribe-2", "mistralai/voxtral-mini-transcribe")
    rows = tuple(next(row for row in catalog.cloud_candidates() if row.model == model) for model in models)
    monkeypatch.setattr(catalog, "PRESETS", {**catalog.PRESETS,
        "balanced": replace(catalog.PRESETS["balanced"], candidates=rows)})
    return models


@pytest.mark.parametrize("local", [True, False])
def test_retries_then_next_cloud_then_allowed_local(context, tmp_path, monkeypatch, local):
    from test_provider_list import install_assets
    from test_provider_surface import fake_worker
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


def test_in_cloud_fallback_never_dispatches_route_outside_ceiling(context, monkeypatch):
    request, policy, store = context
    models = two_clouds(monkeypatch)
    calls = []
    def transport(payload):
        calls.append(json.loads(payload.body)["model"])
        return HTTPResponse(503, b'{"error":{"message":"unavailable"}}')
    result = provide(replace(request, prefer="cloud", fallback=False, max_cost_usd=.002),
                     store=store, policy=policy, runner=FakeTools(duration=60), http_transport=transport)
    assert result.status.processing is Processing.UNAVAILABLE
    assert calls == [models[0]]
    plan = next(r.data for r in records(Path(request.bundle_dir)) if r.kind == "route-plan")
    skipped = next(row for row in plan["skipped"] if row["route"]["model"] == models[1])
    assert "cost-ceiling-exceeded" in skipped["eligibility_reasons"]


def test_reported_charge_blocks_automatic_fallback_and_remains_counted(context):
    request, policy, store = context
    calls = []
    def transport(payload):
        calls.append(payload)
        return HTTPResponse(429, b'{"usage":{"cost":0.003}}')
    result = provide(replace(request, prefer="cloud"), store=store, policy=policy,
                     runner=FakeTools(duration=1), http_transport=transport)
    assert result.status.processing is Processing.FAILED and len(calls) == 1
    assert not result.data["fallbacks"]
    outcome = next(r.data for r in records(Path(request.bundle_dir)) if r.kind == "provider-outcome")
    assert outcome["actual_cost_usd"] == .003


def test_cli_retry_overrides(capsys):
    from ai_transcribe import cli
    assert cli.main(["settings", "--cloud-retry-max-attempts", "1", "--cloud-retry-max-wait-seconds", "4", "--json"]) == 0
    value = json.loads(capsys.readouterr().out)["data"]["cloud_retry"]
    assert value == {**DEFAULTS, "retry_max_attempts": 1, "retry_max_wait_seconds": 4}
    assert cli.main(["settings", "--cloud-retry-max-attempts", "0", "--json"]) != 0


@pytest.mark.parametrize("body", [b"", b"<html>Proxy failure</html>", b'{}', b'{"error":"unavailable"}'])
@pytest.mark.parametrize("status", [429, 500, 502, 503, 504])
def test_unverified_gateway_body_does_not_retry(context, mocked_wait, body, status):
    request, policy, store = context
    calls = []
    def transport(payload):
        calls.append(payload)
        return HTTPResponse(status, body)
    provide(cloud(request), store=store, policy=policy, runner=FakeTools(duration=1), http_transport=transport)
    assert len(calls) == 1 and not mocked_wait
    directory = Path(request.bundle_dir)
    record = next(r.data for r in records(directory) if r.kind == "cloud-request")
    assert record["billing"] == "unverified" and not record["retry_scheduled"]
    assert record["wait_reason"] == "billing-unverified" and record["http_status"] == status
    outcome = next(r.data for r in records(directory) if r.kind == "provider-outcome")
    assert outcome["actual_cost_usd"] is None
    assert outcome["reserved_unconfirmed_cost_usd"] == pytest.approx(record["estimated_cost_usd"])
    assert verify_bundle(directory) == ()


@pytest.mark.parametrize("value", ["600", "Thu, 01 Jan 1970 00:10:00 GMT"])
def test_retry_after_above_cap_is_not_shortened(value):
    assert wait({"retry-after": value}, 1, DEFAULTS, now=0) == (0, "retry-after-exceeds-cap")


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


@pytest.mark.parametrize("status", [429, 500, 502, 503, 504, 520, 521, 522, 523, 524])
def test_transient_attempt_reservations_stop_retries_at_ceiling(context, mocked_wait, status):
    request, policy, store = context
    calls = []
    def transport(payload):
        calls.append(payload)
        return HTTPResponse(status, b'{"error":{}}', headers={"retry-after": "1"})
    request = cloud(request, max_cost_usd=.004)
    result = provide(request, store=store, policy=policy, runner=FakeTools(duration=60), http_transport=transport)
    assert result.status.processing is Processing.UNAVAILABLE
    assert len(calls) == 2 and mocked_wait == [1]
    directory = Path(request.bundle_dir)
    outcome = next(r.data for r in records(directory) if r.kind == "provider-outcome")
    assert outcome["actual_cost_usd"] is None
    assert outcome["reserved_unconfirmed_cost_usd"] == pytest.approx(2 * (5/3)/1000)
    assert outcome["estimated_cost_usd"] <= .004
    latest = max((r.data for r in records(directory) if r.kind == "cloud-request"), key=lambda r: r["attempt_number"])
    assert latest["wait_reason"] == "cost-ceiling-exceeded" and not latest["retry_scheduled"]
    assert latest["billing"] == ("unverified" if status >= 520 else "documented-unbilled")
    assert verify_bundle(directory) == ()


@pytest.mark.parametrize("override_job_limit", [True, False])
def test_job_wait_limit_is_shared_across_chunks(context, mocked_wait, override_job_limit):
    request, policy, store = context
    calls = []
    def transport(payload):
        calls.append(payload)
        return HTTPResponse(429, b'{"error":{}}', headers={"retry-after": "1"}) if len(calls) % 2 else HTTPResponse(
            200, b'{"text":"Example", "usage":{"cost":0.001}}')
    path = settings_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f'[cloud]\nretry_job_max_wait_seconds = {60 if override_job_limit else 1}')
    overrides = {"retry_job_max_wait_seconds": 1} if override_job_limit else {
        key: value for key, value in DEFAULTS.items() if key != "retry_job_max_wait_seconds"}
    request = cloud(request, cloud_retry={**overrides, "pacing_max_interval_seconds": 0})
    result = provide(request, store=store, policy=policy, runner=FakeTools(duration=121), http_transport=transport)
    assert result.status.processing is Processing.FAILED and result.counts["utterances"] == 1
    assert len(calls) == 3 and mocked_wait == [1]
    directory = Path(request.bundle_dir)
    inference = next(r.data for r in records(directory) if r.kind == "inference")
    assert inference["requests"][-1]["wait_reason"] == "job-wait-limit"
    outcome = next(r.data for r in records(directory) if r.kind == "provider-outcome")
    assert outcome["retry_wait_seconds"] == 1
    assert verify_bundle(directory) == ()


def test_job_wait_limit_is_shared_across_fallback_routes(context, monkeypatch, mocked_wait):
    request, policy, store = context
    models = two_clouds(monkeypatch)
    calls = []
    def transport(payload):
        calls.append(json.loads(payload.body)["model"])
        return HTTPResponse(429, b'{"error":{}}', headers={"retry-after": "1"})
    result = provide(replace(request, prefer="cloud", fallback=False, cloud_retry={"retry_job_max_wait_seconds": 1}),
                     store=store, policy=policy, runner=FakeTools(duration=1), http_transport=transport)
    assert result.status.processing is Processing.UNAVAILABLE
    assert calls == [models[0], models[0], models[1]] and mocked_wait == [1]
    assert all(r.data["requests"][-1]["wait_reason"] == "job-wait-limit"
               for r in records(Path(request.bundle_dir)) if r.kind == "inference")


def test_job_wait_setting_is_validated_overridden_and_frozen(context, capsys):
    from ai_transcribe import cli
    request, policy, store = context
    path = settings_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('[cloud]\nretry_job_max_wait_seconds = 12')
    submitted = submit(cloud(request), store=store)
    frozen = store.job_status(submitted.job_id).submission.request
    path.write_text('[cloud]\nretry_job_max_wait_seconds = 6')
    assert ProvideRequest.from_dict(frozen).to_dict()["cloud_retry"]["retry_job_max_wait_seconds"] == 12
    assert cli.main(["settings", "--cloud-retry-job-max-wait-seconds", "2", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["data"]["cloud_retry"]["retry_job_max_wait_seconds"] == 2


@pytest.mark.parametrize("value", [-1, float('inf'), float('nan'), True, 3601, 10**1000])
def test_invalid_job_wait_limit(value):
    with pytest.raises(ValueError):
        retry_policy({"retry_job_max_wait_seconds": value})


def test_four_key_api_override_inherits_and_freezes_job_wait_setting(context):
    request, policy, store = context
    path = settings_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('[cloud]\nretry_job_max_wait_seconds = 2')
    older = {key: value for key, value in DEFAULTS.items() if key != "retry_job_max_wait_seconds"}
    submitted = submit(cloud(request, cloud_retry=older), store=store)
    frozen = store.job_status(submitted.job_id).submission.request
    assert frozen["cloud_retry"] == {**older, "retry_job_max_wait_seconds": 2}
    path.write_text('[cloud]\nretry_job_max_wait_seconds = 6')
    assert ProvideRequest.from_dict(frozen).to_dict()["cloud_retry"] == frozen["cloud_retry"]


def test_complete_legacy_override_inherits_every_omitted_setting(context):
    request, _, store = context
    path = settings_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('[cloud]\nrate_limit_chunk_fallback = false\nretry_rate_limit_max_attempts = 12\npacing_wait_seconds_per_chunk = 20')
    legacy = {key: DEFAULTS[key] for key in ("retry_max_attempts", "retry_max_wait_seconds", "retry_wait_cap_seconds",
                                           "retry_base_seconds", "retry_job_max_wait_seconds")}
    options = retry_policy(legacy)
    assert options["rate_limit_chunk_fallback"] is False
    assert options["retry_rate_limit_max_attempts"] == 12
    assert options["pacing_wait_seconds_per_chunk"] == 20
    submitted = submit(cloud(request, cloud_retry=legacy), store=store)
    frozen = store.job_status(submitted.job_id).submission.request
    assert frozen["cloud_retry_frozen"] is True and frozen["cloud_retry"] == options
    path.write_text('[cloud]\nrate_limit_chunk_fallback = true\nretry_rate_limit_max_attempts = 2')
    assert ProvideRequest.from_dict(frozen).to_dict()["cloud_retry"] == options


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


@pytest.mark.parametrize("options,expected,reason", [({}, 3, "attempt-limit"),
    ({"retry_max_attempts": 1}, 1, "attempt-limit"), ({"retry_max_wait_seconds": 0}, 1, "total-wait-limit"),
    ({"retry_job_max_wait_seconds": 0}, 1, "job-wait-limit")])
def test_edge_retries_obey_attempt_and_wait_bounds(context, mocked_wait, options, expected, reason):
    request, policy, store = context
    result = provide(cloud(request, cloud_retry=options), store=store, policy=policy, runner=FakeTools(duration=1),
        http_transport=lambda _: HTTPResponse(520, b"<html>Edge failure</html>", headers={"retry-after": "1"}))
    assert result.status.processing is Processing.UNAVAILABLE
    attempts = sorted((r.data for r in records(Path(request.bundle_dir)) if r.kind == "cloud-request"),
                      key=lambda r: r["attempt_number"])
    assert len(attempts) == expected and attempts[-1]["wait_reason"] == reason
    assert sum(mocked_wait) == expected - 1


@pytest.mark.parametrize("response", [HTTPResponse(520, b'{"cost":0.003,"error":{}}'),
    HTTPResponse(521, b'{"text":"Partial","error":{}}'), HTTPResponse(522, b"edge", truncated=True),
    HTTPResponse(523, b"edge", interrupted=True)])
def test_potentially_billed_or_incomplete_edge_error_never_retries(context, mocked_wait, response):
    request, policy, store = context
    calls = []
    def transport(payload):
        calls.append(payload)
        return response
    result = provide(cloud(request), store=store, policy=policy, runner=FakeTools(duration=1), http_transport=transport)
    assert result.status.processing is Processing.FAILED and len(calls) == 1
    assert not mocked_wait
    assert verify_bundle(Path(request.bundle_dir)) == ()


def test_direct_openai_edge_status_remains_unverified_without_retry(context, mocked_wait):
    request, policy, store = context
    calls = []
    def transport(payload):
        calls.append(payload)
        return HTTPResponse(520, b"<html>Edge failure</html>")
    provide(replace(request, engine="openai", model="gpt-transcribe"), store=store, policy=policy,
            runner=FakeTools(duration=1), http_transport=transport)
    assert len(calls) == 1 and not mocked_wait
