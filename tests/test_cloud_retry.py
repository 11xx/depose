import json
from dataclasses import replace
from pathlib import Path
import httpx
import pytest
from ai_transcribe.cloud import HTTPResponse
from ai_transcribe.cloud_retry import DEFAULTS, policy as retry_policy, wait
from ai_transcribe.domain import Processing
from ai_transcribe.evidence import verify_bundle
from ai_transcribe.provider import provide
from ai_transcribe.settings import settings_path
from ai_transcribe.surface import ProvideRequest, submit
from support.media_stages import FakeTools
from support.provider_surface import records
from support.cloud_retry import cloud, two_clouds


pytestmark = pytest.mark.usefixtures("mocked_wait")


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


@pytest.mark.parametrize("value", ["600", "Thu, 01 Jan 1970 00:10:00 GMT"])
def test_retry_after_above_cap_is_not_shortened(value):
    assert wait({"retry-after": value}, 1, DEFAULTS, now=0) == (0, "retry-after-exceeds-cap")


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
