from dataclasses import replace
import json
from pathlib import Path
import httpx
import pytest
from ai_transcribe.cloud import HTTPResponse
from ai_transcribe.cloud_retry import wait
from support.cloud_retry import DEFAULTS
from ai_transcribe.domain import ErrorCode, Processing, ProviderFailure
from ai_transcribe.evidence import verify_bundle
from ai_transcribe.provider import provide
from ai_transcribe.setups import resolve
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
    result = provide(request.with_values({"routing.prefer": "cloud"}), store=store, policy=policy, runner=FakeTools(duration=1), http_transport=transport)
    assert result.status.processing is Processing.FAILED and len(calls) == 1
    assert not result.data["fallbacks"]
    data = next(r.data for r in records(Path(request["output.bundle_dir"])) if r.kind == "cloud-request")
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
    request = cloud(request, values={"cloud.retry_max_attempts": limit, "cloud.retry_rate_limit_max_attempts": limit, "cloud.retry_max_wait_seconds": total})
    calls = []
    def transport(payload):
        calls.append(payload)
        return HTTPResponse(429, b'{"error":{"message":"unavailable"}}', headers={"retry-after": "10"})
    result = provide(request, store=store, policy=policy, runner=FakeTools(duration=1), http_transport=transport)
    assert result.status.processing is Processing.UNAVAILABLE and len(calls) == expected
    assert sum(mocked_wait) <= total
    attempts = sorted((r.data for r in records(Path(request["output.bundle_dir"])) if r.kind == "cloud-request"),
                      key=lambda r: r["attempt_number"])
    assert attempts[-1]["wait_reason"] == reason and not attempts[-1]["retry_scheduled"]
    if mocked_wait:
        assert attempts[0]["wait_reason"] == "retry-after"


def test_date_and_jitter_waits():
    assert wait({"retry-after": "Thu, 01 Jan 1970 00:00:08 GMT"}, 1, DEFAULTS, now=0) == (8, "retry-after")
    assert wait({"retry-after": "Thu, 01 Jan 1970 00:00:08 GMT"}, 1, DEFAULTS, now=9) == (0, "retry-after")
    assert wait({"retry-after": "invalid"}, 3, DEFAULTS, jitter=.75) == (3, "exponential-jitter")
    assert wait({}, 10, DEFAULTS, jitter=1) == (10, "exponential-jitter")


def test_in_cloud_fallback_never_dispatches_route_outside_ceiling(context, monkeypatch):
    request, policy, store = context
    models = two_clouds(monkeypatch)
    calls = []
    def transport(payload):
        calls.append(json.loads(payload.body)["model"])
        return HTTPResponse(503, b'{"error":{"message":"unavailable"}}')
    result = provide(request.with_values({"routing.prefer": "cloud", "routing.fallback": False, "cloud.max_cost_usd": .002}),
                     store=store, policy=policy, runner=FakeTools(duration=60), http_transport=transport)
    assert result.status.processing is Processing.UNAVAILABLE
    assert calls == [models[0]]
    plan = next(r.data for r in records(Path(request["output.bundle_dir"])) if r.kind == "route-plan")
    skipped = next(row for row in plan["skipped"] if row["route"]["model"] == models[1])
    assert "cost-ceiling-exceeded" in skipped["eligibility_reasons"]


def test_reported_charge_blocks_automatic_fallback_and_remains_counted(context):
    request, policy, store = context
    calls = []
    def transport(payload):
        calls.append(payload)
        return HTTPResponse(429, b'{"usage":{"cost":0.003}}')
    result = provide(request.with_values({"routing.prefer": "cloud"}), store=store, policy=policy,
                     runner=FakeTools(duration=1), http_transport=transport)
    assert result.status.processing is Processing.FAILED and len(calls) == 1
    assert not result.data["fallbacks"]
    outcome = next(r.data for r in records(Path(request["output.bundle_dir"])) if r.kind == "provider-outcome")
    assert outcome["actual_cost_usd"] == .003


@pytest.mark.parametrize("value", ["600", "Thu, 01 Jan 1970 00:10:00 GMT"])
def test_retry_after_above_cap_is_not_shortened(value):
    assert wait({"retry-after": value}, 1, DEFAULTS, now=0) == (0, "retry-after-exceeds-cap")


def test_rounding_cannot_admit_an_over_budget_retry(context, monkeypatch):
    from ai_transcribe import catalog

    request, policy, store = context
    candidates = catalog.cloud_candidates()
    monkeypatch.setattr(catalog, "cloud_candidates", lambda: tuple(
        replace(row, usd_per_1000min=5.0) if row.model == "microsoft/mai-transcribe-2" else row
        for row in candidates))
    calls = []

    def transport(payload):
        calls.append(payload)
        return HTTPResponse(503, b'{"error":{}}', headers={"retry-after": "1"})

    # Two one-second attempts cost 10/60000 USD, just above the ceiling.
    result = provide(cloud(request, {"cloud.max_cost_usd": 0.00016666666666666666}),
                     store=store, policy=policy, runner=FakeTools(duration=1), http_transport=transport)
    assert len(calls) == 1
    assert ErrorCode.COST_CEILING_EXCEEDED in {problem.code for problem in result.problems}


@pytest.mark.parametrize("status", [429, 500, 502, 503, 504, 520, 521, 522, 523, 524])
def test_transient_attempt_reservations_stop_retries_at_ceiling(context, mocked_wait, status):
    request, policy, store = context
    calls = []
    def transport(payload):
        calls.append(payload)
        return HTTPResponse(status, b'{"error":{}}', headers={"retry-after": "1"})
    request = cloud(request, values={"cloud.max_cost_usd": .004})
    result = provide(request, store=store, policy=policy, runner=FakeTools(duration=60), http_transport=transport)
    assert result.status.processing is Processing.UNAVAILABLE
    assert len(calls) == 2 and mocked_wait == [1]
    directory = Path(request["output.bundle_dir"])
    outcome = next(r.data for r in records(directory) if r.kind == "provider-outcome")
    assert outcome["actual_cost_usd"] is None
    assert outcome["reserved_unconfirmed_cost_usd"] == pytest.approx(2 * (5/3)/1000)
    assert outcome["estimated_cost_usd"] <= .004
    latest = max((r.data for r in records(directory) if r.kind == "cloud-request"), key=lambda r: r["attempt_number"])
    assert latest["wait_reason"] == "cost-ceiling-exceeded" and not latest["retry_scheduled"]
    assert latest["billing"] == ("unverified" if status >= 520 else "documented-unbilled")
    assert verify_bundle(directory) == ()


@pytest.mark.parametrize("value", [-1, float('inf'), float('nan'), True, 3601, 10**1000])
def test_invalid_job_wait_limit(value):
    with pytest.raises(ProviderFailure):
        resolve(call={"cloud.retry_job_max_wait_seconds": value})


@pytest.mark.landing_cases("502-<html>Proxy failure</html>", '502-{"error":"unavailable"}')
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
    directory = Path(request["output.bundle_dir"])
    record = next(r.data for r in records(directory) if r.kind == "cloud-request")
    assert record["billing"] == "unverified" and not record["retry_scheduled"]
    assert record["wait_reason"] == "billing-unverified" and record["http_status"] == status
    outcome = next(r.data for r in records(directory) if r.kind == "provider-outcome")
    assert outcome["actual_cost_usd"] is None
    assert outcome["reserved_unconfirmed_cost_usd"] == pytest.approx(record["estimated_cost_usd"])
    assert verify_bundle(directory) == ()


def test_job_wait_limit_is_shared_across_chunks(context, mocked_wait):
    request, policy, store = context
    calls = []
    def transport(payload):
        calls.append(payload)
        return HTTPResponse(429, b'{"error":{}}', headers={"retry-after": "1"}) if len(calls) % 2 else HTTPResponse(
            200, b'{"text":"Example", "usage":{"cost":0.001}}')
    request = cloud(request, {"cloud.retry_job_max_wait_seconds": 1, "cloud.pacing_max_interval_seconds": 0})
    result = provide(request, store=store, policy=policy, runner=FakeTools(duration=121), http_transport=transport)
    assert result.status.processing is Processing.FAILED and result.counts["utterances"] == 1
    assert len(calls) == 3 and mocked_wait == [1]
    directory = Path(request["output.bundle_dir"])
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
    result = provide(request.with_values({"routing.prefer": "cloud", "routing.fallback": False, "cloud.retry_job_max_wait_seconds": 1}),
                     store=store, policy=policy, runner=FakeTools(duration=1), http_transport=transport)
    assert result.status.processing is Processing.UNAVAILABLE
    assert calls == [models[0], models[0], models[1]] and mocked_wait == [1]
    assert all(r.data["requests"][-1]["wait_reason"] == "job-wait-limit"
               for r in records(Path(request["output.bundle_dir"])) if r.kind == "inference")


@pytest.mark.landing_cases("options0-3-attempt-limit", "options2-1-total-wait-limit", "options3-1-job-wait-limit")
@pytest.mark.parametrize("options,expected,reason", [({}, 3, "attempt-limit"),
    ({"cloud.retry_max_attempts": 1}, 1, "attempt-limit"), ({"cloud.retry_max_wait_seconds": 0}, 1, "total-wait-limit"),
    ({"cloud.retry_job_max_wait_seconds": 0}, 1, "job-wait-limit")])
def test_edge_retries_obey_attempt_and_wait_bounds(context, mocked_wait, options, expected, reason):
    request, policy, store = context
    result = provide(cloud(request, options), store=store, policy=policy, runner=FakeTools(duration=1),
        http_transport=lambda _: HTTPResponse(520, b"<html>Edge failure</html>", headers={"retry-after": "1"}))
    assert result.status.processing is Processing.UNAVAILABLE
    attempts = sorted((r.data for r in records(Path(request["output.bundle_dir"])) if r.kind == "cloud-request"),
                      key=lambda r: r["attempt_number"])
    assert len(attempts) == expected and attempts[-1]["wait_reason"] == reason
    assert sum(mocked_wait) == expected - 1


@pytest.mark.landing_cases("response0", "response1", "response2")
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
    assert verify_bundle(Path(request["output.bundle_dir"])) == ()


def test_direct_openai_edge_status_remains_unverified_without_retry(context, mocked_wait):
    request, policy, store = context
    calls = []
    def transport(payload):
        calls.append(payload)
        return HTTPResponse(520, b"<html>Edge failure</html>")
    provide(request.with_values({"routing.model": "openai:gpt-transcribe"}), store=store, policy=policy,
            runner=FakeTools(duration=1), http_transport=transport)
    assert len(calls) == 1 and not mocked_wait


def test_retry_after_above_cap_advances_to_next_cloud_without_sleep(context, monkeypatch, mocked_wait):
    request, policy, store = context
    models = two_clouds(monkeypatch)
    calls = []
    def transport(payload):
        model = json.loads(payload.body)["model"]
        calls.append(model)
        return HTTPResponse(429, b'{"error":{}}', headers={"retry-after": "600"}) if model == models[0] else HTTPResponse(
            200, b'{"text":"Example", "usage":{"cost":0.001}}')
    result = provide(request.with_values({"routing.prefer": "cloud", "routing.fallback": False}), store=store, policy=policy,
                     runner=FakeTools(duration=1), http_transport=transport)
    assert result.status.processing is Processing.SUCCEEDED
    assert calls == list(models) and not mocked_wait
    data = next(r.data for r in records(Path(request["output.bundle_dir"]))
                if r.kind == "cloud-request" and r.data["requested_model"] == models[0])
    assert data["wait_reason"] == "retry-after-exceeds-cap" and not data["retry_scheduled"]


def test_retry_billing_keeps_incomplete_payloads_and_recognizes_native_output():
    from ai_transcribe.cloud import HTTPResponse
    from ai_transcribe.cloud_retry import billing

    assert billing(HTTPResponse(429, b"", interrupted=True), {"error": {}}, "openrouter") == "indeterminate"
    assert billing(HTTPResponse(429, b""), {"error": {}}, "openrouter") == "documented-unbilled"
    assert billing(HTTPResponse(429, b""), {"error": {}}, "openai") == "unverified"
    assert billing(HTTPResponse(400, b""), {"error": {}}, "openrouter") == "unverified"
    for field in ("text", "segments", "words", "choices"):
        assert billing(HTTPResponse(429, b""), {field: ["example"]}, "openrouter") == "output-present"


def test_retry_reset_headers_require_complete_values_and_distinguish_epoch_seconds():
    from ai_transcribe.cloud_pacing import _seconds

    now = 999_999_990
    assert _seconds("999999999", now) == 999_999_999
    assert _seconds("1000000000", now) == 10
    assert _seconds("1m5s250ms", now) == 65.25
    assert _seconds("1s extra", now) is None
    assert _seconds("", now) is None
    assert _seconds("Sun, 09 Sep 2001 01:46:40 GMT", now) == 10


def test_route_pace_keeps_the_exact_acceptance_and_interval_basis():
    from ai_transcribe.cloud_pacing import RoutePace
    from ai_transcribe.cloud_retry import default_options

    options = {**default_options(), "pacing_max_interval_seconds": 2}
    reset = {"x-ratelimit-reset-requests": "4", "x-ratelimit-remaining-requests": "2"}
    disabled = RoutePace(last_dispatch=7)
    assert disabled.observe(200, reset, {**options, "pacing_max_interval_seconds": 0},
                            monotonic=8, wall=0) is None
    assert disabled.last_accepted_dispatch is None and disabled.interval == 0
    for status, accepted in ((199, None), (200, 7), (299, 7), (300, None)):
        pace = RoutePace(last_dispatch=7)
        assert pace.observe(status, {}, options, monotonic=8, wall=0) is None
        assert pace.last_accepted_dispatch == accepted

    pace = RoutePace()
    assert pace.observe(200, {**reset, "x-ratelimit-remaining-requests": "-0.5"}, options,
                        monotonic=8, wall=0) is None
    assert pace.interval == 0
    pace = RoutePace()
    response = {"retry-after": "2", **reset}
    assert pace.observe(429, response, options, monotonic=8, wall=0, retained=False) == 1
    assert pace.interval_basis == {"reason": "retry-after", "retry_after_seconds": 2}
    assert pace.headers == {} and pace.cooldown_until == 10

    for elapsed, cap, expected in ((0, 1, 1), (0.5, 2, 1.5), (2, 2, 2)):
        pace = RoutePace(last_accepted_dispatch=8)
        assert pace.observe(429, {"retry-after": "1"}, {**options, "pacing_max_interval_seconds": cap},
                            monotonic=8 + elapsed, wall=0) == 1
        assert pace.interval == expected
        assert pace.interval_basis == {"reason": "retry-after-from-accepted-dispatch", "retry_after_seconds": 1,
                                      "accepted_to_response_seconds": elapsed}


    pace = RoutePace()
    headers = {"retry-after": "1000000100"}
    assert pace.observe(429, headers, options, monotonic=8, wall=1_000_000_000) == 1
    assert pace.interval == 2 and pace.cooldown_until == 108


def test_retry_wait_uses_finite_header_delays_and_literal_job_limits():
    from ai_transcribe.cloud_retry import wait

    options = {**DEFAULTS, "retry_base_seconds": 2, "retry_wait_cap_seconds": 3}
    assert wait({}, 1, options, now=0, jitter=.5) == (1, "exponential-jitter")
    assert wait({"retry-after": "9" * 400}, 1, options, now=0, jitter=.5) == (1, "exponential-jitter")
    assert wait({"retry-after": "3"}, 1, options, now=0) == (3, "retry-after")
    assert wait({"retry-after": "4"}, 1, options, now=0) == (0, "retry-after-exceeds-cap")
