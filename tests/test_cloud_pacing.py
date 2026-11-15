from dataclasses import replace
from datetime import datetime
from pathlib import Path

import pytest

from ai_transcribe.cloud import HTTPResponse
from ai_transcribe.cloud_pacing import RoutePace
from ai_transcribe.cloud_retry import DEFAULTS, attempt_limit
from ai_transcribe.domain import Processing
from ai_transcribe.evidence import verify_bundle
from ai_transcribe.provider import provide
from support.cloud_retry import cloud
from support.media_stages import FakeTools
from support.provider_surface import records

pytestmark = pytest.mark.usefixtures("mocked_wait")


def test_route_pacing_learns_spacing_and_preserves_long_cooldown():
    pace = RoutePace(last_dispatch=0)
    pace.observe(429, {"retry-after": "4"}, DEFAULTS, monotonic=1, wall=0)
    assert pace.interval == 4 and pace.delay(2, 10) == 3
    pace.last_dispatch = pace.last_accepted_dispatch = 5
    assert pace.delay(6, 10) == 3
    pace.observe(429, {"retry-after": "600"}, DEFAULTS, monotonic=6, wall=0)
    assert pace.interval == 10 and pace.delay(7, 10) == 599
    assert pace.delay(7, 0) == 0


@pytest.mark.parametrize("suffix", ["", "-requests"])
def test_request_limit_headers_and_exhausted_capacity(suffix):
    pace = RoutePace(last_dispatch=0)
    headers = {"x-ratelimit-reset" + suffix: "8s", "x-ratelimit-limit" + suffix: "4"}
    pace.observe(200, headers, DEFAULTS, monotonic=1, wall=0)
    assert pace.interval == 2 and pace.headers == headers
    headers["x-ratelimit-remaining" + suffix] = "0"
    headers["x-ratelimit-reset" + suffix] = "1000000008"
    pace.observe(200, headers, DEFAULTS, monotonic=1, wall=1000000000)
    assert pace.interval == 8 and pace.delay(2, 10) == 7


@pytest.mark.parametrize("reset,expected_eligible", [(None, True), ("1s", True), ("4s", False), ("30s", False)])
def test_rate_limit_eligibility_follows_the_retained_interval_basis(reset, expected_eligible):
    pace = RoutePace(last_dispatch=0)
    pace.observe(429, {"retry-after": "4"}, DEFAULTS, monotonic=1, wall=0)
    pace.rate_limit_eligible = True
    headers = {} if reset is None else {"x-ratelimit-reset-requests": reset, "x-ratelimit-remaining-requests": "0"}
    pace.observe(200, headers, DEFAULTS, monotonic=5, wall=0)
    assert pace.rate_limit_eligible is expected_eligible
    assert pace.interval_basis["reason"] == ("retry-after" if expected_eligible else "request-reset-capacity")
    assert pace.headers == ({"retry-after": "4"} if expected_eligible else headers)


@pytest.mark.parametrize("headers", [{}, {"retry-after": "bad"}, {"x-ratelimit-reset": "bad", "x-ratelimit-limit": "1"},
    {"x-ratelimit-reset-tokens": "8s", "x-ratelimit-limit-tokens": "1"},
    {"x-ratelimit-reset": "8s", "x-ratelimit-limit": "nan"}])
def test_unknown_or_invalid_headers_do_not_learn(headers):
    pace = RoutePace()
    pace.observe(200, headers, DEFAULTS, monotonic=0, wall=0)
    assert pace.interval == 0


def test_rate_limit_attempts_require_short_positive_header():
    assert attempt_limit(429, {"retry-after": "2"}, DEFAULTS) == 8
    for status, header in [(500, "2"), (429, "0"), (429, "bad"), (429, "11")]:
        assert attempt_limit(status, {"retry-after": header}, DEFAULTS) == 3
    assert attempt_limit(429, {"retry-after": "2"}, {**DEFAULTS, "retry_max_attempts": 1}) == 1


def test_pacing_between_chunks_has_timestamps_and_retained_headers(context, mocked_wait):
    request, policy, store = context
    calls = []
    def transport(payload):
        calls.append(payload)
        return HTTPResponse(429, b'{"error":{}}', headers={"Retry-After": "2"}) if len(calls) == 1 else HTTPResponse(
            200, b'{"text":"Example","usage":{"cost":0.001}}', headers={"X-Generation-ID": "example-generation"})
    request = cloud(request)
    result = provide(request, store=store, policy=policy, runner=FakeTools(duration=180), http_transport=transport)
    assert result.status.processing is Processing.SUCCEEDED
    assert mocked_wait == [2, 2, 2]
    directory = Path(request.bundle_dir)
    requests = sorted((r.data for r in records(directory) if r.kind == "cloud-request"),
                      key=lambda r: r["dispatch_job_offset_seconds"])
    assert [r["dispatch_job_offset_seconds"] for r in requests] == [0, 2, 4, 6]
    assert all(datetime.fromisoformat(r["dispatched_at_utc"]).utcoffset().total_seconds() == 0 for r in requests)
    assert requests[-1]["response_headers"] == {"x-generation-id": "example-generation"}
    assert requests[-1]["pacing"]["learned_headers"] == {"retry-after": "2"}
    from ai_transcribe.everyday import _route_report
    report = _route_report(records(directory))
    assert report["wait_seconds"] == 6
    assert [w["reason"] for w in report["waits"]] == ["retry-after", "route-pacing", "route-pacing"]
    assert verify_bundle(directory) == ()


def test_pacing_survives_between_jobs_in_one_process(context, mocked_wait):
    request, policy, store = context
    calls = []
    def transport(payload):
        calls.append(payload)
        return HTTPResponse(429, b'{"error":{}}', headers={"retry-after": "2"}) if len(calls) == 1 else HTTPResponse(200, b'{"text":"Example"}')
    first = provide(cloud(request), store=store, policy=policy, runner=FakeTools(duration=1), http_transport=transport)
    second = provide(cloud(replace(request, bundle_dir=str(Path(request.bundle_dir).with_name("other")), region_seconds=30)),
        store=store, policy=policy, runner=FakeTools(duration=1), http_transport=transport)
    assert first.job_id != second.job_id and second.status.processing is Processing.SUCCEEDED
    assert mocked_wait == [2, 2]


def test_pacing_refuses_dispatch_when_its_own_allowance_is_exhausted(context, mocked_wait):
    request, policy, store = context
    calls = []
    def transport(payload):
        calls.append(payload)
        return HTTPResponse(429, b'{"error":{}}', headers={"retry-after": "1"}) if len(calls) == 1 else HTTPResponse(200, b'{"text":"Example"}')
    request = cloud(request, cloud_retry={"retry_job_max_wait_seconds": 1, "pacing_wait_seconds_per_chunk": 0})
    result = provide(request, store=store, policy=policy, runner=FakeTools(duration=121), http_transport=transport)
    assert result.status.processing is Processing.FAILED and len(calls) == 2
    blocked = next(r.data for r in records(Path(request.bundle_dir)) if r.kind == "cloud-request" and r.data.get("pacing_refusal"))
    assert blocked["pacing_refusal"] == "pacing-total-wait-limit" and blocked["dispatched_at_utc"] is None


def test_larger_rate_limit_budget_recovers_fourth_attempt(context, mocked_wait):
    request, policy, store = context
    calls = []
    def transport(payload):
        calls.append(payload)
        return HTTPResponse(429, b'{"error":{}}', headers={"retry-after": "1"}) if len(calls) < 4 else HTTPResponse(200, b'{"text":"Example"}')
    result = provide(cloud(request), store=store, policy=policy, runner=FakeTools(duration=1), http_transport=transport)
    assert result.status.processing is Processing.SUCCEEDED and len(calls) == 4
    assert mocked_wait == [1, 1, 1]


def test_retry_after_learns_full_spacing_from_latest_accepted_dispatch():
    pace = RoutePace(last_dispatch=0)
    pace.observe(200, {}, DEFAULTS, monotonic=1, wall=0)
    pace.last_dispatch = 1
    pace.observe(429, {"retry-after": "3"}, DEFAULTS, monotonic=1.5, wall=0)
    assert pace.interval == 4.5
    assert pace.interval_basis == {"reason": "retry-after-from-accepted-dispatch", "retry_after_seconds": 3,
                                   "accepted_to_response_seconds": 1.5}
    assert pace.delay(2, 10) == 2.5
    pace.observe(429, {"retry-after": "4"}, DEFAULTS, monotonic=9, wall=0)
    assert pace.interval == 10


def test_stale_accepted_dispatch_does_not_inflate_spacing():
    pace = RoutePace(last_dispatch=0)
    pace.observe(200, {}, DEFAULTS, monotonic=1, wall=0)
    pace.last_dispatch = 100
    pace.observe(429, {"retry-after": "2"}, DEFAULTS, monotonic=101, wall=0)
    assert pace.interval == 2 and pace.interval_basis["reason"] == "retry-after"


def test_zero_retry_after_does_not_infer_spacing_from_accepted_age():
    pace = RoutePace(last_dispatch=0)
    pace.observe(200, {}, DEFAULTS, monotonic=1, wall=0)
    pace.last_dispatch = 2
    pace.observe(429, {"retry-after": "0"}, DEFAULTS, monotonic=2, wall=0)
    assert pace.interval == 0


def test_long_retry_after_keeps_bounded_spacing_and_full_cooldown():
    pace = RoutePace(last_dispatch=0)
    pace.observe(429, {"retry-after": "3601"}, DEFAULTS, monotonic=1, wall=0)
    assert pace.interval == 10 and pace.delay(2, 10) == 3600
    assert pace.headers == {"retry-after": "3601"}


@pytest.mark.parametrize("server_interval", [2, 3, 4])
def test_sixty_chunks_complete_with_separate_scaling_pacing_allowance(context, monkeypatch, server_interval):
    import math
    request, policy, store = context
    clock, available, statuses, waits = [0.0], [0.0], [], []
    monkeypatch.setattr("ai_transcribe.cloud.time.monotonic", lambda: clock[0])
    def sleep(seconds):
        waits.append(seconds)
        clock[0] += seconds
    monkeypatch.setattr("ai_transcribe.cloud.time.sleep", sleep)
    def transport(payload):
        dispatched = clock[0]
        status = 200 if dispatched + 1e-8 >= available[0] else 429
        headers = {} if status == 200 else {"retry-after": str(math.ceil(available[0] - dispatched))}
        if status == 200:
            available[0] = dispatched + server_interval
        statuses.append(status)
        clock[0] += 1.5
        return HTTPResponse(status, b'{"text":"Example","cost":0.0001}' if status == 200 else b'{"error":{}}', headers=headers)
    request = cloud(replace(request, region_seconds=2))
    result = provide(request, store=store, policy=policy, runner=FakeTools(duration=120), http_transport=transport)
    assert result.status.processing is Processing.SUCCEEDED, result.to_dict()
    assert statuses.count(200) == 60 and statuses.count(429) == 1
    retained = records(Path(request.bundle_dir))
    outcome = next(r.data for r in retained if r.kind == "provider-outcome")
    assert outcome["pacing_chunks"] == 60 and outcome["pacing_allowance_seconds"] == 600
    assert 60 < outcome["pacing_wait_seconds"] <= 600
    assert outcome["retry_wait_seconds"] <= DEFAULTS["retry_job_max_wait_seconds"]
    assert sum(waits) == pytest.approx(outcome["pacing_wait_seconds"] + outcome["retry_wait_seconds"])
    assert not any(r.data.get("pacing_refusal") for r in retained if r.kind == "cloud-request")
    assert verify_bundle(Path(request.bundle_dir)) == ()


@pytest.mark.parametrize("failure", ["credentials", "connect", "connect-timeout"])
def test_known_undispatched_failures_leave_timestamps_and_pacing_clock_untouched(context, monkeypatch, failure):
    import httpx
    from ai_transcribe import cloud as adapter
    from ai_transcribe.cloud import TransportUnavailable
    request, policy, store = context
    clock = [10.0]
    monkeypatch.setattr("ai_transcribe.cloud.time.monotonic", lambda: clock[0])
    pace = adapter.PACER.route("openrouter:microsoft/mai-transcribe-2")
    pace.last_dispatch = 1
    pace.last_accepted_dispatch = 1
    def transport(_):
        clock[0] += 1
        if failure == "credentials":
            raise TransportUnavailable
        raise (httpx.ConnectError if failure == "connect" else httpx.ConnectTimeout)("Example setup failure")
    request = cloud(request, cloud_retry={"retry_max_attempts": 1})
    result = provide(request, store=store, policy=policy, runner=FakeTools(duration=1), http_transport=transport)
    assert result.status.processing is Processing.UNAVAILABLE
    request_data = next(r.data for r in records(Path(request.bundle_dir)) if r.kind == "cloud-request")
    assert request_data["dispatched_at_utc"] is None and request_data["dispatch_job_offset_seconds"] is None
    assert pace.last_dispatch == pace.last_accepted_dispatch == 1
    outcome = next(r.data for r in records(Path(request.bundle_dir)) if r.kind == "provider-outcome")
    assert outcome["estimated_cost_usd"] == outcome["reserved_unconfirmed_cost_usd"] == 0


REPEATED = {"x-ratelimit-reset": "1000000008", "x-ratelimit-remaining": "1", "retry-after": "0"}
LIMITED = {"retry-after": "2"}
# Each series is the answer to the nth request as (status, headers), then clean successes; the second member
# names the answers that are once kept and once withheld.
SERIES = {
    "a rate limit repeats the headers the pace was learned from": ({1: (200, REPEATED), 2: (429, REPEATED)}, {2}),
    "a rate limit replaces the pace and is then repeated": ({2: (429, LIMITED), 3: (429, LIMITED)}, {2}),
    "a rate limit arrives before any other response": ({1: (429, LIMITED), 3: (429, LIMITED)}, {1}),
    "a later rate limit repeats the headers of a withheld one": ({1: (429, REPEATED), 2: (429, REPEATED)}, {1}),
    "two rate limits with the same headers": ({1: (429, REPEATED), 2: (429, REPEATED)}, {1, 2}),
    "a success between two rate limits with the same headers": ({1: (429, REPEATED), 3: (429, REPEATED)}, {1, 3}),
    "every rate limit of a series": ({1: (200, REPEATED), 2: (429, REPEATED), 4: (429, LIMITED), 5: (429, LIMITED)},
                                     {2, 4, 5}),
}


@pytest.mark.parametrize("name", SERIES)
def test_a_series_of_responses_paces_the_same_kept_or_withheld(context, monkeypatch, name):
    # Claim: withholding a response changes no pacing decision. Rejects a job whose requests, waits, routes or
    # transcript differ because a response in the series carried the key in a header the tool does not keep.
    import json
    import re
    import httpx
    from ai_transcribe import cloud as adapter
    from ai_transcribe._archive import read_bytes
    from ai_transcribe.cloud_pacing import RoutePacer
    from test_cloud_retry import two_clouds
    request, policy, store = context
    two_clouds(monkeypatch)
    answers, withholdable = SERIES[name]
    placeholder = "sk-example-PACING-0123456789abcdefghij"
    monkeypatch.setattr(adapter.keys, "resolve", lambda backend: type("Key", (), {"value": placeholder})())

    observed = RoutePace.observe

    def job(held):
        clock, waits, calls, rested = [0.0], [], [], []
        monkeypatch.setattr(adapter, "PACER", RoutePacer())

        def observe(pace, status, *arguments, **options):  # whether the pace rests on each response, as it is told
            learned = observed(pace, status, *arguments, **options)
            rested.append((status, learned is not None and learned == pace.learned))
            return learned
        monkeypatch.setattr(RoutePace, "observe", observe)
        monkeypatch.setattr(adapter.time, "monotonic", lambda: clock[0])
        monkeypatch.setattr(adapter.time, "time", lambda: 1000000000.0 + clock[0])

        def sleep(delay):
            waits.append(delay)
            clock[0] += delay
        monkeypatch.setattr(adapter.time, "sleep", sleep)

        def provider(payload):
            calls.append(json.loads(payload.content)["model"])
            status, headers = answers.get(len(calls), (200, {}))
            if held and len(calls) in withholdable:
                headers = {**headers, "x-debug-credential": placeholder}
            return httpx.Response(status, headers=headers, stream=httpx.ByteStream(
                b'{"error":{}}' if status == 429 else b'{"text":"Example %d","cost":0.001}' % len(calls)))
        directory = Path(request.bundle_dir).with_name("held" if held else "kept")
        result = provide(replace(request, prefer="cloud", fallback=False, region_seconds=60, bundle_dir=str(directory),
                                 cloud_retry={"pacing_wait_seconds_per_chunk": 3}),
                         store=store, policy=policy, runner=FakeTools(duration=180),
                         http_transport=adapter.HTTPTransport(transport=httpx.MockTransport(provider)))
        found = records(directory)
        requests = sorted((r.data for r in found if r.kind == "cloud-request"),
                          key=lambda r: (r["dispatched_at_utc"] is None, r["dispatch_job_offset_seconds"] or 0, r["attempt_number"]))
        decided = [(r["route"], r["attempt_number"], r.get("http_status"), r.get("billing"), r["retry_scheduled"],
                    r["wait_seconds"], r["wait_reason"], r.get("pacing_refusal"),
                    {k: v for k, v in r["pacing"].items() if k != "learned_headers"}) for r in requests]
        withheld = [r.get("response_withheld") for r in requests]
        state = [(route, {k: v for k, v in vars(pace).items() if k not in ("lock", "headers", "mark")})
                 for route, pace in sorted(adapter.PACER.routes.items())]
        assert placeholder not in repr([vars(pace) for pace in adapter.PACER.routes.values()])
        transcript = [text for path in sorted((directory / "projections").glob("*.jsonl"))
                      for text in re.findall(rb"Example \d+", read_bytes(path))]
        assert len(transcript) >= result.counts["utterances"] > 0
        return (calls, waits, decided, rested, state, result.status.processing, transcript,
                [(f["from_route"], f["to_route"], f["reason"]["code"], f["reason"]["recovery"][0]["arguments"].get("reason"))
                 for f in result.data["fallbacks"]]), withheld

    kept, kept_withheld = job(False)
    held, held_withheld = job(True)
    assert not any(kept_withheld) and any(held_withheld)
    assert held == kept
