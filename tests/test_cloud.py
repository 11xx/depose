import json
from dataclasses import replace
from pathlib import Path
import httpx
import pytest
from ai_transcribe.evidence import read_bytes
from ai_transcribe.cloud import HTTPResponse
from ai_transcribe.domain import ErrorCode, Processing, Sha256, json_bytes
from ai_transcribe.evidence import verify_bundle
from ai_transcribe.jobs import AttemptState, DispatchGrant
from ai_transcribe.provider import provide, run
from support.media_stages import FakeTools
from support.provider_surface import records, summary
from support.cloud import TransportTools
from support.cloud import cloud_request


def test_openai_exact_payload_grant_response_and_summary(context):
    request, policy, store = context
    request = cloud_request(request)
    body = b'{ "text": "Example", "model": "reported-example", "usage": {"cost":0.001, "seconds":1} }\n'
    calls = []

    class Authority:
        def authorize(self, attempt):
            saved = store.job_status(attempt.job_id).attempts[-1]
            assert saved == attempt and saved.grant is None
            calls.append(("grant", attempt.id))
            return DispatchGrant(attempt.id, "example", "example-grant")

    def transport(payload):
        child = store.job_status(job_id).attempts[-1]
        assert child.grant is not None and child.parent_id is not None
        assert "payload_base64" not in child.request
        assert child.request["payload_bytes"] == len(payload.body)
        from ai_transcribe.request_payload import assemble
        saved = json.loads(read_bytes(Path(request.bundle_dir) / child.request["payload_artifact"]["path"]))
        audio = payload.body.split(b'filename="audio.m4a"', 1)[1].split(b"\r\n\r\n", 1)[1].rsplit(b"\r\n--", 1)[0]
        assert assemble(saved, audio) == payload.body
        assert child.request["payload_sha256"] == str(Sha256.of(payload.body))
        assert child.request_sha256 == Sha256.of(json_bytes(child.request))
        assert b'Authorization' not in payload.body and "Authorization" not in child.request["headers"]
        assert b'name="model"\r\n\r\ngpt-transcribe' in payload.body
        calls.append(("http", child.id))
        return HTTPResponse(200, body)

    submitted = provide(request, wait=False, store=store)
    job_id = submitted.job_id
    result = run(job_id, store=store, policy=policy, runner=FakeTools(duration=1),
                 authority=Authority(), http_transport=transport)
    assert result.status.processing is Processing.SUCCEEDED, result.to_dict()
    assert [c[0] for c in calls] == ["grant", "grant", "http"]
    assert calls[1][1] == calls[2][1]
    directory = Path(request.bundle_dir)
    native = next(r for r in records(directory) if r.kind == "cloud-request")
    assert read_bytes(directory / native.data["response"]["path"]) == body
    assert native.data["requested_model"] == "gpt-transcribe"
    assert native.data["reported_model"] == "reported-example"
    assert native.data["provider_reported_cost_usd"] == .001
    data = summary(directory)
    assert data["inference"]["actual_cost_usd"] == .001
    assert data["inference"]["route_kind"] == "cloud" and data["inference"]["fallback_reason"] is None
    assert data["projection"]["timing_origins"] == ["chunk-only"]
    assert verify_bundle(directory) == ()
    assert run(job_id, store=store, http_transport=lambda r: pytest.fail("replayed")) == result


def test_timeout_retains_indeterminate_attempt_and_never_resends(context):
    request, policy, store = context
    calls = []
    def timeout(payload):
        calls.append(payload)
        raise httpx.ReadTimeout("Example timeout")
    result = provide(cloud_request(request), store=store, policy=policy, runner=FakeTools(duration=121), http_transport=timeout)
    assert result.status.processing is Processing.FAILED
    snapshot = store.job_status(result.job_id)
    assert len(snapshot.attempts) == 2 and snapshot.attempts[-1].state is AttemptState.INDETERMINATE
    assert ErrorCode.DISPATCH_INDETERMINATE in {p.code for p in result.problems}
    run(result.job_id, store=store, http_transport=timeout)
    assert len(calls) == 1
    assert verify_bundle(Path(request.bundle_dir)) == ()


def test_remote_authority_denial_sends_nothing(context):
    from ai_transcribe.domain import Problem, ProviderFailure
    request, policy, store = context
    class Authority:
        def authorize(self, attempt):
            if attempt.parent_id:
                raise ProviderFailure(Problem.make(ErrorCode.AUTHORITY_MISSING, "Example denied", arguments={"authority":"dispatch"}))
            return DispatchGrant(attempt.id, "example", "example-grant")
    result = provide(cloud_request(request), store=store, policy=policy, runner=FakeTools(duration=1),
                     authority=Authority(), http_transport=lambda r: pytest.fail("unauthorized"))
    assert result.status.processing is Processing.UNAVAILABLE
    assert store.job_status(result.job_id).attempts[-1].state is AttemptState.DENIED


@pytest.mark.parametrize("change,code", [("stale", ErrorCode.COST_UNVERIFIABLE),
                                       ("missing", ErrorCode.COST_UNVERIFIABLE),
                                       ("ceiling", ErrorCode.COST_CEILING_EXCEEDED)])
def test_price_is_rechecked_before_each_request(context, monkeypatch, change, code):
    from ai_transcribe import catalog
    request, policy, store = context
    original = catalog.cloud_candidates
    calls = []
    def transport(payload):
        calls.append(payload)
        if change == "stale":
            monkeypatch.setattr(catalog, "cloud_candidates", lambda: tuple(
                replace(c, price_observed_on="2020-01-01") if c.backend == "openai" and c.model == "gpt-transcribe" else c
                for c in original()))
        else:
            rate = None if change == "missing" else 1000
            monkeypatch.setattr(catalog, "cloud_candidates", lambda: tuple(
                replace(c, usd_per_1000min=rate) if c.backend == "openai" and c.model == "gpt-transcribe" else c
                for c in original()))
        return HTTPResponse(200, b'{"text":"Example"}')
    result = provide(cloud_request(request), store=store, policy=policy, runner=FakeTools(duration=121), http_transport=transport)
    assert len(calls) == 1
    assert code in {p.code for p in result.problems}
    assert result.status.processing is Processing.UNAVAILABLE
    assert result.status.result_kind.value == "partial"
    assert verify_bundle(Path(request.bundle_dir)) == ()


def test_404_after_success_does_not_restart_another_route(context):
    request, policy, store = context
    calls = []
    def transport(payload):
        calls.append(json.loads(payload.body)["model"])
        return HTTPResponse(200 if len(calls) == 1 else 404, b'{"text":"Example"}')
    result = provide(request, store=store, policy=policy, runner=TransportTools(duration=121), http_transport=transport)
    assert result.status.processing is Processing.FAILED
    assert calls == ["microsoft/mai-transcribe-2"] * 2
    assert len(result.data["fallbacks"]) == 1
    assert result.counts["utterances"] == 1


def test_cumulative_ceiling_cannot_be_reset_by_fallback(context):
    request, policy, store = context
    calls = []
    def transport(payload):
        calls.append(payload)
        return HTTPResponse(404, b'{"error":{"message":"unavailable"}}')
    result = provide(replace(request, max_cost_usd=.003), store=store, policy=policy,
                     runner=TransportTools(duration=60), http_transport=transport)
    assert len(calls) == 1
    assert ErrorCode.COST_CEILING_EXCEEDED in {p.code for p in result.problems}
    problem = next(p for p in result.problems if p.code is ErrorCode.COST_CEILING_EXCEEDED)
    assert "--max-cost" in problem.message and problem.recovery[0].arguments["committed_usd"] == pytest.approx(.1 / 60)


@pytest.mark.parametrize("as_of,ceiling,code", [("2026-10-05", 0, ErrorCode.COST_CEILING_EXCEEDED),
                                              ("2027-02-01", .2, ErrorCode.COST_UNVERIFIABLE)])
def test_cost_policy_refuses_without_any_http_request(context, as_of, ceiling, code):
    request, policy, store = context
    result = provide(replace(request, max_cost_usd=ceiling), store=store, policy=replace(policy, as_of=as_of),
                     runner=TransportTools(duration=60), http_transport=lambda r: pytest.fail("cost refusal dispatched"))
    assert result.status.processing is Processing.UNAVAILABLE
    assert code in {p.code for p in result.problems}
    assert len(store.job_status(result.job_id).attempts) == 1


def test_reported_cost_and_padding_guard_later_requests(context):
    request, policy, store = context
    calls = []
    def transport(payload):
        calls.append(payload)
        return HTTPResponse(200, b'{"text":"Example", "usage":{"cost":0.2}}')
    result = provide(request, store=store, policy=policy, runner=TransportTools(duration=121), http_transport=transport)
    assert len(calls) == 1
    assert ErrorCode.COST_CEILING_EXCEEDED in {p.code for p in result.problems}
    assert summary(Path(request.bundle_dir))["inference"]["actual_cost_usd"] == .2


def test_interruption_keeps_partial_cloud_output_and_indeterminate_dispatch(context):
    request, policy, store = context
    calls = []
    def transport(payload):
        calls.append(payload)
        if len(calls) == 2:
            raise KeyboardInterrupt
        return HTTPResponse(200, b'{"text":"Example"}')
    result = provide(request, store=store, policy=policy, runner=TransportTools(duration=121), http_transport=transport)
    assert result.status.processing is Processing.CANCELLED
    assert result.counts["utterances"] == 1
    assert store.job_status(result.job_id).attempts[-1].state is AttemptState.INDETERMINATE
    run(result.job_id, store=store, http_transport=transport)
    assert len(calls) == 2
    assert verify_bundle(Path(request.bundle_dir)) == ()


def test_fallback_crosses_backends_using_the_same_shared_plan(context):
    request, policy, store = context
    calls = []
    def transport(payload):
        model = json.loads(payload.body)["model"] if payload.backend == "openrouter" else "gpt-transcribe"
        calls.append((payload.backend, model))
        return HTTPResponse(404, b'{"error":"unavailable", "usage":{"cost":0}}') if len(calls) < 3 else HTTPResponse(
            200, b'{"text":"Example", "usage":{"cost":0.001}}')
    result = provide(request, store=store, policy=policy, runner=TransportTools(duration=60), http_transport=transport)
    assert result.status.processing is Processing.SUCCEEDED, result.to_dict()
    assert calls == [("openrouter", "microsoft/mai-transcribe-2"),
                     ("openrouter", "example/steady"), ("openai", "gpt-transcribe")]
    directory = Path(request.bundle_dir)
    plans = [r for r in records(directory) if r.kind == "transport-plan"]
    assert len({r.options["source_plan_id"] for r in plans}) == 1
    assert summary(directory)["inference"]["actual_cost_usd"] is None
    outcome = next(r.data for r in records(directory) if r.kind == "provider-outcome")
    assert outcome["confirmed_cost_usd"] == .001
    assert outcome["no_generation_created_unconfirmed_count"] == 2
    assert not result.problems and verify_bundle(directory) == ()


def test_cloud_does_not_dispatch_a_final_sliver(context):
    request, policy, store = context
    request = replace(request, engine="openrouter", model="example/cheapest", max_cost_usd=.01)
    intervals = []
    def transport(payload):
        attempt = store.job_status(job_id).attempts[-1]
        interval = attempt.request["chunk"]
        assert interval["core_end"] - interval["core_start"] >= 2
        intervals.append((interval["core_start"], interval["core_end"]))
        return HTTPResponse(200, b'{"text":"Example"}')
    submitted = provide(request, wait=False, store=store)
    job_id = submitted.job_id
    result = run(job_id, store=store, policy=policy, runner=TransportTools(duration=120.0135), http_transport=transport)
    assert result.status.processing is Processing.SUCCEEDED, result.to_dict()
    assert intervals == [(0, 60), (60, 120.0135)]
    assert result.counts["coverage"] == 0
    assert len(store.job_status(job_id).attempts) == 3
    directory = Path(request.bundle_dir)
    segmentation = next(r for r in records(directory) if r.kind == "segmentation")
    assert [(r["start"], r["end"]) for r in segmentation.data["speech_map"]["regions"]] == intervals
    assert summary(directory)["coverage"]["missing"] == []
    assert verify_bundle(directory) == ()


@pytest.mark.parametrize("ceiling,expected", [(.2, Processing.SUCCEEDED), (0, Processing.UNAVAILABLE)])
def test_oom_load_failure_is_a_cost_guarded_cloud_fallback(context, tmp_path, ceiling, expected):
    from support.provider_list import install_assets
    from support.provider_surface import load_failure_worker
    request, policy, store = context
    install_assets(policy, tmp_path, profile="cuda")
    calls = []
    def transport(payload):
        calls.append(payload)
        return HTTPResponse(200, b'{"text":"Example"}')
    result = provide(replace(request, max_cost_usd=ceiling), store=store, policy=policy,
                     runner=TransportTools(duration=60), worker=load_failure_worker("CUDA failed with error out of memory"),
                     http_transport=transport)
    assert result.status.processing is expected, result.to_dict()
    assert len(calls) == (1 if ceiling else 0)
    if ceiling:
        reason = result.data["fallbacks"][0]["reason"]
        assert reason["code"] == "local-resources-unavailable" and reason["message"] == "CUDA failed with error out of memory"
        assert summary(Path(request.bundle_dir))["inference"]["fallback_reason"] == "local-resources-unavailable"
    else:
        assert {ErrorCode.LOCAL_RESOURCES_UNAVAILABLE, ErrorCode.COST_CEILING_EXCEEDED} <= {p.code for p in result.problems}
    assert verify_bundle(Path(request.bundle_dir)) == ()
