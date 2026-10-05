import base64
import json
from dataclasses import replace
from pathlib import Path

import httpx
import pytest

from ai_transcribe.cloud import HTTPResponse, RESPONSE_MAX_BYTES
from ai_transcribe.domain import ErrorCode, Processing, Sha256, json_bytes
from ai_transcribe.evidence import verify_bundle
from ai_transcribe.jobs import AttemptState, DispatchGrant
from ai_transcribe.provider import provide, run
from test_media_stages import FakeTools
from test_provider_surface import context, records, summary


def cloud_request(request, model="gpt-transcribe"):
    return replace(request, engine="openai", model=model)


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
        assert base64.b64decode(child.request["payload_base64"]) == payload.body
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
    assert (directory / native.data["response"]["path"]).read_bytes() == body
    assert native.data["requested_model"] == "gpt-transcribe"
    assert native.data["reported_model"] == "reported-example"
    assert native.data["provider_reported_cost_usd"] == .001
    data = summary(directory)
    assert data["inference"]["actual_cost_usd"] == .001
    assert data["inference"]["route_kind"] == "cloud" and data["inference"]["fallback_reason"] is None
    assert data["projection"]["timing_origins"] == ["chunk-only"]
    assert verify_bundle(directory) == ()
    assert run(job_id, store=store, http_transport=lambda r: pytest.fail("replayed")) == result


@pytest.mark.parametrize("status", [400, 401, 404, 413, 422, 500, 503])
def test_http_error_bodies_are_retained_verbatim(context, status):
    request, policy, store = context
    request = cloud_request(request)
    body = b'  <error>Example upstream failure\x00\xff</error>\n'
    result = provide(request, store=store, policy=policy, runner=FakeTools(duration=1),
                     http_transport=lambda r: HTTPResponse(status, body))
    assert result.status.processing is (Processing.UNAVAILABLE if status == 404 else Processing.FAILED)
    directory = Path(request.bundle_dir)
    native = next(r for r in records(directory) if r.kind == "cloud-request")
    assert (directory / native.data["response"]["path"]).read_bytes() == body
    assert store.job_status(result.job_id).attempts[-1].state is AttemptState.COMPLETED
    assert verify_bundle(directory) == ()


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
    assert (directory / native.data["response"]["path"]).read_bytes() == body[:RESPONSE_MAX_BYTES]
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
    request = cloud_request(request, "whisper-1")
    tools = FakeTools(duration=1)
    tools.decode_offset = 4
    result = provide(request, store=store, policy=policy, runner=tools,
                     http_transport=lambda r: HTTPResponse(200, json.dumps(native).encode()))
    assert result.status.processing is Processing.SUCCEEDED
    assert result.counts["words"] == words
    directory = Path(request.bundle_dir)
    data = summary(directory)
    assert data["projection"]["timing_origins"] == ([origin] if origin else [])
    rows = [json.loads(line) for line in (directory / data["projection"]["file"]).read_bytes().splitlines()]
    if origin:
        utterance = next(r for r in rows if r["kind"] == "utterance")
        assert utterance["start"] == (4.25 if origin == "engine" else 4)
        assert utterance["speaker"] == ("A" if native.get("segments") else None)
    assert verify_bundle(directory) == ()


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
            monkeypatch.setattr(catalog.presets, "PRESET_SNAPSHOT_DATE", "2020-01-01")
            # The catalog module retains its snapshot date binding.
            monkeypatch.setattr(catalog, "PRESET_SNAPSHOT_DATE", "2020-01-01")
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
