import json
from dataclasses import replace
from pathlib import Path

import httpx
import pytest

from ai_transcribe.evidence import read_bytes
from ai_transcribe import catalog
from ai_transcribe.cloud import HTTPResponse, HTTPTransport
from ai_transcribe.cloud_generation import export_request, GenerationLookup, MAX_BYTES
from ai_transcribe.domain import Processing, IdKind, OpaqueId
from ai_transcribe.evidence import verify_bundle
from ai_transcribe.everyday import _cost, _route_report, render
from ai_transcribe.provider import provide, run
from test_cloud import TransportTools
from test_cloud_timing import qualified, response
from test_provider_surface import context, records, summary

DATED_MODEL = "microsoft/mai-transcribe-2-20260903"


def metadata(generation_id, cost=.001694444, **fields):
    return HTTPResponse(200, json.dumps({"data": {"id": generation_id, "api_type": "stt",
        "model": DATED_MODEL, "provider_name": "Azure", "total_cost": cost,
        "finish_reason": None, "cancelled": False,
        "provider_responses": [{"provider_name": "Azure", "status": 200}], **fields}}).encode())


@pytest.fixture(autouse=True)
def isolated_lookup_clock(monkeypatch):
    monkeypatch.setattr("ai_transcribe.cloud_generation._next_query", 0.0)
    monkeypatch.setattr("ai_transcribe.cloud_generation.time.sleep", lambda _: None)


class Transport:
    def __init__(self, bodies=None, lookup=None):
        self.events = []
        self.bodies = iter(bodies or [HTTPResponse(200, b'{"text":"Example"}',
                                                 headers={"X-Generation-ID": "gen-example"})])
        self.lookup = lookup or metadata

    def __call__(self, request):
        self.events.append(("transcription", request.backend))
        return next(self.bodies)

    def generation(self, generation_id, *, timeout):
        assert 0 < timeout <= 2
        self.events.append(("lookup", generation_id))
        return self.lookup(generation_id)


def execute(context, transport, **options):
    request, policy, store = context
    result = provide(replace(request, engine="openrouter", model="microsoft/mai-transcribe-2", **options),
        store=store, policy=policy, runner=TransportTools(duration=1), http_transport=transport)
    return result, Path(request.bundle_dir)


def test_exact_cost_identity_usage_and_reuse(context, tmp_path, capsys):
    transport = Transport()
    result, directory = execute(context, transport)
    assert result.status.processing is Processing.SUCCEEDED, result.to_dict()
    assert transport.events == [("transcription", "openrouter"), ("lookup", "gen-example")]
    retained = records(directory)
    original = next(r.data for r in retained if r.kind == "cloud-request")
    enriched = next(r.data for r in retained if r.kind == "cloud-generation-request")
    assert original["reported_model"] is None and original["provider_reported_cost_usd"] is None
    assert enriched["reported_model"] == DATED_MODEL and enriched["reported_provider"] == "Azure"
    assert enriched["provider_reported_cost_usd"] == .001694444
    assert enriched["generation"]["first_observed_available_at_utc"]
    assert enriched["generation"]["first_observed_available_after_dispatch_seconds"] >= 0
    assert summary(directory)["inference"]["route_suppliers"][0]["reported_models"] == [DATED_MODEL]
    report = _route_report(retained)
    assert report["confirmed_cost_usd"] == report["actual_cost_usd"] == .001694444
    assert report["conservative_cost_usd"] == .001694444 and report["reserved_unconfirmed_cost_usd"] == 0
    _cost(retained, reused=False)
    assert "Confirmed cost subtotal: $0.001694444" in capsys.readouterr().err
    render(directory, tmp_path / "exports")
    usage = json.loads(read_bytes(tmp_path / "exports/usage.json"))
    assert usage["confirmed_cost_usd"] == usage["total_cost"] == .001694444
    assert usage["requests"][0]["reported_model"] == DATED_MODEL
    assert run(result.job_id, store=context[2], http_transport=transport).status == result.status
    assert len(transport.events) == 2
    assert verify_bundle(directory) == ()


def test_retry_missing_id_keeps_unconfirmed_reservation(context, monkeypatch, capsys):
    monkeypatch.setattr("ai_transcribe.cloud.time.sleep", lambda _: None)
    transport = Transport([
        HTTPResponse(429, b'{"error":{},"usage":{"cost":0}}', headers={"retry-after": "0"}),
        HTTPResponse(200, b'{"text":"Example"}', headers={"x-generation-id": "gen-success"})])
    result, directory = execute(context, transport)
    assert result.status.processing is Processing.SUCCEEDED, result.to_dict()
    assert [event[0] for event in transport.events] == ["transcription", "transcription", "lookup"]
    report = _route_report(records(directory))
    assert report["actual_cost_usd"] is None
    assert report["confirmed_cost_usd"] == .001694444
    assert report["no_generation_created_unconfirmed_count"] == 1
    reservation = report["no_generation_created_unconfirmed_cost_usd"]
    assert reservation > 0 and report["reserved_unconfirmed_cost_usd"] == reservation
    assert report["conservative_cost_usd"] == pytest.approx(.001694444 + reservation)
    missing = next(r for r in report["requests"] if r["http_status"] == 429)
    assert missing["generation"]["state"] == "no-generation-created"
    assert missing["cost_confirmation"] == "unconfirmed" and missing["provider_reported_cost_usd"] is None
    _cost(records(directory), reused=False)
    stderr = capsys.readouterr().err
    assert "No generation created (unconfirmed): 1 requests" in stderr
    assert "Confirmed cost subtotal: $0.001694444 (incomplete)" in stderr
    assert verify_bundle(directory) == ()


@pytest.mark.parametrize("charge", [0, .002])
def test_failed_generation_can_refute_or_confirm_charge(context, monkeypatch, charge):
    monkeypatch.setattr("ai_transcribe.cloud.time.sleep", lambda _: None)
    transport = Transport([
        HTTPResponse(429, b'{"error":{}}', headers={"x-generation-id": "gen-failure", "retry-after": "0"}),
        HTTPResponse(200, b'{"text":"Example"}', headers={"x-generation-id": "gen-success"})],
        lambda identifier: metadata(identifier, charge if identifier == "gen-failure" else .001,
                                    provider_responses=[{"status": 429 if identifier == "gen-failure" else 200}]))
    result, directory = execute(context, transport)
    assert result.status.processing is Processing.SUCCEEDED
    report = _route_report(records(directory))
    assert report["actual_cost_usd"] == pytest.approx(charge + .001)
    assert report["conservative_cost_usd"] == report["actual_cost_usd"]
    assert report["reserved_unconfirmed_cost_usd"] == 0
    assert report["requests"][0]["cost_source"] == "generation-total-cost"


@pytest.mark.parametrize("failure", [404, 401, 429, "network", "wrong-id", "wrong-type", "oversized", "interrupt"])
def test_lookup_failures_never_fail_transcription(context, failure):
    def lookup(identifier):
        if failure == "network":
            raise httpx.ReadTimeout("example")
        if failure == "interrupt":
            raise KeyboardInterrupt
        if failure == "wrong-id":
            return metadata("gen-other")
        if failure == "wrong-type":
            return metadata(identifier, api_type="completions")
        if failure == "oversized":
            return HTTPResponse(200, b"x" * (MAX_BYTES + 1))
        return HTTPResponse(failure, b'{"error":{}}', headers={"retry-after": "60"} if failure == 429 else {})
    transport = Transport(lookup=lookup)
    result, directory = execute(context, transport)
    expected = Processing.CANCELLED if failure == "interrupt" else Processing.SUCCEEDED
    assert result.status.processing is expected and result.counts["utterances"] == 1
    if failure == "interrupt":
        from ai_transcribe.provider_cli import exit_code
        assert exit_code(result) == 130
        assert any(r.status.processing is Processing.CANCELLED for r in records(directory)
                   if r.kind == "cloud-generation-lookup")
    report = _route_report(records(directory))
    assert report["actual_cost_usd"] is None and report["reserved_unconfirmed_cost_usd"] > 0
    attempts = next(r.data["attempts"] for r in records(directory) if r.kind == "cloud-generation-lookup")
    assert 1 <= len(attempts) <= 3
    if failure in (401, 429, "wrong-id", "wrong-type", "oversized", "interrupt"):
        assert len([event for event in transport.events if event[0] == "lookup"]) == 1
    assert verify_bundle(directory) == ()


@pytest.mark.parametrize("served_model,words", [(DATED_MODEL, 2), ("microsoft/mai-transcribe-2-other", 0)])
def test_dated_qualification_uses_lookup_identity(context, monkeypatch, served_model, words):
    candidate = qualified()
    candidate = replace(candidate, structured_timing=replace(candidate.structured_timing, reported_model=DATED_MODEL))
    original = catalog.cloud_candidates
    monkeypatch.setattr(catalog, "cloud_candidates", lambda: tuple(candidate if c.model == candidate.model
                                                                  else c for c in original()))
    raw = response("word-timing")
    raw.pop("model")
    raw.pop("provider")
    transport = Transport([HTTPResponse(200, json.dumps(raw).encode(), headers={"x-generation-id": "gen-timing"})],
                          lambda identifier: metadata(identifier, model=served_model))
    result, directory = execute(context, transport, timing="word")
    assert result.status.processing is Processing.SUCCEEDED, result.to_dict()
    assert result.counts["words"] == words
    data = summary(directory)
    assert data["inference"]["route_suppliers"][0]["reported_models"] == [served_model]
    enriched = next(r.data for r in records(directory) if r.kind == "cloud-generation-inference")
    observation = enriched["timing_observations"][0]
    assert observation["reported_model"] == served_model
    assert observation["qualification"]["reported_model"] == DATED_MODEL
    assert observation["status"] == ("accepted" if words else "degraded")
    assert verify_bundle(directory) == ()


@pytest.mark.parametrize('timing', ['word', 'segment'])
def test_live_mai_qualification_projects_lookup_verified_timing(context, timing):
    retained = response('mai-qualification-2026-10-06')
    request, policy, store = context
    calls = []
    class Replay(Transport):
        def __call__(self, payload):
            calls.append(json.loads(payload.body))
            return super().__call__(payload)
    transport = Replay([HTTPResponse(retained['http_status'], json.dumps(retained['response']).encode(),
                                   headers={'x-generation-id': 'gen-example'})],
                       lambda identifier: metadata(identifier, **retained['generation']))
    result = provide(replace(request, engine='openrouter', model='microsoft/mai-transcribe-2',
                             timing=timing, languages=('en',)), store=store, policy=policy,
                     runner=TransportTools(duration=retained['audio_seconds']), http_transport=transport)
    assert result.status.processing is Processing.SUCCEEDED, result.to_dict()
    assert result.counts['words'] == 18
    assert calls[0]['response_format'] == retained['response_format']
    assert calls[0]['timestamp_granularities'] == retained['granularities']
    assert {key: calls[0][key] for key in retained['request']} == retained['request']
    directory = Path(request.bundle_dir)
    initial = next(r.data for r in records(directory) if r.kind == 'cloud-request')
    assert initial['timing']['reason'] == 'missing-reported-provider'
    enriched = next(r.data for r in records(directory) if r.kind == 'cloud-generation-inference')
    observation = enriched['timing_observations'][0]
    assert observation['status'] == 'accepted' and observation['basis'] == 'native-cloud-word'
    assert observation['reported_model'] == retained['generation']['model']
    assert observation['reported_provider'] == retained['generation']['provider_name']
    assert enriched['requests'][0]['identity_source'] == 'generation-lookup'
    data = summary(directory)
    rows = [json.loads(line) for line in read_bytes(directory / data['projection']['file']).decode("utf-8").splitlines()]
    utterance = next(r for r in rows if r['kind'] == 'utterance')
    assert utterance['text'] == retained['response']['text']
    assert (utterance['start'], utterance['end']) == (.08, 7.96)
    assert [w['text'] for w in utterance['words']] == [w['word'] for w in retained['response']['words']]
    assert verify_bundle(directory) == ()


def test_live_mai_fixture_replayed_without_diarization_is_not_qualified_timing(context):
    # Rejects native timing accepted for a request shape the retained qualification never observed.
    from ai_transcribe.catalog.presets import OPENROUTER_MAI_2
    from ai_transcribe.cloud_timing import normalize
    from test_project import fixture

    retained = response('mai-qualification-2026-10-06')
    request, policy, store = context
    transport = Transport([HTTPResponse(200, json.dumps(retained['response']).encode(),
                                        headers={'x-generation-id': 'gen-example'})],
                          lambda identifier: metadata(identifier, **retained['generation']))
    result = provide(replace(request, engine='openrouter', model=OPENROUTER_MAI_2.model, timing='segment',
                             languages=('en',), cloud_text={'mai_diarization': False}),
                     store=store, policy=policy, runner=TransportTools(duration=retained['audio_seconds']),
                     http_transport=transport)
    assert result.status.processing is Processing.SUCCEEDED, result.to_dict()
    directory = Path(request.bundle_dir)
    enriched = next(r.data for r in records(directory) if r.kind == 'cloud-generation-inference')['requests'][0]
    assert enriched['provider_options'] == {'azure': {}} and 'speakers' not in enriched
    assert enriched['identity_source'] == 'generation-lookup'
    assert (enriched['timing']['status'], enriched['timing']['reason']) == ('unqualified', 'unqualified-option-combination')
    rows = [json.loads(line) for line in read_bytes(directory / summary(directory)['projection']['file']).splitlines()]
    assert all(r['timing_origin'] == 'chunk-only' for r in rows if r['kind'] == 'utterance')
    assert verify_bundle(directory) == ()
    identity = {'model': retained['generation']['model'], 'provider': retained['generation']['provider_name']}
    plan, _ = fixture()
    chunk = replace(plan.chunks[0], input_end=retained['audio_seconds'], core_end=retained['audio_seconds'])
    _, timing = normalize(OPENROUTER_MAI_2, retained['response'], chunk, identity=identity,
                          options=retained['request']['provider']['options'])
    assert timing.status == 'accepted'
    native, timing = normalize(OPENROUTER_MAI_2, retained['response'], chunk, identity=identity, options={'azure': {}})
    assert (timing.status, timing.reason, timing.provider_options) == (
        'unqualified', 'unqualified-option-combination', {'azure': {}})
    assert all(not item['words'] and 'start' not in item for item in native)


@pytest.mark.parametrize('failure,reason', [
    ('new-version', 'reported-model-substitution'),
    ('failed-lookup', 'missing-reported-provider'),
    ('no-lookup', 'missing-reported-provider'),
    ('body-identity-only', 'missing-reported-provider'),
    ('lookup-without-provider', 'missing-reported-provider'),
    ('lookup-without-model', 'missing-reported-model'),
    ('nonmonotonic-words', 'nonmonotonic-words'),
])
def test_live_mai_degradation_uses_local_alignment(context, tmp_path, monkeypatch, failure, reason):
    from test_cohere_route import install, engine_worker
    from ai_transcribe.local import transformer_worker
    retained = response('mai-qualification-2026-10-06')
    raw = retained['response']
    request, policy, store = context
    install(policy, tmp_path, 'cpu')
    calls = []
    worker = engine_worker(policy, tmp_path, monkeypatch, calls)
    class Backend:
        def infer(self, audio, language, text=None):
            assert language == 'en' and text == retained['response']['text']
            units = [{**w, 'matched': True} for w in response('mai-qualification-2026-10-06')['response']['words']]
            return {'text': text, 'raw': units, 'units': units, 'word_lists': [[w['word'] for w in units]]}
    monkeypatch.setattr(transformer_worker, 'load_backend', lambda *args: Backend())
    if failure in ('body-identity-only', 'lookup-without-provider', 'lookup-without-model'):
        raw.update(model=retained['generation']['model'], provider=retained['generation']['provider_name'])
    if failure == 'nonmonotonic-words':
        raw['words'][1]['start'] = .01
    def lookup(identifier):
        if failure == 'failed-lookup':
            return HTTPResponse(401, b'{"error":{}}')
        fields = dict(retained['generation'])
        if failure == 'new-version':
            fields['model'] = 'microsoft/mai-transcribe-2-other'
        if failure in ('lookup-without-provider', 'lookup-without-model'):
            absent = 'provider_name' if failure == 'lookup-without-provider' else 'model'
            body = json.loads(metadata(identifier, **fields).body)
            body['data'].pop(absent)
            return HTTPResponse(200, json.dumps(body).encode())
        return metadata(identifier, **fields)
    headers = {} if failure in ('no-lookup', 'body-identity-only') else {'x-generation-id': 'gen-example'}
    transport = Transport([HTTPResponse(200, json.dumps(raw).encode(), headers=headers)], lookup)
    result = provide(replace(request, engine='openrouter', model='microsoft/mai-transcribe-2',
                             timing='word', languages=('en',)), store=store, policy=policy,
                     runner=TransportTools(duration=retained['audio_seconds']), worker=worker,
                     http_transport=transport)
    assert result.status.processing is Processing.SUCCEEDED, result.to_dict()
    assert calls == ['qwen3-align'] and result.counts['words'] == 18
    directory = Path(request.bundle_dir)
    inference = next(r.data for r in records(directory) if r.kind == 'cloud-generation-inference')
    assert inference['timing_observations'][0]['reason'] == reason
    if failure in ('lookup-without-provider', 'lookup-without-model'):
        absent = 'reported_provider' if failure == 'lookup-without-provider' else 'reported_model'
        assert inference['requests'][0][absent] is None
        assert inference['timing_observations'][0][absent] is None
    assert summary(directory)['projection']['timing_origins'] == ['aligned']
    assert verify_bundle(directory) == ()


def test_unqualified_route_stays_chunk_timed(context):
    raw = response("word-timing")
    raw.pop("model")
    raw.pop("provider")
    request, policy, store = context
    request = replace(request, engine='openrouter', model='microsoft/mai-transcribe-1.5')
    result = provide(request, store=store, policy=policy, runner=TransportTools(duration=1), http_transport=Transport([
        HTTPResponse(200, json.dumps(raw).encode(), headers={"x-generation-id": "gen-timing"})]))
    directory = Path(request.bundle_dir)
    assert result.status.processing is Processing.SUCCEEDED and result.counts["words"] == 0
    enriched = next(r.data for r in records(directory) if r.kind == "cloud-generation-inference")
    assert enriched["timing_observations"][0]["status"] == "unqualified"
    assert enriched["timing_observations"][0]["reported_model"] == DATED_MODEL


def test_all_pass_dispatches_precede_lookup_and_duplicate_ids_keep_reservations(context):
    transport = Transport([
        HTTPResponse(200, b'{"text":"Example"}', headers={"x-generation-id": "gen-shared"}),
        HTTPResponse(200, b'{"text":"Other"}', headers={"x-generation-id": "gen-shared"})])
    result, directory = execute(context, transport, also=("openai/whisper-large-v3-turbo",))
    assert result.status.processing is Processing.SUCCEEDED, result.to_dict()
    assert [event[0] for event in transport.events] == ["transcription", "transcription", "lookup"]
    report = _route_report(records(directory))
    assert report["confirmed_cost_usd"] == .001694444
    assert report["actual_cost_usd"] is None and report["reserved_unconfirmed_cost_usd"] > 0
    assert report["requests"][1]["generation"]["cached"]
    assert report["requests"][1]["generation"]["cost_unconfirmed_reason"] == "generation-id-reused"
    assert verify_bundle(directory) == ()


@pytest.mark.parametrize("charge", [None, -1, True, "0"])
def test_invalid_lookup_charge_preserves_reservation(context, charge):
    result, directory = execute(context, Transport(lookup=lambda identifier: metadata(identifier, charge)))
    assert result.status.processing is Processing.SUCCEEDED
    report = _route_report(records(directory))
    assert report["actual_cost_usd"] is None and report["reserved_unconfirmed_cost_usd"] > 0


def test_openai_without_cost_stays_estimated(context):
    request, policy, store = context
    transport = Transport([HTTPResponse(200, b'{"text":"Example"}')])
    result = provide(replace(request, engine="openai", model="gpt-transcribe"), store=store, policy=policy,
                     runner=TransportTools(duration=1), http_transport=transport)
    report = _route_report(records(Path(request.bundle_dir)))
    assert result.status.processing is Processing.SUCCEEDED
    assert report["confirmed_cost_usd"] == 0 and report["actual_cost_usd"] is None
    assert report["reserved_unconfirmed_cost_usd"] > 0
    assert report["no_generation_created_unconfirmed_count"] == 0
    assert len(transport.events) == 1


def test_lookup_rate_limits_retries_caches_and_records_availability(context, monkeypatch):
    from ai_transcribe.evidence import EvidenceWriter
    from ai_transcribe.domain import Producer
    clock = [0.0]
    calls = []
    class LookupTransport:
        def generation(self, identifier, *, timeout):
            calls.append((identifier, clock[0]))
            return HTTPResponse(404, b'{"error":{}}') if len(calls) < 3 else metadata(identifier)
    def sleep(seconds):
        clock[0] += seconds
    with EvidenceWriter(Path(context[0].bundle_dir), job_id=OpaqueId.mint(IdKind.JOB),
                        producer=Producer("example", "1")) as writer:
        lookup = GenerationLookup(writer, LookupTransport(), sleep=sleep, clock=lambda: clock[0])
        first = lookup.get("gen-example")
        assert lookup.get("gen-example") == first
        second = lookup.get("gen-second")
        assert [when for _, when in calls] == [0, 1, 3, 3.25]
        assert first[0]["state"] == second[0]["state"] == "available"
        assert first[0]["first_observed_available_at_utc"]
        lookup.deadline = clock[0]
        assert lookup.get("gen-exhausted")[0]["state"] == "lookup-budget-exhausted"


def test_real_get_transport_uses_auth_query_and_bounds(monkeypatch):
    from types import SimpleNamespace
    monkeypatch.setattr("ai_transcribe.cloud.resolve_api_key", lambda *args: SimpleNamespace(value="example-secret"))
    seen = []
    def handler(request):
        seen.append(request)
        assert request.method == "GET" and request.url.params["id"] == "gen-example"
        assert request.headers["authorization"] == "Bearer example-secret"
        return httpx.Response(200, stream=httpx.ByteStream(metadata("gen-example").body))
    client = httpx.Client
    monkeypatch.setattr("ai_transcribe.cloud.httpx.Client", lambda **kwargs:
                        client(transport=httpx.MockTransport(handler), **kwargs))
    returned = HTTPTransport().generation("gen-example", timeout=2)
    assert returned.status == 200 and len(seen) == 1


@pytest.mark.parametrize("lookup_result", ["failed", "not-published", "new-version", "invalid-timing"])
def test_qualified_route_aligns_after_unusable_generation_timing(context, tmp_path, monkeypatch, lookup_result):
    from test_cohere_route import install, engine_worker
    candidate = qualified()
    candidate = replace(candidate, structured_timing=replace(candidate.structured_timing, reported_model=DATED_MODEL))
    original = catalog.cloud_candidates
    monkeypatch.setattr(catalog, "cloud_candidates", lambda: tuple(candidate if c.model == candidate.model else c
                                                                  for c in original()))
    request, policy, store = context
    install(policy, tmp_path, "cpu")
    calls = []
    worker = engine_worker(policy, tmp_path, monkeypatch, calls)
    raw = {"text": " Example text ", "segments": [{"text": " Example text ", "start": .1, "end": 1.2}],
           "words": [{"word": "Example", "start": .1, "end": .7}, {"word": "text", "start": .8, "end": 1.2}]}
    if lookup_result == "invalid-timing":
        raw["words"][0]["start"] = -1
    def lookup(identifier):
        if lookup_result in ("failed", "not-published"):
            return HTTPResponse(401 if lookup_result == "failed" else 404, b'{"error":{}}')
        return metadata(identifier, model=DATED_MODEL if lookup_result == "invalid-timing" else "microsoft/mai-transcribe-2-other")
    transport = Transport([HTTPResponse(200, json.dumps(raw).encode(), headers={"x-generation-id": "gen-align"})], lookup)
    def checked_worker(*args, **kwargs):
        assert transport.events[-1][0] == "lookup"
        return worker(*args, **kwargs)
    result = provide(replace(request, engine="openrouter", model=candidate.model, timing="word", languages=("pt",)),
        store=store, policy=policy, runner=TransportTools(duration=2), worker=checked_worker, http_transport=transport)
    assert result.status.processing is Processing.SUCCEEDED, result.to_dict()
    assert calls == ["qwen3-align"] and result.counts["words"] == 2
    directory = Path(request.bundle_dir)
    assert summary(directory)["projection"]["timing_origins"] == ["aligned"]
    assert verify_bundle(directory) == ()


@pytest.mark.parametrize("charge", [0, .001])
def test_zero_response_usage_requires_lookup_confirmation(context, charge):
    transport = Transport([HTTPResponse(200, json.dumps({"text": "Example", "usage": {"cost": charge}}).encode(),
        headers={"x-generation-id": "gen-zero"})], lambda identifier: HTTPResponse(401, b'{"error":{}}'))
    result, directory = execute(context, transport)
    report = _route_report(records(directory))
    assert result.status.processing is Processing.SUCCEEDED
    assert report["actual_cost_usd"] == (charge if charge else None)
    assert (report["reserved_unconfirmed_cost_usd"] > 0) == (charge == 0)


def test_usage_allowlists_metadata_and_retains_full_evidence(context, tmp_path):
    transport = Transport(lookup=lambda identifier: metadata(identifier, workspace_id="example-account",
        origin="https://www.example.com/private", external_user="example-user", http_referer="private-referrer",
        latency={"workspace_id": "example-nested-account"},
        provider_responses=[{"status": 200, "provider_name": "Azure", "account_secret": "example-hidden"}]))
    result, directory = execute(context, transport)
    assert result.status.processing is Processing.SUCCEEDED
    render(directory, tmp_path / "exports")
    usage = read_bytes(tmp_path / "exports/usage.json").decode("utf-8")
    assert "example-account" not in usage and "example-hidden" not in usage and "private-referrer" not in usage
    assert "workspace_id" not in usage and "origin" not in usage and "external_user" not in usage
    assert "example-nested-account" not in usage
    lookup = next(r.data for r in records(directory) if r.kind == "cloud-generation-lookup")
    assert lookup["metadata"]["workspace_id"] == "example-account"


@pytest.mark.parametrize("charge", [0, .001])
def test_enrichment_interrupt_records_user_cancel(context, monkeypatch, charge):
    def interrupt(*args):
        raise KeyboardInterrupt
    monkeypatch.setattr("ai_transcribe.surface.enrich_result", interrupt)
    transport = Transport(lookup=lambda identifier: metadata(identifier, charge))
    result, directory = execute(context, transport)
    assert result.status.processing is Processing.CANCELLED and result.counts["utterances"] == 1
    assert transport.events == [("transcription", "openrouter"), ("lookup", "gen-example")]
    assert any(r.data.get("user_cancel") for r in records(directory) if r.kind == "cloud-generation-error")
    assert _route_report(records(directory))["actual_cost_usd"] == charge
    assert verify_bundle(directory) == ()


@pytest.mark.parametrize("generation_id", [None, "gen-cancel"])
def test_cancel_before_reconciliation_preserves_unconfirmed_zeros(context, tmp_path, monkeypatch, capsys,
                                                                 generation_id):
    def interrupt(_):
        raise KeyboardInterrupt
    monkeypatch.setattr("ai_transcribe.cloud.time.sleep", interrupt)
    headers = {"retry-after": "2"}
    if generation_id:
        headers["x-generation-id"] = generation_id
    transport = Transport([HTTPResponse(503, b'{"error":{},"usage":{"cost":0}}',
                                        headers=headers)],
                          lambda _: pytest.fail("cancelled job dispatched a lookup"))
    result, directory = execute(context, transport)
    assert result.status.processing is Processing.CANCELLED
    assert transport.events == [("transcription", "openrouter")]
    retained = records(directory)
    report = _route_report(retained)
    assert report["actual_cost_usd"] is None
    assert report["confirmed_cost_usd"] == 0
    assert report["reserved_unconfirmed_cost_usd"] > 0
    request, = report["requests"]
    assert request["provider_reported_cost_usd"] is None
    assert request["cost_confirmation"] == "unconfirmed"
    assert any(r.data.get("user_cancel") for r in retained if r.kind == "cloud-generation-error")
    _cost(retained, reused=False, bundle=directory)
    assert ("ai-transcribe reconcile" in capsys.readouterr().err) is bool(generation_id)
    render(directory, tmp_path / "exports")
    usage = json.loads(read_bytes(tmp_path / "exports/usage.json"))
    assert usage["route_report"]["confirmed_cost_usd"] == 0
    assert usage["route_report"]["reserved_unconfirmed_cost_usd"] > 0
    assert verify_bundle(directory) == ()


def test_local_cancel_does_not_record_cloud_generation_error(context, monkeypatch):
    def interrupt(*args, **kwargs):
        raise KeyboardInterrupt
    monkeypatch.setattr("ai_transcribe.surface.prepare_audio", interrupt)
    request, policy, store = context
    result = provide(replace(request, engine="faster-whisper", model="large-v3", offline=True),
                     store=store, policy=policy, runner=TransportTools(duration=1))
    assert result.status.processing is Processing.CANCELLED
    directory = Path(request.bundle_dir)
    assert not any(r.kind == "cloud-generation-error" for r in records(directory))
    assert verify_bundle(directory) == ()


def test_interrupted_lookup_labels_every_unreconciled_request(context, tmp_path):
    def interrupt(_):
        raise KeyboardInterrupt
    transport = Transport([
        HTTPResponse(200, b'{"text":"Example","usage":{"cost":0}}',
                     headers={"x-generation-id": "gen-first"}),
        HTTPResponse(200, b'{"text":"Other","usage":{"cost":0}}',
                     headers={"x-generation-id": "gen-second"})], interrupt)
    result, directory = execute(context, transport, also=("openai/whisper-large-v3-turbo",))
    assert result.status.processing is Processing.CANCELLED
    retained = records(directory)
    report = _route_report(retained)
    assert len(report["requests"]) == 2
    assert report["reported_cost_subtotal_usd"] is None
    for request in report["requests"]:
        assert request["provider_reported_cost_usd"] is None
        assert request["cost_confirmation"] == "unconfirmed"
        assert request["cost_source"] == "estimate"
    raw = [r.data for r in retained if r.kind == "cloud-request"]
    assert len(raw) == 2 and all(r["provider_reported_cost_usd"] == 0 for r in raw)
    render(directory, tmp_path / "exports")
    usage = json.loads(read_bytes(tmp_path / "exports/usage.json"))
    assert all(r["cost_confirmation"] == "unconfirmed" for r in usage["requests"])
    assert verify_bundle(directory) == ()


def test_export_keeps_generation_confirmed_zero():
    request = export_request({"route": "openrouter:example", "provider_reported_cost_usd": 0,
                              "cost_source": "generation-total-cost"})
    assert request["provider_reported_cost_usd"] == 0
    assert request["cost_confirmation"] == "confirmed"
