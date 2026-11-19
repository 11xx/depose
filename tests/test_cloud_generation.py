import json
from dataclasses import replace
from pathlib import Path
import httpx
import pytest
from ai_transcribe.evidence import read_bytes
from ai_transcribe.cloud import HTTPResponse, HTTPTransport
from ai_transcribe.cloud_generation import export_request, GenerationLookup
from ai_transcribe.domain import Processing, ProviderFailure, IdKind, OpaqueId
from ai_transcribe.evidence import verify_bundle
from ai_transcribe.everyday import _cost, _route_report, render
from ai_transcribe.provider import provide, run
from ai_transcribe.surface import admit
from support.cloud import TransportTools
from support.cloud_timing import response
from support.provider_surface import records, summary
from support.cloud_generation import DATED_MODEL, metadata, Transport, execute
from ai_transcribe import catalog
from support.cloud_timing import qualified
from ai_transcribe.cloud_generation import MAX_BYTES


pytestmark = pytest.mark.usefixtures("isolated_lookup_clock")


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


def test_live_mai_fixture_replayed_without_diarization_is_not_qualified_timing(context):
    # Rejects native timing accepted for a request shape the retained qualification never observed.
    from support.catalog import OPENROUTER_MAI_2
    from ai_transcribe.cloud_timing import normalize
    from support.project import fixture

    retained = response('mai-qualification-2026-10-06')
    request, _, _ = context
    with pytest.raises(ProviderFailure, match='mai-transcribe-2 cannot honor --timestamps'):
        admit(request.with_values({"routing.model": f"openrouter:{OPENROUTER_MAI_2.model}", "features.timestamps": 'segment',
                                   "hints.languages": ('en',), "cloud.mai_diarization": False}))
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


def test_all_pass_dispatches_precede_lookup_and_duplicate_ids_keep_reservations(context):
    transport = Transport([
        HTTPResponse(200, b'{"text":"Example"}', headers={"x-generation-id": "gen-shared"}),
        HTTPResponse(200, b'{"text":"Other"}', headers={"x-generation-id": "gen-shared"})])
    result, directory = execute(context, transport, values={"routing.also": ("example/cheapest",)})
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
    result = provide(request.with_values({"routing.model": "openai:gpt-transcribe"}), store=store, policy=policy,
                     runner=TransportTools(duration=1), http_transport=transport)
    report = _route_report(records(Path(request["output.bundle_dir"])))
    assert result.status.processing is Processing.SUCCEEDED
    assert report["confirmed_cost_usd"] == 0 and report["actual_cost_usd"] is None
    assert report["reserved_unconfirmed_cost_usd"] > 0
    assert report["no_generation_created_unconfirmed_count"] == 0
    assert len(transport.events) == 1


@pytest.mark.parametrize("status", [404, 429, 500, 502, 503, 504])
def test_retryable_lookup_statuses_recover_and_cache_availability(context, status):
    from ai_transcribe.evidence import EvidenceWriter
    from ai_transcribe.domain import Producer
    clock = [0.0]
    calls = []
    class LookupTransport:
        def generation(self, identifier, *, timeout):
            calls.append((identifier, clock[0]))
            return HTTPResponse(status, b'{"error":{}}') if len(calls) < 3 else metadata(identifier)
    def sleep(seconds):
        clock[0] += seconds
    with EvidenceWriter(Path(context[0]["output.bundle_dir"]), job_id=OpaqueId.mint(IdKind.JOB),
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
    monkeypatch.setenv("AI_TRANSCRIBE_OPENROUTER_API_KEY", "example-secret")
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


@pytest.mark.parametrize("charge", [0, .001])
def test_zero_response_usage_requires_lookup_confirmation(context, charge):
    transport = Transport([HTTPResponse(200, json.dumps({"text": "Example", "usage": {"cost": charge}}).encode(),
        headers={"x-generation-id": "gen-zero"})], lambda identifier: HTTPResponse(401, b'{"error":{}}'))
    result, directory = execute(context, transport)
    report = _route_report(records(directory))
    assert result.status.processing is Processing.SUCCEEDED
    assert report["actual_cost_usd"] == (charge if charge else None)
    assert (report["reserved_unconfirmed_cost_usd"] > 0) == (charge == 0)


def test_local_cancel_does_not_record_cloud_generation_error(context, monkeypatch):
    def interrupt(*args, **kwargs):
        raise KeyboardInterrupt
    monkeypatch.setattr("ai_transcribe.surface.prepare_audio", interrupt)
    request, policy, store = context
    result = provide(request.with_values({"routing.model": "faster-whisper:large-v3", "routing.offline": True}),
                     store=store, policy=policy, runner=TransportTools(duration=1))
    assert result.status.processing is Processing.CANCELLED
    directory = Path(request["output.bundle_dir"])
    assert not any(r.kind == "cloud-generation-error" for r in records(directory))
    assert verify_bundle(directory) == ()


def test_export_keeps_generation_confirmed_zero():
    request = export_request({"route": "openrouter:example", "provider_reported_cost_usd": 0,
                              "cost_source": "generation-total-cost"})
    assert request["provider_reported_cost_usd"] == 0
    assert request["cost_confirmation"] == "confirmed"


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
    result, directory = execute(context, transport, values={"features.timestamps": "word"})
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


@pytest.mark.landing_cases("new-version-reported-model-substitution", "lookup-without-model-missing-reported-model")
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
    from support.cohere_route import install, engine_worker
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
    result = provide(request.with_values({"routing.model": "openrouter:microsoft/mai-transcribe-2", "features.timestamps": 'word', "hints.languages": ('en',)}), store=store, policy=policy,
                     runner=TransportTools(duration=retained['audio_seconds']), worker=worker,
                     http_transport=transport)
    assert result.status.processing is Processing.SUCCEEDED, result.to_dict()
    assert calls == ['qwen3-align'] and result.counts['words'] == 18
    directory = Path(request["output.bundle_dir"])
    inference = next(r.data for r in records(directory) if r.kind == 'cloud-generation-inference')
    assert inference['timing_observations'][0]['reason'] == reason
    if failure in ('lookup-without-provider', 'lookup-without-model'):
        absent = 'reported_provider' if failure == 'lookup-without-provider' else 'reported_model'
        assert inference['requests'][0][absent] is None
        assert inference['timing_observations'][0][absent] is None
    assert summary(directory)['projection']['timing_origins'] == ['aligned']
    assert verify_bundle(directory) == ()


@pytest.mark.landing_cases("failed")
@pytest.mark.parametrize("lookup_result", ["failed", "not-published", "new-version", "invalid-timing"])
def test_qualified_route_aligns_after_unusable_generation_timing(context, tmp_path, monkeypatch, lookup_result):
    from support.cohere_route import install, engine_worker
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
    result = provide(request.with_values({"routing.model": f"openrouter:{candidate.model}", "features.timestamps": "word", "hints.languages": ("pt",)}),
        store=store, policy=policy, runner=TransportTools(duration=2), worker=checked_worker, http_transport=transport)
    assert result.status.processing is Processing.SUCCEEDED, result.to_dict()
    assert calls == ["qwen3-align"] and result.counts["words"] == 2
    directory = Path(request["output.bundle_dir"])
    assert summary(directory)["projection"]["timing_origins"] == ["aligned"]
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
    assert ("ai-transcribe evidence reconcile" in capsys.readouterr().err) is bool(generation_id)
    render(directory, tmp_path / "exports")
    usage = json.loads(read_bytes(tmp_path / "exports/usage.json"))
    assert usage["route_report"]["confirmed_cost_usd"] == 0
    assert usage["route_report"]["reserved_unconfirmed_cost_usd"] > 0
    assert verify_bundle(directory) == ()


def test_interrupted_lookup_labels_every_unreconciled_request(context, tmp_path):
    def interrupt(_):
        raise KeyboardInterrupt
    transport = Transport([
        HTTPResponse(200, b'{"text":"Example","usage":{"cost":0}}',
                     headers={"x-generation-id": "gen-first"}),
        HTTPResponse(200, b'{"text":"Other","usage":{"cost":0}}',
                     headers={"x-generation-id": "gen-second"})], interrupt)
    result, directory = execute(context, transport, values={"routing.also": ("example/cheapest",)})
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


@pytest.mark.landing_cases("429", "interrupt", "network", "wrong-id", "wrong-type")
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
        from ai_transcribe.result import envelope_exit_code as exit_code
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


def test_generation_lookup_enforces_type_size_identity_and_response_contract(monkeypatch):
    from ai_transcribe import cloud_generation
    from ai_transcribe.pipeline.retention import MemorySink
    from ai_transcribe.pipeline.runner import Runner

    def lookup(identifier, response, *, max_seconds=20, transport=True):
        called = []
        monkeypatch.setattr(cloud_generation, "_next_query", 0)
        class Transport:
            def generation(self, name, *, timeout):
                called.append((name, timeout))
                return response
        stage = cloud_generation.GenerationLookupStage(Transport() if transport else object(),
                                                        max_seconds=max_seconds, clock=lambda: 0, sleep=lambda _: None)
        execution = Runner(MemorySink())
        try:
            result, record = execution.run(stage.get(identifier))
        except (AttributeError, TypeError, ValueError) as error:
            pytest.fail(f"Invalid generation identity lost its recorded refusal: {error}")
        assert execution.observations.records[record.path].data == result
        return result, called

    for identifier in (42, "other", "gen-" + "x" * 125):
        result, called = lookup(identifier, HTTPResponse(200, b"{}"))
        assert result["state"] == "invalid-generation-id" and called == []
    boundary = "gen-" + "x" * 124
    result, called = lookup(boundary, metadata(boundary))
    assert result["state"] == "available" and called == [(boundary, 2.0)]
    for enabled, transport, expected in ((False, True, "lookup-disabled"), (True, False, "lookup-transport-unavailable")):
        result, called = lookup("gen-result", metadata("gen-result"),
                                max_seconds=20 if enabled else 0, transport=transport)
        assert result["state"] == expected and called == []

    valid = b'{"data":{"id":"gen-result","api_type":"stt","total_cost":0.25}}'
    for status in (199, 200, 299, 300):
        response = HTTPResponse(status, valid, headers={"x-request-id": "example-request", "other": "ignored"})
        result, _ = lookup("gen-result", response)
        assert result["state"] == ("available" if status in (200, 299) else "unavailable")
        assert result["attempts"][0]["response_headers"] == {"x-request-id": "example-request"}
    for body in (b'{"data":[]}', b'{"data":{"id":"gen-else","api_type":"stt"}}',
                 b'{"data":{"id":"gen-result","api_type":"chat"}}'):
        result, _ = lookup("gen-result", HTTPResponse(200, body))
        assert result["state"] == "invalid-generation-response" and result["metadata"] is None

    exact_limit = valid.ljust(256 * 1024)
    result, _ = lookup("gen-result", HTTPResponse(200, exact_limit))
    assert result["state"] == "available"
    oversize = exact_limit + b" "
    for body, truncated, interrupted in ((valid, True, False), (valid, False, True), (oversize, False, False)):
        result, _ = lookup("gen-result", HTTPResponse(200, body, truncated=truncated, interrupted=interrupted))
        assert result["state"] == "unavailable" and result["metadata"] is None
        attempt, = result["attempts"]
        assert attempt["response_truncated"] is (truncated or body is oversize)
        assert attempt["response_interrupted"] is interrupted

    restricted = b'{"data":{"id":"gen-result","api_type":"stt","latency":"bad","total_cost":0.25,"extra":"synthetic"}}'
    result, _ = lookup("gen-result", HTTPResponse(200, restricted, credential=True))
    assert result["metadata"] == {"id": "gen-result", "api_type": "stt", "total_cost": 0.25}
    attempt, = result["attempts"]
    assert attempt["response"] is None and attempt["response_headers"] == {}
    overflow = valid.replace(b"0.25", str(10 ** 309).encode())
    result, _ = lookup("gen-result", HTTPResponse(200, overflow, credential=True))
    assert result["metadata"] is None
    assert [a["failure_type"] for a in result["attempts"]] == ["OverflowError"] * 3


def test_generation_lookup_limits_clock_and_preserves_failed_attempts(monkeypatch):
    from types import SimpleNamespace

    from ai_transcribe import cloud_generation
    from ai_transcribe.pipeline.retention import MemorySink
    from ai_transcribe.pipeline.runner import Runner

    def run(responses, *, allowance=20, oversleep=0, await_missing=False, exhausted=False, cancel=False):
        elapsed = 0.0
        sleeps, calls = [], []
        monkeypatch.setattr(cloud_generation, "_next_query", 0)
        def sleep(seconds):
            nonlocal elapsed
            sleeps.append(seconds)
            elapsed += seconds + oversleep
        answers = iter(responses)
        def fetch(identifier, *, timeout):
            calls.append((identifier, timeout))
            response = next(answers)
            if isinstance(response, BaseException):
                raise response
            return response
        stage = cloud_generation.GenerationLookupStage(SimpleNamespace(generation=fetch), max_seconds=allowance,
                                                        clock=lambda: elapsed, sleep=sleep)
        if exhausted:
            stage.queries = stage.max_queries
        execution = Runner(MemorySink())
        if cancel:
            with pytest.raises(KeyboardInterrupt):
                execution.run(stage.get("gen-result"))
            with pytest.raises(KeyboardInterrupt):
                execution.run(stage.get("gen-after-cancel"))
            record = tuple(execution.observations.records.values())[0]
            assert tuple(execution.observations.records.values())[1].data["attempts"] == []
            return record.data, calls, sleeps
        result, _ = execution.run(stage.get("gen-result", await_missing=await_missing))
        return result, calls, sleeps

    transient = HTTPResponse(500, b"{}", headers={"retry-after": "12"})
    result, calls, sleeps = run([transient, metadata("gen-result")])
    assert result["state"] == "available" and len(calls) == 2 and sleeps == [1]
    result, _, _ = run([HTTPResponse(429, b"{}"), metadata("gen-result")])
    assert "failure_type" not in result["attempts"][0]
    for allowance, oversleep, expected_sleeps in ((1, 0, []), (2, 1, [1]), (2, 1.25, [1])):
        result, calls, sleeps = run([transient], allowance=allowance, oversleep=oversleep)
        assert result["state"] == "lookup-budget-exhausted"
        assert len(calls) == 1 and sleeps == expected_sleeps
    result, calls, sleeps = run([], exhausted=True)
    assert result["state"] == "lookup-budget-exhausted" and calls == sleeps == []
    result, calls, _ = run([transient] * 4, await_missing=True)
    assert result["state"] == "unavailable" and len(calls) == 3
    result, _, _ = run([transient, RuntimeError(), HTTPResponse(503, b"{}")])
    assert [a.get("failure_type") for a in result["attempts"]] == [None, "RuntimeError", None]
    result, calls, _ = run([transient, KeyboardInterrupt()], cancel=True)
    assert result["state"] == "lookup-cancelled" and len(calls) == 2
    assert [a.get("failure_type") for a in result["attempts"]] == [None, "KeyboardInterrupt"]


def test_generation_exports_retain_only_the_public_scalar_observations():
    from ai_transcribe.cloud_generation import export_request

    metadata = {"id": "gen-fixture", "api_type": "stt", "model": "example/model", "provider_name": "Example",
                "total_cost": 0, "latency": 12, "generation_time": 34, "created_at": "2026-10-05",
                "request_id": "request-fixture", "upstream_id": None, "finish_reason": "stop",
                "native_finish_reason": None, "cancelled": False, "upstream_inference_cost": 0.25}
    response = {"id": "response-fixture", "model_permaslug": "example/model", "provider_name": "Example",
                "status": 200, "latency": 1.5}
    generation = {"generation_id": "gen-fixture", "state": "available", "lookup": {"path": "retained"},
                  "cached": False, "unconfirmed": False, "cost_unconfirmed_reason": None, "attempts": [],
                  "first_observed_available_at_utc": None, "first_observed_available_after_dispatch_seconds": 0}
    value = {"route": "openrouter:example/model", "provider_reported_cost_usd": 0,
             "cost_source": "generation-total-cost", "generation": {
                 **generation, "private": "example nonpublic field",
                 "metadata": {**metadata, "private": "example nonpublic metadata", "provider_responses": [
                     {**response, "private": "example nonpublic response"}, "discard", None, {"status": []},
                 ]},
             }}
    expected = {**generation, "metadata": {**metadata, "provider_responses": [response, {}]}}
    exported = export_request(value)
    assert exported["generation"] == expected
    assert exported["provider_reported_cost_usd"] == 0 and exported["cost_confirmation"] == "confirmed"

    for route, cost_source, actual, expected_source in (
        ("openrouter:example/model", "response-usage", None, "estimate"),
        ("openai:example", "response-usage", 0, "response-usage"),
    ):
        reading = export_request({"route": route, "provider_reported_cost_usd": 0, "cost_source": cost_source})
        assert reading["provider_reported_cost_usd"] == actual
        assert reading["cost_source"] == expected_source
        assert reading["cost_confirmation"] == ("confirmed" if actual == 0 else "unconfirmed")

    for charge in (0.25, None):
        reading = export_request({"route": "openai:example", "provider_reported_cost_usd": charge})
        assert reading["cost_source"] == ("estimate" if charge is None else "response-usage")

    malformed = export_request({**value, "generation": {**generation, "metadata": ["untyped"]}})
    assert malformed["generation"] == generation
    malformed = export_request({**value, "generation": {**generation, "metadata": {"provider_responses": {"status": 200}}}})
    assert malformed["generation"] == {**generation, "metadata": {}}


def test_reconciled_charges_use_the_current_request_and_confirm_shared_ids_once():
    from fractions import Fraction
    from types import SimpleNamespace
    from ai_transcribe.cloud_generation import reconcile_stage
    from ai_transcribe.domain import Reference
    from ai_transcribe.pipeline.retention import MemorySink
    from ai_transcribe.pipeline.runner import Runner

    provider = "openrouter:example/model"
    outcomes = (
        ("openai:example", 0, None, None),
        (provider, 0, None, 200),
        (provider, 1, None, 200),
        (provider, None, "gen-shared", 200),
        (provider, 0.3, "gen-shared", 200),
        (provider, None, "gen-shared", 200),
        (provider, None, "gen-unpriced", 200),
        (provider, None, "gen-zero", 200),
        (provider, None, None, None),
        (provider, 0, "gen-prior", 200),
        (provider, 0, None, None),
        (provider, 0, None, 200),
        (provider, 0, None, 401),
    )
    reference = Reference(f"records/{OpaqueId.mint(IdKind.RECORD)}.json")
    requests = [(index, {"attempt_id": str(index), "route": route, "http_status": status,
                         "response_headers": {"x-generation-id": generation}, "estimated_cost_usd": 0.125},
                 reference)
                for index, (route, _, generation, status) in enumerate(outcomes)]
    for index in (9, 10, 11, 12):
        requests[index][1]["cost_source"] = "generation-total-cost"
    requests[12][1]["response_withheld"] = "credential"
    reported = [item[1] for item in outcomes]
    settled = {}
    budget = SimpleNamespace(requests=requests, reported_costs=reported, reconciled={}, references=[],
                             dispatch_costs={index: lambda actual, index=index: settled.update({index: actual})
                                             for index, _, _ in requests})
    cached = {}
    for identifier, cost in (("gen-shared", 0.25), ("gen-unpriced", None), ("gen-zero", 0)):
        details = {"id": identifier, "api_type": "stt", "model": "example/model", "provider_name": "Example"}
        if cost is not None:
            details["total_cost"] = cost
        cached[identifier] = ({"generation_id": identifier, "state": "available", "attempts": [],
                               "metadata": details}, reference)
    Runner(MemorySink()).run(reconcile_stage(budget, object(), cached=cached, max_seconds=0))
    expected = [0, None, 1, 0.25, 0.3, None, None, 0, None, 0, 0, None, None]
    assert budget.reported_costs == expected
    assert settled == dict(enumerate(expected))
    assert budget.reconciled["1"][0]["generation"]["state"] == "no-generation-created"
    assert "cost_unconfirmed_reason" not in budget.reconciled["4"][0]["generation"]
    assert budget.reconciled["5"][0]["generation"]["cost_unconfirmed_reason"] == "generation-id-reused"
    assert "cost_unconfirmed_reason" not in budget.reconciled["6"][0]["generation"]
    assert budget.reconciled["6"][0]["cost_source"] == "estimate"
    assert budget.reconciled["7"][0]["cost_source"] == "generation-total-cost"
    assert budget.reconciled["8"][0]["generation"]["state"] == "response-unavailable"
    assert budget.reconciled["9"][0]["generation"]["state"] == "lookup-disabled"
    assert budget.reconciled["10"][0]["cost_source"] == "generation-total-cost"
    assert budget.reconciled["11"][0]["generation"]["state"] == "no-generation-created"
    assert budget.reconciled["12"][0]["generation"]["state"] == "response-withheld"
    assert budget.unconfirmed_usd == Fraction(3, 4)
    assert budget.committed_usd == Fraction(23, 10)


def test_generation_lookup_uses_the_qualified_allowance():
    from ai_transcribe.cloud_generation import GenerationLookupStage

    for count, expected in ((1, 15), (4, 16), (100, 300)):
        stage = GenerationLookupStage(object(), request_count=count, max_seconds=None, clock=lambda: 0)
        assert stage.job_seconds == expected


def test_generation_reconciliation_distinguishes_retained_and_unconfirmed_zero():
    from fractions import Fraction

    from ai_transcribe import cloud_generation
    from ai_transcribe.domain import Reference
    from ai_transcribe.engines import CloudBudget
    from ai_transcribe.pipeline.retention import MemorySink
    from ai_transcribe.pipeline.runner import Runner

    estimate = .125
    budget = CloudBudget(reported_costs=[0, 0, 0, .25])
    for index, route, source, headers in (
        (0, "openai:gpt-transcribe", "response-usage", {}),
        (1, "openrouter:example/steady", "generation-total-cost", {"x-generation-id": "gen-confirmed"}),
        (2, "openrouter:example/steady", "response-usage", {}),
        (3, "openrouter:example/steady", "response-usage", {}),
    ):
        budget.requests.append((index, {"route": route, "cost_source": source, "response_headers": headers,
            "estimated_cost_usd": estimate, "http_status": 200, "attempt_id": str(index)},
            Reference(f"records/request-{index}.json")))
    Runner(MemorySink()).run(cloud_generation.reconcile_stage(budget, object(), max_seconds=0))
    assert budget.reported_costs == [0, 0, None, .25]
    assert budget.unconfirmed_usd == Fraction(1, 8) and budget.committed_usd == Fraction(3, 8)
    assert budget.reconciled["3"][0]["generation"]["state"] == "no-generation-created"
    result = cloud_generation.cost_report(budget)
    assert result["no_generation_created_unconfirmed_count"] == 1
    assert result["no_generation_created_unconfirmed_cost_usd"] == estimate
    assert result["confirmed_cost_usd"] == .25
    assert cloud_generation._cost(0) == 0 and cloud_generation._cost(.25) == .25
    for value in (float("inf"), float("nan"), -1, True, "0.25"):
        assert cloud_generation._cost(value) is None

    try:
        output = cloud_generation.export_request({"route": "openrouter:example/steady",
            "provider_reported_cost_usd": 0, "generation": {"state": "unavailable", "metadata": []}})
    except (AttributeError, KeyError, TypeError) as error:
        pytest.fail(f"Malformed generation metadata escaped the public export filter: {error}")
    assert output["generation"] == {"state": "unavailable"}


def test_generation_startup_respects_the_initial_slot_and_small_scaled_limit():
    from ai_transcribe import cloud_generation
    from ai_transcribe.pipeline.retention import MemorySink
    from ai_transcribe.pipeline.runner import Runner

    class Canned:
        def generation(self, identifier, *, timeout):
            assert timeout == 2
            return metadata(identifier)

    now, waits = [0.0], []

    def sleep(delay):
        waits.append(delay)
        now[0] += delay

    with pytest.MonkeyPatch.context() as patch:
        original = cloud_generation._next_query
        patch.setattr(cloud_generation, "_next_query", original)
        stage = cloud_generation.GenerationLookupStage(Canned(), max_seconds=.5, scaled=True,
            clock=lambda: now[0], sleep=sleep)
        assert stage.job_seconds >= cloud_generation.JOB_SECONDS
        result, _ = Runner(MemorySink()).run(stage.get("gen-example"))
        assert result["state"] == "available"
        assert waits == [] and result["attempts"][0]["wait_seconds"] == 0
    with pytest.raises(ProviderFailure) as invalid:
        cloud_generation.GenerationLookupStage(Canned(), max_seconds=-1, clock=lambda: 0)
    assert invalid.value.problem.field == "cloud.generation_lookup_max_seconds"
