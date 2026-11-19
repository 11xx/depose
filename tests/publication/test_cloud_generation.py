import json
import weakref
from pathlib import Path
import pytest
from ai_transcribe.evidence import read_bytes
from ai_transcribe.cloud import HTTPResponse
from ai_transcribe.domain import Processing
from ai_transcribe.evidence import verify_bundle
from ai_transcribe.everyday import _route_report
from ai_transcribe.provider import provide
from support.cloud import TransportTools
from support.cloud_timing import response
from support.provider_surface import records, summary
from support.cloud_generation import DATED_MODEL, metadata, Transport, execute


pytestmark = pytest.mark.usefixtures("isolated_lookup_clock")


def test_generation_lookup_does_not_own_earlier_decoded_bodies(context, monkeypatch):
    from ai_transcribe import cloud
    from ai_transcribe.domain import Sha256

    class Metadata(str):
        pass

    request, policy, store = context
    metadata_refs, lookups, bodies = [], [], []
    parse = cloud.parsed

    def tracked(response):
        body = parse(response)
        if body is not None and "unused" in body:
            body["unused"] = Metadata(body["unused"])
            metadata_refs.append(weakref.ref(body["unused"]))
        return body

    class Provider:
        def __call__(self, request):
            index = len(bodies)
            body = json.dumps({"text": f"Chunk {index}.", "unused": "r" * (512 * 1024)}).encode()
            bodies.append(Sha256.of(body))
            return HTTPResponse(200, body, headers={"x-generation-id": f"gen-{index}"})

        def generation(self, generation_id, *, timeout):
            lookups.append((generation_id, sum(ref() is not None for ref in metadata_refs)))
            return metadata(generation_id, cost=.00001)

    monkeypatch.setattr(cloud, "parsed", tracked)
    request = request.with_values({"audio.chunk_seconds": 2, "routing.model": "openrouter:microsoft/mai-transcribe-2"})
    result = provide(request, policy=policy, store=store, runner=TransportTools(duration=16),
                     http_transport=Provider())
    assert result.status.processing is Processing.SUCCEEDED
    assert len(metadata_refs) == len(bodies) == 8
    assert lookups == [(f"gen-{i}", 0) for i in range(8)]
    directory = Path(request["output.bundle_dir"])
    assert verify_bundle(directory) == ()
    requests = {r.data["attempt_id"]: r.data for r in records(directory) if r.kind == "cloud-request"}
    enriched = [r.data for r in records(directory) if r.kind == "cloud-generation-request"]
    assert len(requests) == len(enriched) == 8
    for record in enriched:
        index = int(record["generation"]["generation_id"].removeprefix("gen-"))
        assert record["response"] == requests[record["attempt_id"]]["response"]
        assert Sha256.of(read_bytes(directory / record["response"]["path"])) == bodies[index]
    assert not list(directory.parent.glob(".provider-*"))


def test_generation_reinterprets_the_successful_attempts_across_continuation(context, monkeypatch, mocked_wait):
    from ai_transcribe.adapters.openrouter import OpenRouterAdapter
    from support.cloud_continuation import request_options
    from support.cloud_retry import two_clouds
    from support.media_stages import FakeTools

    request, policy, store = context
    primary, fallback = two_clouds(monkeypatch)
    bodies = [b'{"text":"First chunk."}', b'{"error":{}}', b'{"text":"Second chunk."}']
    calls, readings = [], []
    read = OpenRouterAdapter.read

    def observe_read(self, route, raw, **options):
        attempt = options["request_data"]
        if attempt.get("identity_source") == "generation-lookup":
            readings.append((route, attempt["attempt_id"], raw["text"]))
        return read(self, route, raw, **options)

    monkeypatch.setattr(OpenRouterAdapter, "read", observe_read)

    class Script:
        def __call__(self, payload):
            model = json.loads(payload.body)["model"]
            calls.append(model)
            if model == primary and len(calls) > 1:
                return HTTPResponse(429, bodies[1], headers={
                    "retry-after": "1", "x-generation-id": f"gen-retry-{len(calls)}"})
            first = model == primary
            return HTTPResponse(200, bodies[0 if first else 2], headers={
                "x-generation-id": "gen-first" if first else "gen-last"})

        def generation(self, generation_id, *, timeout):
            return metadata(generation_id, cost=0 if generation_id.startswith("gen-retry-") else .001)

    result = provide(request_options(request), store=store, policy=policy, runner=FakeTools(duration=120),
                     http_transport=Script())
    assert result.status.processing is Processing.SUCCEEDED
    assert calls == [primary] * 4 + [fallback]
    directory = Path(request["output.bundle_dir"])
    retained = records(directory)
    enriched = next(r.data for r in retained if r.kind == "cloud-generation-inference")
    assert enriched["model"] == "mixed"
    assert enriched["actual_cost_usd"] == .002
    attempts = {a["generation"]["generation_id"]: a for a in enriched["requests"]}
    assert len(attempts) == 5
    assert readings == [(f"openrouter:{primary}", attempts["gen-first"]["attempt_id"], "First chunk."),
                        (f"openrouter:{fallback}", attempts["gen-last"]["attempt_id"], "Second chunk.")]
    assert verify_bundle(directory) == ()


def test_withheld_attempt_skips_response_scratch_and_corruption_keeps_prior_projection(context):
    request, policy, store = context
    directory = Path(request["output.bundle_dir"])
    first = b'{"text":"Keep this projection."}'
    withheld = b'{"text":"synthetic credential"}'
    scopes = []

    def lookup(identifier):
        scopes.extend(directory.parent.glob(".provider-*"))
        sources = list(scopes[0].glob("response-*.json"))
        assert [p.read_bytes() for p in sources] == [first]
        sources[0].write_bytes(first.replace(b"Keep", b"Lose"))
        return metadata(identifier)

    transport = Transport([
        HTTPResponse(200, first, headers={"x-generation-id": "gen-first"}),
        HTTPResponse(200, withheld, headers={"x-generation-id": "gen-withheld"}, credential=True),
    ], lookup)
    result = provide(request.with_values({"audio.chunk_seconds": 2, "routing.model": "openrouter:microsoft/mai-transcribe-2"}),
        store=store, policy=policy, runner=TransportTools(duration=4), http_transport=transport)
    assert transport.events == [("transcription", "openrouter"), ("transcription", "openrouter"),
                                ("lookup", "gen-first")]
    retained = records(directory)
    attempts = {r.data["status"]: r.data for r in retained if r.kind == "cloud-request"}
    first_attempt, withheld_attempt = attempts["succeeded"], attempts["failed"]
    assert read_bytes(directory / first_attempt["response"]["path"]) == first
    assert withheld_attempt["response"] is None
    error = next(r.data for r in retained if r.kind == "cloud-generation-error")
    assert error["failure_type"] == "ValueError"
    assert result.counts["utterances"] == 1
    projected = summary(directory)["projection"]["file"]
    assert b"Keep this projection." in read_bytes(directory / projected)
    assert scopes and not any(p.exists() for p in scopes)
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
    result = provide(request.with_values({"routing.model": "openrouter:microsoft/mai-transcribe-2", "features.timestamps": timing, "hints.languages": ('en',)}), store=store, policy=policy,
                     runner=TransportTools(duration=retained['audio_seconds']), http_transport=transport)
    assert result.status.processing is Processing.SUCCEEDED, result.to_dict()
    assert result.counts['words'] == 18
    assert calls[0]['response_format'] == retained['response_format']
    assert calls[0]['timestamp_granularities'] == retained['granularities']
    assert {key: calls[0][key] for key in retained['request']} == retained['request']
    directory = Path(request["output.bundle_dir"])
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


def test_unqualified_route_stays_chunk_timed(context):
    raw = response("word-timing")
    raw.pop("model")
    raw.pop("provider")
    request, policy, store = context
    request = request.with_values({"routing.model": "openrouter:example/predecessor"})
    result = provide(request, store=store, policy=policy, runner=TransportTools(duration=1), http_transport=Transport([
        HTTPResponse(200, json.dumps(raw).encode(), headers={"x-generation-id": "gen-timing"})]))
    directory = Path(request["output.bundle_dir"])
    assert result.status.processing is Processing.SUCCEEDED and result.counts["words"] == 0
    enriched = next(r.data for r in records(directory) if r.kind == "cloud-generation-inference")
    assert enriched["timing_observations"][0]["status"] == "unqualified"
    assert enriched["timing_observations"][0]["reported_model"] == DATED_MODEL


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


