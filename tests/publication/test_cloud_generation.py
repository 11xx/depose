import json
from dataclasses import replace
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


def test_unqualified_route_stays_chunk_timed(context):
    raw = response("word-timing")
    raw.pop("model")
    raw.pop("provider")
    request, policy, store = context
    request = replace(request, engine='openrouter', model='example/predecessor')
    result = provide(request, store=store, policy=policy, runner=TransportTools(duration=1), http_transport=Transport([
        HTTPResponse(200, json.dumps(raw).encode(), headers={"x-generation-id": "gen-timing"})]))
    directory = Path(request.bundle_dir)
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


