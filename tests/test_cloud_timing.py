import copy
import json
from dataclasses import replace
from pathlib import Path

import pytest

from ai_transcribe.evidence import read_bytes
from ai_transcribe import catalog
from ai_transcribe.catalog.presets import OPENROUTER_MAI_2, StructuredTimingQualification
from ai_transcribe.cloud import HTTPResponse
from ai_transcribe.cloud_timing import TimingObservation, normalize
from ai_transcribe.domain import Processing, SampleClock, Sha256, TimingOrigin
from ai_transcribe.evidence import verify_bundle
from ai_transcribe.provider import ProviderQuery, provide
from ai_transcribe.resolution import PlanRequest, RoutePlan, resolve_plan
from test_media_stages import FakeTools
from test_project import end, fixture, projection, start
from test_provider_surface import context, records, summary

FIXTURES = Path(__file__).parent / 'fixtures/cloud'


def response(name):
    return json.loads(read_bytes(FIXTURES / f'{name}.json'))


def qualified(granularities=('segment', 'word')):
    name = 'word-timing' if 'word' in granularities else 'segments-only'
    qualification = StructuredTimingQualification(
        OPENROUTER_MAI_2.model, 'azure', 'verbose_json', granularities,
        OPENROUTER_MAI_2.model, 'Azure', '2026-10-05', f'tests/fixtures/cloud/{name}.json',
        str(Sha256.of(read_bytes(FIXTURES / f'{name}.json'))), {'azure': {'diarization': {'enabled': True}}})
    return replace(OPENROUTER_MAI_2, structured_timing=qualification)


def install_qualification(monkeypatch, granularities=('segment', 'word')):
    candidate = qualified(granularities)
    original = catalog.cloud_candidates
    monkeypatch.setattr(catalog, 'cloud_candidates', lambda: tuple(
        candidate if row.model == candidate.model and row.backend == candidate.backend else row
        for row in original()))
    return candidate


def test_every_timing_qualification_matches_the_options_its_route_forwards():
    # Rejects a catalog qualification whose route forwards another shape, which could never accept timing.
    from ai_transcribe.cloud_timing import provider_options

    qualified_rows = [row for row in catalog.cloud_candidates() if row.structured_timing]
    assert qualified_rows
    for row in qualified_rows:
        assert provider_options(row) == dict(row.structured_timing.provider_options), row.model


@pytest.mark.parametrize('model', ['elevenlabs/scribe-v2', 'elevenlabs/scribe-v2-medical'])
def test_live_scribe_fixtures_qualify_native_words_and_reject_supplier_substitution(model):
    from ai_transcribe.catalog.presets import builtin_candidate

    candidate = builtin_candidate(model)
    qualification = candidate.structured_timing
    path = Path(__file__).parents[1] / qualification.fixture
    retained = path.read_bytes()
    assert str(Sha256.of(retained)) == qualification.fixture_sha256
    live = json.loads(retained)
    assert live['provenance'] == 'live-synthetic-speech' and live['http_status'] == 200
    assert live['generation']['model'] == qualification.reported_model
    assert live['generation']['provider_name'] == qualification.reported_provider
    plan, _ = fixture()
    chunk = replace(plan.chunks[0], input_end=live['audio_seconds'], core_end=live['audio_seconds'])
    identity = {'model': qualification.reported_model, 'provider': qualification.reported_provider}
    native, timing = normalize(candidate, live['response'], chunk, identity=identity)
    assert timing.status == 'accepted' and timing.basis is TimingOrigin.CLOUD_WORD
    assert len(native[0]['words']) == 18 and native[0]['words'][0]['confidence'] > 0
    _, timing = normalize(candidate, live['response'], chunk,
                          identity={**identity, 'provider': 'Another provider'})
    assert timing.status == 'degraded' and timing.reason == 'reported-provider-substitution'


@pytest.mark.parametrize('name,grains,origin,reason', [
    ('word-timing', ('segment', 'word'), TimingOrigin.CLOUD_WORD, None),
    ('segments-only', ('segment',), TimingOrigin.CLOUD_SEGMENT, None),
    ('segments-only', ('segment', 'word'), TimingOrigin.CLOUD_SEGMENT, 'missing-or-invalid-words'),
    ('missing-fields', ('segment', 'word'), TimingOrigin.CHUNK_ONLY, 'missing-or-invalid-segments'),
    ('out-of-range', ('segment', 'word'), TimingOrigin.CLOUD_SEGMENT, 'out-of-range-words'),
    ('provider-substitution', ('segment', 'word'), TimingOrigin.CHUNK_ONLY, 'reported-provider-substitution'),
])
def test_recorded_timing_is_projected_or_explicitly_degraded(context, monkeypatch, name, grains, origin, reason):
    request, policy, store = context
    candidate = install_qualification(monkeypatch, grains)
    request = replace(request, engine='openrouter', model=candidate.model, timing=grains[-1])
    tools = FakeTools(duration=1)
    tools.decode_offset = 4
    body = read_bytes(FIXTURES / f'{name}.json')
    calls = []
    class Transport:
        def __call__(self, payload):
            calls.append(json.loads(payload.body))
            return HTTPResponse(200, body, headers={'x-generation-id': 'gen-example'})
        def generation(self, identifier, *, timeout):
            return HTTPResponse(200, json.dumps({'data': {'id': identifier, 'api_type': 'stt',
                'model': response(name)['model'], 'provider_name': response(name)['provider']}}).encode())
    result = provide(request, store=store, policy=policy, runner=tools, http_transport=Transport())
    assert result.status.processing is Processing.SUCCEEDED, result.to_dict()
    assert result.status.result_kind.value == ("partial" if reason else "nonempty")
    assert calls[0]['response_format'] == 'verbose_json'
    assert calls[0]['timestamp_granularities'] == list(grains)
    assert calls[0]['provider'] == {'options': {'azure': {'diarization': {'enabled': True}}}}
    directory = Path(request.bundle_dir)
    record = next(row for row in records(directory) if row.kind == 'cloud-generation-inference').data['requests'][0]
    timing = TimingObservation.from_dict(record['timing'])
    assert timing.basis is origin and timing.reason == reason
    assert timing.status == ('degraded' if reason else 'accepted')
    assert timing.provider_options == {'azure': {'diarization': {'enabled': True}}}
    assert 'requested_provider' not in record
    assert record['provider_options'] == calls[0]['provider']['options']
    assert timing.reported_provider == response(name)['provider']
    assert timing.requested_model == timing.reported_model == candidate.model
    assert timing.qualification['fixture_sha256'] == candidate.structured_timing.fixture_sha256
    assert read_bytes(directory / record['response']['path']) == body
    data = summary(directory)
    origins = [origin.value]
    if origin is TimingOrigin.CLOUD_WORD:
        origins.append(TimingOrigin.CLOUD_WORD_DERIVED.value)
    assert data['projection']['timing_origins'] == sorted(origins)
    rows = [json.loads(line) for line in read_bytes(directory / data['projection']['file']).splitlines()]
    utterance = next(row for row in rows if row['kind'] == 'utterance')
    assert utterance['text'] == 'Hello lake.'
    assert utterance['start'] == (4 if origin is TimingOrigin.CHUNK_ONLY else 4.1)
    assert utterance['end'] == (5 if origin is TimingOrigin.CHUNK_ONLY else 4.9)
    assert len(utterance['words']) == (2 if origin is TimingOrigin.CLOUD_WORD else 0)
    assert utterance['timing_origin'] == (TimingOrigin.CLOUD_WORD_DERIVED.value
                                         if origin is TimingOrigin.CLOUD_WORD else origin.value)
    assert verify_bundle(directory) == ()


def test_long_word_timed_job_keeps_native_words_beyond_the_untimed_lookup_cap(context, monkeypatch):
    """Each confirmed chunk of a word-timed job keeps native words, not only the first 64 lookups."""
    monkeypatch.setattr('ai_transcribe.cloud_generation._next_query', 0.0)
    monkeypatch.setattr('ai_transcribe.cloud_generation.time.sleep', lambda _: None)
    request, policy, store = context
    candidate = install_qualification(monkeypatch)
    request = replace(request, engine='openrouter', model=candidate.model, timing='word', region_seconds=2)
    body, served, dispatches, lookups = read_bytes(FIXTURES / 'word-timing.json'), response('word-timing'), [], []
    class Transport:
        def __call__(self, payload):
            dispatches.append(payload)
            return HTTPResponse(200, body, headers={'x-generation-id': f'gen-example-{len(dispatches)}'})
        def generation(self, identifier, *, timeout):
            lookups.append(identifier)
            return HTTPResponse(200, json.dumps({'data': {'id': identifier, 'api_type': 'stt',
                'model': served['model'], 'provider_name': served['provider']}}).encode())
    result = provide(request, store=store, policy=policy, runner=FakeTools(duration=65 * 2), http_transport=Transport())
    assert result.status.processing is Processing.SUCCEEDED, result.to_dict()
    requests = next(row for row in records(Path(request.bundle_dir))
                    if row.kind == 'cloud-generation-inference').data['requests']
    reasons = [TimingObservation.from_dict(r['timing']).reason for r in requests]
    assert reasons == [None] * 65
    assert len(set(lookups)) == 65


def late_metadata_job(context, monkeypatch, timing, missing):
    """Run a one-chunk job whose generation lookup returns 404 `missing` times, on a fake clock."""
    from ai_transcribe import cloud_generation
    now = [0.0]
    def sleep(seconds):
        now[0] += seconds
    class Lookup(cloud_generation.GenerationLookup):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, sleep=sleep, clock=lambda: now[0], **kwargs)
    monkeypatch.setattr(cloud_generation, 'GenerationLookup', Lookup)
    monkeypatch.setattr(cloud_generation, '_next_query', 0.0)
    request, policy, store = context
    candidate = install_qualification(monkeypatch)
    request = replace(request, engine='openrouter', model=candidate.model, timing=timing)
    tools = FakeTools(duration=1)
    tools.decode_offset = 4
    body, served, lookups = read_bytes(FIXTURES / 'word-timing.json'), response('word-timing'), []
    class Transport:
        def __call__(self, payload):
            return HTTPResponse(200, body, headers={'x-generation-id': 'gen-example'})
        def generation(self, identifier, *, timeout):
            lookups.append(now[0])
            if len(lookups) <= missing:
                return HTTPResponse(404, b'{"error": {"code": 404}}')
            return HTTPResponse(200, json.dumps({'data': {'id': identifier, 'api_type': 'stt',
                'model': served['model'], 'provider_name': served['provider']}}).encode())
    result = provide(request, store=store, policy=policy, runner=tools, http_transport=Transport())
    assert result.status.processing is Processing.SUCCEEDED, result.to_dict()
    requests = next(row for row in records(Path(request.bundle_dir))
                    if row.kind == 'cloud-generation-inference').data['requests']
    return requests[0], lookups


def test_word_timed_job_keeps_native_words_when_generation_metadata_arrives_late(context, monkeypatch):
    """A word-timed chunk keeps native words when its generation record appears after five 404 lookups."""
    # Rejects stopping that ID at three lookups, which leaves its identity unconfirmed and the chunk chunk-only.
    record, lookups = late_metadata_job(context, monkeypatch, 'word', missing=5)
    timing = TimingObservation.from_dict(record['timing'])
    assert timing.status == 'accepted' and timing.basis is TimingOrigin.CLOUD_WORD, timing
    assert record['generation']['state'] == 'available'
    assert len(lookups) == 6 and lookups[-1] < 20


def test_untimed_job_stops_a_missing_generation_lookup_after_three_attempts(context, monkeypatch):
    """An untimed job does not wait on late generation metadata beyond three lookups per ID."""
    # Rejects extending the missing-record window to jobs whose transcript does not depend on it.
    record, lookups = late_metadata_job(context, monkeypatch, 'any', missing=5)
    assert record['generation']['state'] == 'unavailable'
    assert len(lookups) == 3


@pytest.mark.parametrize('change,reason', [
    (lambda r: r['words'][0].update(start=-.1), 'out-of-range-words'),
    (lambda r: r['words'][0].update(start=True), 'out-of-range-words'),
    (lambda r: r['words'][0].update(end=float('nan')), 'out-of-range-words'),
    (lambda r: r['words'][0].update(end=10**1000), 'out-of-range-words'),
    (lambda r: r['words'].reverse(), 'nonmonotonic-words'),
    (lambda r: r['words'][1].update(word='wrong'), 'inconsistent-word-segment-text'),
    (lambda r: r['segments'][0].update(text='wrong'), 'inconsistent-segments-text'),
    (lambda r: r['segments'][0].update(start=.3), 'inconsistent-word-segment-timing'),
    (lambda r: r.update(model='example/substitute'), 'reported-model-substitution'),
    (lambda r: r.pop('provider'), 'missing-reported-provider'),
    (lambda r: r.pop('model'), 'missing-reported-model'),
    (lambda r: r.update(words={}), 'missing-or-invalid-words'),
    (lambda r: r.update(segments={}), 'missing-or-invalid-segments'),
])
def test_contradictions_retain_valid_segments_or_chunk_text(change, reason):
    plan, _ = fixture()
    raw = copy.deepcopy(response('word-timing'))
    change(raw)
    native, timing = normalize(qualified(), raw, plan.chunks[0], identity=raw)
    assert timing.status == 'degraded' and timing.reason == reason
    if reason in ('inconsistent-segments-text', 'reported-model-substitution', 'missing-reported-provider',
                  'missing-reported-model', 'missing-or-invalid-segments'):
        assert timing.basis is TimingOrigin.CHUNK_ONLY
        assert native == [{'text':'wrong' if reason == 'inconsistent-segments-text' else 'Hello lake.',
                           'words':[], 'word_joiner':' '}]
    else:
        assert timing.basis is TimingOrigin.CLOUD_SEGMENT
        assert native[0]['text'] == 'Hello lake.' and native[0]['words'] == []
        assert native[0]['segment_timing_origin'] == 'cloud-segment'


def test_qualified_word_midpoints_use_source_clock_and_overlap_ownership():
    plan, speech_map = fixture(clock=SampleClock(-2, .02))
    a, b = plan.chunks
    rows = []
    for chunk, offset in ((a, 0), (b, 1)):
        raw = {'text':'left boundary right', 'model':OPENROUTER_MAI_2.model, 'provider':'Azure',
               'words':[{'word':text, 'start':left-offset, 'end':right-offset} for text,left,right in
                        [('left',1.5,1.9),('boundary',1.9,2.1),('right',2.4,2.6)]]}
        native, timing = normalize(qualified(('word',)), raw, chunk, identity=raw)
        assert timing.status == 'accepted'
        rows.extend([start(chunk), *[{'record':'segment', 'chunk':{'id':chunk.id}, 'native':n} for n in native], end(chunk)])
    result = projection(plan, speech_map, rows)
    words = [word for utterance in result.utterances for word in utterance.words]
    assert [word.text for word in words] == ['left', 'boundary', 'right']
    assert [word.start for word in words] == pytest.approx([1, 1.8, 2.8])
    assert all(word.timing_origin is TimingOrigin.CLOUD_WORD for word in words)
    assert all(utterance.timing_origin is TimingOrigin.CLOUD_WORD_DERIVED for utterance in result.utterances)


@pytest.mark.parametrize('with_segments', [False, True])
def test_provider_segment_intervals_are_distinct_from_projected_cloud_word_bounds(with_segments):
    plan, speech_map = fixture()
    chunk = plan.chunks[0]
    raw = response('word-timing')
    if with_segments:
        raw['segments'][0].update(start=0, end=1)
    else:
        raw.pop('segments')
    grains = ('segment', 'word') if with_segments else ('word',)
    native, timing = normalize(qualified(grains), raw, chunk, identity=raw)
    assert timing.status == 'accepted'
    assert native[0]['segment_timing_origin'] == (TimingOrigin.CLOUD_SEGMENT.value if with_segments
                                                 else TimingOrigin.CLOUD_WORD_DERIVED.value)
    if with_segments:
        assert (native[0]['start'], native[0]['end']) == (0, 1)
    else:
        assert 'start' not in native[0] and 'end' not in native[0]
    result = projection(plan, speech_map, [start(chunk),
        {'record':'segment', 'chunk':{'id':chunk.id}, 'native':native[0]}, end(chunk)])
    utterance = result.utterances[0]
    assert utterance.timing_origin is TimingOrigin.CLOUD_WORD_DERIVED
    assert (utterance.start, utterance.end) == (5.1, 5.9)
    assert utterance.start == utterance.words[0].start and utterance.end == utterance.words[-1].end
    assert all(word.timing_origin is TimingOrigin.CLOUD_WORD for word in utterance.words)


def test_segment_only_cloud_overlap_is_retained_and_flagged():
    plan, speech_map = fixture()
    chunk = plan.chunks[1]
    raw = {'text':'Hello lake.', 'model':OPENROUTER_MAI_2.model, 'provider':'Azure',
           'segments':[{'text':'Hello lake.', 'start':0, 'end':2}]}
    native, timing = normalize(qualified(('segment',)), raw, chunk, identity=raw)
    result = projection(plan, speech_map, [start(chunk), {'record':'segment', 'chunk':{'id':chunk.id}, 'native':native[0]}, end(chunk)])
    assert timing.status == 'accepted'
    assert result.utterances[0].timing_origin is TimingOrigin.CLOUD_SEGMENT
    assert result.utterances[0].start == 6
    assert any(flag.reason.startswith('unresolved-overlap') for flag in result.flags)


def test_aggregator_timestamp_flag_and_unqualified_fields_are_never_timing(context, monkeypatch):
    request, policy, store = context
    original = catalog.cloud_candidates
    monkeypatch.setattr(catalog, 'cloud_candidates', lambda: tuple(replace(row,
        structured_timing=None, capabilities=replace(row.capabilities, timestamps=True)) if row.backend == 'openrouter' else row
        for row in original()))
    explicit = PlanRequest(ProviderQuery(1, timing='word'), route=f'openrouter:{OPENROUTER_MAI_2.model}')
    assert not RoutePlan.from_dict(resolve_plan(explicit, policy).data).routes
    accepted = replace(request, engine='openrouter', model=OPENROUTER_MAI_2.model, timing='word')
    assert accepted.timing == 'word'
    request = replace(request, engine='openrouter', model=OPENROUTER_MAI_2.model)
    calls=[]
    def transport(payload):
        calls.append(json.loads(payload.body))
        return HTTPResponse(200, read_bytes(FIXTURES/'word-timing.json'))
    result = provide(request, store=store, policy=policy, runner=FakeTools(duration=1), http_transport=transport)
    assert result.status.processing is Processing.SUCCEEDED
    assert calls[0]['response_format'] == 'verbose_json'
    assert calls[0]['timestamp_granularities'] == ['segment', 'word']
    assert calls[0]['provider'] == {'options': {'azure': {'diarization': {'enabled': True}}}}
    assert summary(Path(request.bundle_dir))['projection']['timing_origins'] == ['chunk-only']


def test_segment_qualification_does_not_advertise_words(context, monkeypatch):
    request, policy, _ = context
    candidate = install_qualification(monkeypatch, ('segment',))
    for timing, eligible in (('word', False), ('segment', True)):
        resolved = resolve_plan(PlanRequest(ProviderQuery(1, timing=timing), route=f'openrouter:{candidate.model}'), policy)
        plan = RoutePlan.from_dict(resolved.data)
        assert bool(plan.routes) is eligible
    accepted = replace(request, engine='openrouter', model=candidate.model, timing='word')
    assert accepted.timing == 'word'
    assert replace(request, engine='openrouter', model=candidate.model, timing='segment')


def test_direct_diarized_segment_request_requires_diarization(context):
    request, _, _ = context
    with pytest.raises(ValueError, match='cannot honor'):
        replace(request, engine='openai', model='gpt-4o-transcribe-diarize', timing='segment')
    assert replace(request, engine='openai', model='gpt-4o-transcribe-diarize', timing='segment', diarization=True)


def planned_routes(context, **options):
    """Run a job without a usable transport and return its planned route IDs and plan query."""
    from ai_transcribe.cloud import TransportUnavailable
    request, policy, store = context
    request = replace(request, **options)
    def unavailable(payload):
        raise TransportUnavailable
    provide(request, store=store, policy=policy, runner=FakeTools(duration=1), http_transport=unavailable)
    plan = next(row for row in records(Path(request.bundle_dir)) if row.kind == 'route-plan').data
    return [entry['route']['id'] for entry in plan['routes']], plan['request']['query']


@pytest.mark.parametrize('timing', ['segment', 'word'])
def test_timed_plan_skips_mai_when_its_forwarded_shape_has_no_timing_qualification(context, timing):
    """A timed job that withholds MAI diarization plans routes whose forwarded shape qualifies native timing."""
    # Rejects planning MAI first, whose azure: {} request the qualification never accepts, leaving chunk-only text.
    routes, query = planned_routes(context, timing=timing, cloud_text={'mai_diarization': False})
    assert routes == ['openai:whisper-1']
    assert query['mai_diarization'] is False


@pytest.mark.parametrize('options', [{}, {'features': {'speakers': 'optional'}, 'cloud_text': {'mai_diarization': False}}])
def test_timed_plan_keeps_mai_when_its_forwarded_shape_qualifies(context, options):
    """MAI stays first while it forwards diarization, by default or because a speaker request applies on it."""
    # Rejects dropping MAI for a shape that qualifies, or a plan query whose bytes change without the setting.
    routes, query = planned_routes(context, timing='segment', **options)
    assert routes == ['openrouter:microsoft/mai-transcribe-2', 'openai:whisper-1']
    assert query.get('mai_diarization', 'absent') == ('absent' if not options else False)


def test_explicit_mai_segment_request_without_diarization_is_invalid():
    """An explicit MAI route cannot honor segment timestamps when its request withholds diarization."""
    # Rejects reaching acquisition with a route whose timing would be unqualified for the shape it forwards.
    from ai_transcribe.domain import ErrorCode, ProviderFailure
    from ai_transcribe.surface import _request
    explicit = {'source': 'example.wav', 'bundle_dir': 'example-bundle', 'engine': 'openrouter',
                'model': OPENROUTER_MAI_2.model, 'cloud_text': {'mai_diarization': False}}
    with pytest.raises(ProviderFailure) as refused:
        _request({**explicit, 'timing': 'segment'})
    assert refused.value.problem.code is ErrorCode.INVALID_REQUEST
    assert 'mai-transcribe-2 cannot honor --timestamps' in refused.value.problem.message
    assert _request({**explicit, 'timing': 'word'}).timing == 'word'
    assert _request({**explicit, 'timing': 'segment', 'diarization': True}).timing == 'segment'


def test_429_is_retained_typed_unavailability_after_bounded_retries(context, monkeypatch):
    request, policy, store = context
    candidate = install_qualification(monkeypatch)
    request=replace(request, engine='openrouter', model=candidate.model, timing='word')
    calls=[]
    body=read_bytes(FIXTURES/'rate-limited.json')
    def transport(payload):
        calls.append(payload)
        return HTTPResponse(429, body)
    result=provide(request, store=store, policy=policy, runner=FakeTools(duration=1), http_transport=transport)
    assert result.status.processing is Processing.UNAVAILABLE and len(calls) == 3
    directory=Path(request.bundle_dir)
    record=next(row for row in records(directory) if row.kind == 'cloud-request')
    timing=TimingObservation.from_dict(record.data['timing'])
    assert timing.status == 'unavailable' and timing.reason == 'http-429'
    assert read_bytes(directory/record.data['response']['path']) == body
    assert verify_bundle(directory) == ()


@pytest.mark.parametrize('changes', [
    {'response_format':'json'}, {'granularities':('word','word')}, {'granularities':('speaker',)},
    {'reported_provider':''}, {'fixture':'../response.json'}, {'fixture_sha256':'invalid'},
])
def test_qualification_requires_complete_catalog_coordinates(changes):
    with pytest.raises(ValueError):
        replace(qualified().structured_timing, **changes)
    with pytest.raises(ValueError):
        replace(qualified(), model='example/other-model')


def test_live_qualification_refusal_replays_offline(context):
    request, policy, store = context
    retained = response('mai-qualification-429')
    candidate = catalog.presets.OPENROUTER_MAI_2
    request = replace(request, engine='openrouter', model=candidate.model)
    calls=[]
    body=json.dumps(retained['response']).encode()
    def transport(payload):
        calls.append(payload)
        return HTTPResponse(retained['http_status'], body)
    result=provide(request, store=store, policy=policy,
                   runner=FakeTools(duration=retained['audio_seconds']), http_transport=transport)
    assert result.status.processing is Processing.UNAVAILABLE and len(calls) == 3
    record=next(row for row in records(Path(request.bundle_dir)) if row.kind == 'cloud-request')
    timing=TimingObservation.from_dict(record.data['timing'])
    assert timing.status == 'unavailable' and timing.reason == 'http-429'
    assert timing.qualification['observed_on'] == '2026-10-06'
    assert candidate.timing_qualification_attempt['observed_on'] == '2026-10-05'



def test_timing_observation_reads_historical_provider_label_as_forwarded_options():
    original = {
        "status": "unqualified", "basis": "chunk-only", "reason": "route-not-qualified",
        "requested_model": "microsoft/mai-transcribe-2", "requested_provider": "azure",
        "reported_model": None, "reported_provider": None, "qualification": None,
    }
    observed = TimingObservation.from_dict(original)
    assert observed.provider_options == {"azure": {}}
    assert "requested_provider" not in observed.to_dict()


def test_response_identity_cannot_qualify_timing_without_lookup():
    plan, _ = fixture()
    raw = response('word-timing')
    native, timing = normalize(qualified(), raw, plan.chunks[0], identity={})
    assert timing.status == 'degraded' and timing.reason == 'missing-reported-provider'
    assert timing.reported_model is None and timing.reported_provider is None
    assert all(not row['words'] for row in native)
    with pytest.raises(TypeError, match='identity'):
        normalize(qualified(), raw, plan.chunks[0])
