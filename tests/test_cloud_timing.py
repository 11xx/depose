import copy
import json
from dataclasses import replace
from pathlib import Path

import pytest

from ai_transcribe.evidence import read_bytes
from ai_transcribe import catalog
from support.catalog import OPENROUTER_MAI_2
from ai_transcribe.cloud import HTTPResponse
from ai_transcribe.cloud_timing import TimingObservation, normalize
from ai_transcribe.domain import ErrorCode, Processing, ProviderFailure, SampleClock, Sha256, TimingOrigin
from ai_transcribe.evidence import verify_bundle
from ai_transcribe.provider import provide
from ai_transcribe.resolution import RoutePlan, resolve_plan
from ai_transcribe.surface import admit
from support.media_stages import FakeTools
from support.project import end, fixture, projection, start
from support.provider_surface import records, summary
from support.cloud_timing import FIXTURES, response, qualified
import support
from support import catalog as synthetic


def install_qualification(monkeypatch, granularities=('segment', 'word')):
    candidate = qualified(granularities)
    original = catalog.cloud_candidates
    monkeypatch.setattr(catalog, 'cloud_candidates', lambda: tuple(
        candidate if row.model == candidate.model and row.backend == candidate.backend else row
        for row in original()))
    return candidate


@pytest.mark.parametrize('model', ['elevenlabs/scribe-v2', 'elevenlabs/scribe-v2-medical'])
def test_live_scribe_fixtures_qualify_native_words_and_reject_supplier_substitution(model):
    from ai_transcribe.catalog.presets import builtin_candidate

    candidate = builtin_candidate(model)
    qualification = candidate.structured_timing
    path = support.REPOSITORY / qualification.fixture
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
    request = request.with_values({"routing.model": f"openrouter:{candidate.model}", "features.timestamps": grains[-1]})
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
    directory = Path(request["output.bundle_dir"])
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


@pytest.mark.usefixtures("mocked_wait", "isolated_lookup_clock")
@pytest.mark.landing_cases("private")
@pytest.mark.parametrize("retention", ["private", "retained"])
def test_long_word_timed_job_keeps_native_words_beyond_the_untimed_lookup_cap(context, monkeypatch, tmp_path, retention):
    """Each confirmed chunk of a word-timed job keeps native words, not only the first 64 lookups."""
    monkeypatch.setattr('ai_transcribe.cloud_generation._next_query', 0.0)
    monkeypatch.setattr('ai_transcribe.cloud_generation.time.sleep', lambda _: None)
    request, policy, store = context
    candidate = install_qualification(monkeypatch)
    request = request.with_values({"routing.model": f"openrouter:{candidate.model}", "features.timestamps": 'word', "audio.chunk_seconds": 2})
    body, served, dispatches, lookups = read_bytes(FIXTURES / 'word-timing.json'), response('word-timing'), [], []
    class Transport:
        def __call__(self, payload):
            dispatches.append(payload)
            return HTTPResponse(200, body, headers={'x-generation-id': f'gen-example-{len(dispatches)}'})
        def generation(self, identifier, *, timeout):
            lookups.append(identifier)
            return HTTPResponse(200, json.dumps({'data': {'id': identifier, 'api_type': 'stt',
                'model': served['model'], 'provider_name': served['provider']}}).encode())
    if retention == "private":
        from ai_transcribe.surface import execute_private

        private = request.with_values({"output.retention": "none", "output.bundle_dir": None})
        result = execute_private(private, tmp_path, policy=policy, runner=FakeTools(duration=65 * 2),
                                 http_transport=Transport())
        assert result.attempt.status.processing is Processing.SUCCEEDED, result.attempt.problems
        requests = result.inference.data["requests"]
    else:
        result = provide(request, store=store, policy=policy, runner=FakeTools(duration=65 * 2), http_transport=Transport())
        assert result.status.processing is Processing.SUCCEEDED, result.to_dict()
        requests = next(row for row in records(Path(request["output.bundle_dir"]))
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
    class Lookup(cloud_generation.GenerationLookupStage):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, sleep=sleep, clock=lambda: now[0], **kwargs)
    monkeypatch.setattr(cloud_generation, 'GenerationLookupStage', Lookup)
    monkeypatch.setattr(cloud_generation, '_next_query', 0.0)
    request, policy, store = context
    candidate = install_qualification(monkeypatch)
    request = request.with_values({"routing.model": f"openrouter:{candidate.model}", "features.timestamps": timing})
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
    requests = next(row for row in records(Path(request["output.bundle_dir"]))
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
    record, lookups = late_metadata_job(context, monkeypatch, 'chunk', missing=5)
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


@pytest.mark.parametrize("change,reason,basis", [
    ({"segments": ["Hello lake."]}, "invalid-segments-text", TimingOrigin.CHUNK_ONLY),
    ({"words": []}, "missing-or-invalid-words", TimingOrigin.CLOUD_SEGMENT),
    ({"words": [{"word": " ", "start": 0, "end": 1}]}, "invalid-words-text", TimingOrigin.CLOUD_SEGMENT),
    ({"words": [{"word": "Hello", "start": 0, "end": "1"}]}, "out-of-range-words", TimingOrigin.CLOUD_SEGMENT),
    ({"words": [{"word": "Hello", "start": 0, "end": 1},
                {"word": "lake.", "start": .5, "end": .9}]}, "nonmonotonic-words", TimingOrigin.CLOUD_SEGMENT),
    ({"words": [{"word": "Hello", "start": .1, "end": .4},
                {"word": "lake.", "start": .05, "end": .9}]}, "nonmonotonic-words", TimingOrigin.CLOUD_SEGMENT),
    ({"provider": "Another provider"}, "reported-provider-conflict", TimingOrigin.CHUNK_ONLY),
    ({"words": [{"word": 1, "start": 0, "end": 1}]}, "invalid-words-text", TimingOrigin.CLOUD_SEGMENT),
])
def test_invalid_supplier_timing_keeps_text_without_claiming_untrusted_words(change, reason, basis):
    plan, _ = fixture()
    raw = response("word-timing")
    native, timing = normalize(qualified(), {**raw, **change}, plan.chunks[0], identity=raw)
    assert (timing.status, timing.reason, timing.basis) == ("degraded", reason, basis)
    row, = native
    assert row["text"] == raw["text"] and row["words"] == []


def test_blank_segments_cannot_supply_required_timing():
    plan, _ = fixture()
    raw = response("word-timing")
    native, timing = normalize(qualified(), {**raw, "segments": [{"text": " "}]}, plan.chunks[0], identity=raw)
    assert timing.status == "degraded" and timing.reason == "missing-or-invalid-segments"
    assert timing.basis is TimingOrigin.CHUNK_ONLY and native == []


def test_word_qualification_accepts_point_words_with_or_without_segment_evidence():
    plan, _ = fixture()
    raw = response("word-timing")
    raw["words"][0]["end"] = raw["words"][0]["start"]
    raw["words"][1]["start"] = raw["words"][0]["start"]
    candidate = qualified(("word",))
    native, timing = normalize(candidate, raw, plan.chunks[0], identity=raw)
    assert timing.status == "accepted"
    assert native[0]["segment_timing_origin"] == TimingOrigin.CLOUD_SEGMENT.value
    assert native[0]["words"] == raw["words"]

    for segments in (None, []):
        native, timing = normalize(candidate, {**raw, "segments": segments}, plan.chunks[0], identity=raw)
        assert timing.status == "accepted"
        assert native[0]["segment_timing_origin"] == TimingOrigin.CLOUD_WORD_DERIVED.value
        assert native[0]["words"] == raw["words"]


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
    explicit = resolve_plan(policy.with_values({"features.timestamps": 'word'}), 1, route=f'openrouter:{OPENROUTER_MAI_2.model}')
    assert not RoutePlan.from_dict(explicit.data).routes
    assert admit(request.with_values({"routing.model": f"openrouter:{OPENROUTER_MAI_2.model}", "features.timestamps": 'word'}))
    request = request.with_values({"routing.model": f"openrouter:{OPENROUTER_MAI_2.model}"})
    calls=[]
    def transport(payload):
        calls.append(json.loads(payload.body))
        return HTTPResponse(200, read_bytes(FIXTURES/'word-timing.json'))
    result = provide(request, store=store, policy=policy, runner=FakeTools(duration=1), http_transport=transport)
    assert result.status.processing is Processing.SUCCEEDED
    assert calls[0]['response_format'] == 'verbose_json'
    assert calls[0]['timestamp_granularities'] == ['segment', 'word']
    assert calls[0]['provider'] == {'options': {'azure': {'diarization': {'enabled': True}}}}
    assert summary(Path(request["output.bundle_dir"]))['projection']['timing_origins'] == ['chunk-only']


def test_segment_qualification_does_not_advertise_words(context, monkeypatch):
    request, policy, _ = context
    candidate = install_qualification(monkeypatch, ('segment',))
    for timing, eligible in (('word', False), ('segment', True)):
        resolved = resolve_plan(policy.with_values({"features.timestamps": timing}), 1, route=f'openrouter:{candidate.model}')
        plan = RoutePlan.from_dict(resolved.data)
        assert bool(plan.routes) is eligible
    for timing in ('word', 'segment'):
        assert admit(request.with_values({"routing.model": f"openrouter:{candidate.model}", "features.timestamps": timing}))


def test_direct_diarized_segment_request_requires_diarization(context):
    request, _, _ = context
    timed = request.with_values({"routing.model": "openai:example-speakers", "features.timestamps": 'segment'})
    with pytest.raises(ProviderFailure, match='cannot honor'):
        admit(timed)
    assert admit(timed.with_values({"features.speakers": "require"}))


def planned_routes(context, values):
    """Run a job without a usable transport and return the route IDs its recorded plan takes in order."""
    from ai_transcribe.cloud import TransportUnavailable
    request, policy, store = context
    request = request.with_values(values)
    def unavailable(payload):
        raise TransportUnavailable
    provide(request, store=store, policy=policy, runner=FakeTools(duration=1), http_transport=unavailable)
    plan = next(row for row in records(Path(request["output.bundle_dir"])) if row.kind == 'route-plan').data
    return [entry['route']['id'] for entry in plan['routes']]


@pytest.mark.parametrize('timing', ['segment', 'word'])
def test_timed_plan_skips_mai_when_its_forwarded_shape_has_no_timing_qualification(context, timing):
    """A timed job that withholds MAI diarization plans routes whose forwarded shape qualifies native timing."""
    # Rejects planning MAI first, whose azure: {} request the qualification never accepts, leaving chunk-only text.
    assert planned_routes(context, {"features.timestamps": timing, "cloud.mai_diarization": False}) == ['openai:example-timed']


@pytest.mark.parametrize('values', [{}, {"features.speakers": 'optional', "cloud.mai_diarization": False}])
def test_timed_plan_keeps_mai_when_its_forwarded_shape_qualifies(context, values):
    """MAI stays first while it forwards diarization, by default or because a speaker request applies on it."""
    # Rejects dropping MAI for a shape that qualifies.
    assert planned_routes(context, {"features.timestamps": 'segment', **values}) == [
        'openrouter:microsoft/mai-transcribe-2', 'openai:example-timed']


def test_explicit_mai_segment_request_without_diarization_is_invalid(context):
    """An explicit MAI route cannot honor segment timestamps when its request withholds diarization."""
    # Rejects reaching acquisition with a route whose timing would be unqualified for the shape it forwards.
    request, _, _ = context
    explicit = request.with_values({"routing.model": f"openrouter:{OPENROUTER_MAI_2.model}", "cloud.mai_diarization": False})
    with pytest.raises(ProviderFailure) as refused:
        admit(explicit.with_values({"features.timestamps": 'segment'}))
    assert refused.value.problem.code is ErrorCode.INVALID_REQUEST
    assert 'mai-transcribe-2 cannot honor --timestamps' in refused.value.problem.message
    assert admit(explicit.with_values({"features.timestamps": 'word'}))
    assert admit(explicit.with_values({"features.timestamps": 'segment', "features.speakers": 'require'}))


@pytest.mark.usefixtures("mocked_wait", "isolated_lookup_clock")
def test_429_is_retained_typed_unavailability_after_bounded_retries(context, monkeypatch):
    request, policy, store = context
    candidate = install_qualification(monkeypatch)
    request=request.with_values({"routing.model": f"openrouter:{candidate.model}", "features.timestamps": 'word'})
    calls=[]
    body=read_bytes(FIXTURES/'rate-limited.json')
    def transport(payload):
        calls.append(payload)
        return HTTPResponse(429, body)
    result=provide(request, store=store, policy=policy, runner=FakeTools(duration=1), http_transport=transport)
    assert result.status.processing is Processing.UNAVAILABLE and len(calls) == 3
    directory=Path(request["output.bundle_dir"])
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


@pytest.mark.usefixtures("mocked_wait", "isolated_lookup_clock")
def test_live_qualification_refusal_replays_offline(context):
    request, policy, store = context
    retained = response('mai-qualification-429')
    candidate = synthetic.OPENROUTER_MAI_2
    request = request.with_values({"routing.model": f"openrouter:{candidate.model}"})
    calls=[]
    body=json.dumps(retained['response']).encode()
    def transport(payload):
        calls.append(payload)
        return HTTPResponse(retained['http_status'], body)
    result=provide(request, store=store, policy=policy,
                   runner=FakeTools(duration=retained['audio_seconds']), http_transport=transport)
    assert result.status.processing is Processing.UNAVAILABLE and len(calls) == 3
    record=next(row for row in records(Path(request["output.bundle_dir"])) if row.kind == 'cloud-request')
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
    for status, basis, reason in (
        ("unqualified", TimingOrigin.CHUNK_ONLY, "route-not-qualified"),
        ("accepted", TimingOrigin.CLOUD_SEGMENT, None),
        ("degraded", TimingOrigin.CHUNK_ONLY, "reported-model-substitution"),
        ("unavailable", TimingOrigin.CHUNK_ONLY, "http-429"),
    ):
        observed = TimingObservation.from_dict({**original, "status": status, "basis": basis.value, "reason": reason})
        assert (observed.status, observed.basis, observed.reason) == (status, basis, reason)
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


def test_structured_request_selects_only_the_requested_qualification():
    from ai_transcribe.adapters.openrouter_timing import structured_request

    candidate = qualified()
    base = candidate.structured_timing
    speaker = replace(base, granularities=("segment",), top_level={"diarize": True})
    clean = replace(base, granularities=("word",), provider_options={})
    candidate = replace(candidate, speaker_timing=speaker, clean_timing=clean)

    def shape(grains, **controls):
        return {"response_format": "verbose_json", "timestamp_granularities": grains, **controls}

    option = {"options": {"azure": {"diarization": {"enabled": True}}}}
    default = shape(["segment", "word"], provider=option)
    assert structured_request(candidate) == default
    assert structured_request(candidate, speakers=True, timing="word") == default
    assert structured_request(candidate, speakers=True, timing="segment", mai_diarization=False) == (
        shape(["segment"], provider=option, diarize=True)
    )
    assert structured_request(replace(candidate, speaker_timing=None), speakers=True, timing="segment") == default
    assert structured_request(candidate, clean=True) == shape(["word"])
    assert structured_request(replace(candidate, explicit_only=True)) == {}
    assert structured_request(candidate, mai_diarization=False) == shape(["segment", "word"], provider={"options": {"azure": {}}})
    unqualified = replace(candidate, structured_timing=None, speaker_timing=None, clean_timing=None)
    assert structured_request(unqualified, mai_diarization=False, speakers=True) == default
    assert structured_request(replace(unqualified, backend="openai")) == {}
    other_model = "example/other"
    other = replace(candidate, model=other_model, structured_timing=replace(base, requested_model=other_model),
                    speaker_timing=None, clean_timing=None)
    assert structured_request(other, mai_diarization=False) == default
    assert structured_request(other, speakers=True, timing="segment") == default
    assert structured_request(replace(other, structured_timing=None)) == {}
    assert structured_request(unqualified) == default


def test_timing_observation_preserves_explicit_options_and_typed_identity():
    from ai_transcribe.adapters.openrouter_timing import observation

    candidate = qualified()
    model = candidate.model
    default = observation(candidate, {}, identity={"model": model, "provider": "Azure"})
    assert default.requested_model == default.reported_model == model
    assert default.reported_provider == "Azure"
    assert default.provider_options == {"azure": {"diarization": {"enabled": True}}}
    assert default.qualification is not None and "top_level" not in default.qualification
    qualification = replace(candidate.structured_timing, top_level={"diarize": True})
    explicit = observation(candidate, {}, identity={"model": 42, "provider": ["Azure"]},
                           options={}, qualification=qualification)
    assert (explicit.reported_model, explicit.reported_provider, explicit.provider_options) == (None, None, {})
    assert explicit.qualification is not None and explicit.qualification.get("top_level") == {"diarize": True}
    try:
        unqualified = observation(replace(candidate, structured_timing=None), {}, identity={})
    except (AttributeError, KeyError, TypeError, ValueError) as error:
        pytest.fail(f"An unqualified route lost its timing observation: {error}")
    assert unqualified.qualification is None


def test_supplier_timing_units_distinguish_optional_missing_fields_and_typed_bounds():
    from ai_transcribe.adapters.openrouter_timing import _TimingInvalid, _units

    def units(raw, field="words", required=False):
        return _units(raw, field, "word" if field == "words" else "text", 1, required)

    def retained(raw, field="words", required=False):
        try:
            return units(raw, field, required)
        except _TimingInvalid as error:
            pytest.fail(f"Valid supplier timing units were refused: {error}")

    assert retained({"text": "a", "words": []}) == []
    assert retained({"text": "", "words": []}, required=True) == []
    blank = [{"text": " ", "start": 0, "end": 0.5}]
    assert retained({"text": "a", "segments": blank}, field="segments") == []
    assert retained({"text": "", "segments": blank}, field="segments", required=True) == []
    nested = [{"text": "a", "start": 0, "end": 0.75}, {"text": "b", "start": 0, "end": 0.5}]
    assert retained({"text": "a b", "segments": nested}, field="segments") == [
        {**item, "_source_index": i} for i, item in enumerate(nested)
    ]

    same_bounds = [{"word": name, "start": 0, "end": 0.5} for name in ("a", "b")]
    assert retained({"text": "a b", "words": same_bounds}) == same_bounds

    for field, value, reason in (
        ("words", (), "missing-or-invalid-words"),
        ("words", [[]], "invalid-words-text"),
        ("words", [{"word": 7}], "invalid-words-text"),
        ("segments", [[]], "invalid-segments-text"),
        ("segments", [{"text": 7}], "invalid-segments-text"),
    ):
        with pytest.raises((_TimingInvalid, AttributeError, TypeError, KeyError)) as refusal:
            units({"text": "a", field: value}, field=field)
        assert type(refusal.value) is _TimingInvalid and str(refusal.value) == reason

    for left, right in ((False, 1), (0, True), (10 ** 400, 1), (0, 10 ** 400),
                       (float("nan"), 1), (0, float("inf"))):
        with pytest.raises((_TimingInvalid, OverflowError)) as refusal:
            units({"text": "a", "words": [{"word": "a", "start": left, "end": right}]})
        assert type(refusal.value) is _TimingInvalid and str(refusal.value) == "out-of-range-words"


def test_supplier_normalization_reports_exact_identity_and_retains_word_only_or_empty_results():
    from types import SimpleNamespace
    from ai_transcribe.adapters.openrouter_timing import normalize

    chunk = SimpleNamespace(input_start=10, input_end=11)
    candidate = qualified(("segment",))
    identity = {"model": candidate.model, "provider": "Azure"}
    segment = {"text": "hello", "start": 0.25, "end": 0.5}
    raw = {"text": "hello", "segments": [segment]}
    def retained_normalization(*args, **options):
        try:
            return normalize(*args, **options)
        except (AttributeError, KeyError, TypeError, UnboundLocalError, ValueError) as error:
            pytest.fail(f"Supplier timing did not retain its qualified evidence or degraded result: {error}")

    output, accepted = retained_normalization(candidate, raw, chunk, identity=identity)
    assert accepted.status == "accepted" and output[0]["start"] == 0.25
    fallback, unqualified = retained_normalization(replace(candidate, structured_timing=None), raw, chunk, identity=identity)
    assert fallback == [{"text": "hello", "words": [], "word_joiner": " "}]
    assert (unqualified.status, unqualified.reason) == ("unqualified", "route-not-qualified")
    for changed_raw, observed_identity, reason in (
        ({**raw, "provider": "Other"}, identity, "reported-provider-conflict"),
        ({**raw, "text": None}, identity, "missing-transcript-text"),
        ({**raw, "segments": [{**segment, "end": 1.25}]}, identity, "out-of-range-segments"),
        (raw, {**identity, "provider": []}, "missing-reported-provider"),
        (raw, {**identity, "provider": " "}, "missing-reported-provider"),
    ):
        output, degraded = retained_normalization(candidate, changed_raw, chunk, identity=observed_identity)
        assert (degraded.status, degraded.reason, output) == ("degraded", reason, fallback)

    empty, accepted = retained_normalization(candidate, {"text": "", "segments": []}, chunk, identity=identity)
    assert empty == [] and accepted.status == "accepted"
    words = [{"word": "hello", "start": 0.25, "end": 0.5}]
    standalone, accepted = retained_normalization(qualified(("word",)), {"text": "hello", "words": words}, chunk,
                                     identity=identity)
    assert accepted.status == "accepted"
    assert standalone == [{"text": "hello", "words": words, "word_joiner": " ",
                           "segment_timing_origin": "cloud-word-derived", "word_timing_origin": "native-cloud-word"}]
    explicit_words = [{**words[0], "start": True, "end": 1}]
    invalid = {**raw, "words": words, "segments": [{**segment, "words": explicit_words}]}
    retained, degraded = retained_normalization(qualified(), invalid, chunk, identity=identity)
    assert degraded.reason == "out-of-range-words"
    assert len(retained) == 1 and retained[0]["words"] == []
    beyond_segment = {**raw, "words": [{**words[0], "start": .75, "end": .9}]}
    retained, degraded = retained_normalization(qualified(), beyond_segment, chunk, identity=identity)
    assert degraded.reason == "inconsistent-word-segment-timing"
    assert len(retained) == 1 and retained[0]["words"] == []


def test_direct_openai_timing_only_admits_typed_owned_supplier_words():
    from types import SimpleNamespace
    from ai_transcribe.adapters.openai import native

    chunk = SimpleNamespace(input_start=3, input_end=5)
    original = {"word": "Example", "start": 0, "end": 2.1, "speaker": "A",
                "confidence": .75, "probability": .8}
    details = {}
    rows = native({"text": "Example", "words": [original]}, chunk, details)
    assert rows == [{"text": "Example", "speaker": None, "words": [original], "word_joiner": " "}]
    assert details == {"word_assignment": {"rule": "segment-text-order-and-midpoint/1", "reason": None}}
    point = {**original, "end": 0}
    assert native({"text": "Example", "words": [point]}, chunk)[0]["words"] == [point]

    for invalid in ("Example", 1, {**original, "start": True}, {**original, "end": True},
                    {**original, "start": ""}, {**original, "end": ""},
                    {**original, "start": -.1}, {**original, "start": 2, "end": 1},
                    {**original, "end": 2.101}, {**original, "word": 1}):
        try:
            result = native({"text": "Example", "words": [invalid]}, chunk)
        except (AttributeError, TypeError) as error:
            pytest.fail(f"Malformed word did not preserve the available text: {error}")
        assert [r["text"] for r in result] == ["Example"]
        assert result[0]["words"] == []

    segment = {"text": "Example", "start": 0, "end": 2.1}
    explicit = {**segment, "words": [original]}
    details = {}
    [row] = native({"segments": [explicit]}, chunk, details)
    assert row["words"] == [original] and (row["start"], row["end"]) == (0, 2.1)
    assert details == {"word_assignment": {"rule": "explicit-segment-words-and-containment/1", "reason": None}}
    details = {}
    try:
        [row] = native({"segments": [{"text": "Example"}], "words": [original]}, chunk, details)
    except KeyError as error:
        pytest.fail(f"Unqualified timing lookup discarded the original transcript: {error}")
    assert row["words"] == [] and "start" not in row
    assert details["word_assignment"]["reason"] == "missing-segment-timing"

    for text in ("Different", "Example\nOther"):
        details = {}
        rows = native({"text": text, "words": [original]}, chunk, details)
        assert all(row["words"] == [] for row in rows)
        assert details["word_assignment"]["reason"] == "inconsistent-words-text"

    details = {}
    [row] = native({"segments": [{"text": "Example"}]}, chunk, details)
    assert row["words"] == []
    assert details["word_assignment"]["reason"] is None


def test_routed_speaker_options_export_only_a_qualified_request_fragment():
    from ai_transcribe.adapters.openrouter_speakers import forwarded_speaker_options

    for options, controls, expected in (
        ({}, None, {}),
        ({"azure": "untyped"}, {}, {}),
        ({"azure": {"diarization": False}}, None, {}),
        ({"azure": {"unrelated": True}}, {}, {}),
        ({"azure": {"diarization": True, "unrelated": True}}, {}, {"azure": {"diarization": True}}),
        ({"azure": {"diarization": True}}, {"diarize": True}, {"diarize": True}),
        ({}, {"diarize": 1}, {}),
    ):
        try:
            provided = forwarded_speaker_options(options, controls)
        except (AttributeError, KeyError, TypeError) as error:
            pytest.fail(f"Optional speaker settings did not provide a usable observation: {error}")
        assert provided == expected


def test_direct_speaker_request_retains_observed_and_forwarded_counts():
    from types import SimpleNamespace

    from ai_transcribe.adapters.openai import OPENAI

    candidate = SimpleNamespace(capabilities=SimpleNamespace(diarization=True))
    raw = {"segments": [{"text": "First.", "start": 0, "end": 1, "speaker": "Person"},
                        {"text": "Second.", "start": 1, "end": 2}]}
    result = OPENAI.read("openai:example-speakers", raw, candidate=candidate,
                         interval=SimpleNamespace(id="a", input_start=0, input_end=2), request_data={},
                         context=SimpleNamespace(speakers="require"))
    assert result.evidence.get("speakers") == {
        "requested": "require",
        "forwarded": {"wire": {"response_format": "diarized_json"}, "purpose": "speakers", "identity": "direct"},
        "observed": {"labelled_segments": 1, "unlabelled_segments": 1},
        "exposed": True,
    }
