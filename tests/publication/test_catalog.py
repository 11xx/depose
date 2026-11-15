from dataclasses import replace

from ai_transcribe import catalog
from ai_transcribe.catalog import presets
from ai_transcribe.domain import Sha256, json_bytes
import support


# Routes admitted from a dated roster without a live probe: comparable price, the date it
# was read, whether a ZDR endpoint is listed, and the features the model page advertises.
UNPROBED_ROUTES = (
    ('mistralai/voxtral-mini-transcribe-3-0', 3.850002, '2026-10-21', True, ('timing', 'speakers', 'vocabulary')),
    ('mistralai/voxtral-small-transcribe-3-0', 4.4, '2026-10-21', True, ('timing', 'speakers', 'vocabulary')),
    ('assemblyai/universal-3-6-pro', 5.0, '2026-10-21', True, ('timing', 'prompt', 'vocabulary')),
    ('x-ai/grok-stt-2.0', 5 / 3, '2026-11-10', False, ('timing', 'speakers')),
    ('nvidia/nemotron-3.5-transcribe', 1.998, '2026-11-10', True, ('speakers', 'prompt', 'vocabulary')),
    ('moondream/parakeet-ultra', 1.0, '2026-11-10', True, ('timing',)),
)
import pytest

# Assertions about named rows of the shipped catalog.
pytestmark = pytest.mark.production_catalog


def test_new_catalog_models_resolve_without_qualifying_advertised_features():
    """Explicit selection must recognize the new routes without treating advertised outputs as qualified."""
    from ai_transcribe.provider import ProviderPolicy, ProviderQuery
    from ai_transcribe.resolution import PlanRequest, RoutePlan, resolve_plan

    for model, price, observed_on, zdr, documented in UNPROBED_ROUTES:
        policy = ProviderPolicy(as_of=observed_on, credentials={'openrouter': True}, prefer='cloud', fallback=False)
        route = 'openrouter:' + model
        result = resolve_plan(PlanRequest(ProviderQuery(60), route=route), policy)
        assert result.data and not result.problems, f'explicit model selection cannot resolve {route}'
        assert RoutePlan.from_dict(result.data).routes[0].route.id == route
        candidate = presets.builtin_candidate(model)
        assert candidate.usd_per_1000min == price and candidate.price_observed_on == observed_on
        assert candidate.price_sources and candidate.zdr is zdr
        assert all(candidate not in preset.candidates for preset in presets.PRESETS.values())
        assert not candidate.use_cases, f'{route} must not be designated for a use case unprobed'
        assert candidate.structured_timing is None
        assert candidate.media_policy.safe_extension == 'wav'
        assert not candidate.capabilities.diarization and not candidate.capabilities.keywords
        assert not candidate.capabilities.prompt
        advertised = {name for name, feature in candidate.features.items() if feature.status == 'documented'}
        assert advertised == set(documented)
        for name in documented:
            feature = candidate.features[name]
            assert not feature.to_dict()['available'] and feature.documented.observed_on == observed_on
def test_local_rows_are_free_unqualified_and_outside_cloud_presets():
    assert [row.model for row in catalog.LOCAL_CANDIDATES] == ["large-v3", "turbo", "cohere-transcribe"]
    for row in catalog.LOCAL_CANDIDATES:
        assert row.backend == "local"
        assert row.usd_per_minute == 0 and row.qualification == "unqualified"
    assert [row.model for row in catalog.LOCAL_CANDIDATES if row.auto_select] == ["large-v3", "turbo"]
    assert catalog.LOCAL_CANDIDATES[-1].word_timing == "unavailable"
    assert all(candidate.backend != "local" for preset in presets.PRESETS.values()
               for candidate in preset.candidates)


def test_snapshot_is_stable_across_mapping_and_set_order(monkeypatch):
    before = catalog.catalog_digest()
    assert before == Sha256.of(json_bytes(catalog.catalog_snapshot()))
    monkeypatch.setattr(catalog, "PRESETS", dict(reversed(list(catalog.PRESETS.items()))))
    assert catalog.catalog_digest() == before
    rows = catalog.cloud_candidates()
    assert len(rows) == len({(row.backend, row.model) for row in rows})


def test_snapshot_changes_for_route_metadata_and_preset_order(monkeypatch):
    before = catalog.catalog_digest()
    monkeypatch.setattr(catalog, "LOCAL_CANDIDATES", (
        replace(catalog.LOCAL_CANDIDATES[0], usd_per_minute=0.01),
        catalog.LOCAL_CANDIDATES[1],
    ))
    assert catalog.catalog_digest() != before
    before = catalog.catalog_digest()
    balanced = catalog.PRESETS["balanced"]
    monkeypatch.setattr(catalog, "PRESETS", {**catalog.PRESETS,
                       "balanced": replace(balanced, candidates=balanced.candidates[::-1])})
    assert catalog.catalog_digest() != before


def test_dated_primary_price_evidence_and_failed_timing_attempt():
    import json

    rows = {(row.backend, row.model): row for row in catalog.cloud_candidates()}
    original_models = set(json.loads((support.FIXTURES / 'cloud/openrouter-roster-2026-10-10.json').read_text())['models'])
    mai = rows['openrouter', 'microsoft/mai-transcribe-2']
    assert mai.usd_per_1000min == 5 / 3
    assert 'promotional' in mai.price
    # A row re-observed after 2026-10-05 carries the later date.
    reobserved = {'nvidia/parakeet-tdt-0.6b-v3': '2026-11-10'}
    assert all(row.price_observed_on == reobserved.get(row.model, '2026-10-05') and row.price_sources
               for row in rows.values() if row.backend == 'openrouter'
               and row.model in original_models and not row.model.startswith('elevenlabs/'))
    parakeet = rows['openrouter', 'nvidia/parakeet-tdt-0.6b-v3']
    assert parakeet.usd_per_1000min == 1.5 and 'highest listed rate' in parakeet.price
    assert parakeet.speed_factor == 655.5 and 'omits' not in parakeet.note
    for model in ('qwen/qwen3-asr-0.6b', 'openai/whisper-large-v3-turbo',
                  'nvidia/nemotron-3.5-asr-streaming-multilingual-0.6b'):
        assert rows['openrouter', model].usd_per_1000min == .1998
    assert rows['openrouter', 'assemblyai/universal-3-5-pro'].usd_per_1000min == 7.5
    assert rows['openrouter', 'google/gemini-3.5-transcribe'].usd_per_1000min == 3
    attempt = mai.timing_qualification_attempt
    fixture = support.REPOSITORY / attempt['fixture']
    assert attempt['fixture_sha256'] == str(Sha256.of(fixture.read_bytes()))
    raw = json.loads(fixture.read_bytes())
    assert raw['provenance'] == 'live-synthetic-speech' and raw['http_status'] == 429
    assert raw['estimated_cost_usd'] < .02 and raw['reported_cost_usd'] is None
    assert attempt['reason'] == 'http-429' and attempt['reported_provider'] is None
    qualification = mai.structured_timing
    retained = support.REPOSITORY / qualification.fixture
    assert qualification.fixture_sha256 == str(Sha256.of(retained.read_bytes()))
    live = json.loads(retained.read_bytes())
    assert live['provenance'] == 'live-synthetic-speech' and live['http_status'] == 200
    assert qualification.reported_model == live['generation']['model']
    assert qualification.reported_provider == live['generation']['provider_name']
    assert qualification.observed_on == live['observed_on'] == '2026-10-06'
    assert qualification.requested_model == live['requested_model'] == mai.model
    assert qualification.requested_provider == live['requested_provider'] == 'azure'
    assert qualification.response_format == live['response_format'] == 'verbose_json'
    assert qualification.granularities == tuple(live['granularities']) == ('segment', 'word')
    assert mai.supports_timing('word') and mai.supports_timing('segment')
    assert all(row.structured_timing is None for row in rows.values()
               if row.backend == 'openrouter' and row.model != mai.model
               and not row.model.startswith('elevenlabs/'))
    snapshot = catalog.catalog_snapshot()
    assert snapshot['date'] == '2026-11-10'
    assert next(row for row in snapshot['cloud'] if row['model'] == mai.model)['timing_qualification_attempt']['fixture_sha256'] == attempt['fixture_sha256']


def test_scribe_routes_resolve_without_promising_unqualified_features():
    from ai_transcribe.cloud_timing import structured_request

    for model in ('elevenlabs/scribe-v2', 'elevenlabs/scribe-v2-medical'):
        candidate = presets.builtin_candidate(model)
        assert candidate in catalog.cloud_candidates()
        if model == 'elevenlabs/scribe-v2':
            assert presets.PRESETS['best'].candidates[1] is candidate
            assert presets.PRESETS['balanced'].candidates[2] is candidate
        else:
            assert all(candidate not in preset.candidates for preset in presets.PRESETS.values())
        assert candidate not in presets.PRESETS['cheap'].candidates
        assert candidate not in presets.PRESETS['fast'].candidates
        assert candidate.price_observed_on == '2026-10-10' and candidate.price_sources
        assert candidate.usd_per_1000min == 11 / 3 and candidate.zdr
        if model == 'elevenlabs/scribe-v2-medical':
            assert candidate.aa_wer == 'unranked' and candidate.speed_factor == 29.4
            assert 'Local OpenRouter speed' in candidate.note
        else:
            assert candidate.aa_wer == '2.2%' and candidate.speed_factor == 67.3
        assert '2026-10-19' in candidate.price and 'discount' in candidate.price
        assert candidate.media_policy.safe_extension == 'ogg'
        assert candidate.supports_timing('word') and candidate.supports_timing('segment')
        assert not candidate.capabilities.diarization and not candidate.capabilities.keywords
        assert structured_request(candidate) == {
            'response_format': 'verbose_json', 'timestamp_granularities': ['segment', 'word'],
            'provider': {'options': {'elevenlabs': {'tag_audio_events': False}}},
        }


def test_catalog_covers_the_dated_openrouter_transcription_roster():
    """The catalog names every route of the latest roster; each roster keeps the routes of the one before."""
    import json

    rosters = []
    for observed_on, count in (('2026-10-10', 25), ('2026-10-21', 28), ('2026-11-10', 31)):
        roster = json.loads((support.FIXTURES / f'cloud/openrouter-roster-{observed_on}.json').read_text())
        assert roster['observed_on'] == observed_on and len(set(roster['models'])) == count
        Sha256.parse(roster['source_sha256'])
        assert not rosters or set(rosters[-1]) <= set(roster['models'])
        rosters.append(roster['models'])
    assert {c.model for c in catalog.cloud_candidates() if c.backend == 'openrouter'} == set(rosters[-1])
    assert catalog.catalog_snapshot()['date'] == '2026-11-10'
    assert presets.builtin_candidate('qwen/qwen3-asr-flash-2026-02-10') is None
