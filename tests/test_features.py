import json
from dataclasses import replace
import pytest
from ai_transcribe import cli, provider
from ai_transcribe.catalog.features import Documented, FeatureSupport, support_matrix
from ai_transcribe.provider import ProviderBounds, ProviderQuery, provider_list
from support import catalog as synthetic


LEGACY_FIELDS = {'prompt': {'prompt': True}, 'vocabulary': {'keywords': True},
                 'language': {'languages': ('en',)}, 'speakers': {'diarization': True}}


def test_capabilities_and_descriptors_agree(policy):
    """Discovery reports a legacy feature available exactly where its legacy request field is
    admitted, and timing with the route's native details; it must not call example-timed timing,
    example-speakers speakers or local timing and language unavailable."""
    for feature, fields in LEGACY_FIELDS.items():
        routes, _, _ = provider._observe(ProviderQuery(60, **fields), policy)
        assert {r.backend for r in routes} == {'local', 'openai', 'openrouter'}
        for route in routes:
            admitted = next(c.passed for c in route.checks if c.dimension == 'input')
            assert route.features[feature]['available'] == admitted, (route.id, feature)
    routes, _, _ = provider._observe(ProviderQuery(60), policy)
    for route in routes:
        native = {d for d in ('segment', 'word') if getattr(route, d + '_timing') == 'native'}
        timing = route.features['timing']
        assert timing['available'] == bool(native), route.id
        assert set(timing['parameters'].get('detail', {}).get('values', ())) == native, route.id
    matrix = support_matrix()
    assert matrix['openai:example-timed']['timing']['status'] == 'contract'
    assert matrix['openai:example-speakers']['speakers']['status'] == 'contract'
    assert matrix['local:faster-whisper:large-v3']['language']['status'] == 'contract'


def test_documented_support_names_the_document_read():
    """A documented descriptor cites the document it read; the catalog itself is no source."""
    for features in support_matrix().values():
        for value in features.values():
            assert value['documented'] is None or all(s.startswith('https://') for s in value['documented']['sources'])
    with pytest.raises(ValueError):
        Documented('openai', 'Existing catalog request contract', ('ai-transcribe catalog',), '2026-10-05')
    with pytest.raises(ValueError):
        FeatureSupport('timing', 'openai', 'contract', Documented('openai', 'example', ('https://example.com',), '2026-10-13'))


def test_descriptors_refuse_unattributed_or_cross_transport_qualification():
    with pytest.raises(ValueError):
        FeatureSupport('speakers', 'openrouter', 'qualified')
    with pytest.raises(ValueError):
        FeatureSupport('speakers', 'openrouter', 'documented', Documented('openai', 'example', ('https://example.com',), '2026-10-13'))
    q = synthetic.OPENROUTER_MAI_2.features['speakers'].qualifications[0]
    with pytest.raises(ValueError):
        replace(q, fixture='../private.json')
    with pytest.raises(ValueError):
        replace(q, fixture_sha256='invalid')


def test_discovery_does_not_resolve_credentials_or_dispatch(monkeypatch, capsys, policy):
    monkeypatch.setattr('ai_transcribe.keys.resolve', lambda *a, **k: pytest.fail('credential access'))
    assert cli.main(['features', '--model', 'openrouter:elevenlabs/scribe-v2', '--json']) == 0
    result = json.loads(capsys.readouterr().out)
    assert result['schema'] == 'ai-transcribe-feature-catalog/1'
    assert not result['routes']['openrouter:elevenlabs/scribe-v2']['speakers']['available']
    listed = provider_list(ProviderQuery(0), policy, bounds=ProviderBounds(100))
    assert all(row['features'] for row in listed.data['routes'])
