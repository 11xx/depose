import json
from dataclasses import replace
from pathlib import Path

import pytest

from ai_transcribe import catalog, cli
from ai_transcribe.catalog.features import Documented, FeatureSupport, support_matrix
from ai_transcribe.cloud import _multipart
from ai_transcribe.cloud_timing import structured_request
from ai_transcribe.domain import Sha256
from ai_transcribe.provider import ProviderBounds, ProviderQuery, provider_list
from test_provider_list import policy

FIXTURES = Path(__file__).parent / 'fixtures/features'


def test_default_wire_goldens_cover_every_cloud_candidate():
    actual = {}
    for row in catalog.cloud_candidates():
        kind = 'diarized' if row.capabilities.diarization else 'verbose_word' if row.capabilities.timestamps else 'json'
        actual[f'{row.backend}:{row.model}'] = structured_request(row) if row.backend == 'openrouter' else {
            'kind': kind, 'sha256': str(Sha256.of(_multipart(row.model, kind, b'fixture-audio', 'ogg').body))}
    assert actual == json.loads((FIXTURES / 'default-requests.json').read_bytes())


def test_matrix_and_qualification_fixtures():
    matrix = support_matrix()
    assert {r: {k: v['status'] for k,v in f.items()} for r,f in matrix.items()} == json.loads((FIXTURES / 'support-matrix.json').read_bytes())
    for row in catalog.cloud_candidates():
        for feature in row.features.values():
            assert feature.transport == row.backend
            for q in feature.qualifications:
                fixture = Path(q.fixture).read_bytes()
                assert str(Sha256.of(fixture)) == q.fixture_sha256
                value = json.loads(fixture)
                options = value.get('provider_options', value.get('request', {}).get('provider', {}).get('options', {}))
                assert options == q.provider_options
                assert q.matches(transport=row.backend, model=q.reported_model, provider=q.reported_provider,
                                 options=options, response_format=q.response_format, granularities=q.granularities)
                assert not q.matches(transport=row.backend, model=q.reported_model, provider=q.reported_provider,
                                     options={'elevenlabs': {'diarize': True}}, response_format=q.response_format, granularities=q.granularities)
    medical = matrix['openrouter:elevenlabs/scribe-v2-medical']
    assert medical['text_policy']['status'] == 'unknown'
    assert not medical['speakers']['available']
    assert matrix['openrouter:elevenlabs/scribe-v2']['word_confidence']['available']


def test_descriptors_refuse_unattributed_or_cross_transport_qualification():
    with pytest.raises(ValueError):
        FeatureSupport('speakers', 'openrouter', 'qualified')
    with pytest.raises(ValueError):
        FeatureSupport('speakers', 'openrouter', 'documented', Documented('openai', 'example', ('example',), '2026-10-13'))
    q = catalog.presets.OPENROUTER_MAI_2.features['speakers'].qualifications[0]
    with pytest.raises(ValueError):
        replace(q, fixture='../private.json')
    with pytest.raises(ValueError):
        replace(q, fixture_sha256='invalid')


def test_discovery_does_not_resolve_credentials_or_dispatch(monkeypatch, capsys, policy):
    monkeypatch.setattr('ai_transcribe.auth.resolve_api_key', lambda *a, **k: pytest.fail('credential access'))
    assert cli.main(['features', '--model', 'openrouter:elevenlabs/scribe-v2', '--json']) == 0
    result = json.loads(capsys.readouterr().out)
    assert result['schema'] == 'ai-transcribe-feature-catalog/1'
    assert not result['routes']['openrouter:elevenlabs/scribe-v2']['speakers']['available']
    listed = provider_list(ProviderQuery(0), policy, bounds=ProviderBounds(100))
    assert all(row['features'] for row in listed.data['routes'])
