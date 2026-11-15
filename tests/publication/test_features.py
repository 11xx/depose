import json
from pathlib import Path
import pytest
from ai_transcribe import catalog
from ai_transcribe.catalog.features import support_matrix
from ai_transcribe.cloud import _multipart
from ai_transcribe.cloud_timing import structured_request
from ai_transcribe.domain import Sha256
import support


FIXTURES = support.FIXTURES / 'features'


@pytest.mark.production_catalog
def test_default_wire_goldens_cover_every_cloud_candidate():
    actual = {}
    for row in catalog.cloud_candidates():
        kind = 'diarized' if row.capabilities.diarization else 'verbose_word' if row.capabilities.timestamps else 'json'
        actual[f'{row.backend}:{row.model}'] = structured_request(row) if row.backend == 'openrouter' else {
            'kind': kind, 'sha256': str(Sha256.of(_multipart(row.model, kind, b'fixture-audio', 'ogg').body))}
    assert actual == json.loads((FIXTURES / 'default-requests.json').read_bytes())


@pytest.mark.production_catalog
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
