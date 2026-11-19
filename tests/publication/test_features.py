import json
from pathlib import Path
import pytest
from ai_transcribe import catalog
from ai_transcribe.domain import Sha256
import support


FIXTURES = support.FIXTURES / 'features'


@pytest.mark.production_catalog
def test_no_feature_qualification_admits_another_request_shape():
    for row in catalog.cloud_candidates():
        for feature in row.features.values():
            assert feature.transport == row.backend
            for q in feature.qualifications:
                fixture = Path(q.fixture).read_bytes()
                assert str(Sha256.of(fixture)) == q.fixture_sha256
                value = json.loads(fixture)
                request = value.get("request_fields", value.get("request", {}))
                options = value.get("provider_options", request.get("provider", {}).get("options", {}))
                controls = {key: val for key, val in value.get("request_fields", {}).items()
                            if key not in ("provider", "response_format", "timestamp_granularities")}
                assert options == q.provider_options
                assert q.matches(transport=row.backend, model=q.reported_model, provider=q.reported_provider,
                                 options=options, top_level=controls, response_format=q.response_format, granularities=q.granularities)
                assert not q.matches(transport=row.backend, model=q.reported_model, provider=q.reported_provider,
                                     options={'elevenlabs': {'diarize': True}}, response_format=q.response_format, granularities=q.granularities)
                assert not q.matches(transport=row.backend, model=q.reported_model, provider=q.reported_provider,
                                     options=options, top_level={**controls, "unobserved": True},
                                     response_format=q.response_format, granularities=q.granularities)
