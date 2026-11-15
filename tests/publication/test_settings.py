from dataclasses import replace
from pathlib import Path
import pytest
from support.catalog import OPENROUTER_MAI_2
from ai_transcribe.domain import Processing, ProviderFailure, Sha256, json_bytes
from ai_transcribe.evidence import read_bytes
from ai_transcribe.provider import ProviderQuery, run
from ai_transcribe.resolution import PlanRequest, RoutePlan, resolve_plan
from ai_transcribe.surface import ProvideRequest, _request
from support.cloud_turns import ConfirmedMai
from support.media_stages import FakeTools
from support.provider_list import install_assets
from support.provider_surface import records
from support.settings import configure
import support
from support.settings import BASE


FIXTURES = support.FIXTURES / "cloud"


def test_stored_request_without_feature_sources_keeps_no_defaults_and_its_digest(context):
    # Rejects current settings defaults reaching a job stored without feature provenance, and a rewritten submission.
    request, policy, store = context
    legacy = replace(request, engine="openrouter", model=OPENROUTER_MAI_2.model).to_dict()
    del legacy["feature_sources"]
    submitted = store.submit(legacy)
    configure('[features]\nspeakers = "prefer"\n')
    result = run(submitted.job_id, store=store, policy=policy, runner=FakeTools(duration=20),
                 http_transport=ConfirmedMai(read_bytes(FIXTURES / "alternating-speakers.json")))
    assert result.status.processing is Processing.SUCCEEDED, result.to_dict()
    snapshot = store.job_status(submitted.job_id)
    assert snapshot.submission.request == legacy
    assert snapshot.submission.request_sha256 == submitted.request_sha256 == Sha256.of(json_bytes(legacy))
    effective = snapshot.attempts[0].request
    assert "features" not in effective
    assert effective["feature_sources"]["speakers"] == {"mode": "off", "source": "default"}
    layers = next(r for r in records(Path(request.bundle_dir)) if r.kind == "evidence-layers").data["layers"]
    assert layers["speakers"] == {"state": "not-requested", "requested": False}


@pytest.mark.parametrize("prefer", ["local", "cloud"])
def test_settings_prefer_reorders_as_a_request_prefer_and_never_refuses(policy, tmp_path, prefer):
    # Rejects a settings preference that leaves routes in place, orders them unlike the same request mode,
    # or refuses a job whose route cannot apply the feature.
    install_assets(policy, tmp_path)
    def planned(request):
        query = ProviderQuery(60, features=_request(request).features)
        return [e.route.id for e in RoutePlan.from_dict(
            resolve_plan(PlanRequest(query, preset="cheap", prefer=prefer), policy).data).routes]
    plain, explicit = planned(ProvideRequest(*BASE)), planned(ProvideRequest(*BASE, features={"speakers": "prefer"}))
    configure('[features]\nspeakers = "prefer"\n')
    assert planned(ProvideRequest(*BASE)) == explicit != plain
    for options in ({"engine": "openai", "model": "gpt-transcribe"}, {"use_case": "technical"}, {"timing": "word"}):
        assert _request(ProvideRequest(*BASE, **options)).features == {"speakers": {"mode": "prefer"}}
    with pytest.raises(ProviderFailure):
        _request({"source": BASE[0], "bundle_dir": BASE[1], "engine": "openai", "model": "gpt-transcribe",
                  "diarization": True})
