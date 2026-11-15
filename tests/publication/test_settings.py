import pytest
from ai_transcribe.domain import ProviderFailure
from ai_transcribe.provider import ProviderQuery
from ai_transcribe.resolution import PlanRequest, RoutePlan, resolve_plan
from ai_transcribe.surface import ProvideRequest, _request
from support.provider_list import install_assets
from support.settings import configure
from support.settings import BASE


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
