from dataclasses import replace
import pytest
from support.catalog import OPENROUTER_MAI_2
from ai_transcribe import catalog
from ai_transcribe.provider import ProviderQuery
from ai_transcribe.resolution import PlanRequest, resolve_plan
from support.provider_list import install_assets
from support.feature_requests import routes
from ai_transcribe.domain import ErrorCode
from ai_transcribe.resolution import RoutePlan


@pytest.mark.parametrize("prefer", ["local", "cloud"])
def test_prefer_reorders_within_a_kind_and_never_crosses_kinds(policy, tmp_path, prefer):
    # Rejects a preferred feature that is ignored, or that moves a cloud route ahead of local.
    install_assets(policy, tmp_path)
    plain = routes(resolve_plan(PlanRequest(ProviderQuery(60), preset="cheap", prefer=prefer), policy))
    preferred = routes(resolve_plan(PlanRequest(ProviderQuery(60, features={"speakers": "prefer"}), preset="cheap",
                                                prefer=prefer), policy))
    local = [route for route in plain if route.startswith("local:")]
    cloud = [route for route in plain if not route.startswith("local:")]
    mai = "openrouter:microsoft/mai-transcribe-2"
    reordered = [mai, *(route for route in cloud if route != mai)]
    assert cloud[0] != mai and local
    assert preferred == (local + reordered if prefer == "local" else reordered + local)


@pytest.mark.parametrize("restriction", [
    {"offline": True}, {"require_zdr": True}, {"max_cost_usd": .000001}, {"credentials": {"openai": True}}])
def test_policy_still_excludes_a_preferred_feature_route(policy, monkeypatch, restriction):
    mai = replace(OPENROUTER_MAI_2, zdr=False)
    monkeypatch.setattr(catalog, "PRESETS", {name: replace(preset, candidates=tuple(
        mai if row.model == mai.model else row for row in preset.candidates)) for name, preset in catalog.PRESETS.items()})
    query = ProviderQuery(600, features={"speakers": "prefer"})
    assert routes(resolve_plan(PlanRequest(query, prefer="cloud"), policy))[0] == "openrouter:" + mai.model
    assert "openrouter:" + mai.model not in routes(resolve_plan(PlanRequest(query, prefer="cloud"),
                                                                replace(policy, **restriction)))
    assert "openrouter:" + mai.model not in routes(resolve_plan(PlanRequest(query, backend="openai"), policy))


def test_required_feature_without_an_applying_route_exhausts_presets(policy):
    response = resolve_plan(PlanRequest(ProviderQuery(60, features={"sound_events": "require"}), prefer="cloud"),
                            policy)
    resolved = RoutePlan.from_dict(response.data)
    assert not resolved.routes and response.problems[0].code is ErrorCode.ROUTE_EXHAUSTED
    scribe = next(e.route for e in resolved.skipped if e.route.id == "openrouter:elevenlabs/scribe-v2")
    assert "feature-unsupported" in scribe.reasons and scribe.unsupported_features == ("sound_events",)
