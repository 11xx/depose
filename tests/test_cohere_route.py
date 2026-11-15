from __future__ import annotations
import pytest
from ai_transcribe.provider import ProviderBounds, ProviderQuery, provider_list
from ai_transcribe.resolution import PlanRequest, RoutePlan, resolve_plan
from ai_transcribe.surface import route_selector
from support.provider_list import install_assets
from support.cohere_route import install


def test_composed_catalog_declares_stages_without_changing_default(context, tmp_path):
    request, policy, store = context
    install(policy, tmp_path)
    whisper = tmp_path / "whisper"
    whisper.mkdir()
    install_assets(policy, whisper, profile="cpu")
    query = ProviderQuery(60, timing="word", languages=("pt-BR",))
    listed = provider_list(query, policy, bounds=ProviderBounds(100))
    composed = next(row for row in listed.data["routes"] if row["engine"] == "cohere-transcribe" and row["profile"] == "cpu")
    assert composed["eligible"] and composed["word_timing"] == "unavailable"
    assert [stage["engine"] for stage in composed["stages"]] == ["cohere-transcribe"]
    planned = RoutePlan.from_dict(resolve_plan(PlanRequest(query), policy).data)
    assert planned.routes[0].route.engine == "faster-whisper"
    assert all(route.route.engine != "cohere-transcribe" for route in planned.routes)
    explicit = RoutePlan.from_dict(resolve_plan(PlanRequest(query, route="local:cohere-transcribe"), policy).data)
    assert explicit.routes[0].route.engine == "cohere-transcribe"
    assert route_selector("local:cohere-transcribe") == ("cohere-transcribe", "cohere-transcribe", None)
    with pytest.raises(ValueError):
        route_selector("local:cohere+qwen3-align")
