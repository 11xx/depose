from __future__ import annotations

import pytest

from ai_transcribe.provider import ProviderPolicy, ProviderQuery
from ai_transcribe.resolution import PlanRequest, resolve_plan
from test_local_assets import paths


@pytest.mark.parametrize("plan_request", [PlanRequest(ProviderQuery(1), backend="openai"),
                                    PlanRequest(ProviderQuery(1), route="openai:gpt-transcribe"),
                                    PlanRequest(ProviderQuery(1), prefer="cloud", fallback=False)])
def test_cloud_only_plans_do_not_observe_local_assets(paths, monkeypatch, plan_request):
    policy = ProviderPolicy(paths=paths, credentials={"openai": True}, as_of="2026-10-05")
    monkeypatch.setattr("ai_transcribe.provider._local_routes", lambda *args: pytest.fail("local assets observed"))
    result = resolve_plan(plan_request, policy)
    assert result.data["routes"]
    assert all(row["route"]["backend"] != "local" for row in result.data["routes"])
    assert all(row["route"]["backend"] != "local" for row in result.data["skipped"])
    assert not paths.verifications.exists()



