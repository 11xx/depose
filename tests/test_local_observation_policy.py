from __future__ import annotations

import pytest

from ai_transcribe.provider import ProviderPolicy
from ai_transcribe.resolution import resolve_plan
from ai_transcribe.setups import resolve


@pytest.mark.parametrize("values,route", [({"routing.backend": "openai"}, None), ({}, "openai:gpt-transcribe"),
                                          ({"routing.prefer": "cloud", "routing.fallback": False}, None)])
def test_cloud_only_plans_do_not_observe_local_assets(paths, monkeypatch, values, route):
    policy = ProviderPolicy(resolve(call=values), paths=paths, credentials={"openai": True}, as_of="2026-10-05")
    monkeypatch.setattr("ai_transcribe.provider._local_routes", lambda *args: pytest.fail("local assets observed"))
    result = resolve_plan(policy, 1, route=route)
    assert result.data["routes"]
    assert all(row["route"]["backend"] != "local" for row in result.data["routes"])
    assert all(row["route"]["backend"] != "local" for row in result.data["skipped"])
    assert not paths.verifications.exists()
