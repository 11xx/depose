from dataclasses import replace
from ai_transcribe.provider import ProviderQuery
from ai_transcribe.resolution import PlanRequest, RoutePlan, resolve_plan


def test_explicit_constraint_cannot_bypass_policy(policy):
    request = PlanRequest(ProviderQuery(60), route="openrouter:example/needs-hint")
    for blocked in (replace(policy, offline=True), replace(policy, credentials={}), replace(policy, max_cost_usd=0)):
        assert not RoutePlan.from_dict(resolve_plan(request, blocked).data).routes
