from ai_transcribe.provider import ProviderQuery
from ai_transcribe.resolution import PlanRequest, RoutePlan, resolve_plan


def plan(policy, *, query=None, preset=None, route=None):
    response = resolve_plan(PlanRequest(query or ProviderQuery(600), preset=preset, route=route), policy)
    return response, RoutePlan.from_dict(response.data)
