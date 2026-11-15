from ai_transcribe.resolution import RoutePlan, resolve_plan


def plan(policy, *, duration=600, route=None):
    response = resolve_plan(policy, duration, route=route)
    return response, RoutePlan.from_dict(response.data)
