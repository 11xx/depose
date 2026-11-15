from ai_transcribe.resolution import RoutePlan


def routes(response):
    return [entry.route.id for entry in RoutePlan.from_dict(response.data).routes]
