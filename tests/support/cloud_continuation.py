def request_options(request, **retry):
    """The request on cloud routes alone, with short retries and no pacing; `retry` names further `cloud.` fields."""
    options = {"retry_rate_limit_max_attempts": 3, "pacing_max_interval_seconds": 0, **retry}
    return request.with_values({"routing.prefer": "cloud", "routing.fallback": False,
                                **{f"cloud.{name}": value for name, value in options.items()}})
