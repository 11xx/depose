from dataclasses import replace


def request_options(request, **retry):
    return replace(request, prefer="cloud", fallback=False,
        cloud_retry={"retry_rate_limit_max_attempts": 3, "pacing_max_interval_seconds": 0, **retry})
