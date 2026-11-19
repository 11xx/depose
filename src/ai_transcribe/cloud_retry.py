"""Bounded waits and billing-aware cloud retry eligibility."""
from __future__ import annotations

import math
import random
import time
from email.utils import parsedate_to_datetime

from .adapters.cloud import CLOUD

# The request's `cloud.` fields that bound waits and attempts, by the names the retry code reads them under.
OPTIONS = ("retry_max_attempts", "retry_max_wait_seconds", "retry_wait_cap_seconds", "retry_base_seconds",
           "retry_job_max_wait_seconds", "retry_rate_limit_max_attempts", "pacing_max_interval_seconds",
           "pacing_wait_seconds_per_chunk", "rate_limit_chunk_fallback", "generation_lookup_max_seconds")


def default_options() -> dict:
    """The retry options of a request that sets none of them."""
    from .request import TABLE
    return {name: TABLE[f"cloud.{name}"].default for name in OPTIONS}


EDGE_TRANSIENT = {520, 521, 522, 523, 524}
TRANSIENT = {429, 500, 502, 503, 504} | EDGE_TRANSIENT


def wait(headers, attempt, options, *, now=None, jitter=None):
    value = headers.get("retry-after")
    delay, reason = None, "exponential-jitter"
    if value is not None:
        try:
            delay = float(value) if value.strip().isdigit() else parsedate_to_datetime(value).timestamp() - (
                time.time() if now is None else now)
            if not math.isfinite(delay):
                delay = None
            else:
                delay, reason = max(0.0, delay), "retry-after"
        except (ValueError, TypeError, OverflowError):
            pass
    if delay is None:
        ceiling = min(options["retry_wait_cap_seconds"], options["retry_base_seconds"] * 2 ** (attempt - 1))
        delay = ceiling * (random.uniform(.5, 1) if jitter is None else jitter)
    cap = options["retry_wait_cap_seconds"]
    if reason == "retry-after" and delay > cap:
        return 0.0, "retry-after-exceeds-cap"
    return delay, reason


def attempt_limit(status, headers, options):
    if options["retry_max_attempts"] == 1:
        return 1
    delay, reason = wait(headers, 1, options)
    if status == 429 and reason == "retry-after" and delay > 0:
        return max(options["retry_max_attempts"], options["retry_rate_limit_max_attempts"])
    return options["retry_max_attempts"]


def edge_retryable(status, treatment, backend):
    return (status in EDGE_TRANSIENT and treatment == "unverified"
            and (adapter := CLOUD.get(backend)) is not None and adapter.retry_edge_failures)


def billing(response, raw, backend):
    """Record the failed-request assumption without establishing a zero charge."""
    if response.truncated or response.interrupted:
        return "indeterminate"
    raw = raw or {}
    usage = raw.get("usage")
    costs = [raw.get("cost")]
    if isinstance(usage, dict):
        costs.extend((usage.get("cost"), usage.get("total_cost")))
    adapter = CLOUD.get(backend)
    if not hasattr(adapter, "reported_cost_usd") and any(value is not None and (type(value) not in (int, float) or
            not math.isfinite(value) or value != 0) for value in costs):
        return "reported-charge"
    if any(raw.get(key) for key in ("text", "segments", "words", "choices")):
        return "output-present"
    if response.status in EDGE_TRANSIENT:
        return "unverified"
    if response.status in TRANSIENT and not isinstance(raw.get("error"), dict):
        return "unverified"
    return ("documented-unbilled" if adapter and adapter.failed_transient_unbilled and response.status in TRANSIENT
            else "unverified")
