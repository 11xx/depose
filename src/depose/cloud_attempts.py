"""Bounded content-free observations for dictation cloud attempts."""

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from math import isfinite
import re
from time import monotonic

MAX_ATTEMPTS = 8
_PROVIDER = re.compile(r"[a-z0-9._/-]{1,64}")
_ROUTE = re.compile(r"[a-z0-9._-]{1,32}:[a-z0-9._/-]{1,192}")
_TIMES = ("backoff_ms", "elapsed_ms", "connect_ms", "send_ms", "ttfb_ms", "body_ms")
_FAILURES = {
    "http", "credential-unavailable", "dispatch-indeterminate", "response-interrupted", "unavailable",
    "ConnectError", "ConnectTimeout", "PoolTimeout", "ReadError", "ReadTimeout", "RemoteProtocolError",
    "WriteError", "WriteTimeout", "ProxyError", "TransportError",
}
_REASONS = {
    "success", "nontransient", "billing-documented-unbilled", "billing-unverified", "billing-reported-charge",
    "billing-output-present", "billing-indeterminate", "attempt-limit", "cost-ceiling-exceeded",
    "job-wait-limit", "total-wait-limit", "retry-after", "retry-after-exceeds-cap", "exponential-jitter",
}
_PHASES = {
    "connect_tcp": "connect_ms", "connect_unix_socket": "connect_ms", "start_tls": "connect_ms",
    "send_request_headers": "send_ms", "send_request_body": "send_ms", "receive_response_body": "body_ms",
}
_trace = ContextVar("dictation_http_trace", default=None)


def provider_slug(value):
    if isinstance(value, str) and value.isascii() and _PROVIDER.fullmatch(value.lower()):
        return value.lower()
    return None


def _milliseconds(value):
    if type(value) in (float, int) and 0 <= value <= 1e9 and isfinite(value):
        return round(value, 1)
    return None


def _status(value):
    return value if type(value) is int and 100 <= value <= 599 else None


def _row(item):
    if not isinstance(item, dict):
        return None
    attempt, route = item.get("attempt"), item.get("route")
    if type(attempt) is not int or not 1 <= attempt <= MAX_ATTEMPTS:
        return None
    if not isinstance(route, str) or not _ROUTE.fullmatch(route):
        return None
    fields = {"attempt": attempt, "route": route,
              "http_status": _status(item.get("http_status")), "provider": provider_slug(item.get("provider"))}
    for key, choices in (("failure", _FAILURES), ("wait_reason", _REASONS)):
        if isinstance(value := item.get(key), str) and value in choices:
            fields[key] = value
    fields.update({key: _milliseconds(item.get(key)) for key in _TIMES})
    return {key: value for key, value in fields.items() if value is not None}


def summary(value):
    raw = value.get("cloud_attempts")
    if not isinstance(raw, list) or not raw:
        return {}
    rows = [row for item in raw[:MAX_ATTEMPTS] if (row := _row(item)) is not None]
    result = {"cloud_attempts": rows} if rows else {}
    if len(raw) > MAX_ATTEMPTS or value.get("cloud_attempts_truncated") is True:
        result["cloud_attempts_truncated"] = True
    return result


@dataclass
class AttemptTelemetry:
    rows: list = field(default_factory=list)
    truncated: bool = False

    def record(self, data):
        if len(self.rows) >= MAX_ATTEMPTS:
            self.truncated = True
            return
        status = data.get("http_status")
        failure = data.get("failure_type")
        if failure not in _FAILURES:
            failure = "response-interrupted" if data.get("response_interrupted") else (
                "http" if _status(status) is not None and not 200 <= status < 300 else
                "unavailable" if data.get("status") != "succeeded" else None)
        wait = data.get("wait_seconds", 0)
        item = _row({"attempt": len(self.rows) + 1, "route": data.get("route"), "http_status": status,
                     "failure": failure, "provider": data.get("reported_provider"),
                     "wait_reason": data.get("wait_reason"), "backoff_ms": wait * 1000,
                     **data.get("dictation_http_ms", {})})
        if item is not None:
            self.rows.append(item)

    def document(self):
        return summary({"cloud_attempts": self.rows, "cloud_attempts_truncated": self.truncated})


@contextmanager
def measure_http(data):
    start = monotonic()
    phases = {}
    token = _trace.set((start, {}, phases))
    try:
        yield
    finally:
        phases["elapsed_ms"] = (monotonic() - start) * 1000
        data["dictation_http_ms"] = phases
        _trace.reset(token)


def trace_event(event):
    if (trace := _trace.get()) is None:
        return
    start, pending, phases = trace
    operation, _, state = event.rpartition(".")
    operation = operation.rsplit(".", 1)[-1]
    now = monotonic()
    if operation == "receive_response_headers" and state == "complete":
        phases.setdefault("ttfb_ms", (now - start) * 1000)
    key = _PHASES.get(operation)
    if key and state == "started":
        pending[operation] = now
    elif key and state in ("complete", "failed") and operation in pending:
        phases[key] = phases.get(key, 0.0) + (now - pending.pop(operation)) * 1000


def upstream_metadata(data):
    rows = data.get("provider_responses")
    if not isinstance(rows, list) or not rows:
        rows = [data]
    result = []
    for item in rows[:MAX_ATTEMPTS]:
        if not isinstance(item, dict) or not (provider := provider_slug(item.get("provider_name"))):
            continue
        entry = {"provider": provider}
        if (status := _status(item.get("status"))) is not None:
            entry["http_status"] = status
        if (latency := _milliseconds(item.get("latency"))) is not None:
            entry["latency_ms"] = latency
        result.append(entry)
    return result
