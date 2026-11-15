"""Process-local minimum spacing and server cooldowns for cloud routes."""
from __future__ import annotations

import math
import re
import threading
from dataclasses import dataclass, field
from email.utils import parsedate_to_datetime

from .cloud_retry import wait


def _seconds(value, now):
    try:
        number = float(value)
        delay = number - now if number >= 1_000_000_000 else number
    except (ValueError, TypeError):
        parts = re.findall(r"(\d+(?:\.\d+)?)(ms|s|m|h)", str(value))
        if parts and "".join(n + u for n, u in parts) == value:
            delay = sum(float(n) * {"ms": .001, "s": 1, "m": 60, "h": 3600}[u] for n, u in parts)
        else:
            try:
                delay = parsedate_to_datetime(value).timestamp() - now
            except (ValueError, TypeError, OverflowError):
                return None
    return max(0.0, delay) if math.isfinite(delay) else None


@dataclass
class RoutePace:
    interval: float = 0.0
    last_dispatch: float | None = None
    last_accepted_dispatch: float | None = None
    interval_basis: dict = field(default_factory=dict)
    rate_limit_eligible: bool = False
    cooldown_until: float = 0.0
    headers: dict = field(default_factory=dict)
    # False when the headers came with a response whose content is withheld: they decide, and are not recorded.
    headers_recordable: bool = True
    lock: threading.RLock = field(default_factory=threading.RLock)

    def delay(self, now, cap):
        if cap == 0:
            return 0.0
        spacing = self.last_accepted_dispatch + min(self.interval, cap) if self.last_accepted_dispatch is not None else 0.0
        return max(0.0, max(spacing, self.cooldown_until) - now)

    def observe(self, status, headers, options, *, monotonic, wall, recordable=True):
        cap = options["pacing_max_interval_seconds"]
        if cap == 0:
            return
        interval, cooldown = 0.0, 0.0
        basis = {}
        if 200 <= status < 300:
            self.last_accepted_dispatch = self.last_dispatch
        if status == 429:
            delay, reason = wait(headers, 1, {**options, "retry_wait_cap_seconds": 3600}, now=wall)
            if reason == "retry-after":
                interval, cooldown = delay, delay
                elapsed = monotonic - self.last_accepted_dispatch if self.last_accepted_dispatch is not None else None
                basis = {"reason": "retry-after", "retry_after_seconds": delay}
                if delay > 0 and elapsed is not None and 0 <= elapsed <= cap:
                    interval += elapsed
                    basis.update(reason="retry-after-from-accepted-dispatch", accepted_to_response_seconds=elapsed)
            elif reason == "retry-after-exceeds-cap":
                interval = cooldown = _seconds(headers["retry-after"], wall) or 0.0
                basis = {"reason": "retry-after", "retry_after_seconds": cooldown}
        for suffix in ("-requests", ""):
            reset = _seconds(headers.get("x-ratelimit-reset" + suffix), wall)
            remaining = headers.get("x-ratelimit-remaining" + suffix)
            limit = headers.get("x-ratelimit-limit" + suffix)
            try:
                capacity = float(remaining if remaining is not None else limit)
            except (TypeError, ValueError):
                continue
            if reset is None or not math.isfinite(capacity) or capacity < 0:
                continue
            spacing = reset / max(1.0, capacity)
            if spacing > interval:
                interval = spacing
                basis = {"reason": "request-reset-capacity", "reset_seconds": reset, "capacity": capacity}
            if capacity == 0:
                cooldown = max(cooldown, reset)
        if interval or cooldown:
            if min(cap, interval) >= self.interval:
                self.interval = min(cap, interval)
                self.interval_basis = basis
                self.rate_limit_eligible = False
                self.headers = dict(headers)
                self.headers_recordable = recordable
            self.cooldown_until = max(self.cooldown_until, monotonic + cooldown)


class RoutePacer:
    def __init__(self):
        self.routes = {}
        self.lock = threading.Lock()

    def route(self, identifier):
        with self.lock:
            return self.routes.setdefault(identifier, RoutePace())


PACER = RoutePacer()
