"""Process-local minimum spacing and server cooldowns for cloud routes."""
from __future__ import annotations

import hashlib
import hmac
import math
import os
import re
import threading
from dataclasses import dataclass, field
from email.utils import parsedate_to_datetime

from .cloud_retry import wait

_MARK_KEY = os.urandom(32)


def _mark(headers) -> bytes:
    """A keyed digest of a set of headers: it tells two sets apart and gives back nothing of either."""
    canonical = "\0".join(f"{name}\0{value}" for name, value in sorted(headers.items()))
    return hmac.new(_MARK_KEY, canonical.encode("utf-8", "surrogateescape"), hashlib.sha256).digest()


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
    # The headers the interval was learned from, when their response was retained; empty otherwise.
    headers: dict = field(default_factory=dict)
    learned: int = 0  # how many observations have set the interval; names the one it currently rests on
    mark: bytes | None = None  # the mark of the headers the interval was learned from, retained or not
    lock: threading.RLock = field(default_factory=threading.RLock)

    def delay(self, now, cap):
        if cap == 0:
            return 0.0
        spacing = self.last_accepted_dispatch + min(self.interval, cap) if self.last_accepted_dispatch is not None else 0.0
        return max(0.0, max(spacing, self.cooldown_until) - now)

    def observe(self, status, headers, options, *, monotonic, wall, retained=True):
        """Learn the pace a response asks for. Returns `learned` when the interval rests on this response.

        Of a response that is not retained the pace keeps the numbers computed here and the mark of its
        headers, and none of the headers.
        """
        cap = options["pacing_max_interval_seconds"]
        if cap == 0:
            return None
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
                self.headers = dict(headers) if retained else {}
                self.mark = _mark(headers)
                self.learned += 1
                self.cooldown_until = max(self.cooldown_until, monotonic + cooldown)
                return self.learned
            self.cooldown_until = max(self.cooldown_until, monotonic + cooldown)
        # A response that repeats the headers the interval was learned from rests on the same observation.
        return self.learned if self.mark == _mark(headers) else None


class RoutePacer:
    def __init__(self):
        self.routes = {}
        self.lock = threading.Lock()

    def route(self, identifier):
        with self.lock:
            return self.routes.setdefault(identifier, RoutePace())


PACER = RoutePacer()
