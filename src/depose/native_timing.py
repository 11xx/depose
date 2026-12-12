"""Numeric stage observations collected only during native dictation."""

from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
from math import isfinite
from time import monotonic_ns

def cloud_attempts(fields):
    if (timing := _current.get()) is not None:
        timing.update(fields)


_STAGES = frozenset({
    "reserve_ms", "usage_write_ms",
    "audio_check_ms", "prepare_ms", "route_resolve_ms", "observation_ms",
    "preflight_ms", "gpu_admit_ms", "worker_start_ms", "model_load_ms", "inference_ms",
})
_current = ContextVar("native_timings", default=None)


@contextmanager
def collect():
    timing = {}
    token = _current.set(timing)
    try:
        yield timing
    finally:
        _current.reset(token)


def _duration(value):
    if type(value) is int:
        return 0 <= value <= 10**15
    return type(value) is float and isfinite(value) and 0 <= value <= 10**15


def stages(timing):
    if not isinstance(timing, dict):
        return {}
    return {key: round(timing[key], 1) for key in sorted(_STAGES & timing.keys()) if _duration(timing[key])}


def elapsed(stage, seconds):
    timing = _current.get()
    if timing is not None and _duration(seconds * 1000):
        timing[stage] = timing.get(stage, 0.0) + seconds * 1000


@contextmanager
def measuring(stage):
    if _current.get() is None:
        yield
        return
    started = monotonic_ns()
    try:
        yield
    finally:
        elapsed(stage, (monotonic_ns() - started) / 1e9)


def timed(stage):
    def decorate(function):
        @wraps(function)
        def wrapped(*args, **kwargs):
            if _current.get() is None:
                return function(*args, **kwargs)
            with measuring(stage):
                return function(*args, **kwargs)
        return wrapped
    return decorate


def local_admitted():
    if (timing := _current.get()) is not None:
        timing.setdefault("local_admitted_ns", monotonic_ns())


def admission(timing, clock, started):
    if not isinstance(timing, dict) or "admitted" in clock:
        return
    moment = timing.get("local_admitted_ns")
    if type(moment) is int and started <= moment <= clock.get("text", monotonic_ns()):
        clock["admitted"] = moment


def worker_rows(rows):
    if _current.get() is None:
        return
    for row in rows:
        for key, stage in (("load_wall_seconds", "model_load_ms"), ("inference_wall_seconds", "inference_ms")):
            if _duration(value := row.get(key)):
                elapsed(stage, value)
