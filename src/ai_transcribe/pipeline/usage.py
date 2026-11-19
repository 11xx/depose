"""Measure one logical transcription and append its content-free usage record."""
import fcntl
import os
import stat
import time
from contextlib import contextmanager
from dataclasses import replace
from datetime import UTC, datetime
from math import isfinite
from pathlib import Path

from .. import _durability, catalog
from ..adapters.fixture import ROUTE as FIXTURE_ROUTE
from ..catalog.openrouter import corroborated_model
from ..domain import ErrorCode, Problem, Processing, ProviderFailure, cost_upper_bound, json_bytes
from ..request import CALLER_TAG, RETENTION
from ..result import STAGES, Cost, primary_reading, refused, reported_model, status_word
from ..settings import shown_name


class StageTimer:
    """Time pipeline stages while forwarding progress notifications."""

    def __init__(self, progress=None):
        self._progress = progress
        self._started = time.monotonic()
        self._stage = None
        self._since = self._started
        self._seconds = {}

    def __call__(self, phase, **detail):
        if phase in STAGES and phase != "total":
            now = time.monotonic()
            self._close(now)
            self._stage, self._since = phase, now
        if self._progress is not None:
            self._progress(phase, **detail)

    def _close(self, now):
        if self._stage is not None:
            self._seconds[self._stage] = self._seconds.get(self._stage, 0.0) + (now - self._since)
            self._stage = None

    def timings(self):
        now = time.monotonic()
        self._close(now)
        return {**{stage: round(seconds, 6) for stage, seconds in self._seconds.items()},
                "total": round(now - self._started, 6)}


class Call:
    def __init__(self, request, surface, progress, setup):
        self.request = request
        self.surface = surface if surface in ("run", "bare", "everyday", "provide", "job run", "serve", "replay") else "run"
        self.setup = setup or request.setup
        self.timer = StageTimer(progress)
        self.budget = None
        self.duration = None
        self.route = self.model = None
        self.reused_public_model = None
        self.reused = False
        self.started = False

    def reading(self, route, inference):
        self.route = route
        self.model = reported_model(inference, route)

    def reuse(self, records=()):
        self.reused = True
        primary, data, self.duration = primary_reading(records)
        self.reading(primary["route"] if primary else None, data)
        if self.route and data.get("backend") == "openrouter" and self.route == f"openrouter:{data.get('model')}":
            self.reused_public_model = _verified_public_model(primary, records)

    @property
    def cost(self):
        budget = self.budget
        if budget is None or not budget.upload_count:
            return Cost(0.0, 0.0)
        identifiers = [identifier for data, _ in budget.reconciled.values()
                       if (identifier := (data.get("generation") or {}).get("generation_id"))]
        complete = len(budget.reported_costs) == budget.upload_count
        reported = budget.actual_cost_usd if complete and len(set(identifiers)) == len(identifiers) else None
        return Cost(cost_upper_bound(budget.upload_estimate), reported)

    @property
    def provider_inference_seconds(self):
        budget = self.budget
        if not budget or not budget.upload_count or len(budget.reconciled) != budget.upload_count:
            return None
        timings = {}
        for data, _ in budget.reconciled.values():
            generation = data.get("generation") or {}
            if generation.get("state") != "available":
                return None
            identifier = generation.get("generation_id")
            amount = (generation.get("metadata") or {}).get("generation_time")
            if not identifier or identifier in timings or type(amount) not in (int, float) or not isfinite(amount) or amount < 0:
                return None
            timings[identifier] = amount / 1000
        return sum(timings.values())

    def record(self, status, timings=None):
        if self.request[RETENTION] == "none":
            return None
        known = {f"{row.backend}:{row.model}": row for row in catalog.cloud_candidates()}
        local = {f"local:{row.engine}:{profile}:{row.model}" for row in catalog.LOCAL_CANDIDATES
                 for profile in ("cpu", "cuda")}
        budget = self.budget
        dispatches = sorted(budget.upload_routes) if budget else []
        route = self.route or (dispatches[0] if len(dispatches) == 1 else None)
        public_dispatches = budget.public_upload_routes if budget else set()
        cloud_routes = known.keys() | public_dispatches
        public_model = route.partition(":")[2] if route in public_dispatches else self.reused_public_model
        candidate = known.get(route)
        models = {candidate.model} if candidate else {route.rsplit(":", 1)[-1]} if route in local else set()
        if candidate and candidate.structured_timing:
            models.add(candidate.structured_timing.reported_model)
        if public_model:
            models.add(public_model)
        if route != FIXTURE_ROUTE and route not in cloud_routes and route not in local and not public_model:
            route = None
        costs = self.cost
        measurements = {
            "setup": self.setup if self.setup and shown_name(self.setup) == self.setup else None,
            "caller_tag": self.request[CALLER_TAG],
            "route": route,
            "route_basis": ("reading" if self.route else "dispatch") if route else None,
            "reported_model": self.model if self.model in models else None,
            "audio_seconds": self.duration,
            "provider_inference_seconds": self.provider_inference_seconds,
            "bytes_sent": None if budget and budget.upload_size_unknown else (budget.upload_bytes if budget else 0),
            "estimated_usd": costs.estimated_usd,
            "reported_usd": costs.reported_usd,
            "cloud_posts": budget.upload_count if budget else 0,
            "cloud_routes": [r for r in dispatches if r in cloud_routes],
            "other_cloud_route": any(r not in cloud_routes or r != route for r in dispatches),
            "reused": self.reused,
        }
        try:
            _append({"time": datetime.now(UTC).isoformat(), "surface": self.surface, "outcome": status,
                     "timings": self.timer.timings() if timings is None else timings,
                     **{key: value for key, value in measurements.items() if value is not None}})
        except OSError:
            return Problem.make(ErrorCode.STORAGE_FAILURE, "Usage receipt could not be stored")
        return None

    def envelope(self, envelope, *, timings=None):
        problem = self.record(status_word(envelope.status, envelope.problems), timings)
        return replace(envelope, problems=(*envelope.problems, problem)) if problem else envelope


def _verified_public_model(primary, records):
    """Recover public admission from a recorded dispatch linked to the primary inference."""
    by_path = {f"records/{record.id}.json": record for record in records}
    inference = by_path[primary["inference"]["path"]]
    if inference.kind == "cloud-generation-inference":
        inference = next((source for ref in inference.references
                          if (source := by_path.get(ref.path)) and source.kind == "inference"), None)
    if inference is None or inference.kind != "inference":
        return None
    route = primary["route"]
    model = route.partition(":")[2]
    for ref in inference.references:
        request = by_path.get(ref.path)
        if (request is None or request.kind != "cloud-request" or request.data.get("route") != route
                or request.data.get("requested_model") != model or not request.data.get("dispatched_at_utc")):
            continue
        for price_ref in request.references:
            price = by_path.get(price_ref.path)
            if (price and price.kind == "price-evidence" and price.status.processing is Processing.SUCCEEDED
                    and corroborated_model(route, price.data)):
                return model
    return None


@contextmanager
def account(request, surface, progress=None, setup=None):
    call = Call(request, surface, progress, setup)
    try:
        yield call
    except KeyboardInterrupt:
        call.record("cancelled")
        raise
    except ProviderFailure as exc:
        call.record(refused(surface, exc.problem).status)
        raise
    except (TypeError, ValueError):
        call.record("refused")
        raise
    except Exception:
        call.record("failed")
        raise


def _directory():
    state = Path(os.environ.get("XDG_STATE_HOME") or Path.home() / ".local/state")
    return state / "ai-transcribe"


def _append(data):
    directory = _durability.open_directory(_directory(), create=True)
    try:
        fd = os.open("usage.jsonl", os.O_WRONLY | os.O_APPEND | os.O_CREAT | os.O_NOFOLLOW |
                     os.O_NONBLOCK | os.O_CLOEXEC, 0o600, dir_fd=directory)
        try:
            _check_file(fd)
            fcntl.flock(fd, fcntl.LOCK_EX)
            size = os.fstat(fd).st_size
            body = json_bytes(data)
            try:
                if os.write(fd, body) != len(body):
                    raise OSError("Incomplete usage receipt")
                os.fsync(fd)
                os.fsync(directory)
            except BaseException:
                os.ftruncate(fd, size)
                raise
        finally:
            os.close(fd)
    finally:
        os.close(directory)


@contextmanager
def read_ledger():
    """Hold a shared lock over the existing ledger. An absent ledger is empty."""
    try:
        directory = _durability.open_directory(_directory())
    except FileNotFoundError:
        yield ()
        return
    try:
        try:
            fd = _durability.open_regular(directory, "usage.jsonl")
        except FileNotFoundError:
            yield ()
            return
        with os.fdopen(fd, "rb") as lines:
            _check_file(lines.fileno())
            fcntl.flock(lines, fcntl.LOCK_SH)
            yield lines
    finally:
        os.close(directory)


def _check_file(fd):
    info = os.fstat(fd)
    if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1
            or info.st_uid != os.getuid() or info.st_mode & 0o077):
        raise OSError("Unsafe usage receipt file")
