"""One bounded, manually committed OpenRouter Scribe session per recording."""
from __future__ import annotations

import hashlib
import socket
import threading
import time
from concurrent.futures import Future
from datetime import UTC, datetime
from decimal import Decimal

from . import keys
from .adapters import openrouter_live as adapter
from .adapters.openrouter_live import LiveError
from .catalog.published import LIVE
from .dictation_state import DailyExposure
from .domain import ErrorCode, ProviderFailure
from .intake_credentials import credential_failure
from .pipeline import usage

MODELS = tuple(LIVE)
_RATE = adapter.RATE
_FRAME = _RATE * 2 // 20
# Keep the first samples while endpoint checks, upgrade and session start run.
_BUFFER_SECONDS = adapter.OPEN_TIMEOUT + adapter.START_TIMEOUT + 5
_STEP_SECONDS = 36
_INITIAL_SECONDS = 2 * _STEP_SECONDS
_SHUTDOWN_SECONDS = 7
# Reserve connection time including an allowance for shutdown. A missing
# provider receipt never releases a possibly billed part of the reservation.
_RESERVE = adapter.HOURLY * _INITIAL_SECONDS / 3600


class _SessionBudget:
    """The stream renews only while making progress. A blocked socket still expires."""

    def __init__(self, cap, daily):
        self.cap = Decimal(str(cap)) if cap is not None else None
        self.daily = DailyExposure(daily)
        self.refusal = None
        self.seconds = _INITIAL_SECONDS
        self.finished = threading.Event()
        self.expired = False
        self.started = time.monotonic()

    @property
    def limit(self):
        if self.refusal:
            return self.refusal
        if self.seconds == adapter.SESSION_SECONDS:
            return "live-session-limit"
        return "live-reservation-timeout"

    @property
    def cost(self):
        return adapter.HOURLY * self.seconds / 3600

    def remaining(self):
        return self.started + self.seconds - _SHUTDOWN_SECONDS - time.monotonic()

    def watch(self, interrupt):
        while not self.finished.wait(max(0, self.remaining())):
            if self.remaining() <= 0:
                self.expired = True
                interrupt()
                return

    def check(self):
        remaining = self.remaining()
        if self.expired or remaining <= 0:
            raise LiveError(self.limit)
        if remaining > adapter.COMMIT_TIMEOUT or self.seconds >= adapter.SESSION_SECONDS or self.refusal:
            return
        extension = min(_STEP_SECONDS, adapter.SESSION_SECONDS - self.seconds)
        extra = adapter.HOURLY * extension / 3600
        if self.cap is not None and self.cost + extra > self.cap:
            self.refusal = "live-request-budget"
            return
        try:
            self.daily.reserve(extra)
        except ProviderFailure as exc:
            if exc.problem.code is not ErrorCode.COST_CEILING_EXCEEDED:
                raise
            self.refusal = "live-daily-budget"
            return
        elapsed = self.remaining() <= 0
        self.seconds += extension
        if self.expired or elapsed:
            raise LiveError(self.limit)


def live_model(route):
    if route is not None and route.network_eligible:
        for model in MODELS:
            if route.pinned_route == f"openrouter:{model}":
                return model
    return None


class AudioBuffer:
    """Capture never waits on the network. Overflow invalidates the whole reading."""

    def __init__(self):
        self.lock = threading.Lock()
        self.data = bytearray()
        self.failure = None
        self.done = False
        self.segment_bytes = 0

    def feed(self, pcm):
        with self.lock:
            if self.failure:
                return
            if self.done or len(pcm) % 2:
                self.failure = "live-invalid-audio"
                return
            if len(self.data) + len(pcm) > _BUFFER_SECONDS * _RATE * 2:
                self.failure = "live-buffer-full"
                return
            self.data.extend(pcm)

    def seal(self):
        with self.lock:
            self.done = True

    def next_frame(self):
        with self.lock:
            if self.failure:
                raise LiveError(self.failure)
            # Hold back the last audio sample for an unambiguous final commit.
            if len(self.data) <= _FRAME and not self.done:
                return None
            if not self.data:
                raise LiveError("empty")
            block = bytes(self.data[:_FRAME])
            size = self.segment_bytes + len(block)
            boundary = adapter.segment_boundary(size, block)
            # Avoid a second, very short commit when the user releases near a cut.
            if boundary and len(self.data) - len(block) < 2 * _RATE * 2:
                if not self.done:
                    return None
                boundary = False
            del self.data[:len(block)]
            final = self.done and not self.data
            self.segment_bytes = 0 if boundary else size
            return block, boundary or final, final


class LiveSession:
    """The callback receives replacement hypotheses. Only result() returns final text."""

    def __init__(self, take, audio, routes, on_revision, *, http_pool=None):
        self.take, self.audio = take, audio
        self.ready = Future()
        self.routes, self.on_revision = routes, on_revision
        self.http_pool = http_pool
        self.model = live_model(take.routing)
        self.cancelled = threading.Event()
        self.ws = None
        self.error = self.detail = self.text = None
        self.thread = threading.Thread(target=self._run, name="depose-scribe", daemon=True)

    def checkpoint(self, history, stopped):
        try:
            history.checkpoint(self.take, stopped, self.ready)
        except Exception as exc:
            if not self.ready.done():
                self.ready.set_exception(exc)
            else:
                self.cancel()
            raise

    def start(self):
        self.thread.start()

    def cancel(self):
        self.cancelled.set()
        self._interrupt()

    def _interrupt(self):
        ws = self.ws
        if ws is not None:
            try:
                ws.socket.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass

    def _check(self):
        if self.cancelled.is_set():
            raise LiveError("cancelled")
        if self.audio.failure and not self.error:
            raise LiveError(self.audio.failure)

    def wait(self):
        """Wait for exposure accounting even when capture or the stream failed."""
        self.thread.join()
        return self.take

    def result(self):
        self.wait()
        self._check()
        if self.error:
            raise LiveError(self.error, detail=self.detail)
        if not self.text:
            raise LiveError("empty")
        return self.text

    def _run(self):
        try:
            self.text = self._transcribe()
        except LiveError as exc:
            self.error, self.detail = exc.code, exc.detail
        except keys.KeyUnavailable as exc:
            self.error, detail = credential_failure(exc.problem, include_label=False)
            self.detail = {**(detail or {}), "live": True}
        except ProviderFailure as exc:
            self.error = exc.problem.code.value
        except Exception:
            self.error = "live-processing-failed" if self.take.exposed else "live-setup-failed"
        finally:
            if self.error:
                with self.audio.lock:
                    self.audio.data.clear()
                    self.audio.failure = self.error
                self.on_revision("")

    def _transcribe(self):
        self.ready.result()
        self._check()
        if not self.model or self.take.state != "recording" or self.take.exposed:
            raise LiveError("settings")
        _, cap, _ = self.routes.live_policy(self.take.routing)
        if cap is not None and Decimal(str(cap)) < _RESERVE:
            raise LiveError("live-request-budget")
        client = self.http_pool.acquire() if self.http_pool is not None else None
        try:
            adapter.verify(self.model, client=client, cancelled=self.cancelled)
        except adapter.openrouter.PriceUnavailable:
            raise LiveError("live-metadata-unavailable") from None
        self._check()
        key = keys.resolve("openrouter").value
        self._check()
        # Public metadata reads and key retrieval may span a settings change.
        request, _, daily = self.routes.live_policy(self.take.routing)
        budget = _SessionBudget(cap, daily)
        try:
            settle = budget.daily.reserve(_RESERVE)
        except ProviderFailure as exc:
            if exc.problem.code is ErrorCode.COST_CEILING_EXCEEDED:
                raise LiveError("live-daily-budget") from None
            raise
        try:
            self._check()
            try:
                self.take = self.take.update(exposed=True)
            except OSError:
                raise LiveError("exposure") from None
            self._check()
        except Exception:
            settle(0, unsent=True)
            raise

        def check_stream():
            self._check()
            budget.check()
            self._check()

        started = budget.started = time.monotonic()
        watchdog = threading.Thread(target=budget.watch, args=(self._interrupt,), daemon=True)
        watchdog.start()
        outcome = "failed"
        language = next(iter(request["hints.languages"]), None)
        try:
            with adapter.connect_session(self.model, language, key) as ws:
                self.ws = ws
                check_stream()
                text = adapter.transcribe(ws, self.audio, check_stream, self.on_revision)
            self._check()
            if request.dictionary_rules:
                from .corrections import correct_text
                text = correct_text(text, request.dictionary_rules, language=language,
                                    projection_sha256=hashlib.sha256(text.encode()).hexdigest(),
                                    utterance_id="live")["text"]
            outcome = "succeeded"
            return text
        except LiveError:
            if budget.expired:
                raise LiveError(budget.limit) from None
            raise
        finally:
            budget.finished.set()
            watchdog.join()
            self.ws = None
            route = self.take.routing.pinned_route
            try:
                usage._append({"time": datetime.now(UTC).isoformat(), "surface": usage.NATIVE_DICTATION,
                               "setup": self.take.routing.setup, "route": route, "route_basis": "dispatch",
                               "outcome": outcome, "timings": {"total": time.monotonic() - started},
                               "estimated_usd": float(budget.cost), "cloud_posts": 1, "cloud_routes": [route],
                               "reused": False, "other_cloud_route": False, "transport": "realtime"})
            except OSError:
                raise LiveError("storage-failure") from None
