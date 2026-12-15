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
from .domain import ProviderFailure
from .pipeline import usage

MODELS = tuple(LIVE)
_RATE = adapter.RATE
_FRAME = _RATE * 2 // 20
# Keep the first samples while endpoint checks, upgrade and session start run.
_BUFFER_SECONDS = adapter.OPEN_TIMEOUT + adapter.START_TIMEOUT + 5
_SESSION_SECONDS = 65
# Reserve connection time including an allowance for shutdown. A missing
# provider receipt never releases a possibly billed part of the reservation.
_RESERVE = adapter.HOURLY * 72 / 3600
_DEFAULT_VERIFY = adapter.verify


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
        self.failed = False
        self.done = False
        self.samples = 0
        self.segment_bytes = 0

    def feed(self, pcm):
        with self.lock:
            if self.failed:
                return
            self.samples += len(pcm) // 2
            if self.done or len(pcm) % 2 or len(self.data) + len(pcm) > _BUFFER_SECONDS * _RATE * 2:
                self.failed = True
                return
            self.data.extend(pcm)

    def seal(self):
        with self.lock:
            self.done = True

    def next_frame(self):
        with self.lock:
            if self.failed or self.samples > 60 * _RATE:
                raise LiveError("partial")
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
        self.error = self.text = None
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
        ws = self.ws
        if ws is not None:
            try:
                ws.socket.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass

    def _check(self):
        if self.cancelled.is_set():
            raise LiveError("cancelled")
        if self.audio.failed and not self.error:
            raise LiveError("partial")

    def wait(self):
        """Wait for exposure accounting even when capture or the stream failed."""
        self.thread.join()
        return self.take

    def result(self):
        self.wait()
        self._check()
        if self.error:
            raise LiveError(self.error)
        if not self.text:
            raise LiveError("empty")
        return self.text

    def _run(self):
        try:
            self.text = self._transcribe()
        except LiveError as exc:
            self.error = exc.code
        except keys.KeyUnavailable:
            self.error = "credential-unavailable"
        except ProviderFailure as exc:
            self.error = exc.problem.code.value
        except Exception:
            self.error = "dispatch-indeterminate" if self.take.exposed else "cost-unverifiable"
        finally:
            if self.error:
                with self.audio.lock:
                    self.audio.data.clear()
                    self.audio.failed = True
                self.on_revision("")

    def _transcribe(self):
        self.ready.result()
        self._check()
        if not self.model or self.take.state != "recording" or self.take.exposed:
            raise LiveError("settings")
        _, cap, _ = self.routes.live_policy(self.take.routing)
        if cap is not None and Decimal(str(cap)) < _RESERVE:
            raise LiveError("cost-ceiling-exceeded")
        if adapter.verify is _DEFAULT_VERIFY:
            client = None
            if (self.http_pool is not None
                    and adapter.openrouter._read is adapter.openrouter._DEFAULT_READ):
                client = self.http_pool.acquire()
            adapter.verify(self.model, client=client, cancelled=self.cancelled)
        else:
            adapter.verify(self.model)
        self._check()
        key = keys.resolve("openrouter").value
        self._check()
        # Public metadata reads and key retrieval may span a settings change.
        request, _, daily = self.routes.live_policy(self.take.routing)
        settle = DailyExposure(daily).reserve(_RESERVE)
        try:
            self._check()
            self.take = self.take.update(exposed=True)
            self._check()
        except Exception:
            settle(0, unsent=True)
            raise
        started = time.monotonic()
        timer = threading.Timer(_SESSION_SECONDS, self.cancel)
        timer.start()
        outcome = "failed"
        language = next(iter(request["hints.languages"]), None)
        try:
            with adapter.connect_session(self.model, language, key) as ws:
                self.ws = ws
                self._check()
                text = adapter.transcribe(ws, self.audio, self._check, self.on_revision)
            self._check()
            if request.dictionary_rules:
                from .corrections import correct_text
                text = correct_text(text, request.dictionary_rules, language=language,
                                    projection_sha256=hashlib.sha256(text.encode()).hexdigest(),
                                    utterance_id="live")["text"]
            outcome = "succeeded"
            return text
        finally:
            timer.cancel()
            self.ws = None
            route = self.take.routing.pinned_route
            try:
                usage._append({"time": datetime.now(UTC).isoformat(), "surface": usage.NATIVE_DICTATION,
                               "setup": self.take.routing.setup, "route": route, "route_basis": "dispatch",
                               "outcome": outcome, "timings": {"total": time.monotonic() - started},
                               "estimated_usd": float(_RESERVE), "cloud_posts": 1, "cloud_routes": [route],
                               "reused": False, "other_cloud_route": False, "transport": "realtime"})
            except OSError:
                raise LiveError("storage-failure") from None
