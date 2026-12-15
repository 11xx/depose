"""One bounded, manually committed OpenRouter Scribe session per recording."""
from __future__ import annotations

import base64
import hashlib
import json
import logging
import socket
import threading
import time
from concurrent.futures import Future
from datetime import UTC, datetime
from decimal import Decimal
from urllib.parse import urlencode

from . import keys
from .catalog import openrouter
from .catalog.published import LIVE, SESSION_USD
from .dictation_state import DailyExposure
from .domain import ProviderFailure, _unique_object
from .pipeline import usage

MODELS = tuple(LIVE)
_RATE = 48000
_FRAME = _RATE * 2 // 20
_SESSION_SECONDS = 65
# Reserve connection time including an allowance for shutdown. A missing
# provider receipt never releases a possibly billed part of the reservation.
_HOURLY = Decimal(SESSION_USD)
_RESERVE = _HOURLY * 72 / 3600


class LiveError(Exception):
    def __init__(self, code="dispatch-indeterminate"):
        self.code = code
        super().__init__(code)


def live_model(route):
    if route is not None and route.network_eligible:
        for model in MODELS:
            if route.pinned_route == f"openrouter:{model}":
                return model
    return None


def _verify(model):
    """Require a single, currently ZDR-listed endpoint and the pinned session tariff."""
    endpoint_url, page_url = openrouter.sources(model)

    def public(url):
        return json.loads(openrouter._read(url, "application/json"), object_pairs_hook=_unique_object)["data"]

    data = public(endpoint_url)
    endpoint, = data["endpoints"]
    listed, = (row for row in public(f"{openrouter.ORIGIN}/api/v1/endpoints/zdr") if row["model_id"] == model)
    page = openrouter._StructuredPage()
    page.feed(openrouter._read(page_url, "text/html").decode())
    page.close()
    app, = (item for item in page.documents if isinstance(item, dict)
            and item.get("@type") == "SoftwareApplication" and item.get("url") == page_url)
    offer, = app["offers"]
    if (data["id"] != model or data["architecture"]["modality"] != "audio->text"
            or any(row["model_id"] != model or row["tag"] != "elevenlabs" or row["status"] != 0
                   or row["pricing"] != {"prompt": str(_HOURLY), "completion": "0", "discount": 0}
                   for row in (endpoint, listed))
            or offer["priceSpecification"] != {"@type": "UnitPriceSpecification", "name": "Session Hours",
                                              "price": _HOURLY, "priceCurrency": "USD", "unitText": "per hour"}):
        raise LiveError("cost-unverifiable")


def _connect(model, language, key):
    from websockets.sync.client import connect

    query = {"model": model, "audio_format": "pcm_48000", "commit_strategy": "manual",
             "provider": json.dumps({"only": ["elevenlabs"], "allow_fallbacks": False})}
    if language:
        query["language_code"] = language
    # Frames and upgrade headers must stay out of application debug logging.
    logger = logging.Logger("depose.scribe")
    logger.disabled = True
    return connect("wss://openrouter.ai/api/alpha/realtime?" + urlencode(query),
                   additional_headers={"Authorization": "Bearer " + key}, proxy=None, logger=logger,
                   compression=None, open_timeout=5, close_timeout=1, max_size=65536, max_queue=16)


def _event(ws, timeout):
    packet = json.loads(ws.recv(timeout=timeout), object_pairs_hook=_unique_object)
    if not isinstance(packet, dict) or "error" in packet:
        raise LiveError()
    return packet


class AudioBuffer:
    """Capture never waits on the network. Overflow invalidates the whole reading."""

    def __init__(self):
        self.lock = threading.Lock()
        self.data = bytearray()
        self.failed = False
        self.done = False
        self.samples = 0

    def feed(self, pcm):
        with self.lock:
            if self.failed:
                return
            self.samples += len(pcm) // 2
            if self.done or len(pcm) % 2 or len(self.data) + len(pcm) > 10 * _RATE * 2:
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
            del self.data[:_FRAME]
            return block, self.done and not self.data


class LiveSession:
    """The callback receives replacement hypotheses. Only result() returns final text."""

    def __init__(self, take, audio, routes, on_revision):
        self.take, self.audio = take, audio
        self.ready = Future()
        self.routes, self.on_revision = routes, on_revision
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
        _verify(self.model)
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
            with _connect(self.model, language, key) as ws:
                self.ws = ws
                self._check()
                text = self._stream(ws)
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

    def _stream(self, ws):
        started = _event(ws, 5)
        config = started.get("config", {})
        if (started.get("message_type") != "session_started" or config.get("commit_strategy") != "manual"
                or config.get("sample_rate") != _RATE or config.get("audio_format") != "pcm_48000"):
            raise LiveError()
        deadline = None
        while True:
            self._check()
            frame = None if deadline else self.audio.next_frame()
            if frame:
                block, final = frame
                ws.send(json.dumps({"message_type": "input_audio_chunk", "sample_rate": _RATE,
                                    "audio_base_64": base64.b64encode(block).decode("ascii"), "commit": final}))
                if final:
                    deadline = time.monotonic() + 5
            if deadline and time.monotonic() >= deadline:
                raise LiveError("partial")
            try:
                event = _event(ws, 0 if frame else .02)
            except TimeoutError:
                continue
            kind, text = event.get("message_type"), event.get("text")
            if not isinstance(text, str) or "\0" in text or len(text.encode()) > 32768:
                raise LiveError()
            self._check()
            if kind == "partial_transcript":
                self.on_revision(text)
            elif kind == "committed_transcript" and deadline:
                if not text.strip():
                    raise LiveError("empty")
                return text.strip()
            else:
                raise LiveError("partial")
