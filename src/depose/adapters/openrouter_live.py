"""OpenRouter alpha transport for native, transcript-only Scribe sessions."""
import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import nullcontext
import json
import logging
import struct
import threading
import time
from decimal import Decimal
from urllib.parse import urlencode

from ..catalog import openrouter
from ..catalog.published import SESSION_USD
from ..domain import _unique_object

RATE = 48000
OPEN_TIMEOUT = 15
START_TIMEOUT = 10
_HTTP_FAILURES = {
    400: "live-request-rejected", 401: "credential-rejected", 402: "live-balance",
    403: "live-access-denied", 429: "live-rate-limited", 502: "live-unavailable",
    503: "live-unavailable", 504: "live-gateway-timeout",
}
HOURLY = Decimal(SESSION_USD)


class LiveError(Exception):
    def __init__(self, code="dispatch-indeterminate"):
        self.code = code
        super().__init__(code)


class PublicClientPool:
    """Lazy, unauthenticated HTTP client pool reused across live takes in one daemon."""

    def __init__(self, *, factory=openrouter.public_client):
        self._factory = factory
        self._lock = threading.Lock()
        self._client = None
        self._closed = False

    def acquire(self):
        with self._lock:
            if self._closed:
                raise LiveError("cancelled")
            if self._client is None:
                self._client = self._factory()
            return self._client

    def close(self):
        with self._lock:
            self._closed = True
            client, self._client = self._client, None
        if client is not None:
            client.close()


def verify(model, *, client=None, cancelled=None):
    """Require a single, currently ZDR-listed endpoint and the pinned session tariff."""
    endpoint_url, page_url = openrouter.sources(model)
    zdr_url = f"{openrouter.ORIGIN}/api/v1/endpoints/zdr"
    if cancelled is not None and cancelled.is_set():
        raise LiveError("cancelled")

    use_patched_read = client is None and openrouter._read is not openrouter._DEFAULT_READ
    client_cm = (nullcontext(None) if use_patched_read
                 else nullcontext(client) if client is not None
                 else openrouter.public_client())
    abort = threading.Event()

    def is_aborted():
        return abort.is_set() or (cancelled is not None and cancelled.is_set())

    targets = (
        ("endpoints", endpoint_url, "application/json"),
        ("zdr", zdr_url, "application/json"),
        ("page", page_url, "text/html"),
    )

    with client_cm as active_client:
        def fetch(url, media_type):
            if cancelled is not None and cancelled.is_set():
                abort.set()
                raise LiveError("cancelled")
            if abort.is_set():
                raise openrouter.PriceUnavailable("public metadata read was cancelled")
            try:
                if use_patched_read:
                    return openrouter._read(url, media_type)
                return openrouter._stream_read(active_client, url, media_type, is_aborted=is_aborted)
            except Exception:
                abort.set()
                raise

        bodies = {}
        first_error = None
        with ThreadPoolExecutor(max_workers=len(targets), thread_name_prefix="depose-live-meta") as pool:
            futures = {pool.submit(fetch, url, media_type): name for name, url, media_type in targets}
            for future in as_completed(futures):
                name = futures[future]
                try:
                    bodies[name] = future.result()
                except Exception as exc:
                    abort.set()
                    if first_error is None:
                        first_error = exc
        if cancelled is not None and cancelled.is_set():
            raise LiveError("cancelled")
        if first_error is not None:
            raise first_error

    data = json.loads(bodies["endpoints"], object_pairs_hook=_unique_object)["data"]
    endpoint, = data["endpoints"]
    zdr_rows = json.loads(bodies["zdr"], object_pairs_hook=_unique_object)["data"]
    listed, = (row for row in zdr_rows if row["model_id"] == model)
    page = openrouter._StructuredPage()
    page.feed(bodies["page"].decode())
    page.close()
    app, = (item for item in page.documents if isinstance(item, dict)
            and item.get("@type") == "SoftwareApplication" and item.get("url") == page_url)
    offer, = app["offers"]
    # OpenRouter includes Safety Retention rows in the ZDR inventory.
    if (listed.get("safety_retention") is not False or endpoint.get("safety_retention", False) is not False
            or data["id"] != model or data["architecture"]["modality"] != "audio->text"
            or any(row["model_id"] != model or row["tag"] != "elevenlabs" or row["status"] != 0
                   or row["pricing"] != {"prompt": str(HOURLY), "completion": "0", "discount": 0}
                   for row in (endpoint, listed))
            or offer["priceSpecification"] != {"@type": "UnitPriceSpecification", "name": "Session Hours",
                                              "price": HOURLY, "priceCurrency": "USD", "unitText": "per hour"}):
        raise LiveError("cost-unverifiable")


def connect_session(model, language, key):
    from websockets.exceptions import InvalidStatus, WebSocketException
    from websockets.sync.client import connect

    query = {"model": model, "audio_format": "pcm_48000", "commit_strategy": "manual",
             "provider": json.dumps({"only": ["elevenlabs"], "allow_fallbacks": False})}
    if language:
        query["language_code"] = language
    # Frames and upgrade headers must stay out of application debug logging.
    logger = logging.Logger("depose.scribe")
    logger.disabled = True
    try:
        return connect("wss://openrouter.ai/api/alpha/realtime?" + urlencode(query),
                       additional_headers={"Authorization": "Bearer " + key}, proxy=None, logger=logger,
                       compression=None, open_timeout=OPEN_TIMEOUT, close_timeout=1, max_size=65536, max_queue=16)
    except InvalidStatus as exc:
        raise LiveError(_HTTP_FAILURES.get(exc.response.status_code, "live-upgrade-refused")) from None
    except TimeoutError:
        raise LiveError("live-connect-timeout") from None
    except (OSError, WebSocketException):
        raise LiveError("live-connect-failed") from None


def _event(ws, timeout):
    try:
        packet = json.loads(ws.recv(timeout=timeout), object_pairs_hook=_unique_object)
    except (ValueError, RecursionError):
        raise LiveError("live-protocol") from None
    if not isinstance(packet, dict):
        raise LiveError("live-protocol")
    if "error" in packet or packet.get("message_type") == "error":
        raise LiveError("live-provider-error")
    return packet


def transcribe(ws, audio, check, on_revision):
    from websockets.exceptions import WebSocketException

    try:
        return _stream(ws, audio, check, on_revision)
    except (OSError, WebSocketException):
        raise LiveError("live-disconnected") from None


def segment_boundary(size, block):
    # Scribe may commit automatically after about 36 seconds, even in manual mode.
    # Prefer a quiet frame before reaching the hard cut.
    return size >= 27 * RATE * 2 or (
        size >= 22 * RATE * 2 and all(abs(v) < 300 for v, in struct.iter_unpack("<h", block)))


def _stream(ws, audio, check, on_revision):
    try:
        started = _event(ws, START_TIMEOUT)
    except TimeoutError:
        raise LiveError("live-start-timeout") from None
    config = started.get("config")
    # Manual commits are requested explicitly. The server may omit that default in its acknowledgement.
    if (started.get("message_type") != "session_started" or not isinstance(config, dict)
            or config.get("commit_strategy") not in (None, "manual") or config.get("sample_rate") != RATE
            or config.get("audio_format") != "pcm_48000"):
        raise LiveError("live-protocol")
    deadline = None
    final = False
    committed = []
    while True:
        check()
        frame = None if deadline else audio.next_frame()
        if frame:
            block, commit, final = frame
            ws.send(json.dumps({"message_type": "input_audio_chunk", "sample_rate": RATE,
                                "audio_base_64": base64.b64encode(block).decode("ascii"), "commit": commit}))
            if commit:
                deadline = time.monotonic() + 5
        if deadline and time.monotonic() >= deadline:
            raise LiveError("live-final-timeout")
        try:
            event = _event(ws, 0 if frame else .02)
        except TimeoutError:
            continue
        kind, text = event.get("message_type"), event.get("text")
        if not isinstance(text, str) or "\0" in text or len(text.encode()) > 32768:
            raise LiveError("live-protocol")
        check()
        if kind == "partial_transcript":
            on_revision(" ".join([*committed, text]).strip())
        elif kind == "committed_transcript" and deadline:
            if not text.strip():
                raise LiveError("empty")
            committed.append(text.strip())
            joined = " ".join(committed)
            if final:
                return joined
            deadline = None
            on_revision(joined)
        else:
            raise LiveError("partial")
