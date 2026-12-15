"""OpenRouter alpha transport for native, transcript-only Scribe sessions."""
import base64
import json
import logging
import struct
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


def verify(model):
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
