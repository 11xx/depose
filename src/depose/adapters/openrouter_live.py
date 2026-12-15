"""OpenRouter alpha transport for native, transcript-only Scribe sessions."""
import base64
import json
import logging
import time
from decimal import Decimal
from urllib.parse import urlencode

from ..catalog import openrouter
from ..catalog.published import SESSION_USD
from ..domain import _unique_object

RATE = 48000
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


def transcribe(ws, audio, check, on_revision):
    started = _event(ws, 5)
    config = started.get("config", {})
    if (started.get("message_type") != "session_started" or config.get("commit_strategy") != "manual"
            or config.get("sample_rate") != RATE or config.get("audio_format") != "pcm_48000"):
        raise LiveError()
    deadline = None
    while True:
        check()
        frame = None if deadline else audio.next_frame()
        if frame:
            block, final = frame
            ws.send(json.dumps({"message_type": "input_audio_chunk", "sample_rate": RATE,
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
        check()
        if kind == "partial_transcript":
            on_revision(text)
        elif kind == "committed_transcript" and deadline:
            if not text.strip():
                raise LiveError("empty")
            return text.strip()
        else:
            raise LiveError("partial")
