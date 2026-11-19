"""Read a duration tariff from public OpenRouter metadata."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from decimal import Decimal
from fractions import Fraction
from html.parser import HTMLParser
from time import monotonic

import httpx

from ..domain import Wire, _invalid_constant, _unique_object
from .data import duration_rate

ORIGIN = "https://openrouter.ai"
_MODEL = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9._-]{0,99}/[a-zA-Z0-9][a-zA-Z0-9._-]{0,99}")
_AMOUNT = r"[0-9]{1,12}(?:\.[0-9]{1,30})?"
_LIMIT = 4 * 1024 * 1024
_MAX_ENDPOINTS = 100


class PriceUnavailable(ValueError):
    """The public metadata did not establish a usable price."""


class NotTranscription(PriceUnavailable):
    """The endpoint metadata did not describe the requested audio transcription model."""


def exact_id(model: str) -> bool:
    return _MODEL.fullmatch(model) is not None


def sources(model: str) -> tuple[str, str]:
    if not exact_id(model):
        raise PriceUnavailable("expected an exact OpenRouter namespace/model ID")
    return f"{ORIGIN}/api/v1/models/{model}/endpoints", f"{ORIGIN}/{model}"


@dataclass(frozen=True)
class PublicPrice(Wire):
    observed_at: str
    unit: str
    endpoints: dict[str, str]

    def __post_init__(self):
        observed = datetime.fromisoformat(self.observed_at)
        if observed.tzinfo is None or self.unit != "second" or not 1 <= len(self.endpoints) <= _MAX_ENDPOINTS:
            raise ValueError("invalid public duration observation")
        for tag, amount in self.endpoints.items():
            if not 1 <= len(tag) <= 256 or re.fullmatch(_AMOUNT, amount) is None or Decimal(amount) <= 0:
                raise ValueError("invalid endpoint duration rate")

    @property
    def observed_on(self):
        return self.observed_at[:10]

    @property
    def rate(self):
        return duration_rate(max(map(Decimal, self.endpoints.values())), self.unit, "OpenRouter duration tariff")

    def apply(self, row):
        return replace(row, usd_per_1000min=self.rate, price_observed_on=self.observed_on,
                       price="Highest OpenRouter endpoint standard rate per audio second",
                       price_sources=sources(row.model),
                       public_quote={"usd_per": self.unit, "endpoints": dict(self.endpoints)})


def _read(url: str, media_type: str) -> bytes:
    deadline = monotonic() + 6
    try:
        with httpx.Client(trust_env=False, follow_redirects=False, timeout=3.0) as client:
            with client.stream("GET", url, headers={"Accept": media_type, "Accept-Encoding": "identity"}) as response:
                response.raise_for_status()
                if response.headers.get("Content-Encoding", "identity").lower() != "identity":
                    raise PriceUnavailable("public metadata returned an unsupported encoding")
                body = bytearray()
                for chunk in response.iter_raw():
                    if monotonic() > deadline or len(body) + len(chunk) > _LIMIT:
                        raise PriceUnavailable("public metadata exceeded the time or size limit")
                    body.extend(chunk)
                if monotonic() > deadline:
                    raise PriceUnavailable("public metadata exceeded the time limit")
                return bytes(body)
    except httpx.HTTPStatusError as exc:
        raise PriceUnavailable(f"public metadata returned HTTP {exc.response.status_code}") from None
    except httpx.HTTPError:
        raise PriceUnavailable("public metadata could not be read within the network limits") from None


class _PageText(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts = []
        self.hidden = None

    def handle_starttag(self, tag, attrs):
        if self.hidden is None and tag in ("script", "style", "template"):
            self.hidden = tag

    def handle_endtag(self, tag):
        if self.hidden == tag:
            self.hidden = None

    def handle_data(self, data):
        if self.hidden is None:
            self.parts.append(data)


def _confirm_audio_second(body: bytes, model: str, prices: dict[str, str]):
    page = _PageText()
    page.feed(body.decode("utf-8"))
    page.close()
    parts = [part.strip() for part in page.parts]
    visible = " ".join(" ".join(parts).split())
    # The model summary quotes the starting rate. The provider table labels its
    # common price column Audio /sec. A token chart elsewhere is a different tariff.
    summary = re.findall(rf"\bModalities\s+Price\s+(?:from\s+)?\$\s*({_AMOUNT})\s*/\s*second\s+Released\b",
                         visible, re.IGNORECASE)
    model_heading = rf"(?<![\w./-]){re.escape(model)}(?![\w./-])"
    if (not re.search(model_heading, visible) or len(summary) != 1
            or not re.search(r"\bAudio\s*/\s*sec\b", visible, re.IGNORECASE)):
        raise PriceUnavailable("model page does not corroborate an audio-second tariff")
    shown = Decimal(summary[0])
    cheapest = min(map(Decimal, prices.values()))
    # The page rounds for display, while the endpoint API supplies rate precision.
    if shown <= 0 or abs(Fraction(shown) - Fraction(cheapest)) > Fraction(10) ** shown.as_tuple().exponent / 2:
        raise PriceUnavailable("model page and endpoint prices disagree")


def _endpoint_prices(body: bytes, model: str) -> dict[str, str]:
    data = json.loads(body, object_pairs_hook=_unique_object, parse_constant=_invalid_constant)["data"]
    if data["id"] != model:
        raise NotTranscription("public metadata returned a different model ID")
    architecture = data["architecture"]
    if architecture["input_modalities"] != ["audio"] or architecture["output_modalities"] != ["transcription"]:
        raise NotTranscription("model is not an audio transcription route")
    endpoints = data["endpoints"]
    if not isinstance(endpoints, list) or not 1 <= len(endpoints) <= _MAX_ENDPOINTS:
        raise PriceUnavailable("endpoint metadata did not publish a bounded set of prices")
    result = {}
    for endpoint in endpoints:
        tag, price = endpoint["tag"], endpoint["pricing"]
        if (not isinstance(tag, str) or not tag or tag in result
                or set(price) - {"prompt", "completion", "discount"}):
            raise PriceUnavailable("endpoint price includes unknown or conflicting billing fields")
        prompt, completion = price["prompt"], price["completion"]
        if (not isinstance(prompt, str) or re.fullmatch(_AMOUNT, prompt) is None or Decimal(prompt) <= 0
                or not isinstance(completion, str) or re.fullmatch(_AMOUNT, completion) is None or Decimal(completion) != 0
                or price.get("discount", 0) != 0):
            raise PriceUnavailable("endpoint price is token-based, discounted, or lacks a positive duration rate")
        result[tag] = prompt
    return result


def quote(model: str) -> PublicPrice:
    endpoint_url, page_url = sources(model)
    observed_at = datetime.now(timezone.utc).astimezone().isoformat(timespec="microseconds")
    try:
        prices = _endpoint_prices(_read(endpoint_url, "application/json"), model)
        _confirm_audio_second(_read(page_url, "text/html"), model, prices)
        return PublicPrice(observed_at, "second", prices)
    except PriceUnavailable:
        raise
    except (KeyError, TypeError, ValueError, RecursionError):
        raise PriceUnavailable("public price metadata is malformed or incomplete") from None
