"""Read a duration tariff from public OpenRouter metadata."""
from __future__ import annotations

import http.cookiejar
import json
import re
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from decimal import Decimal, DecimalException
from html.parser import HTMLParser
from time import monotonic

import httpx

from ..adapters.openrouter_options import OPTIONAL_AUDIO_TARIFFS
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


def corroborated_model(route: str, price: dict) -> str | None:
    """Identify the exact model named by an admitted public duration quote."""
    backend, _, model = route.partition(":")
    quote = price.get("public_quote")
    if not isinstance(quote, dict) or quote.get("usd_per") != "second":
        return None
    endpoints = quote.get("endpoints")
    if (isinstance(endpoints, dict) and endpoints and price.get("freshness") == "fresh"
            and backend == "openrouter" and exact_id(model) and price.get("sources") == list(sources(model))):
        return model
    return None


@dataclass(frozen=True)
class PublicPrice(Wire):
    observed_at: str
    unit: str
    endpoints: dict[str, str]
    keyterms_per_second: str | None = None

    def __post_init__(self):
        observed = datetime.fromisoformat(self.observed_at)
        if observed.tzinfo is None or self.unit != "second" or not 1 <= len(self.endpoints) <= _MAX_ENDPOINTS:
            raise ValueError("invalid public duration observation")
        for tag, amount in self.endpoints.items():
            if not 1 <= len(tag) <= 256 or re.fullmatch(_AMOUNT, amount) is None or Decimal(amount) <= 0:
                raise ValueError("invalid endpoint duration rate")

        if self.keyterms_per_second is not None and (
                set(self.endpoints) != {"elevenlabs"}
                or re.fullmatch(_AMOUNT, self.keyterms_per_second) is None
                or Decimal(self.keyterms_per_second) <= 0):
            raise ValueError("invalid keyterms tariff")

    @property
    def observed_on(self):
        return self.observed_at[:10]

    @property
    def rate(self):
        return duration_rate(max(map(Decimal, self.endpoints.values())), self.unit, "OpenRouter duration tariff")

    def apply(self, row):
        evidence = {"usd_per": self.unit, "endpoints": dict(self.endpoints)}
        if self.keyterms_per_second is not None:
            evidence["keyterms_per_second"] = self.keyterms_per_second
        return replace(row, usd_per_1000min=self.rate, price_observed_on=self.observed_on,
                       price="Highest OpenRouter endpoint standard rate per audio second",
                       price_sources=sources(row.model),
                       public_quote=evidence)


class _NoCookiesPolicy(http.cookiejar.DefaultCookiePolicy):
    def set_ok(self, cookie, request):
        return False

    def return_ok(self, cookie, request):
        return False


def public_client(*, transport: httpx.BaseTransport | None = None) -> httpx.Client:
    """Create an unauthenticated, redirect-free, proxy-free HTTP client for public OpenRouter reads."""
    options = {} if transport is None else {"transport": transport}
    return httpx.Client(
        trust_env=False,
        follow_redirects=False,
        timeout=3.0,
        cookies=http.cookiejar.CookieJar(policy=_NoCookiesPolicy()),
        limits=httpx.Limits(max_connections=3, max_keepalive_connections=3, keepalive_expiry=60.0),
        **options,
    )


def _stream_read(client: httpx.Client, url: str, media_type: str, *, is_aborted=None) -> bytes:
    deadline = monotonic() + 6
    if is_aborted is not None and is_aborted():
        raise PriceUnavailable("public metadata read was cancelled")
    try:
        with client.stream("GET", url, headers={"Accept": media_type, "Accept-Encoding": "identity"}) as response:
            response.raise_for_status()
            if response.headers.get("Content-Encoding", "identity").lower() != "identity":
                raise PriceUnavailable("public metadata returned an unsupported encoding")
            body = bytearray()
            for chunk in response.iter_raw():
                if is_aborted is not None and is_aborted():
                    raise PriceUnavailable("public metadata read was cancelled")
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


def _read(url: str, media_type: str) -> bytes:
    with public_client() as client:
        return _stream_read(client, url, media_type)


_DEFAULT_READ = _read


class _StructuredPage(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.documents = []
        self.parts = None

    def handle_starttag(self, tag, attrs):
        if tag == "script" and ("type", "application/ld+json") in attrs:
            self.parts = []

    def handle_endtag(self, tag):
        if tag == "script" and self.parts is not None:
            self.documents.append(json.loads("".join(self.parts), parse_float=Decimal,
                                             object_pairs_hook=_unique_object, parse_constant=_invalid_constant))
            self.parts = None

    def handle_data(self, data):
        if self.parts is not None:
            self.parts.append(data)


def _confirm_audio_second(body: bytes, page_url: str, prices: dict[str, str]):
    page = _StructuredPage()
    page.feed(body.decode("utf-8"))
    page.close()
    models = [item for item in page.documents if isinstance(item, dict)
              and item.get("@type") == "SoftwareApplication" and item.get("url") == page_url]
    if len(models) != 1 or models[0].get("@context") != "https://schema.org":
        raise PriceUnavailable("model page does not corroborate an exact-ID audio-second tariff")
    offers = models[0].get("offers")
    if not isinstance(offers, list) or not 1 <= len(offers) <= 2:
        raise PriceUnavailable("model page does not corroborate an unambiguous audio-second offer")
    vendor = page_url.removeprefix(f"{ORIGIN}/").split("/", 1)[0]
    rates = {}
    for offer in offers:
        name, amount = _audio_offer(offer)
        if name in rates or name not in ("Audio Seconds", OPTIONAL_AUDIO_TARIFFS.get(vendor)):
            raise PriceUnavailable("model page does not corroborate an unambiguous audio-second offer")
        rates[name] = amount
    if "Audio Seconds" not in rates:
        raise PriceUnavailable("model page does not corroborate an audio-second tariff")
    # The page publishes the starting rate. Admission uses the highest endpoint rate.
    if rates["Audio Seconds"] != min(map(Decimal, prices.values())):
        raise PriceUnavailable("model page and endpoint prices disagree")
    keyterms = rates.get("Keyterms Audio Seconds")
    return format(keyterms, "f") if keyterms is not None and set(prices) == {"elevenlabs"} else None


def _audio_offer(offer):
    if not isinstance(offer, dict):
        raise PriceUnavailable("model page does not corroborate an audio-second tariff")
    spec = offer.get("priceSpecification")
    if (offer.get("@type") != "Offer" or offer.get("priceCurrency") != "USD"
            or set(offer) != {"@type", "priceCurrency", "priceSpecification"}
            or not isinstance(spec, dict) or set(spec) != {"@type", "name", "priceCurrency", "unitText", "price"}
            or spec["@type"] != "UnitPriceSpecification" or not isinstance(spec["name"], str)
            or spec["priceCurrency"] != "USD" or spec["unitText"] != "per second"):
        raise PriceUnavailable("model page does not corroborate an audio-second tariff")
    amount = spec["price"]
    if type(amount) not in (Decimal, int) or amount <= 0:
        raise PriceUnavailable("model page does not corroborate a positive audio-second tariff")
    return spec["name"], amount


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
        if endpoint.get("model_id", model) != model:
            raise NotTranscription("public metadata returned a different endpoint model ID")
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
        keyterms = _confirm_audio_second(_read(page_url, "text/html"), page_url, prices)
        return PublicPrice(observed_at, "second", prices, keyterms)
    except PriceUnavailable:
        raise
    except (KeyError, TypeError, ValueError, RecursionError, DecimalException):
        raise PriceUnavailable("public price metadata is malformed or incomplete") from None
