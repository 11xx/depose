"""Reads a catalog data file into typed rows, refusing what it does not understand.

The file is TOML. Top-level tables hold what rows share by name (`media`, `shutdowns`,
`hint_observations`, `claims`); `[[cloud]]` and `[[local]]` hold one row each; `presets` and
`special` name rows by route, `backend:model`.

A price is `usd` per `per`, in the unit its source quotes. It is converted to USD per 1000
audio minutes and rounded up to the micro-dollar. A row's price may carry a `promotion`
with its own rate, last day, sources and observation date.
"""
from __future__ import annotations

from datetime import date
from decimal import Decimal
from fractions import Fraction
import math
from pathlib import Path
import tomllib

from ..domain import cost_upper_bound
from .features import FEATURES, Advertised, Claim, Parameter, Qualified
from .rows import (Aligner, Catalog, ContentPreference, GPUMemoryRequirement, LocalCandidate, MediaPolicy, ModelCandidate,
                   ModelCapabilities, Preset, Promotion, ShutdownAnnouncement, StructuredTimingQualification)

SHIPPED = Path(__file__).with_name("catalog.toml")
# How many of each price unit make 1000 audio minutes.
UNITS_PER_1000MIN = {"second": 60000, "minute": 1000, "hour": Fraction(1000, 60), "1000-minutes": 1}
MICROS_PER_USD = 1_000_000
_REQUIRED = object()


class _Table:
    """A table read key by key; whatever is left unread is an error."""

    def __init__(self, value, where):
        if not isinstance(value, dict):
            raise ValueError(f"{where} must be a table")
        self.rest, self.where = dict(value), where

    def take(self, key, default=_REQUIRED, kind=None):
        if key not in self.rest:
            if default is _REQUIRED:
                raise ValueError(f"{self.where} needs `{key}`")
            return default
        value = self.rest.pop(key)
        if kind is not None and (not isinstance(value, kind) or isinstance(value, bool) and kind is not bool):
            raise ValueError(f"{self.where}: `{key}` has the wrong type")
        return value

    def strings(self, key, default=_REQUIRED):
        value = self.take(key, default, list)
        if not all(isinstance(item, str) for item in value):
            raise ValueError(f"{self.where}: `{key}` lists strings")
        return tuple(value)

    def named(self, key, shared, default=_REQUIRED):
        """The shared table entry this key names."""
        name = self.take(key, default, str)
        return default if name is default else self.lookup(key, name, shared)

    def lookup(self, key, name, shared):
        if name not in shared:
            raise ValueError(f"{self.where}: `{key}` names `{name}`, which is not defined")
        return shared[name]

    def done(self):
        if self.rest:
            raise ValueError(f"{self.where} has unknown keys: {', '.join(sorted(self.rest))}")


def _day(value, where):
    try:
        date.fromisoformat(value)
    except (TypeError, ValueError):
        raise ValueError(f"{where} needs an ISO date") from None
    return value


def _usd_per_1000min(table, *, allow_zero=False):
    usd = Decimal(table.take("usd", kind=(int, Decimal)))
    per = table.take("per", kind=str)
    return duration_rate(usd, per, table.where, allow_zero=allow_zero)


def duration_rate(usd: Decimal, per: str, where: str, *, allow_zero=False) -> float:
    if (per not in UNITS_PER_1000MIN or not usd.is_finite() or usd.adjusted() > 308
            or usd < 0 or (not allow_zero and usd == 0)):
        sign = "nonnegative" if allow_zero else "positive"
        raise ValueError(f"{where} needs a finite, {sign} `usd` per one of {', '.join(UNITS_PER_1000MIN)}")
    # Even in the smallest price unit, a positive rate below this threshold rounds to one micro-dollar.
    if 0 < usd < Decimal("1e-12"):
        return 1 / MICROS_PER_USD
    micros = math.ceil(Fraction(usd) * UNITS_PER_1000MIN[per] * MICROS_PER_USD)
    rate = cost_upper_bound(Fraction(micros, MICROS_PER_USD))
    if not math.isfinite(rate):
        raise ValueError(f"{where} needs a finite normalized rate")
    return rate


def _thaw(value, *, sequence=tuple):
    """Restore ordinary JSON numbers and the row's expected sequence type."""
    if isinstance(value, dict):
        return {key: _thaw(item, sequence=sequence) for key, item in value.items()}
    if isinstance(value, list):
        return sequence(_thaw(item, sequence=sequence) for item in value)
    return float(value) if isinstance(value, Decimal) else value


def _memory(rows, where):
    result = []
    for index, row in enumerate(rows):
        table = _Table(row, f"{where} memory {index + 1}")
        result.append(GPUMemoryRequirement(table.take("compute_type", kind=str), table.take("peak_mb", kind=int),
                                           table.take("provenance", kind=str), table.take("basis", kind=str)))
        table.done()
    if not result:
        raise ValueError(f"{where} needs a memory requirement")
    return tuple(result)


def _media(value, where):
    table = _Table(value, where)
    policy = MediaPolicy(frozenset(table.strings("copy_codecs")), table.take("max_chunk_bytes", kind=int),
                         table.take("safe_codec", kind=str), table.take("safe_extension", kind=str),
                         table.take("safe_segment_format", kind=str), table.strings("safe_codec_args"),
                         table.take("safe_bytes_per_second", kind=int), table.take("copy_webm_opus", False, bool))
    table.done()
    return policy


def _shutdown(value, where):
    table = _Table(value, where)
    shutdown = ShutdownAnnouncement(*(table.take(key, kind=str) for key in
                                      ("announced_on", "shutdown_on", "observed_on", "service", "source")))
    table.done()
    return shutdown


def _claim(feature, value, where):
    table = _Table(value, f"{where}.{feature}")
    parameters = {}
    for name, parameter in table.take("parameters", {}, dict).items():
        fields = _Table(parameter, f"{table.where} parameter {name}")
        parameters[name] = Parameter(fields.take("kind", kind=str), fields.take("minimum", None, int),
                                     fields.take("maximum", None, int), fields.strings("values", []))
        fields.done()
    observed_on = table.take("observed_on", None, str)
    claim = Claim(feature, table.take("status", kind=str), table.strings("establishes", []),
                  table.take("statement", "", str), table.strings("sources", []),
                  observed_on and _day(observed_on, table.where), parameters, table.take("mapping", None, str),
                  table.take("output_scope", None, str), table.strings("affects", []), table.strings("conflicts", []),
                  table.take("note", "", str))
    table.done()
    return claim


def _claims(value, where):
    """One set of claims, in the order the features are declared."""
    table = _Table(value, where)
    unknown = sorted(set(table.rest) - set(FEATURES))
    if unknown:
        raise ValueError(f"{where} names unknown features: {', '.join(unknown)}")
    return tuple(_claim(feature, table.rest[feature], where) for feature in table.rest)


def _price(value, where):
    """The price fields of a row: its description, standard rate, observation, sources and promotion."""
    table = _Table(value, where)
    fields = {"price": table.take("description", kind=str),
              "price_observed_on": _day(table.take("observed_on"), where),
              "price_sources": table.strings("sources", []),
              "usd_per_1000min": _usd_per_1000min(table) if "usd" in table.rest else None}
    if "promotion" in table.rest:
        promotion = _Table(table.take("promotion"), f"{where} promotion")
        fields["promotion"] = Promotion(_usd_per_1000min(promotion, allow_zero=True),
                                        _day(promotion.take("last_day"), promotion.where),
                                        promotion.strings("sources"),
                                        _day(promotion.take("observed_on"), promotion.where))
        promotion.done()
    if "public_quote" in table.rest:
        from .openrouter import PublicPrice
        quote = _Table(table.take("public_quote"), f"{where} public quote")
        endpoints = quote.take("endpoints", kind=dict)
        keyterms = quote.take("keyterms_per_second", kind=str)
        observed = PublicPrice(fields["price_observed_on"] + "T00:00:00+00:00", "second", endpoints, keyterms)
        quote.done()
        if observed.rate != fields["usd_per_1000min"]:
            raise ValueError(f"{where} public quote must corroborate the base price")
        fields["public_quote"] = {"usd_per": "second", "endpoints": endpoints, "keyterms_per_second": keyterms}
    table.done()
    if fields["usd_per_1000min"] is not None and not (
            fields["price_sources"] and all(source.startswith("https://") for source in fields["price_sources"])):
        raise ValueError(f"{where} cites the documents its rate was read from")
    return fields


def _timing(value, where):
    table = _Table(value, where)
    qualification = StructuredTimingQualification(
        table.take("requested_model", kind=str), table.take("requested_provider", kind=str),
        table.take("response_format", kind=str), table.strings("granularities"),
        table.take("reported_model", kind=str), table.take("reported_provider", kind=str),
        _day(table.take("observed_on"), where), table.take("fixture", kind=str), table.take("fixture_sha256", kind=str),
        _thaw(table.take("provider_options", {}, dict), sequence=list),
        _thaw(table.take("top_level", {}, dict), sequence=list))
    table.done()
    return qualification


def _request_qualifications(table, backend, model):
    result = {}
    for feature, fields in table.take("request_qualifications", {}, dict).items():
        shape = _Table(fields, f"{table.where} {feature} qualification")
        result[feature] = Qualified(backend, model, shape.take("requested_provider", kind=str),
            shape.take("reported_model", kind=str), shape.take("reported_provider", kind=str),
            _thaw(shape.take("provider_options", {}, dict), sequence=list),
            shape.take("response_format", None, str), shape.strings("granularities", []),
            shape.strings("establishes"), _day(shape.take("observed_on"), shape.where),
            shape.take("fixture", kind=str), shape.take("fixture_sha256", kind=str),
            _thaw(shape.take("top_level", {}, dict), sequence=list))
        shape.done()
    return result


def _content_preferences(table):
    result = []
    for value in table.take("content_preferences", [], list):
        profile = _Table(value, f"{table.where} content preference")
        thresholds = {name: float(profile.take(name, kind=(int, Decimal))) for name in ("singing_share", "music_share")
                      if name in profile.rest}
        result.append(ContentPreference(profile.take("source", kind=str),
                                        _day(profile.take("observed_on"), profile.where),
                                        profile.take("language", None, str), **thresholds))
        profile.done()
    return tuple(result)


def _cloud(value, shared):
    head = _Table(value, "a cloud row")
    backend, model = head.take("backend", kind=str), head.take("model", kind=str)
    table = _Table(head.rest, f"{backend}:{model}")
    capabilities = _Table(table.take("capabilities", {}), f"{table.where} capabilities")
    hints = capabilities.take("language_hints", 0, (int, str))
    if isinstance(hints, str) and hints != "any":
        raise ValueError(f"{capabilities.where}: `language_hints` is a count or \"any\"")
    flags = {name: capabilities.take(name, False, bool)
             for name in ("prompt", "keywords", "formatting_prompt", "timestamps", "diarization",
                          "segment_timing_from_words")}
    capabilities.done()
    advertised = None
    if "advertised" in table.rest:
        page = _Table(table.take("advertised"), f"{table.where} advertised")
        advertised = Advertised(_day(page.take("observed_on"), page.where), page.strings("features"),
                                page.take("source", kind=str))
        page.done()
    speed_factor = table.take("speed_factor", None, (int, Decimal))
    hint_observation = table.named("language_hint_observation", shared["hint_observations"], None)
    row = ModelCandidate(
        backend, model, table.take("label", kind=str), aa_wer=table.take("aa_wer", "unranked", str),
        speed_factor=None if speed_factor is None else float(speed_factor), note=table.take("note", kind=str),
        capabilities=ModelCapabilities(language_hints=None if hints == "any" else hints, **flags),
        media_policy=table.named("media", shared["media"]),
        use_cases=table.take("use_cases", {}, dict), use_case_note=table.take("use_case_note", "", str),
        zdr=table.take("zdr", None, bool),
        structured_timing=_timing(table.take("structured_timing"), f"{table.where} structured timing")
        if "structured_timing" in table.rest else None,
        speaker_timing=_timing(table.take("speaker_timing"), f"{table.where} speaker timing")
        if "speaker_timing" in table.rest else None,
        clean_timing=_timing(table.take("clean_timing"), f"{table.where} clean timing")
        if "clean_timing" in table.rest else None,
        shutdown=table.named("shutdown", shared["shutdowns"], None),
        timing_qualification_attempt=_thaw(table.take("timing_qualification_attempt", {}, dict)),
        auto_requires_language_hint=hint_observation is not None,
        language_hint_observation=hint_observation or {},
        claims=tuple(claim for name in table.strings("claims", [])
                     for claim in table.lookup("claims", name, shared["claims"])),
        request_qualifications=_request_qualifications(table, backend, model),
        explicit_only=table.take("explicit_only", False, bool),
        advertised=advertised, content_preferences=_content_preferences(table),
        **_price(table.take("price"), f"{table.where} price"))
    table.done()
    return row


def _local(value):
    table = _Table(value, "a local row")
    row = LocalCandidate(table.take("model", kind=str), table.take("label", kind=str),
                         engine=table.take("engine", kind=str), segment_timing=table.take("segment_timing", kind=str),
                         word_timing=table.take("word_timing", kind=str), languages=table.strings("languages"),
                         gpu_memory=_memory(table.take("gpu_memory", kind=list), f"local row {value.get('model')}"),
                         auto_select=table.take("auto_select", kind=bool),
                         content_preferences=_content_preferences(table))
    table.done()
    return row


def _aligner(value):
    table = _Table(value, "aligner")
    aligner = Aligner(table.take("model", kind=str), float(table.take("reference_seconds", kind=(int, Decimal))),
                      table.take("variable_memory_mb", kind=int),
                      _memory([table.take("memory", kind=dict)], "aligner")[0])
    table.done()
    return aligner


def _unique(rows, key, what):
    seen = {}
    for row in rows:
        if seen.setdefault(key(row), row) is not row:
            raise ValueError(f"{what} {':'.join(key(row))} is declared twice")
    return seen


def parse(text: str) -> Catalog:
    """The catalog a data file declares."""
    top = _Table(tomllib.loads(text, parse_float=Decimal), "the catalog")
    shared = {
        "media": {name: _media(value, f"media.{name}") for name, value in top.take("media", kind=dict).items()},
        "shutdowns": {name: _shutdown(value, f"shutdowns.{name}")
                      for name, value in top.take("shutdowns", {}, dict).items()},
        "hint_observations": {name: _thaw(value) for name, value in top.take("hint_observations", {}, dict).items()},
        "claims": {name: _claims(value, f"claims.{name}") for name, value in top.take("claims", {}, dict).items()},
    }
    use_cases = top.strings("use_cases")
    cloud = _unique([_cloud(row, shared) for row in top.take("cloud", kind=list)],
                    lambda row: (row.backend, row.model), "cloud row")
    routes = {f"{backend}:{model}": row for (backend, model), row in cloud.items()}
    for route, row in routes.items():
        if row.explicit_only and row.use_cases:
            raise ValueError(f"{route} is explicit-only and cannot designate a use case")
        if not set(row.use_cases) <= set(use_cases) or not all(type(lean) is int for lean in row.use_cases.values()):
            raise ValueError(f"{route} leans toward a use case the catalog does not declare")

    def named(route, where):
        if route not in routes:
            raise ValueError(f"{where} names {route}, which is not a cloud row")
        return routes[route]

    def automatic(route, where):
        row = named(route, where)
        if row.explicit_only:
            raise ValueError(f"{where} cannot select explicit-only route {route}")
        return row

    evidence_routes = top.strings("evidence_routes", [])
    if len(set(evidence_routes)) != len(evidence_routes):
        raise ValueError("evidence_routes must name distinct routes")
    for route in evidence_routes:
        automatic(route, "evidence_routes")
    dictation_routes = top.strings("dictation_routes", [])
    if len(set(dictation_routes)) != len(dictation_routes) or any(
            automatic(route, "dictation_routes").zdr is not True for route in dictation_routes):
        raise ValueError("dictation_routes must name distinct ZDR routes")
    presets = {}
    for name, value in top.take("presets", kind=dict).items():
        table = _Table(value, f"preset {name}")
        summary, members = table.take("summary", kind=str), table.strings("routes")
        table.done()
        if not members or len(set(members)) != len(members):
            raise ValueError(f"preset {name} names each of its routes once, and at least one")
        presets[name] = Preset(name, summary, tuple(automatic(route, table.where) for route in members))
    special = {mode: automatic(route, f"special mode {mode}") for mode, route in top.take("special", kind=dict).items()}
    chosen = {id(row) for preset in presets.values() for row in preset.candidates} | {id(row) for row in special.values()}
    aliases = top.take("use_case_aliases", {}, dict)
    if not set(aliases.values()) <= set(use_cases):
        raise ValueError("a use-case alias names a use case the catalog does not declare")
    dynamic_media = top.named("dynamic_media", shared["media"], None)
    catalog = Catalog(
        snapshot_date=_day(top.take("snapshot_date"), "the catalog's snapshot_date"),
        use_cases=use_cases, use_case_aliases=aliases, presets=presets, special=special,
        listed=tuple(row for row in routes.values() if id(row) not in chosen),
        local=tuple(_unique([_local(row) for row in top.take("local", kind=list)],
                            lambda row: (row.engine, row.model), "local row").values()),
        unclassified_local_memory=_memory(top.take("unclassified_local_memory", kind=list), "unclassified local"),
        aligner=_aligner(top.take("aligner")), table_notes=top.strings("table_notes", []), dynamic_media=dynamic_media,
        dictation_routes=dictation_routes, evidence_routes=evidence_routes)
    top.done()
    return catalog


def shipped() -> Catalog:
    return parse(SHIPPED.read_text(encoding="utf-8"))
