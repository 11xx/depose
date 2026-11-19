"""Qualified OpenRouter timing and explicit chunk-only observations."""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, replace
from typing import Literal

from ..cloud_text import WordAssignmentError, assign_words, chunk_text, text_key
from ..domain import TimingOrigin, Wire
from .openrouter_options import MAI_DIARIZATION_MODELS


@dataclass(frozen=True)
class TimingObservation(Wire):
    status: Literal["unqualified", "accepted", "degraded", "unavailable"]
    basis: TimingOrigin
    reason: str | None
    requested_model: str
    provider_options: dict
    reported_model: str | None
    reported_provider: str | None
    qualification: dict | None


    @classmethod
    def from_dict(cls, value):
        value = dict(value)
        if "requested_provider" in value:
            provider = value.pop("requested_provider")
            value.setdefault("provider_options", {provider: {}} if provider else {})
        return super().from_dict(value)


def structured_request(candidate, *, mai_diarization=True, speakers=None, timing="any", clean=False):
    """Build the structured request for one observed shape."""
    if candidate.explicit_only:
        return {}
    qualification = candidate.structured_timing
    if speakers and candidate.speaker_timing and timing != "word":
        qualification = candidate.speaker_timing
    if clean:
        qualification = candidate.clean_timing
    if qualification:
        payload = {"response_format": qualification.response_format,
                   "timestamp_granularities": list(qualification.granularities),
                   **qualification.top_level}
        if qualification.provider_options:
            payload["provider"] = {"options": dict(qualification.provider_options)}
        if candidate.model in MAI_DIARIZATION_MODELS and not (mai_diarization or speakers):
            payload["provider"] = {"options": {"azure": {}}}
        return payload
    if candidate.backend == "openrouter" and candidate.model in MAI_DIARIZATION_MODELS:
        azure = {"diarization": {"enabled": True}} if mai_diarization or speakers else {}
        return {"response_format": "verbose_json", "timestamp_granularities": ["segment", "word"],
                "provider": {"options": {"azure": azure}}}
    return {}


def provider_options(candidate, *, mai_diarization=True, speakers=None):
    return structured_request(candidate, mai_diarization=mai_diarization, speakers=speakers).get(
        "provider", {}).get("options", {})


def wire_contract(payload):
    """Keep timing controls alongside supplier options without recording vocabulary."""
    return {key: payload[key] for key in ("response_format", "timestamp_granularities", "diarize") if key in payload} | (
        {"keyterms": True} if payload.get("keyterms") else {})


def matches_contract(shape, options, contract):
    if contract is None:
        # Older retained timing records carry only supplier options.
        return not shape.top_level and shape.admits(options)
    controls = {key: value for key, value in contract.items()
                if key not in ("response_format", "timestamp_granularities")}
    return (contract.get("response_format") == shape.response_format
            and tuple(contract.get("timestamp_granularities", ())) == shape.granularities
            and shape.admits(options, top_level=controls))


def matching_shape(candidate, options, contract):
    shapes = (candidate.structured_timing, candidate.speaker_timing, candidate.clean_timing)
    if contract is None and candidate.structured_timing and not candidate.structured_timing.provider_options:
        return None
    return next((shape for shape in shapes if shape and matches_contract(shape, options, contract)), None)


def observation(candidate, raw, *, status="unavailable", reason=None, identity, options=None, qualification=None):
    qualification = qualification or candidate.structured_timing
    retained = asdict(qualification) if qualification else None
    if retained and not retained["top_level"]:
        del retained["top_level"]
    return TimingObservation(status, TimingOrigin.CHUNK_ONLY, reason, candidate.model,
        provider_options(candidate) if options is None else options,
        identity.get("model") if isinstance(identity.get("model"), str) else None,
        identity.get("provider") if isinstance(identity.get("provider"), str) else None,
        retained)


class _TimingInvalid(ValueError):
    pass


def _units(raw, field, text_field, duration, required, *, consistent=True):
    values = raw.get(field)
    if values is None and not required:
        return []
    if not isinstance(values, list) or required and raw["text"].strip() and not values:
        raise _TimingInvalid(f"missing-or-invalid-{field}")
    if field == "segments":
        values = [{**item, "_source_index": index} if isinstance(item, dict) else item
                  for index, item in enumerate(values)
                  if not (isinstance(item, dict) and isinstance(item.get(text_field), str)
                          and not item[text_field].strip())]
        if required and raw["text"].strip() and not values:
            raise _TimingInvalid(f"missing-or-invalid-{field}")
    previous = (0, 0)
    for item in values:
        if not isinstance(item, dict) or not isinstance(item.get(text_field), str) or not item[text_field].strip():
            raise _TimingInvalid(f"invalid-{field}-text")
        start, end = item.get("start"), item.get("end")
        if (type(start) not in (int, float) or type(end) not in (int, float)
                or type(start) is float and not math.isfinite(start)
                or type(end) is float and not math.isfinite(end)
                or not 0 <= start <= end <= duration):
            raise _TimingInvalid(f"out-of-range-{field}")
        if start < previous[0] or field == "words" and end < previous[1]:
            raise _TimingInvalid(f"nonmonotonic-{field}")
        previous = (start, end)
    if consistent and values and text_key(" ".join(item[text_field] for item in values)) != text_key(raw["text"]):
        raise _TimingInvalid(f"inconsistent-{field}-text")
    return values


def normalize(candidate, raw, chunk, *, identity, options=None, contract=None):
    """Accept consistent timing only for the qualified request options and generation-lookup identity.

    `options` are the provider options the request forwarded, defaulting to the route's own.
    """
    fallback = chunk_text(raw)
    options = provider_options(candidate) if options is None else options
    qualification = matching_shape(candidate, options, contract)
    observed = observation(candidate, raw, identity=identity, options=options, qualification=qualification)
    if qualification is None:
        reason = "unqualified-option-combination" if candidate.structured_timing else "route-not-qualified"
        return fallback, replace(observed, status="unqualified", reason=reason)
    try:
        for field, expected in (("provider", qualification.reported_provider), ("model", qualification.reported_model)):
            value = identity.get(field)
            if not isinstance(value, str) or not value.strip():
                raise _TimingInvalid(f"missing-reported-{field}")
            if value.casefold() != expected.casefold():
                raise _TimingInvalid(f"reported-{field}-substitution")
            if raw.get(field) is not None and raw[field] != value:
                raise _TimingInvalid(f"reported-{field}-conflict")
    except _TimingInvalid as exc:
        return fallback, replace(observed, status="degraded", reason=str(exc))
    output, basis, reason = timing_units(raw, chunk, qualification)
    return (fallback if basis is TimingOrigin.CHUNK_ONLY else output,
            replace(observed, status="degraded" if reason else "accepted", basis=basis, reason=reason))


def timing_units(raw, chunk, qualification):
    """Read candidate units. Exposing their times also requires a verified supplier."""
    output = []
    try:
        if not isinstance(raw.get("text"), str):
            raise _TimingInvalid("missing-transcript-text")
        duration = chunk.input_end - chunk.input_start
        segments = _units(raw, "segments", "text", duration, "segment" in qualification.granularities)
        output = [{"text": s["text"], "start": s["start"], "end": s["end"], "words": [],
                   "word_joiner": " ", "_source_index": s["_source_index"],
                   "segment_timing_origin": TimingOrigin.CLOUD_SEGMENT.value} for s in segments]
        words = (_units(raw, "words", "word", duration, True, consistent=not segments)
                 if "word" in qualification.granularities else [])
        if not output and not words and raw["text"].strip():
            raise _TimingInvalid("missing-qualified-timing")
        if segments and words:
            if any(s.get("words") for s in segments):
                segments = [{**s, "words": _units({"text": s["text"], "words": s.get("words")},
                             "words", "word", duration, True)} for s in segments]
            try:
                groups = assign_words(segments, words)
            except WordAssignmentError as exc:
                raise _TimingInvalid(str(exc)) from exc
            for native, owned in zip(output, groups):
                native["words"] = owned if "word" in qualification.granularities else []
        elif words:
            output = [{"text": raw["text"], "words": words, "word_joiner": " ",
                       "segment_timing_origin": TimingOrigin.CLOUD_WORD_DERIVED.value}]
        for native in output:
            native["word_timing_origin"] = TimingOrigin.CLOUD_WORD.value
        basis = TimingOrigin.CLOUD_WORD if "word" in qualification.granularities else TimingOrigin.CLOUD_SEGMENT
        return output, basis, None
    except _TimingInvalid as exc:
        if output:
            for native in output:
                native["words"] = []
            return output, TimingOrigin.CLOUD_SEGMENT, str(exc)
        return [], TimingOrigin.CHUNK_ONLY, str(exc)
