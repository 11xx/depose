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


def structured_request(candidate, *, mai_diarization=True, speakers=None):
    """Structured fields a request forwards; MAI asks for diarization when speakers apply or text policy asks."""
    if candidate.explicit_only:
        return {}
    qualification = candidate.structured_timing
    if qualification:
        payload = {"response_format": qualification.response_format,
                   "timestamp_granularities": list(qualification.granularities),
                   "provider": {"options": {qualification.requested_provider: {}}}}
    elif candidate.backend == "openrouter" and candidate.model in MAI_DIARIZATION_MODELS:
        payload = {"response_format": "verbose_json", "timestamp_granularities": ["segment", "word"],
                   "provider": {"options": {"azure": {}}}}
    else:
        return {}
    if qualification and qualification.requested_provider == "elevenlabs":
        payload["provider"]["options"]["elevenlabs"]["tag_audio_events"] = False
    if candidate.model in MAI_DIARIZATION_MODELS and (mai_diarization or speakers):
        payload["provider"]["options"].setdefault("azure", {})["diarization"] = {"enabled": True}
    return payload


def provider_options(candidate, *, mai_diarization=True, speakers=None):
    return structured_request(candidate, mai_diarization=mai_diarization, speakers=speakers).get(
        "provider", {}).get("options", {})


def observation(candidate, raw, *, status="unavailable", reason=None, identity, options=None):
    qualification = candidate.structured_timing
    return TimingObservation(status, TimingOrigin.CHUNK_ONLY, reason, candidate.model,
        provider_options(candidate) if options is None else options,
        identity.get("model") if isinstance(identity.get("model"), str) else None,
        identity.get("provider") if isinstance(identity.get("provider"), str) else None,
        asdict(qualification) if qualification else None)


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


def normalize(candidate, raw, chunk, *, identity, options=None):
    """Accept consistent timing only for the qualified request options and generation-lookup identity.

    `options` are the provider options the request forwarded, defaulting to the route's own.
    """
    fallback = chunk_text(raw)
    qualification = candidate.structured_timing
    observed = observation(candidate, raw, identity=identity, options=options)
    if qualification is None:
        return fallback, replace(observed, status="unqualified", reason="route-not-qualified")
    if not qualification.admits(observed.provider_options):
        return fallback, replace(observed, status="unqualified", reason="unqualified-option-combination")
    output = []
    try:
        for field, expected in (("provider", qualification.reported_provider), ("model", qualification.reported_model)):
            value = identity.get(field)
            if not isinstance(value, str) or not value.strip():
                raise _TimingInvalid(f"missing-reported-{field}")
            if value.casefold() != expected.casefold():
                raise _TimingInvalid(f"reported-{field}-substitution")
            if raw.get(field) is not None and raw[field] != value:
                raise _TimingInvalid(f"reported-{field}-conflict")
        if not isinstance(raw.get("text"), str):
            raise _TimingInvalid("missing-transcript-text")
        duration = chunk.input_end - chunk.input_start
        segments = _units(raw, "segments", "text", duration, "segment" in qualification.granularities)
        output = [{"text": s["text"], "start": s["start"], "end": s["end"], "words": [],
                   "word_joiner": " ", "_source_index": s["_source_index"],
                   "segment_timing_origin": TimingOrigin.CLOUD_SEGMENT.value} for s in segments]
        words = _units(raw, "words", "word", duration, "word" in qualification.granularities,
                       consistent=not segments)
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
        return output, replace(observed, status="accepted", basis=basis)
    except _TimingInvalid as exc:
        if output:
            for native in output:
                native["words"] = []
            return output, replace(observed, status="degraded", basis=TimingOrigin.CLOUD_SEGMENT, reason=str(exc))
        return fallback, replace(observed, status="degraded", reason=str(exc))
