"""Qualified OpenRouter timing and explicit chunk-only observations."""
from __future__ import annotations

import math
import re
import unicodedata
from dataclasses import asdict, dataclass, replace
from typing import Literal

from .domain import TimingOrigin, Wire
from .stage_tools import invalid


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


def structured_request(candidate):
    qualification = candidate.structured_timing
    if qualification:
        return {"response_format": qualification.response_format,
                "timestamp_granularities": list(qualification.granularities),
                "provider": {"options": {qualification.requested_provider: {}}}}
    if candidate.backend == "openrouter" and candidate.model == "microsoft/mai-transcribe-2":
        return {"response_format": "verbose_json", "timestamp_granularities": ["segment", "word"],
                "provider": {"options": {"azure": {}}}}
    return {}


def provider_options(candidate):
    return structured_request(candidate).get("provider", {}).get("options", {})


def observation(candidate, raw, *, status="unavailable", reason=None):
    qualification = candidate.structured_timing
    return TimingObservation(status, TimingOrigin.CHUNK_ONLY, reason, candidate.model,
        provider_options(candidate),
        raw.get("model") if isinstance(raw.get("model"), str) else None,
        raw.get("provider") if isinstance(raw.get("provider"), str) else None,
        asdict(qualification) if qualification else None)


def _text_key(text):
    return re.sub(r"\W+", "", unicodedata.normalize("NFKC", text).casefold())


class _TimingInvalid(ValueError):
    pass


def _units(raw, field, text_field, duration, required):
    values = raw.get(field)
    if values is None and not required:
        return []
    if not isinstance(values, list) or required and raw["text"].strip() and not values:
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
        if start < previous[0] or end < previous[1]:
            raise _TimingInvalid(f"nonmonotonic-{field}")
        previous = (start, end)
    if values and _text_key(" ".join(item[text_field] for item in values)) != _text_key(raw["text"]):
        raise _TimingInvalid(f"inconsistent-{field}-text")
    return values


def normalize(candidate, raw, chunk):
    """Accept complete qualified timing, or retain the transcript on its core."""
    if not isinstance(raw.get("text"), str):
        raise invalid("response", "Provider response requires transcript text")
    fallback = [{"text": raw["text"], "words": [], "word_joiner": " "}] if raw["text"] else []
    qualification = candidate.structured_timing
    observed = observation(candidate, raw)
    if qualification is None:
        return fallback, replace(observed, status="unqualified", reason="route-not-qualified")
    try:
        for field, expected in (("provider", qualification.reported_provider), ("model", qualification.reported_model)):
            value = raw.get(field)
            if not isinstance(value, str) or not value.strip():
                raise _TimingInvalid(f"missing-reported-{field}")
            if value.casefold() != expected.casefold():
                raise _TimingInvalid(f"reported-{field}-substitution")
        duration = chunk.input_end - chunk.input_start
        words = _units(raw, "words", "word", duration, "word" in qualification.granularities)
        segments = _units(raw, "segments", "text", duration, "segment" in qualification.granularities)
        output = []
        if segments:
            assigned = []
            for segment in segments:
                owned = [word for word in words
                         if segment["start"] <= (word["start"] + word["end"]) / 2 < segment["end"]]
                if words and (not owned or _text_key(" ".join(w["word"] for w in owned)) != _text_key(segment["text"])
                              or any(w["start"] < segment["start"] or w["end"] > segment["end"] for w in owned)):
                    raise _TimingInvalid("inconsistent-word-segment-timing")
                assigned.extend(owned)
                output.append({"text": segment["text"], "start": segment["start"], "end": segment["end"],
                               "words": owned if "word" in qualification.granularities else [], "word_joiner": " "})
            if words and assigned != words:
                raise _TimingInvalid("inconsistent-word-segment-timing")
        elif words:
            output = [{"text": raw["text"], "words": words, "word_joiner": " "}]
        for native in output:
            native["word_timing_origin"] = TimingOrigin.CLOUD_WORD.value
            native["segment_timing_origin"] = (TimingOrigin.CLOUD_SEGMENT if segments
                                               else TimingOrigin.CLOUD_WORD_DERIVED).value
        basis = TimingOrigin.CLOUD_WORD if "word" in qualification.granularities else TimingOrigin.CLOUD_SEGMENT
        return output, replace(observed, status="accepted", basis=basis)
    except _TimingInvalid as exc:
        return fallback, replace(observed, status="degraded", reason=str(exc))
