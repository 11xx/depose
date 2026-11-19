"""What one cloud request forwarded for speakers, and what its response observably supplied."""
from __future__ import annotations

from ..cloud_text import WordAssignmentError, assign_words
from .openrouter_timing import _TimingInvalid, _units, structured_request
from .response import speaker_evidence

# Provider options that ask an OpenRouter supplier for speaker labels.
SPEAKER_OPTIONS = {"azure": "diarization"}


def forwarded_speaker_options(options, controls=None):
    if controls and controls.get("diarize") is True:
        return {"diarize": True}
    return {provider: {key: options[provider][key]} for provider, key in SPEAKER_OPTIONS.items()
            if isinstance(options.get(provider), dict) and options[provider].get(key)}


def speakers(candidate, raw, request_data, *, mode, identity, timing):
    """Speaker provenance for one response, or None when nothing asked for speakers.

    Forwarding and observation stay separate facts: `forwarded` is the wire fragment and its
    purpose, `observed` counts nonempty segments with and without a label, and labels are
    `exposed` only for a requested mode under a confirmed or direct supplier identity.
    """
    if candidate is None:
        return None
    options = request_data.get("provider_options", {})
    controls = request_data.get("transcription_controls")
    wire = forwarded_speaker_options(options, controls)
    payload = structured_request(candidate) if controls is None else controls
    top_level = {key: value for key, value in payload.items()
                 if key not in ("response_format", "timestamp_granularities", "provider")}
    confirmed = wire and (not top_level or timing.status == "accepted") and any(
        q.matches(transport="openrouter", model=identity.get("model"),
            provider=identity.get("provider"), options=options, top_level=top_level,
            response_format=payload.get("response_format"),
            granularities=payload.get("timestamp_granularities", ()))
        for q in candidate.features["speakers"].qualifications)
    source = "confirmed" if confirmed else "unconfirmed"
    return speaker_evidence(raw, mode, wire, source)


def segment_labels(raw, interval):
    """Expose a segment label only when its validated words all agree on it."""
    duration = interval.input_end - interval.input_start
    try:
        segments = _units(raw, "segments", "text", duration, True)
        words = _units(raw, "words", "word", duration, True, consistent=False)
        groups = assign_words(segments, words)
    except (_TimingInvalid, WordAssignmentError):
        return {**raw, "segments": [{key: value for key, value in segment.items() if key != "speaker"}
                                    for segment in raw["segments"]]}
    labelled = [dict(segment) for segment in raw["segments"]]
    for segment, group in zip(segments, groups):
        target = labelled[segment["_source_index"]]
        reported = target.pop("speaker", None)
        labels = [word.get("speaker") for word in group]
        first = labels[0]
        if (type(first) in (str, int) and str(first).strip()
                and all(type(label) is type(first) and label == first for label in labels)
                and (reported is None or type(reported) is type(first) and reported == first)):
            target["speaker"] = first
    return {**raw, "segments": labelled}
