"""What one cloud request forwarded for speakers, and what its response observably supplied."""
from __future__ import annotations

from .cloud_text import text_segments
from .cloud_timing import structured_request

# Provider options that ask an OpenRouter supplier for speaker labels.
SPEAKER_OPTIONS = {"azure": "diarization"}


def speakers(candidate, raw, request_data, *, mode, identity):
    """Speaker provenance for one response, or None when nothing asked for speakers.

    Forwarding and observation stay separate facts: `forwarded` is the wire fragment and its
    purpose, `observed` counts nonempty segments with and without a label, and labels are
    `exposed` only for a requested mode under a confirmed or direct supplier identity.
    """
    if candidate is None:
        return None
    if candidate.backend == "openrouter":
        options = request_data.get("provider_options", {})
        wire = {provider: {key: options[provider][key]} for provider, key in SPEAKER_OPTIONS.items()
                if isinstance(options.get(provider), dict) and options[provider].get(key)}
        payload = structured_request(candidate)
        confirmed = wire and any(q.matches(transport="openrouter", model=identity.get("model"),
                                           provider=identity.get("provider"), options=options,
                                           response_format=payload.get("response_format"),
                                           granularities=payload.get("timestamp_granularities", ()))
                                 for q in candidate.features["speakers"].qualifications)
        source = "confirmed" if confirmed else "unconfirmed"
    else:
        wire = {"response_format": "diarized_json"} if mode and candidate.capabilities.diarization else {}
        source = "direct"
    if not mode and not wire:
        return None
    segments = text_segments(raw)
    labelled = sum(type(s.get("speaker")) in (int, str) and bool(str(s["speaker"]).strip()) for s in segments)
    return {"requested": mode or False,
            "forwarded": {"wire": wire, "purpose": "speakers" if mode else "text-assembly",
                          "identity": source} if wire else None,
            "observed": {"labelled_segments": labelled, "unlabelled_segments": len(segments) - labelled},
            "exposed": bool(mode and wire and source != "unconfirmed")}

