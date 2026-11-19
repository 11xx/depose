"""What one cloud request forwarded for speakers, and what its response observably supplied."""
from __future__ import annotations

from .openrouter_timing import structured_request
from .response import speaker_evidence

# Provider options that ask an OpenRouter supplier for speaker labels.
SPEAKER_OPTIONS = {"azure": "diarization"}


def forwarded_speaker_options(options):
    return {provider: {key: options[provider][key]} for provider, key in SPEAKER_OPTIONS.items()
            if isinstance(options.get(provider), dict) and options[provider].get(key)}


def speakers(candidate, raw, request_data, *, mode, identity):
    """Speaker provenance for one response, or None when nothing asked for speakers.

    Forwarding and observation stay separate facts: `forwarded` is the wire fragment and its
    purpose, `observed` counts nonempty segments with and without a label, and labels are
    `exposed` only for a requested mode under a confirmed or direct supplier identity.
    """
    if candidate is None:
        return None
    options = request_data.get("provider_options", {})
    wire = forwarded_speaker_options(options)
    payload = structured_request(candidate)
    confirmed = wire and any(q.matches(transport="openrouter", model=identity.get("model"),
                                       provider=identity.get("provider"), options=options,
                                       response_format=payload.get("response_format"),
                                       granularities=payload.get("timestamp_granularities", ()))
                             for q in candidate.features["speakers"].qualifications)
    source = "confirmed" if confirmed else "unconfirmed"
    return speaker_evidence(raw, mode, wire, source)
