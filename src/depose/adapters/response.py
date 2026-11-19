"""Observation fields on cloud transcription responses."""
from ..cloud_text import text_segments
from .contract import Reading, join_utterances


def observations(route, raw, *, segments=None, evidence=None):
    events = raw.get("events")
    text = raw.get("text")
    if not isinstance(text, str):
        # Use response order even when the timed projection regroups turns by speaker.
        text = join_utterances(s["text"] for s in text_segments(raw)) if segments is not None else None
    return Reading(route, text=text, segments=tuple(segments or ()),
                   events=tuple(e for e in events if isinstance(e, dict)) if isinstance(events, list) else (),
                   language=raw.get("language"), usage=raw.get("usage"), reported_model=raw.get("model"),
                   reported_provider=raw.get("provider"), evidence=evidence or {})


def speaker_evidence(raw, mode, wire, source):
    if not mode and not wire:
        return None
    segments = text_segments(raw)
    labelled = sum(type(s.get("speaker")) in (int, str) and bool(str(s["speaker"]).strip()) for s in segments)
    return {"requested": mode or False,
            "forwarded": {"wire": wire, "purpose": "speakers" if mode else "text-assembly",
                          "identity": source} if wire else None,
            "observed": {"labelled_segments": labelled, "unlabelled_segments": len(segments) - labelled},
            "exposed": bool(mode and wire and source != "unconfirmed")}
