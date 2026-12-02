"""Recorded speech-to-text on ElevenLabs' direct endpoint."""
from __future__ import annotations

import math
import re
import sys
from fractions import Fraction
from itertools import groupby

from ..cloud_turns import speaker_label
from ..stage_tools import invalid
from .contract import Reading
from .multipart import multipart_request

BACKEND = "elevenlabs"
ENDPOINT = "https://api.elevenlabs.io/v1/speech-to-text"
KEYTERM_SURCHARGE = Fraction("0.050")
REFERENCE_SURCHARGE = Fraction("0.20")
KEYTERM_LIMIT = 1000
KEYTERM_MINIMUM_THRESHOLD = 100
KEYTERM_MINIMUM_SECONDS = 20


def input_error(request, terms):
    if request["hints.prompt"] is not None:
        return "Scribe does not accept a transcription prompt"
    if any(re.fullmatch(r"[a-zA-Z]{2,3}", code) is None for code in request["hints.languages"]):
        return "Scribe language hints must be two- or three-letter ISO 639 codes"
    if len(terms) > KEYTERM_LIMIT:
        return f"Scribe accepts at most {KEYTERM_LIMIT} keyterms"
    if any(not term.strip() or len(term) > 50 or len(term.split()) > 5
           or any(character in term for character in "<>{}[]\\") for term in terms):
        return "Scribe keyterms must be nonblank, at most 50 characters and five words, and omit <>{}[] and backslash"
    return None


def _string(value):
    return value if isinstance(value, str) and value.strip() else None


def _interval(value, chunk):
    start, end = value.get("start"), value.get("end")
    duration = chunk.input_end - chunk.input_start
    if (type(start) in (int, float) and type(end) in (int, float)
            and math.isfinite(duration)
            and 0 <= start <= end <= duration):
        return {"start": start, "end": end}
    return {}


def _ordered_intervals(intervals):
    previous = None
    for bounds in intervals:
        if not bounds:
            continue
        current = (bounds["start"], bounds["end"])
        if previous is not None and (current[0] < previous[0] or current[1] < previous[1]):
            return False
        previous = current
    return True


def _segment(text, fragments, chunk, speaker):
    lexical = [(token, fragment, _interval(token, chunk))
               for token, fragment in fragments if token["type"] == "word"]
    words = []
    if _ordered_intervals(bounds for _, _, bounds in lexical):
        for token, fragment, bounds in lexical:
            word = {"word": token["text"], "text_fragment": fragment, **bounds}
            score = token.get("logprob")
            if type(score) in (int, float) and -sys.float_info.max <= score <= 0:
                word["logprob"] = score
            words.append(word)
    segment = {"text": text, "words": words, "verbatim_fragments": True,
               **({"word_timing_origin": "native-cloud-word"} if words else {})}
    speaker_label(segment, speaker, chunk, enabled=True)
    return segment


def _event_segment(text, token, chunk, speaker):
    bounds = _interval(token, chunk)
    segment = {"text": text, "words": [], "verbatim_fragments": True, "audio_event": True, **bounds,
               **({"segment_timing_origin": "cloud-segment"} if bounds else {})}
    speaker_label(segment, speaker, chunk, enabled=True)
    return segment


def _fragments(text, tokens):
    """Bind observed lexical and event tokens to their exact transcript slices."""
    spans = []
    cursor = 0
    for token in tokens:
        value = token["text"]
        if not value.strip():
            continue
        if token["type"] == "spacing":
            return
        while cursor < len(text) and text[cursor].isspace() and not text.startswith(value, cursor):
            cursor += 1
        if not text.startswith(value, cursor):
            return
        spans.append((cursor, token))
        cursor += len(value)
    if not spans or text[cursor:].strip():
        return
    boundaries = [0, *(start for start, _ in spans[1:]), len(text)]
    return [(token, text[left:right]) for (_, token), left, right in zip(spans, boundaries, boundaries[1:])]


def _segments(text, tokens, chunk, speakers):
    if not text:
        return []
    fragments = _fragments(text, tokens)
    if fragments is None:
        return [_segment(text, (), chunk, None)]

    def attribution(indexed):
        index, (token, _) = indexed
        speaker = _string(token.get("speaker_id")) if speakers else None
        if token["type"] == "audio_event":
            return "audio_event", index, speaker
        return token["type"], None, speaker

    segments = []
    for (kind, _, speaker), group in groupby(enumerate(fragments), key=attribution):
        members = [member for _, member in group]
        piece = "".join(fragment for _, fragment in members)
        if kind == "audio_event":
            segments.append(_event_segment(piece, members[0][0], chunk, speaker))
        else:
            segments.append(_segment(piece, members, chunk, speaker))
    return segments


class ElevenLabsAdapter:
    backend = BACKEND
    generation_url = None
    failed_transient_unbilled = False
    retry_edge_failures = False

    input_error = staticmethod(input_error)

    def dictionary_control(self, candidate):
        return "keywords" if candidate.capabilities.keywords else None

    def effective_keywords(self, candidate, request):
        from ..dictionary import effective_keywords
        return effective_keywords(candidate, request, self.dictionary_control(candidate) if candidate else None,
                                  deduplicate=True)

    def plannable_layers(self, candidate, *, timing, speakers, mai_diarization, policy=None):
        from ..catalog.features import AVAILABLE

        layers = set()
        if candidate.supports_timing("word") and candidate.features["timing"].status in AVAILABLE:
            layers.update(("words", "segments"))
        if speakers and candidate.capabilities.diarization and candidate.features["speakers"].status in AVAILABLE:
            layers.add("speakers")
        return layers

    def authorization(self, url, key):
        if url != ENDPOINT:
            raise ValueError("ElevenLabs transcription credentials require the direct endpoint")
        return {"xi-api-key": key()}

    always_reserve_uploads = True

    def tariff(self, candidate, rate, duration, term_count):
        if rate is None or not term_count:
            return rate, duration, {}
        minimum = KEYTERM_MINIMUM_SECONDS if term_count > KEYTERM_MINIMUM_THRESHOLD else 0
        hourly = Fraction(str(rate)) * 60
        per_hour = max(hourly + KEYTERM_SURCHARGE, hourly * (1 + REFERENCE_SURCHARGE))
        return per_hour / 60, max(duration, minimum), {
            "keyterm_count": term_count,
            "minimum_billable_seconds": minimum,
            "base_usd_per_hour": float(hourly),
            "pricing_page_surcharge_usd_per_hour": float(KEYTERM_SURCHARGE),
            "convert_reference_surcharge_fraction": float(REFERENCE_SURCHARGE),
        }

    def reported_cost_usd(self, _response):
        # The transcription response has no documented USD charge.
        return None

    def retry_unverified(self, status):
        # Reserve the full tariff for an observed rate limit as well as its retry.
        return status == 429

    def media(self, candidate):
        return candidate.media_policy

    def source_format(self, candidate, facts):
        if facts.codec not in self.media(candidate).copy_codecs:
            return None
        if facts.container == "mp3" and facts.codec == "mp3":
            return "mp3"
        if "m4a" in facts.container.split(",") and facts.codec == "aac":
            return "m4a"
        return None

    def request(self, candidate, source, options):
        if reason := self.input_error(options.policy.request, options.keywords):
            raise invalid("request", reason)
        fields = {"model_id": candidate.model, "timestamps_granularity": "word",
                  "diarize": "true" if options.speakers else "false"}
        if options.languages:
            fields["language_code"] = options.languages[0]
            if options.languages[1:]:
                fields["secondary_language_codes"] = list(options.languages[1:])
        if options.keywords:
            fields["keyterms"] = list(options.keywords)
        return multipart_request(self.backend, ENDPOINT, fields, source.body, source.extension)

    def read(self, route, response, *, candidate, interval, request_data, context=None):
        text = response.get("text")
        if not isinstance(text, str):
            raise invalid("response", "Scribe response must contain transcript text")
        supplied = response.get("words")
        tokens = [token for token in supplied if isinstance(token, dict)
                  and token.get("type") in ("word", "spacing", "audio_event")
                  and isinstance(token.get("text"), str)] if isinstance(supplied, list) else []
        mode = context.speakers if context else None
        segments = _segments(text, tokens, interval, mode)
        events = tuple({"text": token["text"], **_interval(token, interval),
                        **({"speaker_id": speaker} if (speaker := _string(token.get("speaker_id"))) else {})}
                       for token in tokens if token["type"] == "audio_event")
        evidence = {"native_word_confidence": "logprob"}
        if events:
            evidence["audio_events"] = list(events)
        probability = response.get("language_probability")
        if type(probability) in (int, float) and 0 <= probability <= 1:
            evidence["language_probability"] = probability
        if mode:
            labelled = sum("speaker" in segment for segment in segments)
            evidence["speakers"] = {"requested": mode, "exposed": True,
                "forwarded": {"wire": {"diarize": True}, "purpose": "speakers", "identity": "direct"},
                "observed": {"labelled_segments": labelled, "unlabelled_segments": len(segments) - labelled}}
        return Reading(route, text=text, segments=tuple(segments), events=events,
                       language=_string(response.get("language_code")), usage=response.get("usage"),
                       reported_model=_string(response.get("model_id") or response.get("model")),
                       reported_provider=_string(response.get("provider")), evidence=evidence)

    def refusal(self, candidate, status, options):
        return {}


ELEVENLABS = ElevenLabsAdapter()
