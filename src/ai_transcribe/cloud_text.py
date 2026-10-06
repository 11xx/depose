"""Provider text boundaries and conservative word ownership."""
from __future__ import annotations

import re
import unicodedata

from .stage_tools import invalid


def text_key(text):
    return re.sub(r"\W+", "", unicodedata.normalize("NFKC", text).casefold())


def text_segments(raw):
    segments = raw.get("segments")
    if isinstance(segments, list) and segments:
        if all(isinstance(s, dict) and isinstance(s.get("text"), str) for s in segments):
            return [{**s, "_source_index": i} for i, s in enumerate(segments) if s["text"].strip()]
    if not isinstance(raw.get("text"), str):
        raise invalid("response", "Provider response requires transcript text")
    return [{"text": line, "_source_index": i} for i, line in enumerate(raw["text"].splitlines()) if line.strip()]


def chunk_text(raw):
    return [{"text": s["text"], "words": [], "word_joiner": " "} for s in text_segments(raw)]


class WordAssignmentError(ValueError):
    pass


def assign_words(segments, words):
    """Consume flat words in text order only across disjoint segment intervals."""
    if any(s.get("words") for s in segments):
        if not all(isinstance(s.get("words"), list) and s["words"] for s in segments):
            raise WordAssignmentError("incomplete-segment-words")
        groups = [s["words"] for s in segments]
    else:
        if any(a["end"] > b["start"] for a, b in zip(segments, segments[1:])):
            raise WordAssignmentError("ambiguous-word-segment-overlap")
        groups, position = [], 0
        for segment in segments:
            target, owned, key = text_key(segment["text"]), [], ""
            while position < len(words):
                word = words[position]
                next_key = key + text_key(word["word"])
                if not target.startswith(next_key) or word["end"] > segment["end"]:
                    break
                owned.append(word)
                position += 1
                key = next_key
                if key == target and (position == len(words) or
                        text_key(words[position]["word"]) or words[position]["end"] > segment["end"]):
                    break
            groups.append(owned)
        if position != len(words):
            raise WordAssignmentError("inconsistent-word-segment-text")
    for segment, owned in zip(segments, groups):
        if not owned or text_key(" ".join(w["word"] for w in owned)) != text_key(segment["text"]):
            raise WordAssignmentError("inconsistent-word-segment-text")
        if any(w["start"] < segment["start"] or w["end"] > segment["end"] for w in owned):
            raise WordAssignmentError("inconsistent-word-segment-timing")
    return groups
