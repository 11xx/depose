"""Private corpus manifest validation; recording paths are local files only."""
from __future__ import annotations

import json
import math
import re

from local_boundaries import validate_reference
from pathlib import Path

SCHEMA = "ai-transcribe-benchmark-corpus/1"
LANGUAGES = {"en": "en", "pt-BR": "pt", "zh": "zh"}
TAGS = {"technical", "conversation", "noisy", "music", "silence-control"}


def number(value, name, *, positive=False, signed=False):
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or (value < 0 and not signed) or (positive and value == 0)):
        raise ValueError(f"{name} is outside its finite numeric range")
    return value


def spans(items, end_limit, *, start_limit=0.0, words=False):
    if not isinstance(items, list):
        raise ValueError("annotation spans must be lists")
    previous = start_limit
    for item in items:
        start, end = number(item["start"], "start", signed=True), number(item["end"], "end", signed=True)
        if not previous <= start < end <= end_limit:
            raise ValueError("annotation spans must be ordered, disjoint and inside the duration")
        previous = end
        if words:
            spans(item["words"], end, start_limit=start)
        elif not isinstance(item["text"], str):
            raise ValueError("annotation text must be a string")


def load_corpus(path: Path, *, repository: Path) -> dict:
    path = path.resolve()
    if path.is_relative_to(repository.resolve()):
        raise ValueError("the private corpus manifest must be outside the repository")
    body = path.read_bytes()
    corpus = json.loads(body)
    if (not isinstance(corpus, dict) or corpus.get("schema") != SCHEMA
            or not isinstance(corpus.get("recordings"), list)):
        raise ValueError(f"expected {SCHEMA} and a recordings list")
    if not corpus["recordings"]:
        raise ValueError("the corpus must contain a recording")
    seen = set()
    for clip in corpus["recordings"]:
        if not isinstance(clip, dict):
            raise ValueError("recordings must be objects")
        identifier = clip["id"]
        if (not isinstance(identifier, str) or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,79}", identifier)
                or identifier in seen):
            raise ValueError("recording IDs must be unique safe directory names")
        seen.add(identifier)
        if clip["language"] not in LANGUAGES:
            raise ValueError("language must be en, pt-BR or zh")
        duration = number(clip["duration"], "duration", positive=True)
        origin = number(clip.get("source_start", 0.0), "source_start", signed=True)
        number(origin + duration, "source end", signed=True)
        if not isinstance(clip.get("tags", []), list) or any(tag not in TAGS for tag in clip.get("tags", [])):
            raise ValueError("unsupported recording category tag")
        spans(clip.get("reference_segments", []), origin + duration, start_limit=origin)
        spans(clip.get("word_boundaries", []), origin + duration, start_limit=origin, words=True)
        for span in clip.get("word_boundaries", []):
            validate_reference(span.get("reference"))
            for word in span["words"]:
                validate_reference(word.get("reference", span.get("reference")))
        if not isinstance(clip["path"], str) or "://" in clip["path"]:
            raise ValueError("recording paths must name local files")
        source = Path(clip["path"]).expanduser()
        source = (source if source.is_absolute() else path.parent / source).resolve()
        if not source.is_file() or source.is_relative_to(repository.resolve()):
            raise ValueError("recordings must be files outside the repository")
        clip["path"] = str(source)
    return {"manifest_bytes": body, "recordings": corpus["recordings"]}
