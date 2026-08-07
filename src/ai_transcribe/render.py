from __future__ import annotations

import json
import re
import textwrap
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class TranscriptSegment:
    start: float
    end: float | None
    text: str
    chunk_index: int
    speaker: str | None = None
    source: str = "chunk"


def write_transcript(
    output_dir: Path,
    metadata: dict[str, Any],
    backend: str,
    model: str,
    segments: list[TranscriptSegment],
    file_name: str = "transcript.md",
) -> Path:
    path = output_dir / file_name
    title = metadata.get("title") or metadata.get("id") or "Transcript"
    source_url = metadata.get("webpage_url") or metadata.get("original_url") or ""
    generated_at = datetime.now(UTC).isoformat(timespec="seconds")

    with path.open("w", encoding="utf-8") as handle:
        handle.write(f"# Transcript: {title}\n\n")
        if source_url:
            handle.write(f"- Source: {source_url}\n")
        handle.write(f"- Provider: {backend}\n")
        handle.write(f"- Model: {model}\n")
        handle.write(f"- Timestamp detail: {_timestamp_detail(segments)}\n")
        handle.write(f"- Generated: {generated_at}\n\n")
        handle.write("## Transcript\n\n")

        for segment in segments:
            stamp = format_timestamp(segment.start)
            end_stamp = format_timestamp(segment.end) if segment.end is not None else None
            text = segment.text.strip()
            if not text:
                continue
            heading = f"### [{stamp}{f'-{end_stamp}' if end_stamp else ''}]"
            if segment.speaker:
                heading = f"{heading} {segment.speaker}"
            handle.write(f"{heading}\n\n")
            for paragraph in _paragraphs(text):
                handle.write(textwrap.fill(paragraph, width=100, break_long_words=False))
                handle.write("\n\n")

    return path


def transcript_variant_names(routes: list[tuple[str, str, str]]) -> dict[str, str]:
    """Map pass id to its per-model transcript file name.

    ``routes`` holds ``(pass_id, backend, model)``. The name is derived from the
    model id alone; a backend prefix is added only for the models whose bare
    name would collide across backends.
    """
    slugs = {pass_id: _slug(model.rsplit("/", 1)[-1]) for pass_id, _, model in routes}
    backends_by_slug: dict[str, set[str]] = {}
    for pass_id, backend, _ in routes:
        backends_by_slug.setdefault(slugs[pass_id], set()).add(backend)
    names: dict[str, str] = {}
    for pass_id, backend, _ in routes:
        slug = slugs[pass_id]
        if len(backends_by_slug[slug]) > 1:
            slug = f"{_slug(backend)}-{slug}"
        names[pass_id] = f"transcript-{slug}.md"
    return names


def segments_variant_name(transcript_name: str) -> str:
    """Name the segment file that pairs with a per-model transcript file."""
    stem = transcript_name.removeprefix("transcript-").removesuffix(".md")
    return f"segments-{stem}.jsonl"


def write_segments_jsonl(
    output_dir: Path,
    segments: list[TranscriptSegment],
    file_name: str = "segments.jsonl",
) -> Path:
    path = output_dir / file_name
    with path.open("w", encoding="utf-8") as handle:
        for segment in segments:
            handle.write(json.dumps(asdict(segment), ensure_ascii=False) + "\n")
    return path


def write_usage(
    output_dir: Path,
    backend: str,
    model: str,
    chunk_usages: list[dict[str, Any] | None],
    preset: str | None = None,
    selection_reason: str | None = None,
) -> Path:
    path = output_dir / "usage.json"
    usage = {
        "backend": backend,
        "model": model,
        "preset": preset,
        "selection_reason": selection_reason,
        "chunks": chunk_usages,
        "total_cost": sum_costs(chunk_usages),
    }
    path.write_text(json.dumps(usage, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


def format_timestamp(seconds: float) -> str:
    seconds = max(0, int(seconds))
    hours, remainder = divmod(seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def sum_costs(chunk_usages: list[Mapping[str, Any] | None]) -> float | None:
    total = 0.0
    for usage in chunk_usages:
        if not isinstance(usage, Mapping):
            return None
        cost = usage.get("cost")
        if isinstance(cost, bool) or not isinstance(cost, int | float):
            return None
        total += float(cost)
    return total if chunk_usages else None


def _slug(value: str) -> str:
    return re.sub(r"[^a-z0-9.]+", "-", value.lower()).strip("-.") or "model"


def _timestamp_detail(segments: list[TranscriptSegment]) -> str:
    if not segments:
        return "none"
    if any(segment.source == "aligned" for segment in segments):
        return "aligned to timestamp pass"
    if any(segment.source == "provider" for segment in segments):
        return "provider segments"
    if len(segments) == 1:
        return "single chunk only; provider returned no segment timestamps"
    return "chunk-level only; provider returned no segment timestamps"


def _paragraphs(text: str, target_chars: int = 900) -> list[str]:
    source_paragraphs = [part.strip() for part in re.split(r"\n\s*\n", text) if part.strip()]
    output: list[str] = []
    for paragraph in source_paragraphs or [text.strip()]:
        if len(paragraph) <= target_chars:
            output.append(paragraph)
            continue
        output.extend(_split_long_paragraph(paragraph, target_chars))
    return output


def _split_long_paragraph(paragraph: str, target_chars: int) -> list[str]:
    sentences = re.split(r"(?<=[.!?])\s+", paragraph)
    chunks: list[str] = []
    current: list[str] = []
    current_len = 0
    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue
        if current and current_len + len(sentence) + 1 > target_chars:
            chunks.append(" ".join(current))
            current = [sentence]
            current_len = len(sentence)
        else:
            current.append(sentence)
            current_len += len(sentence) + 1
    if current:
        chunks.append(" ".join(current))
    return chunks
