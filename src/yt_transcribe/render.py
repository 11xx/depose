from __future__ import annotations

import json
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
) -> Path:
    path = output_dir / "transcript.md"
    title = metadata.get("title") or metadata.get("id") or "Transcript"
    source_url = metadata.get("webpage_url") or metadata.get("original_url") or ""
    generated_at = datetime.now(UTC).isoformat(timespec="seconds")

    with path.open("w", encoding="utf-8") as handle:
        handle.write(f"# Transcript: {title}\n\n")
        if source_url:
            handle.write(f"- Source: {source_url}\n")
        handle.write(f"- Provider: {backend}\n")
        handle.write(f"- Model: {model}\n")
        handle.write(f"- Generated: {generated_at}\n\n")

        for segment in segments:
            stamp = format_timestamp(segment.start)
            text = segment.text.strip()
            if not text:
                continue
            if segment.speaker:
                handle.write(f"[{stamp}] {segment.speaker}: {text}\n\n")
            else:
                handle.write(f"[{stamp}] {text}\n\n")

    return path


def write_segments_jsonl(output_dir: Path, segments: list[TranscriptSegment]) -> Path:
    path = output_dir / "segments.jsonl"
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
        "total_cost": _sum_costs(chunk_usages),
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


def _sum_costs(chunk_usages: list[dict[str, Any] | None]) -> float | None:
    total = 0.0
    found = False
    for usage in chunk_usages:
        if not usage:
            continue
        cost = usage.get("cost")
        if isinstance(cost, int | float):
            total += float(cost)
            found = True
    return total if found else None
