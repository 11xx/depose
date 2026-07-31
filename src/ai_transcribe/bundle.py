from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from .providers import ProviderResult
from .render import TranscriptSegment


SCHEMA = "ai-transcribe.bundle"
SCHEMA_VERSION = 1
BUNDLE_FILENAME = "transcript.bundle.json"


def build_bundle(
    *,
    source_input: str,
    metadata: dict[str, Any],
    config: dict[str, Any],
    passes: list[dict[str, Any]],
    canonical_segments: list[TranscriptSegment],
    canonical_pass_id: str,
    extra_tracks: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    now = _now()
    tracks: dict[str, dict[str, Any]] = {
        "canonical": {
            "source_pass_id": canonical_pass_id,
            "segments": [asdict(segment) for segment in canonical_segments],
        },
        "accuracy": {
            "source_pass_id": canonical_pass_id,
            "segments": [asdict(segment) for segment in canonical_segments],
        },
    }
    if extra_tracks:
        tracks.update(extra_tracks)
    return {
        "schema": SCHEMA,
        "schema_version": SCHEMA_VERSION,
        "created_at": now,
        "updated_at": now,
        "source": {
            "input": source_input,
            "metadata": metadata,
        },
        "media": _media_snapshot(metadata),
        "config": config,
        "passes": passes,
        "tracks": tracks,
        "artifacts": {
            "derived": [
                "transcript.md",
                "segments.jsonl",
                "usage.json",
                "meta.json",
            ],
        },
    }


def build_transcription_pass(
    *,
    kind: str,
    backend: str,
    model: str,
    preset: str,
    selection_reason: str,
    credential_source: str,
    response_kind: str,
    chunks: list[Path],
    results: list[ProviderResult],
    chunk_seconds: int,
    duration: Any,
) -> dict[str, Any]:
    chunk_records = build_chunk_records(chunks, chunk_seconds=chunk_seconds, duration=duration)
    pass_id = _pass_id(
        kind=kind,
        backend=backend,
        model=model,
        response_kind=response_kind,
        chunk_records=chunk_records,
    )
    return {
        "id": pass_id,
        "kind": kind,
        "created_at": _now(),
        "backend": backend,
        "model": model,
        "preset": preset,
        "selection_reason": selection_reason,
        "credential_source": credential_source,
        "response_kind": response_kind,
        "chunks": chunk_records,
        "results": [result.to_json() for result in results],
        "usage": {
            "chunks": [result.usage for result in results],
            "total_cost": sum_costs([result.usage for result in results]),
        },
    }


def build_chunk_records(chunks: list[Path], chunk_seconds: int, duration: Any) -> list[dict[str, Any]]:
    total_duration = _float_or_none(duration)
    records: list[dict[str, Any]] = []
    for index, chunk in enumerate(chunks):
        start = float(index * chunk_seconds)
        end = start + chunk_seconds
        if total_duration is not None:
            end = min(end, total_duration)
        records.append(
            {
                "index": index,
                "file_name": chunk.name,
                "start": start,
                "end": end,
                "size_bytes": chunk.stat().st_size,
                "sha256": file_sha256(chunk),
            }
        )
    return records


def write_bundle(output_dir: Path, bundle: dict[str, Any]) -> Path:
    path = output_dir / BUNDLE_FILENAME
    temp_path = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        temp_path.write_text(
            json.dumps(bundle, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        temp_path.replace(path)
    finally:
        temp_path.unlink(missing_ok=True)
    return path


def read_bundle(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("schema") != SCHEMA:
        raise ValueError(f"Unsupported bundle schema: {data.get('schema')}")
    if data.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"Unsupported bundle schema version: {data.get('schema_version')}")
    return data


def bundle_segments(bundle: dict[str, Any], track: str = "canonical") -> list[TranscriptSegment]:
    track_data = bundle["tracks"][track]
    return [
        TranscriptSegment(
            start=float(segment["start"]),
            end=_float_or_none(segment.get("end")),
            text=str(segment.get("text") or ""),
            chunk_index=int(segment.get("chunk_index") or 0),
            speaker=segment.get("speaker"),
            source=str(segment.get("source") or "chunk"),
        )
        for segment in track_data.get("segments", [])
    ]


def bundle_primary_usage(bundle: dict[str, Any]) -> dict[str, Any]:
    pass_id = bundle["tracks"]["canonical"]["source_pass_id"]
    for pass_data in bundle.get("passes", []):
        if pass_data.get("id") == pass_id:
            usage = pass_data.get("usage") or {}
            return {
                "backend": pass_data.get("backend"),
                "model": pass_data.get("model"),
                "preset": pass_data.get("preset"),
                "selection_reason": pass_data.get("selection_reason"),
                "chunks": usage.get("chunks") or [],
                "total_cost": usage.get("total_cost"),
            }
    return {
        "backend": None,
        "model": None,
        "preset": None,
        "selection_reason": None,
        "chunks": [],
        "total_cost": None,
    }


def sum_costs(chunk_usages: list[dict[str, Any] | None]) -> float | None:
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


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _pass_id(
    *,
    kind: str,
    backend: str,
    model: str,
    response_kind: str,
    chunk_records: list[dict[str, Any]],
) -> str:
    payload = json.dumps(
        {
            "kind": kind,
            "backend": backend,
            "model": model,
            "response_kind": response_kind,
            "chunks": [
                {
                    "index": chunk["index"],
                    "sha256": chunk["sha256"],
                }
                for chunk in chunk_records
            ],
        },
        sort_keys=True,
    )
    return f"{kind}-{hashlib.sha256(payload.encode('utf-8')).hexdigest()[:12]}"


def _media_snapshot(metadata: dict[str, Any]) -> dict[str, Any]:
    keys = [
        "duration",
        "local_media_path",
        "info_json_path",
        "webpage_url",
        "original_url",
        "extractor",
        "extractor_key",
    ]
    return {key: metadata[key] for key in keys if key in metadata}


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _float_or_none(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None
