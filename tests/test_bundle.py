from __future__ import annotations

from ai_transcribe.bundle import (
    BUNDLE_FILENAME,
    build_bundle,
    build_transcription_pass,
    bundle_primary_usage,
    bundle_segments,
    read_bundle,
    write_bundle,
)
from ai_transcribe.providers import ProviderResult
from ai_transcribe.render import TranscriptSegment


def test_bundle_keeps_raw_response_without_views(tmp_path) -> None:
    chunk = tmp_path / "chunk_0000.mp3"
    chunk.write_bytes(b"audio")
    result = ProviderResult(
        text="Accurate text",
        segments=[],
        words=[],
        usage={"cost": 0.01},
        raw={"text": "Accurate text", "provider_specific": True},
    )
    pass_data = build_transcription_pass(
        kind="accuracy",
        backend="openrouter",
        model="mistralai/voxtral-mini-transcribe",
        preset="balanced",
        selection_reason="test route",
        credential_source="env:AI_TRANSCRIBE_OPENROUTER_API_KEY",
        response_kind="json",
        chunks=[chunk],
        results=[result],
        chunk_seconds=1200,
        duration=60,
    )
    bundle = build_bundle(
        source_input="https://example.test/video",
        metadata={"title": "Example", "duration": 60},
        config={"timestamps": "chunk"},
        passes=[pass_data],
        canonical_segments=[
            TranscriptSegment(
                start=0,
                end=60,
                text="Accurate text",
                chunk_index=0,
            )
        ],
        canonical_pass_id=pass_data["id"],
    )

    path = write_bundle(tmp_path, bundle)
    loaded = read_bundle(path)

    assert path.name == BUNDLE_FILENAME
    assert "views" not in loaded
    assert loaded["schema"] == "ai-transcribe.bundle"
    assert loaded["passes"][0]["results"][0]["raw"]["provider_specific"] is True
    assert loaded["artifacts"]["derived"] == [
        "transcript.md",
        "segments.jsonl",
        "usage.json",
        "meta.json",
    ]


def test_bundle_helpers_read_canonical_segments_and_usage(tmp_path) -> None:
    chunk = tmp_path / "chunk_0000.mp3"
    chunk.write_bytes(b"audio")
    result = ProviderResult(
        text="Text",
        segments=[],
        words=[],
        usage={"cost": 0.02},
        raw={"text": "Text"},
    )
    pass_data = build_transcription_pass(
        kind="accuracy",
        backend="openai",
        model="gpt-4o-mini-transcribe-2025-12-15",
        preset="balanced",
        selection_reason="test route",
        credential_source="env:AI_TRANSCRIBE_OPENAI_API_KEY",
        response_kind="json",
        chunks=[chunk],
        results=[result],
        chunk_seconds=1200,
        duration=30,
    )
    bundle = build_bundle(
        source_input="/tmp/example.mp3",
        metadata={"title": "Example", "duration": 30},
        config={"timestamps": "chunk"},
        passes=[pass_data],
        canonical_segments=[TranscriptSegment(start=0, end=30, text="Text", chunk_index=0)],
        canonical_pass_id=pass_data["id"],
    )

    segments = bundle_segments(bundle)
    usage = bundle_primary_usage(bundle)

    assert segments[0].text == "Text"
    assert usage["backend"] == "openai"
    assert usage["total_cost"] == 0.02
