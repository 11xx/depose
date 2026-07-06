from __future__ import annotations

from ai_transcribe.alignment import align_accuracy_to_timestamps
from ai_transcribe.render import TranscriptSegment


def test_align_accuracy_text_to_timestamp_segments() -> None:
    result = align_accuracy_to_timestamps(
        [
            TranscriptSegment(
                start=0,
                end=20,
                text="Hello, world. This is accurate.",
                chunk_index=0,
                source="chunk",
            )
        ],
        {
            "mode": "segment",
            "segments": [
                {"start": 0, "end": 5, "text": "hello world", "chunk_index": 0},
                {"start": 5, "end": 10, "text": "this is accurate", "chunk_index": 0},
            ],
        },
    )

    assert [segment.text for segment in result.segments] == [
        "Hello, world.",
        "This is accurate.",
    ]
    assert result.segments[0].start == 0
    assert result.segments[0].end == 5
    assert result.segments[1].start == 5
    assert result.stats["matched_word_count"] == 5
    assert result.stats["match_ratio"] == 1.0


def test_align_accuracy_text_to_word_timestamps() -> None:
    result = align_accuracy_to_timestamps(
        [
            TranscriptSegment(
                start=0,
                end=20,
                text="Hello world.",
                chunk_index=0,
                source="chunk",
            )
        ],
        {
            "mode": "word",
            "segments": [
                {"start": 0, "end": 2, "text": "hello world", "chunk_index": 0},
            ],
            "words": [
                {"start": 0.0, "end": 0.5, "text": "hello", "chunk_index": 0},
                {"start": 0.6, "end": 1.2, "text": "world", "chunk_index": 0},
            ],
        },
    )

    assert result.segments[0].text == "Hello world."
    assert result.words == [
        {
            "text": "Hello",
            "start": 0.0,
            "end": 0.5,
            "segment_index": 0,
            "matched": True,
        },
        {
            "text": "world",
            "start": 0.6,
            "end": 1.2,
            "segment_index": 0,
            "matched": True,
        },
    ]
