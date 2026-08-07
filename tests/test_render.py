from __future__ import annotations

from ai_transcribe.render import (
    TranscriptSegment,
    format_timestamp,
    sum_costs,
    transcript_variant_names,
    write_transcript,
)


def test_format_timestamp_minutes() -> None:
    assert format_timestamp(125.9) == "02:05"


def test_format_timestamp_hours() -> None:
    assert format_timestamp(3661) == "01:01:01"


def test_sum_costs_requires_numeric_cost_for_every_chunk() -> None:
    assert sum_costs([{"cost": 0.01}, {}]) is None
    assert sum_costs([{"cost": 0.01}, None]) is None
    assert sum_costs([{"cost": True}]) is None
    assert sum_costs([]) is None
    assert sum_costs([{"cost": 0.01}, {"cost": 0.02}]) == 0.03


def test_write_transcript_documents_chunk_timestamp_detail(tmp_path) -> None:
    write_transcript(
        tmp_path,
        {"title": "Example", "webpage_url": "https://www.youtube.com/watch?v=abc"},
        "openrouter",
        "microsoft/mai-transcribe-1.5",
        [
            TranscriptSegment(
                start=0,
                end=839,
                text="One sentence. Another sentence.",
                chunk_index=0,
                source="chunk",
            )
        ],
    )

    text = (tmp_path / "transcript.md").read_text(encoding="utf-8")

    assert "- Timestamp detail: single chunk only; provider returned no segment timestamps" in text
    assert "### [00:00-13:59]" in text
    assert "One sentence. Another sentence." in text


def test_write_transcript_marks_provider_segments(tmp_path) -> None:
    write_transcript(
        tmp_path,
        {"title": "Example"},
        "openai",
        "whisper-1",
        [
            TranscriptSegment(
                start=12.3,
                end=45.6,
                text="Provider timed text.",
                chunk_index=0,
                source="provider",
            )
        ],
    )

    text = (tmp_path / "transcript.md").read_text(encoding="utf-8")

    assert "- Timestamp detail: provider segments" in text
    assert "### [00:12-00:45]" in text


def test_write_transcript_marks_aligned_segments(tmp_path) -> None:
    write_transcript(
        tmp_path,
        {"title": "Example"},
        "openrouter",
        "mistralai/voxtral-mini-transcribe",
        [
            TranscriptSegment(
                start=12.3,
                end=45.6,
                text="Aligned accurate text.",
                chunk_index=0,
                source="aligned",
            )
        ],
    )

    text = (tmp_path / "transcript.md").read_text(encoding="utf-8")

    assert "- Timestamp detail: aligned to timestamp pass" in text


def test_variant_names_use_the_bare_model_id() -> None:
    names = transcript_variant_names(
        [
            ("a", "openrouter", "microsoft/mai-transcribe-1.5"),
            ("b", "openai", "gpt-transcribe"),
        ]
    )

    assert names == {"a": "transcript-mai-transcribe-1.5.md", "b": "transcript-gpt-transcribe.md"}


def test_variant_names_add_a_backend_prefix_only_where_models_collide() -> None:
    names = transcript_variant_names(
        [
            ("a", "openai", "whisper-1"),
            ("b", "openrouter", "openai/whisper-1"),
            ("c", "openai", "gpt-transcribe"),
        ]
    )

    assert names == {
        "a": "transcript-openai-whisper-1.md",
        "b": "transcript-openrouter-whisper-1.md",
        "c": "transcript-gpt-transcribe.md",
    }
