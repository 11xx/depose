from __future__ import annotations

from ai_transcribe.compare import compare_segments, write_transcript_diff
from ai_transcribe.render import TranscriptSegment


def _segments(text: str, start: float = 0.0) -> list[TranscriptSegment]:
    return [TranscriptSegment(start=start, end=start + 60, text=text, chunk_index=0)]


def _compare(left: str, right: str):
    return compare_segments(
        _segments(left),
        _segments(right),
        label="other",
        backend="openai",
        model="gpt-transcribe",
    )


def test_identical_text_has_no_divergence() -> None:
    comparison = _compare("The quick brown fox", "The quick brown fox")

    assert comparison.divergences == []
    assert comparison.agreement == 1.0


def test_casing_and_punctuation_are_not_disagreement() -> None:
    comparison = _compare("The quick brown fox.", "the Quick brown fox!")

    assert comparison.divergences == []
    assert comparison.agreement == 1.0


def test_divergent_span_keeps_both_readings_and_its_timestamp() -> None:
    comparison = compare_segments(
        _segments("we used Claude and GPT here", start=90.0),
        _segments("we used cloud and GPT here", start=90.0),
        label="other",
        backend="openrouter",
        model="microsoft/mai-transcribe-1.5",
    )

    assert len(comparison.divergences) == 1
    divergence = comparison.divergences[0]
    assert divergence.canonical == "Claude"
    assert divergence.other == "cloud"
    assert divergence.start == 90.0
    assert divergence.after == "and GPT here"
    assert comparison.agreement is not None and comparison.agreement < 1.0


def test_a_missing_span_reads_as_nothing_on_one_side(tmp_path) -> None:
    comparison = _compare("alpha beta gamma", "alpha gamma")

    assert [(d.canonical, d.other) for d in comparison.divergences] == [("beta", "")]

    path = write_transcript_diff(tmp_path, {"title": "Example"}, "whisper-1", [comparison])
    text = path.read_text(encoding="utf-8")

    assert path.name == "transcript.diff.md"
    assert "*(nothing)*" in text
    assert "`beta`" in text


def test_diff_header_reports_agreement_and_span_count(tmp_path) -> None:
    comparison = _compare("one two three four", "one two three five")

    path = write_transcript_diff(tmp_path, {"title": "Example"}, "whisper-1", [comparison])
    text = path.read_text(encoding="utf-8")

    assert "- Reference model: whisper-1" in text
    assert "75.0% word agreement, 1 divergent span(s)" in text
