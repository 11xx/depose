import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "war"))
from local_scores import error_counts, in_span, score, units


@pytest.fixture
def chunk_report():
    segments, chunks = [], []
    tokens = [f"token{i}" for i in range(204)]
    for i in range(10):
        first, last = i * 204 // 10, (i + 1) * 204 // 10
        start = i // 2 * 60 + (5 if i % 2 == 0 else 35)
        if i >= 8:
            start = 241 if i == 8 else 261
        segments.append({"start": start, "end": start + (10 if i >= 8 else 20),
                         "text": " ".join(tokens[first:last])})
    for i in range(5):
        start, end = i * 60, min((i + 1) * 60, 272)
        owned = []
        for span in segments:
            text = span["text"].split()
            owned.extend(token for j, token in enumerate(text)
                         if start <= span["start"] + (j + .5) / len(text) * (span["end"] - span["start"]) < end)
        chunks.append({"start": start, "end": end, "timing": "chunk-only",
                       "timing_origin": "chunk-only", "text": " ".join(owned)})
    hypothesis = chunks[0]["text"].split()
    hypothesis[:26] = [f"other{i}" for i in range(26)]
    chunks[0]["text"] = " ".join([*hypothesis, *(f"extra{i}" for i in range(12))])
    return json.loads(json.dumps({"recording": {"id": "synthetic-song", "language": "en",
        "tags": ["music"], "duration": 272, "reference_segments": segments,
        "word_boundaries": []}, "words": chunks}))


def test_five_chunk_transcript_is_not_assigned_to_reference_segment_midpoints(chunk_report):
    clip, words = chunk_report["recording"], chunk_report["words"]
    old_deletions = sum(error_counts(units(span["text"], "en"), units(
        " ".join(word["text"] for word in in_span(words, span)), "en"))["deletion"]
        for span in clip["reference_segments"])
    assert old_deletions > 140
    result = score(clip, words)
    assert result["wer"] == {"reference_units": 204, "substitution": 26,
                             "deletion": 0, "insertion": 12, "rate": 38 / 204}
    assert result["whole_recording"]["wer"] == result["wer"]
    assert result["timestamps"]["matched_units"] == 0
    assert result["timestamps"]["p95_seconds"] is None


def chunk(text, start, end):
    return {"text": text, "start": start, "end": end, "timing": "chunk-only"}


def test_segment_crossing_cores_owns_each_word_and_character_once():
    clip = {"language": "en", "reference_segments": [
        {"start": 8, "end": 12, "text": "one two three four"}]}
    result = score(clip, [chunk("one two", 0, 10), chunk("three four", 10, 20)])
    assert result["wer"]["reference_units"] == 4
    assert result["wer"]["rate"] == 0
    assert result["cer"]["reference_units"] == 15
    assert result["cer"]["rate"] == 0
    assert result["whole_recording"]["wer"]["rate"] == 0


def test_reference_word_midpoints_override_uniform_segment_apportionment():
    reference = [{"text": "one", "start": 11, "end": 11.5},
                 {"text": "two", "start": 11.5, "end": 12}]
    clip = {"language": "en", "reference_segments": [{"start": 8, "end": 12, "text": "one two"}],
            "word_boundaries": [{"start": 8, "end": 12, "words": reference}]}
    result = score(clip, [chunk("", 0, 10), chunk("one two", 10, 20)])
    assert result["wer"]["rate"] == 0
    assert result["timestamps"]["reference_units"] == 2
    assert result["timestamps"]["unmatched_units"] == 2
    assert result["timestamps"]["boundary_errors_seconds"] == []


def test_boundary_midpoint_belongs_to_right_core_and_missing_core_keeps_deletions():
    clip = {"language": "en", "reference_segments": [{"start": 9, "end": 11, "text": "one"}]}
    assert score(clip, [chunk("", 0, 10), chunk("one", 10, 20)])["wer"]["rate"] == 0
    result = score(clip, [chunk("", 0, 10)])
    assert result["wer"]["reference_units"] == 1
    assert result["wer"]["deletion"] == 1


def test_untimed_alignment_tokens_share_their_scoring_core():
    clip = {"language": "en", "reference_segments": [{"start": 2, "end": 4, "text": "one two"}]}
    words = [{"text": text, "start": None, "end": None, "timing": "untimed",
              "scoring_span": {"start": 0, "end": 10}} for text in ("one", "two")]
    assert score(clip, words)["wer"]["rate"] == 0


def test_mixed_word_and_chunk_timing_retains_text_and_word_boundary_metrics():
    clip = {"language": "en", "reference_segments": [
        {"start": 0, "end": 20, "text": "one two"}],
        "word_boundaries": [{"start": 0, "end": 20, "words": [
            {"text": "one", "start": 2, "end": 3}, {"text": "two", "start": 12, "end": 13}]}]}
    words = [chunk("one", 0, 10), {"text": "two", "start": 12, "end": 13, "timing": "word"}]
    result = score(clip, words)
    assert result["wer"]["rate"] == 0
    assert result["timestamps"]["matched_units"] == 1
    assert result["timestamps"]["unmatched_units"] == 1
    assert result["timestamps"]["p95_seconds"] == 0


def test_chinese_segment_apportionment_and_whole_text_use_folded_characters():
    clip = {"language": "zh", "reference_segments": [{"start": 0, "end": 20, "text": "傳統中文"}]}
    result = score(clip, [chunk("传统", 0, 10), chunk("中文", 10, 20)])
    assert result["wer"] is None and result["whole_recording"]["wer"] is None
    assert result["cer"]["reference_units"] == 4 and result["cer"]["rate"] == 0
    assert result["whole_recording"]["cer"]["rate"] == 0


def test_whole_text_counts_output_outside_reference_windows_without_changing_word_scores():
    clip = {"language": "en", "reference_segments": [{"start": 2, "end": 4, "text": "one"}]}
    words = [{"text": text, "start": start, "end": start + 1, "timing": "word"}
             for text, start in (("extra", 0), ("one", 2))]
    result = score(clip, words)
    assert result["wer"]["rate"] == 0
    assert result["whole_recording"]["wer"]["insertion"] == 1
    assert score({"language": "en"}, words)["whole_recording"]["wer"] is None


def test_chunk_hallucinations_against_empty_control_keep_insertion_counts():
    clip = {"language": "en", "tags": ["silence-control"],
            "reference_segments": [{"start": 0, "end": 20, "text": ""}]}
    result = score(clip, [chunk("extra", 0, 10), chunk("", 10, 20)])
    assert result["wer"]["reference_units"] == 0
    assert result["wer"]["insertion"] == 1
    assert result["whole_recording"]["wer"]["insertion"] == 1
    assert result["controls"]["inserted_characters"] == 5
