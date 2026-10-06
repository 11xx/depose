import sys
from pathlib import Path

import pytest

from ai_transcribe.evidence import read_bytes
from ai_transcribe.domain import EngineLimits, EvidenceRecord, IdKind, OpaqueId, Producer
from ai_transcribe.evidence import EvidenceWriter, verify_bundle
from ai_transcribe.acquire import acquire_local
from ai_transcribe.prepare import prepare_audio
from ai_transcribe.segment import plan_chunks, segment_audio
from test_local_benchmark import FakeMedia, manifest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "war"))
from local_corpus import load_corpus
from local_slices import clip_annotations, planned_seconds, recording_windows, slice_reference


def test_common_defaults_keep_songs_and_controls_whole():
    clips = [{"id": tag, "duration": 700, "tags": [tag]} for tag in ("technical", "music", "silence-control")]
    selected = recording_windows({"recordings": clips}, {}, cloud=True)
    assert [clip["slice"]["end"] for clip in selected] == [300, 700, 700]
    assert recording_windows({"recordings": clips}, {}, cloud=False)[0]["slice"]["end"] == 700


@pytest.mark.parametrize("selection", [{"first_seconds": 0}, {"whole": False},
    {"windows": []}, {"windows": [{"id": "../escape", "start": 0, "end": 2}]},
    {"windows": [{"id": "a", "start": 0, "end": 4}, {"id": "b", "start": 3, "end": 5}]}])
def test_invalid_windows_refuse(selection):
    with pytest.raises(ValueError):
        recording_windows({"recordings": [{"id": "example", "duration": 5}]}, {"slices": {"example": selection}})


def test_annotations_use_word_ownership_and_exclude_unknown_partial_text():
    words = [{"text": "one", "start": 10, "end": 11}, {"text": "two", "start": 11, "end": 12}]
    clip = {"language": "en", "reference_segments": [{"start": 10, "end": 12, "text": "one two"},
            {"start": 12, "end": 14, "text": "unknown text"}],
            "word_boundaries": [{"start": 10, "end": 12, "words": words}]}
    selected = clip_annotations(clip, 10.75, 13)
    assert selected["reference_segments"] == [{"start": 10.75, "end": 12, "text": "two"}]
    assert selected["word_boundaries"][0]["words"] == [words[1]]
    assert selected["excluded_partial_references"] == [clip["reference_segments"][1]]
    assert selected["source_start"] == 10.75 and selected["duration"] == 2.25


def test_slice_pcm_clock_and_planning_evidence(tmp_path):
    path, _ = manifest(tmp_path)
    corpus = load_corpus(path, repository=tmp_path / "repository")
    settings = {"slices": {"synthetic": {"windows": [{"id": "middle", "start": 10, "end": 20}]}}}
    clip, = recording_windows(corpus, settings)
    with EvidenceWriter(tmp_path / "media", job_id=OpaqueId.mint(IdKind.JOB), producer=Producer("example", "1")) as writer:
        acquired = acquire_local(Path(clip["path"]), writer, runner=FakeMedia())
        with prepare_audio(acquired, writer, work_directory=tmp_path, retain_pcm=True, runner=FakeMedia()) as full:
            selected, reference = slice_reference(clip, full, writer, tmp_path)
            assert selected["id"] == "synthetic--middle"
            assert reference.samples == 160000 and reference.clock.offset == 10
            assert reference.content != full.content
            assert selected["reference_segments"] == []
            segmentation = segment_audio(reference, writer)
            plan = plan_chunks(reference, segmentation, writer, limits=EngineLimits(Producer("example", "1")))
            assert sum(c.input_end - c.input_start for c in plan.plan.chunks) == planned_seconds(10)
            from ai_transcribe.enrich import _prepared

            records = [EvidenceRecord.from_bytes(read_bytes(p)) for p in (writer.directory / "records").glob("*.json")]
            reused = _prepared(writer, records, plan, tmp_path, FakeMedia())
            assert reused.content == reference.content and reused.clock == reference.clock
        writer.finish()
    assert verify_bundle(tmp_path / "media") == ()


@pytest.mark.parametrize("duration,seconds", [(60, 60), (61.25, 61.25), (62, 64), (300, 308)])
def test_preview_padding_and_short_tail_follow_fixed_planner(duration, seconds):
    assert planned_seconds(duration) == seconds
