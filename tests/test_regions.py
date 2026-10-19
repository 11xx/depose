from dataclasses import replace
from math import gcd
from pathlib import Path
import struct
import sys

import pytest

from ai_transcribe.acquire import acquire_local
from ai_transcribe.domain import (Classification, CoverageState, EngineLimits, EvidenceRecord, IdKind,
                                 OpaqueId, Producer, RegionLabel, Selection, SpeechMap, SpeechRegion)
from ai_transcribe.evidence import EvidenceWriter, verify_bundle
from ai_transcribe.prepare import prepare_audio
from ai_transcribe.project import project
from ai_transcribe.region_policy import RegionPolicy, effective_region_policies
from ai_transcribe.regions import RegionSegmenter
from ai_transcribe.segment import FixedSegmenter, bound_plan, plan_chunks, segment_audio
from test_media_stages import FakeTools

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "war"))

DETECTOR = Producer("example-detector", "1")


@pytest.fixture
def audio(tmp_path):
    source = tmp_path / "example.webm"
    source.write_bytes(b"example audio")
    tools = FakeTools(duration=100)
    with EvidenceWriter(tmp_path / "bundle", job_id=OpaqueId.mint(IdKind.JOB), producer=DETECTOR) as writer:
        acquired = acquire_local(source, writer, runner=tools)
        prepared = prepare_audio(acquired, writer, work_directory=tmp_path, runner=tools)
        yield prepared, writer
        prepared.close()


def region_map(reference, cells, *, aggregation="maximum", writer=None):
    regions, runs, start = [], [], 0
    hop = gcd(160, *(round(end * reference.sample_rate) for end, scores, classification in cells))
    for end, scores, classification in cells:
        labels = tuple(RegionLabel(label, DETECTOR, score) for label, score in scores.items())
        regions.append(SpeechRegion(OpaqueId.mint(IdKind.RECORD), start, end, classification,
                                    Selection.SELECTED, "detector observation", labels))
        runs.append({"first_frame": round(start * reference.sample_rate) // hop,
                     "end_frame": round(end * reference.sample_rate) // hop,
                     "speech": struct.unpack("<f", struct.pack("<f", scores.get("speech", 0)))[0],
                     "singing": struct.unpack("<f", struct.pack("<f", scores.get("singing", 0)))[0],
                     "trusted": {"speech", "singing"} <= scores.keys() and classification is not Classification.UNKNOWN})
        start = end
    evidence, refs = None, (reference.record,)
    if writer is not None and aggregation == "maximum":
        def chunks():
            yield b"PHTRK001" + struct.pack("<I", 2)
            for run in runs:
                row = struct.pack("<ff", run["speech"], run["singing"])
                for first in range(run["first_frame"], run["end_frame"], 4096):
                    count = min(4096, run["end_frame"] - first)
                    yield struct.pack("<QI", first, count)
                    yield row * count
        retained = writer.add_chunks(chunks(), extension="track", role="synthetic-vocal-track")
        artifact = next(a for a in writer.manifest.files if a.path == retained.path)
        evidence = {"schema": "phonotope-vocal-track/1", "pass_id": "aed", "samples": reference.samples,
                    "sample_rate": reference.sample_rate, "reference": retained.to_dict(),
                    "frame_grid": {"origin_samples": 0, "hop_samples": hop, "window_samples": hop, "tail": "partial"},
                    "track": {"path": "example.track", "frames": runs[-1]["end_frame"],
                              "bytes": artifact.bytes, "sha256": str(artifact.sha256),
                              "columns": [{"label": label, "native_name": "example:" + label,
                                           "kind": "sigmoid-uncalibrated"} for label in ("speech", "singing")]},
                    "trusted_spans": [{"start": r["first_frame"] * hop, "end": r["end_frame"] * hop}
                                      for r in runs if r["trusted"]]}
        refs = (*refs, retained)
    return SpeechMap(OpaqueId.mint(IdKind.SEGMENTATION), reference.duration, DETECTOR,
                     refs, tuple(regions), {"score_aggregation": aggregation, "vocal_evidence": evidence})


class MapSegmenter:
    def __init__(self, speech_map):
        self.speech_map = speech_map

    def segment(self, reference):
        return self.speech_map


def selected(audio, cells, *, policy=None, aggregation="maximum"):
    reference, writer = audio
    detected = segment_audio(reference, writer, segmenter=MapSegmenter(region_map(reference, cells, aggregation=aggregation, writer=writer)))
    policy = policy or RegionPolicy(mode="gate")
    evidence = effective_region_policies(region_mode=policy.mode)["cohere-transcribe"]
    return segment_audio(reference, writer, segmenter=RegionSegmenter(detected, policy, evidence))


def low(end, speech=.01, singing=.02, music=.95):
    return end, {"speech": speech, "singing": singing, "music": music}, Classification.NON_SPEECH


def vocal(end, *, singing=False):
    return end, {"speech": .01 if singing else .9, "singing": .9 if singing else .01}, Classification.SPEECH


def test_gate_bridges_short_gaps_keeps_islands_and_pads_long_nonvocal_runs(audio):
    segmentation = selected(audio, [vocal(5), low(7), vocal(8, singing=True), low(40), vocal(41), low(100)])
    regions = segmentation.speech_map.regions
    assert [(r.start, r.end, r.selection) for r in regions] == [
        (0, 9, Selection.SELECTED), (9, 39, Selection.NOT_SELECTED),
        (39, 42, Selection.SELECTED), (42, 99, Selection.NOT_SELECTED), (99, 100, Selection.SELECTED)]
    reference, writer = audio
    planned = plan_chunks(reference, segmentation, writer, limits=EngineLimits(DETECTOR, max_input_seconds=35))
    assert [(c.core_start, c.core_end) for c in planned.plan.chunks] == [(0, 9), (39, 42), (99, 100)]
    assert planned.plan.options["region_policy_sources"]["min_skip_seconds"]["qualification"] == {
        "project": "phonotope", "document": "docs/qualification.md", "revision": "23345f3"}
    projection = project((), planned.plan, segmentation.speech_map, job_id=writer.manifest.job_id,
                         references=(segmentation.record, planned.record))
    skipped = [c for c in projection.coverage if c.state is CoverageState.NOT_SELECTED]
    assert all(c.reason == "not-transcribed-non-vocal" and c.decision["vocal_score"] == pytest.approx(.02) for c in skipped)
    assert skipped[0].decision["decider"]["package"] == "ai-transcribe.region-policy"
    assert skipped[0].decision["detectors"] == [DETECTOR.to_dict()]
    assert skipped[0].decision["context_only"] == [
        {"window": "chunk-1", "start": 9, "end": 10}, {"window": "chunk-3", "start": 38, "end": 39}]
    writer.add_projection(projection.header, projection.records)
    writer.finish()
    assert verify_bundle(writer.directory) == ()


def test_present_vocals_are_selected_even_with_low_native_scores(audio):
    segmentation = selected(audio, [(100, {"speech": .1, "singing": .1}, Classification.SPEECH)])
    assert all(r.selection is Selection.SELECTED for r in segmentation.speech_map.regions)


@pytest.mark.parametrize("score,skips", [(.199, True), (.20, False), (.9, False)])
@pytest.mark.parametrize("label", ["speech", "singing"])
def test_strict_threshold_and_music_never_vetoes_voice(audio, score, skips, label):
    segmentation = selected(audio, [low(100, **{label: score})])
    assert any(r.selection is Selection.NOT_SELECTED for r in segmentation.speech_map.regions) is skips


def test_skip_duration_boundary_and_large_bridge(audio):
    cells = [low(29.99), vocal(30), low(60), vocal(100)]
    segmentation = selected(audio, cells)
    assert [(r.start, r.end) for r in segmentation.speech_map.regions if r.selection is Selection.NOT_SELECTED] == [(31, 59)]
    segmentation = selected(audio, cells, policy=RegionPolicy(mode="gate", bridge_seconds=30))
    assert all(r.selection is Selection.SELECTED for r in segmentation.speech_map.regions)


def test_fully_nonvocal_recording_retains_padded_edges(audio):
    segmentation = selected(audio, [low(100)])
    assert [(r.start, r.end, r.selection) for r in segmentation.speech_map.regions] == [
        (0, 1, Selection.SELECTED), (1, 99, Selection.NOT_SELECTED), (99, 100, Selection.SELECTED)]
    reference, writer = audio
    planned = plan_chunks(reference, segmentation, writer, limits=EngineLimits(DETECTOR))
    assert [(c.core_start, c.core_end, c.input_start, c.input_end) for c in planned.plan.chunks] == [
        (0, 1, 0, 2), (99, 100, 98, 100)]


@pytest.mark.parametrize("gap,skipped", [(2, [(0, 2), (98, 100)]),
    (2 + 1 / 16000, [(0, 2), (3, 5 + 1 / 16000), (98, 100)])])
def test_bridge_retains_only_interior_gaps_at_most_the_limit(audio, gap, skipped):
    segmentation = selected(audio, [low(2), vocal(3), low(3 + gap), vocal(98), low(100)],
                            policy=RegionPolicy(mode="gate", min_skip_seconds=1, padding_seconds=0))
    assert [(r.start, r.end) for r in segmentation.speech_map.regions if r.selection is Selection.NOT_SELECTED] == skipped


@pytest.mark.parametrize("aggregation,cell", [
    ("mean", low(100)), ("maximum", (100, {"music": .99}, Classification.NON_SPEECH)),
    ("maximum", (100, {"speech": .01, "singing": .01}, Classification.UNKNOWN)),
])
def test_incomplete_uncertain_or_mean_evidence_fails_open(audio, aggregation, cell):
    segmentation = selected(audio, [cell], aggregation=aggregation)
    assert all(r.selection is Selection.SELECTED for r in segmentation.speech_map.regions)


def test_uncertain_selection_stays_selected_with_low_scores(audio):
    reference, writer = audio
    source = region_map(reference, [low(100)], writer=writer)
    source = replace(source, regions=(replace(source.regions[0], selection=Selection.UNKNOWN),))
    detected = segment_audio(reference, writer, segmenter=MapSegmenter(source))
    result = RegionSegmenter(detected, RegionPolicy(mode="gate"), {}).segment(reference)
    assert all(r.selection is Selection.SELECTED for r in result.regions)


def test_partition_maxima_without_native_frames_cannot_establish_absence(audio):
    reference, writer = audio
    source = region_map(reference, [low(100)], writer=writer)
    source = replace(source, options={"score_aggregation": "maximum"})
    detected = segment_audio(reference, writer, segmenter=MapSegmenter(source))
    result = RegionSegmenter(detected, RegionPolicy(mode="gate"), {}).segment(reference)
    assert all(r.selection is Selection.SELECTED for r in result.regions)


def test_observe_preserves_fixed_cores_and_retains_fine_labels(audio):
    reference, writer = audio
    segmentation = selected(audio, [vocal(10), vocal(30, singing=True), low(100)], policy=RegionPolicy())
    fixed = FixedSegmenter().segment(reference)
    assert [(r.start, r.end, r.selection) for r in segmentation.speech_map.regions] == [
        (r.start, r.end, r.selection) for r in fixed.regions]
    planned = plan_chunks(reference, segmentation, writer, limits=EngineLimits(DETECTOR))
    chunk = planned.plan.chunks[0]
    rows = ({"record": "audio", "sample_rate": 16000},
            {"record": "chunk-start", "chunk": {"id": chunk.id}, "bounds": chunk.worker_chunk(),
             "sample_start": 0, "sample_end": round(chunk.input_end * 16000)},
            {"record": "segment", "chunk": {"id": chunk.id}, "native": {"text": "Example", "start": 20, "end": 21}},
            {"record": "chunk-end", "chunk": {"id": chunk.id}, "status": "complete"})
    projection = project(rows, planned.plan, segmentation.speech_map, job_id=writer.manifest.job_id,
                         references=(segmentation.record, planned.record))
    assert {label.label: label.score for label in projection.utterances[0].labels} == {"speech": .01, "singing": .9}


def test_off_and_absent_regions_preserve_fixed_planning(audio):
    reference, writer = audio
    for mode in ("off", "observe", "gate"):
        policy = RegionPolicy(mode=mode)
        segmentation = segment_audio(reference, writer, segmenter=RegionSegmenter(None, policy, {}))
        fixed = FixedSegmenter().segment(reference)
        assert [(r.start, r.end, r.classification) for r in segmentation.speech_map.regions] == [
            (r.start, r.end, r.classification) for r in fixed.regions]


@pytest.mark.parametrize("mode", ["observe", "gate"])
@pytest.mark.parametrize("cap", [None, 35, 60])
def test_unskipped_plans_match_fixed_cores_inputs_and_cap_reductions(audio, mode, cap):
    segmentation = selected(audio, [vocal(20), low(22), vocal(50), low(52), vocal(80), low(82), vocal(100)],
                            policy=RegionPolicy(mode=mode))
    reference, writer = audio
    fixed = segment_audio(reference, writer)
    limits = EngineLimits(DETECTOR, max_input_seconds=cap)
    planned = plan_chunks(reference, segmentation, writer, limits=limits)
    baseline = plan_chunks(reference, fixed, writer, limits=limits)
    assert [c.worker_chunk() for c in planned.plan.chunks] == [c.worker_chunk() for c in baseline.plan.chunks]
    for smaller in (20, 10):
        planned = bound_plan(reference, planned, writer, max_input_seconds=smaller)
        baseline = bound_plan(reference, baseline, writer, max_input_seconds=smaller)
        assert [c.worker_chunk() for c in planned.plan.chunks] == [c.worker_chunk() for c in baseline.plan.chunks]


def test_observe_plan_matches_off_even_with_hypothetical_skips(audio):
    reference, writer = audio
    observed = selected(audio, [vocal(20), low(70), vocal(100)], policy=RegionPolicy())
    fixed = segment_audio(reference, writer)
    assert observed.speech_map.options["would_skip"]
    for cap in (None, 35):
        limits = EngineLimits(DETECTOR, max_input_seconds=cap)
        plan = plan_chunks(reference, observed, writer, limits=limits)
        baseline = plan_chunks(reference, fixed, writer, limits=limits)
        assert [c.worker_chunk() for c in plan.plan.chunks] == [c.worker_chunk() for c in baseline.plan.chunks]


def test_gate_uses_contiguous_selected_ranges_at_actual_skips(audio):
    reference, writer = audio
    segmentation = selected(audio, [vocal(10), low(45), vocal(100)])
    plan = plan_chunks(reference, segmentation, writer, limits=EngineLimits(DETECTOR))
    assert [(c.core_start, c.core_end) for c in plan.plan.chunks] == [(0, 11), (44, 100)]


def test_detector_failure_keeps_unknown_coverage_even_for_empty_asr(audio):
    segmentation = selected(audio, [(100, {}, Classification.UNKNOWN)], policy=RegionPolicy())
    reference, writer = audio
    planned = plan_chunks(reference, segmentation, writer, limits=EngineLimits(DETECTOR))
    rows = [{"record": "audio", "sample_rate": 16000}]
    for chunk in planned.plan.chunks:
        rows.extend([{"record": "chunk-start", "chunk": {"id": chunk.id}, "bounds": chunk.worker_chunk(),
                      "sample_start": round(chunk.input_start * 16000), "sample_end": round(chunk.input_end * 16000)},
                     {"record": "chunk-end", "chunk": {"id": chunk.id}, "status": "complete"}])
    projection = project(tuple(rows), planned.plan, segmentation.speech_map, job_id=writer.manifest.job_id,
                         references=(segmentation.record, planned.record))
    assert {c.state for c in projection.coverage} == {CoverageState.CLASSIFICATION_UNKNOWN, CoverageState.TRANSCRIBED_EMPTY}


def test_control_floor_rejects_one_trusted_false_alarm_island(audio):
    from local_regions import control_core_metrics

    reference, writer = audio
    detected = segment_audio(reference, writer, segmenter=MapSegmenter(
        region_map(reference, [low(40), vocal(40.01), low(100)], writer=writer)))
    policy = RegionPolicy(mode="gate")
    result = segment_audio(reference, writer, segmenter=RegionSegmenter(detected, policy, {}))
    samples = sum(round(r.end * reference.sample_rate) - round(r.start * reference.sample_rate)
                  for r in result.speech_map.regions if r.selection is Selection.SELECTED)
    metrics = control_core_metrics(detected, reference, policy, samples)
    assert metrics["untrusted_frame_floor_seconds"] == 2
    assert metrics["control_core_limit_seconds"] == 2
    assert metrics["false_positive_excess_seconds"] > 2
    assert metrics["control_core_passes"] is False


@pytest.mark.parametrize("vocal_end", [59 + 1 / 16000, 60])
@pytest.mark.parametrize("cap", [35, 60])
def test_gate_does_not_create_sliver_cores_at_fixed_boundaries(audio, vocal_end, cap):
    reference, writer = audio
    segmentation = selected(audio, [vocal(vocal_end), low(100)])
    selected_ranges = [(r.start, r.end) for r in segmentation.speech_map.regions if r.selection is Selection.SELECTED]
    assert selected_ranges == [(0, vocal_end + 1), (99, 100)]
    plan = plan_chunks(reference, segmentation, writer, limits=EngineLimits(DETECTOR, max_input_seconds=cap))
    initial = [c for c in plan.plan.chunks if c.core_start < 99]
    assert initial[0].core_start == 0 and initial[-1].core_end == vocal_end + 1
    assert all(c.core_end == following.core_start for c, following in zip(initial, initial[1:]))
    assert all(c.core_end - c.core_start >= 2 for c in initial)
    assert all(c.input_end - c.input_start <= cap for c in plan.plan.chunks)
    selected_samples = sum(round((c.core_end - c.core_start) * reference.sample_rate) for c in plan.plan.chunks)
    assert selected_samples == round((vocal_end + 2) * reference.sample_rate)


def test_gate_removes_artificial_two_second_cores_from_long_selected_spans(audio):
    reference, writer = audio
    segmentation = selected(audio, [vocal(69), low(100)])
    plan = plan_chunks(reference, segmentation, writer, limits=EngineLimits(DETECTOR, max_input_seconds=60))
    assert [(c.core_start, c.core_end) for c in plan.plan.chunks] == [(0, 58), (58, 70), (99, 100)]
