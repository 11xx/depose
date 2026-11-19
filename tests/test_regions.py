import pytest
from ai_transcribe.domain import (EngineLimits, Selection)
from ai_transcribe.region_policy import RegionPolicy
from ai_transcribe.regions import RegionSegmenter, _skip_runs
from ai_transcribe.segment import plan_chunks, segment_audio
from support.regions import DETECTOR, selected, low, vocal
from ai_transcribe.domain import (Classification, CoverageState)
from ai_transcribe.evidence import verify_bundle
from ai_transcribe.project import project
from ai_transcribe.segment import FixedSegmenter, bound_plan


def test_gate_bridges_short_gaps_keeps_islands_and_pads_long_nonvocal_runs(audio):
    segmentation = selected(audio, [vocal(5), low(7), vocal(8, singing=True), low(40), vocal(41), low(100)])
    regions = segmentation.speech_map.regions
    assert [(r.start, r.end, r.selection) for r in regions] == [
        (0, 9, Selection.SELECTED), (9, 39, Selection.NOT_SELECTED),
        (39, 42, Selection.SELECTED), (42, 99, Selection.NOT_SELECTED), (99, 100, Selection.SELECTED)]
    reference, writer = audio
    planned = plan_chunks(reference, segmentation, writer, limits=EngineLimits(DETECTOR, max_input_seconds=35))
    assert [(c.core_start, c.core_end) for c in planned.plan.chunks] == [(0, 9), (39, 42), (99, 100)]
    assert planned.plan.options["region_policy_qualification"] == {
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
        segmentation = segment_audio(reference, writer, segmenter=RegionSegmenter(None, policy))
        fixed = FixedSegmenter().segment(reference)
        assert [(r.start, r.end, r.classification) for r in segmentation.speech_map.regions] == [
            (r.start, r.end, r.classification) for r in fixed.regions]


@pytest.mark.landing_cases("35-gate")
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


def test_gate_removes_artificial_two_second_cores_from_long_selected_spans(audio):
    reference, writer = audio
    segmentation = selected(audio, [vocal(69), low(100)])
    plan = plan_chunks(reference, segmentation, writer, limits=EngineLimits(DETECTOR, max_input_seconds=60))
    assert [(c.core_start, c.core_end) for c in plan.plan.chunks] == [(0, 58), (58, 70), (99, 100)]


def test_present_vocals_are_selected_even_with_low_native_scores(audio):
    segmentation = selected(audio, [(100, {"speech": .1, "singing": .1}, Classification.SPEECH)])
    assert all(r.selection is Selection.SELECTED for r in segmentation.speech_map.regions)


@pytest.mark.parametrize("extra_sample", [0, 1])
def test_bridge_limit_keeps_low_edges_and_counts_reference_samples(extra_sample):
    rate = 16_000
    boundaries = [0, 2 * rate, 3 * rate, 5 * rate + extra_sample, 98 * rate, 100 * rate]
    track = [
        {"start": start, "end": end, "first_frame": start, "end_frame": end, "score": score}
        for start, end, score in zip(boundaries[:-1], boundaries[1:], (.01, .9, .01, .9, .01), strict=True)
    ]
    policy = RegionPolicy(mode="gate", min_skip_seconds=1, padding_seconds=0)
    skipped = _skip_runs(track, policy, rate)
    expected = [(0, 2 * rate), (98 * rate, 100 * rate)]
    if extra_sample:
        expected.insert(1, (3 * rate, 5 * rate + extra_sample))
    assert [(run["start"], run["end"]) for run in skipped] == expected


def test_native_vocal_rows_and_score_statistics_use_clipped_sample_coverage(tmp_path):
    from types import SimpleNamespace
    from ai_transcribe.regions import _score_statistics, _vocal_rows
    from support.phonotope_fixture import track

    root = tmp_path / "bundle"
    root.mkdir()
    columns = [{"label": name, "kind": "sigmoid-uncalibrated"} for name in ("speech", "singing")]
    scores = [(0, 0.25), (0.5, 0), (0, 0.125), (0.75, 0)]
    metadata = track(root, "vocal.track", columns, scores)
    evidence = {"frame_grid": {"origin_samples": 0, "hop_samples": 4}, "samples": 13, "track": metadata,
                "trusted_spans": [{"start": 4, "end": 8}, {"start": 12, "end": 13}]}

    def detection(relative, *, directory=root, explicit=None):
        vocal = {**evidence, "reference": {"path": relative}}
        return SimpleNamespace(speech_map=SimpleNamespace(options={"vocal_evidence": vocal}),
                               directory=directory, vocal_path=explicit)

    observed = [(0, 0, 4, .25, False), (1, 4, 8, .5, True),
                (2, 8, 12, .125, False), (3, 12, 13, .75, True)]
    retained = detection("vocal.track")
    assert list(_vocal_rows(retained)) == observed
    explicit = detection("unused.track", directory=None, explicit=root / "vocal.track")
    assert list(_vocal_rows(explicit)) == observed
    with pytest.raises((ValueError, TypeError)) as missing:
        list(_vocal_rows(detection("vocal.track", directory=None)))
    assert type(missing.value) is ValueError and "requires an observed track" in str(missing.value)
    (root / "inner").mkdir()
    separate = tmp_path / "separate"
    separate.mkdir()
    track(separate, "vocal.track", columns, scores)
    (root / "linked").symlink_to(separate, target_is_directory=True)
    for name in (str(root / "vocal.track"), "inner/../vocal.track", "linked/vocal.track"):
        with pytest.raises(ValueError, match="must stay inside its bundle"):
            list(_vocal_rows(detection(name)))

    scored = detection("vocal.track")
    scored.speech_map.options["vocal_evidence"]["trusted_spans"] = [{"start": 0, "end": 13}]
    for windows, expected in (
        ([(1, 7), (11, 12)], [([0, 2], .25, .5, .375, 6), ([2, 3], .125, .125, .125, 1)]),
        ([(8, 9)], [([2, 3], .125, .125, .125, 1)]),
    ):
        skipped = [{"start": left, "end": right} for left, right in windows]
        _score_statistics(scored, skipped)
        actual = []
        for row in skipped:
            stats = row["vocal_score_statistics"]
            assert row["vocal_score"] == stats["maximum"]
            actual.append((row["frame_range"], stats["minimum"], stats["maximum"], stats["mean"], stats["samples"]))
        assert actual == expected
    absent = SimpleNamespace(speech_map=SimpleNamespace(options={}))
    assert _score_statistics(absent, []) is None


def test_merged_region_labels_keep_the_strongest_observation_and_first_tie():
    from types import SimpleNamespace
    from ai_transcribe.domain import Producer, RegionLabel
    from ai_transcribe.regions import _labels

    first, second = Producer("first", "1"), Producer("second", "1")
    weak = RegionLabel("speech", first, 0.1)
    strongest = RegionLabel("speech", second, 0.8)
    tie = RegionLabel("speech", first, 0.8)
    music = RegionLabel("music", first, 0.2)
    regions = tuple(SimpleNamespace(labels=labels) for labels in ((weak, music), (strongest,), (tie,)))
    assert _labels(regions) == (strongest, music)
