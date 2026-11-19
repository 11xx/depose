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
    try:
        rows = list(_vocal_rows(retained))
    except (IndexError, TypeError, ValueError) as error:
        pytest.fail(f"Qualified detector track lost its exact native rows: {error}")
    assert rows == observed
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
        ([(0, 4), (4, 8)], [([0, 1], .25, .25, .25, 4), ([1, 2], .5, .5, .5, 4)]),
    ):
        skipped = [{"start": left, "end": right} for left, right in windows]
        try:
            _score_statistics(scored, skipped)
        except (AttributeError, IndexError, KeyError, ZeroDivisionError) as error:
            pytest.fail(f"Clipped detector statistics lost their exact sample weights: {error}")
        actual = []
        for row in skipped:
            stats = row["vocal_score_statistics"]
            assert row["vocal_score"] == stats["maximum"]
            actual.append((row["frame_range"], stats["minimum"], stats["maximum"], stats["mean"], stats["samples"]))
        assert actual == expected
    absent = SimpleNamespace(speech_map=SimpleNamespace(options={}))
    try:
        assert _score_statistics(absent, []) is None
    except (AttributeError, IndexError, KeyError, ZeroDivisionError) as error:
        pytest.fail(f"An empty skip set consulted detector statistics: {error}")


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
    try:
        result = _labels(regions)
    except (AttributeError, TypeError, ValueError) as error:
        pytest.fail(f"Qualified region labels did not preserve a detectable supplier: {error}")
    assert result == (strongest, music)


def test_frame_track_keeps_exact_native_cells_and_vetoes_uncertain_audio(tmp_path):
    from types import SimpleNamespace
    from ai_transcribe.domain import IdKind, OpaqueId, SpeechMap, SpeechRegion
    from ai_transcribe.regions import _frame_track
    from support.phonotope_fixture import track

    columns = [{"label": name, "kind": "sigmoid-uncalibrated"} for name in ("speech", "singing")]
    scores = [(0, .125), (.25, 0), (0, .25), (.125, 0), (.375, 0), (.5, 0), (.125, 0), (.125, 0)]
    native = track(tmp_path, "vocal.track", columns, scores)
    evidence = {"schema": "phonotope-vocal-track/1", "frame_grid": {"origin_samples": 0, "hop_samples": 2},
                "samples": 15, "sample_rate": 8, "track": native, "reference": {"path": "vocal.track"},
                "trusted_spans": [{"start": 0, "end": 12}, {"start": 14, "end": 15}]}
    selected = Selection.SELECTED
    non_speech = Classification.NON_SPEECH
    regions = tuple(
        SpeechRegion(OpaqueId.mint(IdKind.RECORD), start, end, kind, selection, "synthetic classification")
        for start, end, kind, selection in (
            (0, .5, non_speech, selected), (.5, .75, Classification.UNKNOWN, selected),
            (.75, 1, non_speech, Selection.UNKNOWN), (1, 1.25, Classification.SPEECH, selected),
            (1.25, 1.875, non_speech, selected),
        )
    )
    mapped = SpeechMap(OpaqueId.mint(IdKind.SEGMENTATION), 1.875, DETECTOR, (), regions)
    reference = SimpleNamespace(samples=15, sample_rate=8)
    policy = RegionPolicy(vocal_threshold=.25)

    def read(supplied, *, veto=True):
        options = {} if supplied is None else {"vocal_evidence": supplied}
        from dataclasses import replace
        detected = SimpleNamespace(speech_map=replace(mapped, options=options),
                                   vocal_path=tmp_path / "vocal.track")
        return _frame_track(detected, reference, policy, veto=veto)

    def cells(veto):
        try:
            rows = read(evidence, veto=veto)
        except (AttributeError, IndexError, KeyError, TypeError, ValueError) as error:
            pytest.fail(f"Qualified native frames did not retain their partition: {error}")
        return [(r["start"], r["end"], r["first_frame"], r["end_frame"], r["decision"],
                 r["minimum"], r["maximum"], r["score"]) for r in rows]

    edges = [(0, 2, 0, 1, "trusted-low", .125, .125, .125),
             (2, 4, 1, 2, "trusted-high", .25, .25, .25)]
    tail = [(12, 14, 6, 7, "untrusted-or-vetoed", .125, .125, None),
            (14, 15, 7, 8, "trusted-low", .125, .125, .125)]
    assert cells(True) == [*edges,
        (4, 10, 2, 5, "untrusted-or-vetoed", .125, .375, None),
        (10, 12, 5, 6, "trusted-high", .5, .5, .5), *tail]
    assert cells(False) == [*edges,
        (4, 8, 2, 4, "untrusted-or-vetoed", .125, .25, None),
        (8, 12, 4, 6, "trusted-high", .375, .5, .5), *tail]

    from dataclasses import replace
    separated = replace(mapped, regions=(
        *mapped.regions[:2], replace(mapped.regions[2], selection=selected),
        mapped.regions[3], mapped.regions[4],
    ), options={"vocal_evidence": evidence})
    detected = SimpleNamespace(speech_map=separated, vocal_path=tmp_path / "vocal.track")
    assert [(r["first_frame"], r["end_frame"], r["decision"]) for r in _frame_track(detected, reference, policy)] == [
        (0, 1, "trusted-low"), (1, 2, "trusted-high"), (2, 3, "untrusted-or-vetoed"),
        (3, 4, "trusted-low"), (4, 5, "untrusted-or-vetoed"), (5, 6, "trusted-high"),
        (6, 7, "untrusted-or-vetoed"), (7, 8, "trusted-low"),
    ]

    for supplied in (None, {}, {**evidence, "schema": "invalid"}):
        try:
            assert read(supplied) == []
        except (AttributeError, IndexError, KeyError, TypeError, ValueError) as error:
            pytest.fail(f"Missing or unsupported native frame evidence did not fall back: {error}")
    for field, value in (("samples", 16), ("sample_rate", 4)):
        with pytest.raises(ValueError, match="vocal frames must describe the prepared reference"):
            read({**evidence, field: value})


def test_skip_runs_protect_untrusted_frames_and_pad_only_positive_spans():
    from ai_transcribe.regions import _skip_runs

    def cell(left, right, score):
        return {"start": left, "end": right, "first_frame": left, "end_frame": right, "score": score}

    track = [cell(0, 1, .125), cell(1, 3, .125), cell(3, 4, None), cell(4, 7, .25),
             cell(7, 9, .125), cell(9, 12, .75), cell(12, 15, .125)]
    policy = RegionPolicy(vocal_threshold=.25, min_skip_seconds=.25, bridge_seconds=.25, padding_seconds=.125)
    try:
        result = _skip_runs(track, policy, 8)
    except (IndexError, KeyError, TypeError, ValueError) as error:
        pytest.fail(f"Qualified native skip runs did not retain their exact bounds: {error}")
    assert result == [
        {"start": 1, "end": 2, "candidate_span": {"start": 0, "end": 3}, "candidate_frame_range": [0, 3]},
        {"start": 13, "end": 14, "candidate_span": {"start": 12, "end": 15}, "candidate_frame_range": [12, 15]},
    ]
    from dataclasses import replace
    assert _skip_runs([cell(0, 2, .125)], replace(policy, bridge_seconds=0), 8) == []
    assert _skip_runs([cell(0, 1, .125)], replace(policy, bridge_seconds=0, padding_seconds=0), 8) == []
    assert _skip_runs([cell(0, 2, .125)], replace(policy, bridge_seconds=0, padding_seconds=0), 8) == [
        {"start": 0, "end": 2, "candidate_span": {"start": 0, "end": 2}, "candidate_frame_range": [0, 2]},
    ]

    bridge_policy = replace(policy, padding_seconds=0)
    bridge_track = [cell(0, 2, .125), cell(2, 3, .75), cell(3, 5, .125),
                    cell(5, 6, .75), cell(6, 9, .125), cell(9, 10, .75), cell(10, 12, .125)]
    assert [(r["start"], r["end"]) for r in _skip_runs(bridge_track, bridge_policy, 8)] == [
        (0, 2), (6, 9), (10, 12),
    ]
    first_frame_interior = [cell(0, 1, .75), cell(1, 3, .125), cell(3, 4, .75)]
    assert _skip_runs(first_frame_interior, bridge_policy, 8) == []


def test_retained_vocal_track_requires_the_original_map_and_supports_legacy_options(tmp_path):
    from dataclasses import replace
    from types import SimpleNamespace

    from ai_transcribe.domain import EvidenceRecord, IdKind, OpaqueId, ProviderFailure, Reference, Sha256, SpeechMap, Status
    from ai_transcribe.segment import _plan_vocal_track
    from support.evidence import writer

    with writer(tmp_path / "bundle") as output:
        metadata = {"samples": 1, "runs": []}
        speech = SpeechMap(OpaqueId.mint(IdKind.SEGMENTATION), 0, DETECTOR, (), (), {"vocal_track": metadata})
        record = EvidenceRecord(speech.id, "segmentation", DETECTOR, {}, Status(), (), {"speech_map": speech.to_dict()})
        ref = output.add_record(record)
        assert ref == Reference(f"records/{speech.id}.json")
        inventory = output.manifest
        [artifact] = inventory.records
        path = output.directory / ref.path

        for options, expected in (({}, None), ({"vocal_track": True}, metadata),
                                  ({"vocal_track_reference": ref.to_dict()}, metadata)):
            try:
                track = _plan_vocal_track(SimpleNamespace(segmentation_id=speech.id, options=options), output)
            except (AttributeError, OSError, TypeError, ValueError, ProviderFailure) as error:
                pytest.fail(f"Valid stored plan lost its native detector binding: {error}")
            assert track == expected

        def refuse(reference, reason):
            plan = SimpleNamespace(segmentation_id=speech.id, options={"vocal_track_reference": reference.to_dict()})
            with pytest.raises((AttributeError, OSError, ProviderFailure)) as error:
                _plan_vocal_track(plan, output)
            assert isinstance(error.value, ProviderFailure) and reason in str(error.value)

        output.manifest = replace(inventory, records=())
        refuse(ref, "must reference its retained region map")
        output.manifest = inventory
        wrong = output.add_record(replace(record, id=OpaqueId.mint(IdKind.SEGMENTATION)))
        refuse(wrong, "must reference its retained region map")
        for altered in (replace(artifact, bytes=artifact.bytes + 1), replace(artifact, sha256=Sha256.of(b"other"))):
            output.manifest = replace(inventory, records=(altered,))
            refuse(ref, "differs from its digest")

        foreign = replace(speech, id=OpaqueId.mint(IdKind.SEGMENTATION))
        for invalid in (replace(record, kind="other"), replace(record, data={"speech_map": foreign.to_dict()})):
            body = invalid.to_bytes()
            path.write_bytes(body)
            output.manifest = replace(inventory, records=(replace(artifact, bytes=len(body), sha256=Sha256.of(body)),))
            refuse(ref, "must describe its region map")
