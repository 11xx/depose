import pytest
from ai_transcribe.domain import (EngineLimits, Selection)
from ai_transcribe.region_policy import RegionPolicy
from ai_transcribe.regions import RegionSegmenter
from ai_transcribe.segment import plan_chunks, segment_audio
from support.regions import DETECTOR, region_map, MapSegmenter, selected, low, vocal
from dataclasses import replace
from ai_transcribe.domain import (Classification)


@pytest.mark.parametrize("gap,skipped", [(2, [(0, 2), (98, 100)]),
    (2 + 1 / 16000, [(0, 2), (3, 5 + 1 / 16000), (98, 100)])])
def test_bridge_retains_only_interior_gaps_at_most_the_limit(audio, gap, skipped):
    segmentation = selected(audio, [low(2), vocal(3), low(3 + gap), vocal(98), low(100)],
                            policy=RegionPolicy(mode="gate", min_skip_seconds=1, padding_seconds=0))
    assert [(r.start, r.end) for r in segmentation.speech_map.regions if r.selection is Selection.NOT_SELECTED] == skipped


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


def test_present_vocals_are_selected_even_with_low_native_scores(audio):
    segmentation = selected(audio, [(100, {"speech": .1, "singing": .1}, Classification.SPEECH)])
    assert all(r.selection is Selection.SELECTED for r in segmentation.speech_map.regions)


@pytest.mark.parametrize("score,skips", [(.199, True), (.20, False), (.9, False)])
@pytest.mark.parametrize("label", ["speech", "singing"])
def test_strict_threshold_and_music_never_vetoes_voice(audio, score, skips, label):
    segmentation = selected(audio, [low(100, **{label: score})])
    assert any(r.selection is Selection.NOT_SELECTED for r in segmentation.speech_map.regions) is skips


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


