import pytest
from ai_transcribe.domain import Selection
from ai_transcribe.region_policy import RegionPolicy
from ai_transcribe.regions import RegionSegmenter, _frame_track, _skip_runs


@pytest.mark.landing_cases("failed-native-prefix", "speech-and-singing", "uncertain-low-band", "zero-frame-snip")
def test_native_frame_trust_matches_qualification_oracle(native_case):
    case, _, reference, detected = native_case
    evidence = detected.speech_map.options["vocal_evidence"]
    spans = []
    if evidence:
        assert evidence["track"] == next(p["track"] for p in detected.speech_map.options["passes"] if p["id"] == "aed")
        spans = [[s["start"], s["end"]] for s in evidence["trusted_spans"]]
        assert "runs" not in evidence
    assert spans == case["trusted_spans"]


@pytest.mark.landing_cases("clipped-edges-and-origin", "native-silence")
def test_skip_spans_match_qualification_golden_vectors(native_case):
    case, _, reference, detected = native_case
    for vector in case["vectors"]:
        p = vector["policy"]
        policy = RegionPolicy(mode="gate", vocal_threshold=p["threshold"], min_skip_seconds=p["minimum_seconds"],
                              bridge_seconds=p["bridge_seconds"], padding_seconds=p["padding_seconds"])
        gate = RegionSegmenter(detected, policy, {}).segment(reference)
        raw = _frame_track(detected, reference, policy, veto=False)
        assert [[s["start"], s["end"]] for s in _skip_runs(raw, policy, reference.sample_rate)] == vector["skipped"]
        actual = [[round(r.start * reference.sample_rate), round(r.end * reference.sample_rate)]
                  for r in gate.regions if r.selection is Selection.NOT_SELECTED]
        expected = [] if case.get("presence_veto") else vector["skipped"]
        assert actual == expected, p
        assert [[s["start"], s["end"]] for s in gate.options["would_skip"]] == expected
        assert all(r.labels for r in gate.regions)
        for region in gate.regions:
            decision = gate.options["selection_decisions"][str(region.id)]
            if region.selection is Selection.NOT_SELECTED:
                assert decision["policy"] == policy.to_dict()
                assert decision["frame_range"][0] < decision["frame_range"][1]
                assert decision["vocal_score_statistics"]["samples"] == round((region.end - region.start) * reference.sample_rate)
        observe = RegionSegmenter(detected, RegionPolicy(**{**policy.to_dict(), "mode": "observe"}), {}).segment(reference)
        assert observe.options["vocal_track"] == gate.options["vocal_track"]
        assert observe.options["would_skip"] == gate.options["would_skip"]
        assert all(r.selection is Selection.SELECTED for r in observe.regions)
