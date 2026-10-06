import json
import os
from pathlib import Path
import subprocess
from types import SimpleNamespace

import pytest

from ai_transcribe.domain import Reference, SampleClock, Selection, Sha256
from ai_transcribe.phonotope import _bundle, _map
from ai_transcribe.region_policy import RegionPolicy
from ai_transcribe.regions import RegionSegmenter, _skip_runs
from frame_parity_fixture import replay_native, synthetic_bundle
from phonotope_fixture import summary

FIXTURE = json.loads((Path(__file__).parent / "fixtures/regions/frame-parity.json").read_text())


@pytest.fixture(params=FIXTURE["cases"], ids=lambda c: c["id"])
def native_case(request, tmp_path):
    case = request.param
    directory = tmp_path / "bundle"
    if "native_files" in case:
        replay_native(directory, case["native_files"])
    else:
        synthetic_bundle(directory, case)
    assert summary(directory) == case["summary"]
    descriptor = json.loads((directory / "evidence.json").read_bytes())["input"]
    reference = SimpleNamespace(samples=descriptor["samples"], sample_rate=descriptor["sample_rate"],
        duration=descriptor["samples"] / descriptor["sample_rate"],
        content=SimpleNamespace(sha256=Sha256.parse(descriptor["pcm_sha256"])),
        clock=SampleClock.from_dict(descriptor["clock"]), record=Reference("records/reference.json"))
    evidence, _, _ = _bundle(directory, case["summary"], reference)
    source = _map({p.name: p for p in directory.iterdir()}, evidence, reference, ())
    detected = SimpleNamespace(speech_map=source, record=Reference("records/detected.json"))
    return case, directory, reference, detected


def test_native_frame_trust_matches_qualification_oracle(native_case):
    case, _, reference, detected = native_case
    evidence = detected.speech_map.options["vocal_evidence"]
    spans = []
    if evidence:
        origin, hop = (evidence["frame_grid"][key] for key in ("origin_samples", "hop_samples"))
        assert evidence["track"] == next(p["track"] for p in detected.speech_map.options["passes"] if p["id"] == "aed")
        for run in evidence["runs"]:
            if not run["trusted"]:
                continue
            left, right = origin + run["first_frame"] * hop, min(reference.samples, origin + run["end_frame"] * hop)
            if spans and spans[-1][1] == left:
                spans[-1][1] = right
            else:
                spans.append([left, right])
    assert spans == case["trusted_spans"]


def test_skip_spans_match_qualification_golden_vectors(native_case):
    case, _, reference, detected = native_case
    for vector in case["vectors"]:
        p = vector["policy"]
        policy = RegionPolicy(mode="gate", vocal_threshold=p["threshold"], min_skip_seconds=p["minimum_seconds"],
                              bridge_seconds=p["bridge_seconds"], padding_seconds=p["padding_seconds"])
        gate = RegionSegmenter(detected, policy, {}).segment(reference)
        raw = [{**c, "score": max(c["speech"], c["singing"]) if c["trusted"] else None}
               for c in gate.options["vocal_track"]]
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


@pytest.mark.skipif(not os.environ.get("PHONOTOPE_BIN"), reason="PHONOTOPE_BIN opts into native bundle verification")
def test_golden_bundles_verify_with_real_phonotope(native_case):
    case, directory, _, _ = native_case
    checked = subprocess.run([os.environ["PHONOTOPE_BIN"], "verify", str(directory), "--json"], capture_output=True, text=True)
    assert checked.returncode == 0, checked.stdout + checked.stderr
    assert json.loads(checked.stdout)["result"] == case["summary"]
