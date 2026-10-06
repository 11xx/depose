import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from ai_transcribe.domain import Classification, CoverageState, ErrorCode, Processing, Selection, SpeechMap
from ai_transcribe.evidence import verify_bundle
from ai_transcribe.local.executable import register_executable
from ai_transcribe.region_pass import PhonotopeRegionsAdapter
from ai_transcribe.surface import provide
from test_media_stages import FakeTools
from test_provider_list import install_assets
from test_provider_surface import context, fake_worker, records
from test_region_pass import projections
from test_regions import audio
from phonotope_fixture import bundle


def executable(tmp_path, paths, mode):
    binary = tmp_path / "phonotope-example"
    body = Path(__file__).with_name("phonotope_fixture.py").read_text()
    binary.write_text(f"#!{sys.executable}\n" + body + f"\nmain({mode!r})\n")
    binary.chmod(0o755)
    return register_executable("phonotope", binary, paths=paths)


def detection(directory):
    record = next(r for r in records(directory) if r.kind == "segmentation" and r.options.get("schema") == "phonotope-regions/1")
    return SpeechMap.from_dict(record.data["speech_map"])


@pytest.mark.parametrize("mode", ["energy", "three-class", "singing", "tail"])
def test_live_contract_and_shared_detection(context, tmp_path, mode):
    request, policy, store = context
    install_assets(policy, tmp_path, profile="cpu")
    executable(tmp_path, policy.paths, mode)
    request = replace(request, region_mode="observe", also=("local:faster-whisper:cpu:large-v3",))
    result = provide(request, store=store, policy=policy, runner=FakeTools(duration=30), worker=fake_worker)
    assert result.status.processing is Processing.SUCCEEDED, result.problems
    directory = Path(request.bundle_dir)
    speech_map = detection(directory)
    assert speech_map.options["passes"][0]["states"][0]["state"] == "not-evaluated"
    assert any(label.label == "energy:rms" for r in speech_map.regions for label in r.labels)
    retained = speech_map.options["bundle"]
    assert set(retained["files"]) == {"energy.track", "evidence.json", "partition.json"} | ({"aed.track"} if mode != "energy" else set())
    for source, ref in retained["files"].items():
        artifact = next(a for a in json.loads((directory / "manifest.json").read_bytes())["files"] if a["path"] == ref["path"])
        assert artifact["sha256"] in artifact["path"]
    passes = [r for r in records(directory) if r.kind == "evidence-pass" and r.data["kind"] == "classify-regions"]
    assert len(passes) == 1 and passes[0].data["status"]["processing"] == "succeeded"
    layers = next(r.data["layers"] for r in records(directory) if r.kind == "evidence-layers")
    assert layers["regions"]["state"] == "available"
    selections = [r.data["speech_map"] for r in records(directory) if r.kind == "segmentation" and "region_policy" in r.options]
    assert all([(r["start"], r["end"], r["selection"]) for r in m["regions"]] == [(0, 30, "selected")] for m in selections)
    if mode in ("energy", "tail"):
        unknown = [r for r in speech_map.regions if r.classification is Classification.UNKNOWN]
        assert unknown and all(r.selection is Selection.SELECTED for r in unknown)
        assert any(r["state"] == "classification-unknown" for _, rows in projections(directory) for r in rows if r["kind"] == "coverage")
        if mode == "tail":
            assert unknown[-1].start == 29.98 and unknown[-1].end == 30
    else:
        assert {label.label for r in speech_map.regions for label in r.labels} >= {"speech", "singing", "music", "example:speech"}
    assert verify_bundle(directory) == ()


@pytest.mark.parametrize("mode, expected", [("energy", [(0, 30)]), ("music", []), ("three-class", [(0, 6)]), ("tail", [(28.98, 30)])])
def test_gate_retains_unknown_and_records_nonvocal_coverage(context, tmp_path, mode, expected):
    request, policy, store = context
    install_assets(policy, tmp_path, profile="cpu")
    executable(tmp_path, policy.paths, mode)
    chunks = []

    def worker(path, *args, **kwargs):
        chunks.extend(json.loads(path.read_text())["chunks"])
        return fake_worker(path, *args, **kwargs)

    result = provide(replace(request, region_mode="gate", requires_regions=True), store=store, policy=policy,
                     runner=FakeTools(duration=30), worker=worker)
    assert result.status.processing is Processing.SUCCEEDED, result.problems
    assert [(c["core_start"], c["core_end"]) for c in chunks] == expected
    coverage = [r for _, rows in projections(Path(request.bundle_dir)) for r in rows if r["kind"] == "coverage"]
    skipped = [r for r in coverage if r["state"] == CoverageState.NOT_SELECTED.value]
    assert bool(skipped) == (mode != "energy")
    assert all(r["reason"] == "not-transcribed-non-vocal" and r["decision"]["vocal_score"] == 0 for r in skipped)
    assert verify_bundle(Path(request.bundle_dir)) == ()


@pytest.mark.parametrize("mode", ["digest", "clock", "signed-zero", "count", "schema", "unknown-field", "duplicate-field", "verify-failure"])
def test_invalid_identity_or_contract_refuses_dispatch(context, tmp_path, mode):
    request, policy, store = context
    install_assets(policy, tmp_path, profile="cpu")
    executable(tmp_path, policy.paths, mode)

    def forbidden(*args, **kwargs):
        pytest.fail("ASR after invalid region evidence")

    result = provide(replace(request, region_mode="observe"), store=store, policy=policy,
                     runner=FakeTools(duration=30), worker=forbidden)
    assert result.status.processing is Processing.FAILED
    assert any(p.code is ErrorCode.INVALID_REQUEST for p in result.problems)
    assert verify_bundle(Path(request.bundle_dir)) == ()


def test_typed_detector_failure_fails_open_even_when_required(context, tmp_path):
    request, policy, store = context
    install_assets(policy, tmp_path, profile="cpu")
    executable(tmp_path, policy.paths, "failure")
    result = provide(replace(request, region_mode="gate", requires_regions=True), store=store, policy=policy,
                     runner=FakeTools(duration=30), worker=fake_worker)
    assert result.status.processing is Processing.SUCCEEDED
    assert any(p.code is ErrorCode.REGIONS_FAILED for p in result.problems)
    assert verify_bundle(Path(request.bundle_dir)) == ()


@pytest.mark.skipif(not os.environ.get("PHONOTOPE_BIN"), reason="PHONOTOPE_BIN opts into real CPU detection")
def test_real_phonotope_and_synthetic_contract_bundles(audio, tmp_path):
    from ai_transcribe.local.assets import LocalPaths

    prepared, writer = audio
    paths = LocalPaths(data=tmp_path / "local", cache=tmp_path / "cache", config=tmp_path / "config", hub=tmp_path / "hub")
    binary = Path(os.environ["PHONOTOPE_BIN"]).absolute()
    pinned = register_executable("phonotope", binary, paths=paths)
    result = PhonotopeRegionsAdapter().classify(prepared, pinned, work_directory=tmp_path,
                                               options={"device": "cpu", "threads": 1}, writer=writer)
    assert result.duration == prepared.duration and prepared.record in result.references
    assert result.options["bundle"]["samples"] == prepared.samples
    for mode in ("energy", "three-class", "singing", "music", "tail"):
        destination = tmp_path / ("synthetic-" + mode)
        bundle(destination, {"pcm_sha256": str(prepared.content.sha256), "samples": prepared.samples,
                            "sample_rate": 16000, "format": "s16le-mono", "clock": prepared.clock.to_dict()}, mode)
        checked = subprocess.run([str(binary), "verify", str(destination), "--json"], capture_output=True)
        assert checked.returncode == 0, checked.stdout.decode()
