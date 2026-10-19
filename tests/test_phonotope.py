import json
import os
import shutil
import subprocess
import sys
import time
from types import SimpleNamespace
from dataclasses import replace
from pathlib import Path

import pytest

from ai_transcribe.evidence import read_bytes
from ai_transcribe.domain import Classification, CoverageState, ErrorCode, Processing, ResultKind, Selection, SpeechMap
from ai_transcribe.evidence import verify_bundle
from ai_transcribe.convert import convert, verify_conversion
from ai_transcribe.local.executable import PinnedExecutable, register_executable
from ai_transcribe.region_pass import PhonotopeRegionsAdapter
from ai_transcribe.surface import provide
from test_media_stages import FakeTools
from test_provider_list import install_assets
from test_provider_surface import context, fake_worker, records
from test_region_pass import projections
from test_regions import audio
from phonotope_fixture import bundle, CPU_IDENTITY


def executable(tmp_path, paths, mode):
    binary = tmp_path / "phonotope-example"
    body = read_bytes(Path(__file__).with_name("phonotope_fixture.py")).decode("utf-8")
    binary.write_text(f"#!{sys.executable}\n" + body + f"\nmain({mode!r})\n")
    binary.chmod(0o755)
    return register_executable("phonotope", binary, paths=paths)


def native_executable(version_timeout):
    binary = Path(os.environ["PHONOTOPE_BIN"]).absolute()
    version = subprocess.run([str(binary), "--version"], check=True, capture_output=True,
                             timeout=version_timeout).stdout.decode().strip()

    def run(arguments, *, timeout):
        return subprocess.run([str(binary), *arguments], check=True, capture_output=True, timeout=timeout)

    return SimpleNamespace(identity={"version": version}, run=run)


def detection(directory):
    record = next(r for r in records(directory) if r.kind == "segmentation" and r.options.get("schema") == "phonotope-regions/1")
    return SpeechMap.from_dict(record.data["speech_map"])


def retain_evidence_document(writer, body):
    from ai_transcribe.domain import Artifact, Sha256

    manifest = writer.finish()
    digest = Sha256.of(body)
    artifact = Artifact(f"files/sha256-{digest}.json", digest, len(body), "phonotope-evidence")
    (writer.directory / artifact.path).write_bytes(body)
    (writer.directory / "manifest.json").write_bytes(replace(manifest, files=(*manifest.files, artifact)).to_bytes())


def test_sparse_native_spikes_do_not_select_whole_partition_cells(audio, tmp_path):
    from ai_transcribe.local.assets import LocalPaths
    from ai_transcribe.regions import RegionSegmenter
    from ai_transcribe.region_policy import RegionPolicy
    from ai_transcribe.segment import segment_audio
    from test_regions import MapSegmenter

    reference, writer = audio
    paths = LocalPaths(data=tmp_path / "local", cache=tmp_path / "cache", config=tmp_path / "config")
    pinned = executable(tmp_path, paths, "sparse-spikes")
    source = PhonotopeRegionsAdapter().classify(reference, pinned, work_directory=tmp_path,
                                               options={"device": "cpu", "threads": 1}, writer=writer)
    assert len(source.regions) == 1
    assert next(label.score for label in source.regions[0].labels if label.label == "speech") > .4
    frames = source.options["vocal_evidence"]
    assert frames["track"] == source.options["passes"][1]["track"]
    assert frames["trusted_spans"] == [{"start": 0, "end": reference.samples}]
    assert "runs" not in frames
    detected = segment_audio(reference, writer, segmenter=MapSegmenter(source))
    gate = RegionSegmenter(detected, RegionPolicy(mode="gate"), {}).segment(reference)
    observe = RegionSegmenter(detected, RegionPolicy(mode="observe"), {}).segment(reference)
    assert [(r.start, r.end) for r in gate.regions if r.selection is Selection.NOT_SELECTED] == [(1, 39), (41.01, 79)]
    assert gate.options["vocal_track"] == observe.options["vocal_track"]
    assert gate.options["would_skip"] == observe.options["would_skip"]
    assert all(r.selection is Selection.SELECTED for r in observe.regions)
    decision = next(d for d in gate.options["selection_decisions"].values() if d["vocal_score"] is not None)
    assert decision["frame_range"] == [100, 3900]
    assert decision["candidate_frame_range"] == [0, 4000]
    assert decision["vocal_score_statistics"]["mean"] == pytest.approx(.02)
    assert decision["vocal_score_statistics"]["samples"] == 38 * 16000


def test_native_frame_view_rejects_changed_track_bytes(audio, tmp_path):
    from ai_transcribe.phonotope import _map

    reference, _ = audio
    directory = tmp_path / "synthetic"
    bundle(directory, {"pcm_sha256": str(reference.content.sha256), "samples": reference.samples,
                       "sample_rate": 16000, "format": "s16le-mono", "clock": reference.clock.to_dict()}, "music")
    evidence = json.loads(read_bytes(directory / "evidence.json"))
    path = directory / "aed.track"
    body = bytearray(read_bytes(path))
    import struct
    struct.pack_into("<f", body, 24, .1)
    path.write_bytes(body)
    with pytest.raises(ValueError, match="native track digest differs"):
        _map({p.name: p for p in directory.iterdir()}, evidence, reference, ())


@pytest.mark.parametrize("mode", ["energy", "three-class", "singing", "tail", "partial", "smoothing"])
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
    assert all(label.detector.revision == "example" for r in speech_map.regions for label in r.labels)
    assert [p["id"] for p in speech_map.options["passes"]] == ["energy", "aed"]
    aed = speech_map.options["passes"][1]
    assert aed["options"]["values"]["requested_device"] == "cpu"
    assert speech_map.options["passes"][0]["options"]["values"]["rule"] == "consecutive-on-hysteresis-v1"
    assert all(c["hysteresis"]["rule"] == "consecutive-on-hysteresis-v1" for c in aed["options"]["values"]["classes"])
    if mode == "energy":
        assert aed["options"]["values"]["device"] is None
    assert {c["smoothing_frames"] for c in aed["options"]["values"]["classes"]} == ({5} if mode == "smoothing" else {1})
    if mode == "energy":
        assert aed["track"] is None and aed["outcome"]["status"] == "not-requested"
        assert {s["state"] for s in aed["states"]} == {"not-requested"}
    retained = speech_map.options["bundle"]
    assert set(retained["files"]) == {"energy.track", "evidence.json", "partition.json"} | ({"aed.track"} if mode != "energy" else set())
    for source, ref in retained["files"].items():
        artifact = next(a for a in json.loads(read_bytes(directory / "manifest.json"))["files"] if a["path"] == ref["path"])
        assert artifact["sha256"] in artifact["path"]
    passes = [r for r in records(directory) if r.kind == "evidence-pass" and r.data["kind"] == "classify-regions"]
    assert len(passes) == 1 and passes[0].data["status"]["processing"] == "succeeded"
    layers = next(r.data["layers"] for r in records(directory) if r.kind == "evidence-layers")
    assert layers["regions"]["state"] == "available"
    summary = next(r.data for r in records(directory) if r.kind == "transcription-summary")
    assert summary["regions"]["passes"][0]["kind"] == "classify-regions"
    assert summary["regions"]["passes"][0]["provider"] == "local:phonotope"
    selections = [r.data["speech_map"] for r in records(directory) if r.kind == "segmentation" and "region_policy" in r.options]
    assert all([(r["start"], r["end"], r["selection"]) for r in m["regions"]] == [(0, 30, "selected")] for m in selections)
    if mode in ("energy", "tail", "partial"):
        unknown = [r for r in speech_map.regions if r.classification is Classification.UNKNOWN]
        assert unknown and all(r.selection is Selection.SELECTED for r in unknown)
        assert any(r["state"] == "classification-unknown" for _, rows in projections(directory) for r in rows if r["kind"] == "coverage")
        if mode == "tail":
            assert unknown[-1].start == 29.98 and unknown[-1].end == 30
        if mode == "partial":
            assert unknown[-1].start == 15 and result.status.result_kind is ResultKind.PARTIAL
            assert speech_map.options["passes"][1]["outcome"] == {"status": "failed", "error_code": "detector-failed"}
    else:
        assert {label.label for r in speech_map.regions for label in r.labels} >= {"speech", "singing", "music", "example:speech"}
    assert verify_bundle(directory) == ()


@pytest.mark.parametrize("mode, expected", [("energy", [(0, 40)]), ("music", [(0, 1), (39, 40)]),
    ("aed-only", [(0, 1), (39, 40)]), ("smoothing", [(0, 1), (39, 40)]),
    ("conflict-music", [(0, 1), (39, 40)]), ("conflict", [(0, 6), (39, 40)]),
    ("presence", [(0, 6), (39, 40)]), ("three-class", [(0, 6), (39, 40)]), ("tail", [(0, 1), (38.98, 40)])])
def test_gate_retains_unknown_and_records_nonvocal_coverage(context, tmp_path, mode, expected):
    request, policy, store = context
    install_assets(policy, tmp_path, profile="cpu")
    executable(tmp_path, policy.paths, mode)
    chunks = []

    def worker(path, *args, **kwargs):
        chunks.extend(json.loads(read_bytes(path).decode("utf-8"))["chunks"])
        return fake_worker(path, *args, **kwargs)

    result = provide(replace(request, region_mode="gate", requires_regions=True), store=store, policy=policy,
                     runner=FakeTools(duration=40), worker=worker)
    assert result.status.processing is Processing.SUCCEEDED, result.problems
    assert [(c["core_start"], c["core_end"]) for c in chunks] == expected
    coverage = [r for _, rows in projections(Path(request.bundle_dir)) for r in rows if r["kind"] == "coverage"]
    skipped = [r for r in coverage if r["state"] == CoverageState.NOT_SELECTED.value]
    assert bool(skipped) == (mode != "energy")
    assert all(r["reason"] == "not-transcribed-non-vocal" and r["decision"]["vocal_score"] == 0 for r in skipped)
    if skipped:
        assert all(d["package"].startswith("example:aed") for r in skipped for d in r["decision"]["detectors"])
    if mode == "aed-only":
        speech_map = detection(Path(request.bundle_dir))
        assert speech_map.options["passes"][0]["outcome"]["status"] == "not-requested"
        assert "energy.track" not in speech_map.options["bundle"]["files"]
    assert verify_bundle(Path(request.bundle_dir)) == ()


@pytest.mark.parametrize("mode", ["cpu-identity", "cpu-identity-null"])
def test_optional_cpu_identity_is_retained_with_classification_evidence(context, tmp_path, mode):
    request, policy, store = context
    install_assets(policy, tmp_path, profile="cpu")
    executable(tmp_path, policy.paths, mode)
    result = provide(replace(request, region_mode="observe"), store=store, policy=policy,
                     runner=FakeTools(duration=30), worker=fake_worker)
    assert result.status.processing is Processing.SUCCEEDED
    directory = Path(request.bundle_dir)
    speech_map = detection(directory)
    expected = CPU_IDENTITY if mode == "cpu-identity" else None
    assert speech_map.options["passes"][1]["options"]["values"]["cpu_identity"] == expected
    retained = speech_map.options["bundle"]["files"]["evidence.json"]
    raw = json.loads(read_bytes(directory / retained["path"]).decode("utf-8"))
    assert raw["passes"][1]["options"]["values"]["cpu_identity"] == expected
    entry = next(r for r in records(directory) if r.kind == "evidence-pass" and r.data["kind"] == "classify-regions")
    assert {"path": f"records/{speech_map.id}.json"} in entry.data["references"]
    assert verify_bundle(directory) == ()


@pytest.mark.parametrize("mode,status,code,prefix", [
    ("aed-failed", "failed", "detector-failed", False),
    ("aed-invalid-scores", "failed", "invalid-scores", False),
    ("aed-unavailable", "unavailable", "provider-unavailable", False),
    ("partial", "failed", "detector-failed", True),
    ("partial-invalid-scores", "failed", "invalid-scores", True),
])
@pytest.mark.parametrize("required", [False, True])
def test_published_aed_failures_retain_outcomes_and_never_gate(context, tmp_path, mode, status, code, prefix, required):
    request, policy, store = context
    install_assets(policy, tmp_path, profile="cpu")
    executable(tmp_path, policy.paths, mode)
    chunks = []

    def worker(path, *args, **kwargs):
        chunks.extend(json.loads(read_bytes(path).decode("utf-8"))["chunks"])
        return fake_worker(path, *args, **kwargs)

    result = provide(replace(request, region_mode="gate", requires_regions=required), store=store, policy=policy,
                     runner=FakeTools(duration=100), worker=worker)
    assert result.status.processing is Processing.SUCCEEDED, result.problems
    assert result.status.result_kind is ResultKind.PARTIAL
    assert sum(c["core_end"] - c["core_start"] for c in chunks) == 100
    directory = Path(request.bundle_dir)
    speech_map = detection(directory)
    aed = speech_map.options["passes"][1]
    assert aed["outcome"] == {"status": status, "error_code": code}
    assert (aed["track"] is not None) is prefix
    assert all(r.classification is Classification.UNKNOWN for r in speech_map.regions)
    assert ("aed.track" in speech_map.options["bundle"]["files"]) is prefix
    entry = next(r for r in records(directory) if r.kind == "evidence-pass" and r.data["kind"] == "classify-regions")
    assert entry.data["status"]["processing"] == "succeeded" and entry.data["status"]["result_kind"] == "partial"
    assert not any(r.get("state") == "not-selected" for _, rows in projections(directory) for r in rows)
    assert verify_bundle(directory) == ()


@pytest.mark.parametrize("real", [False, pytest.param(True, marks=pytest.mark.skipif(
    not os.environ.get("PHONOTOPE_BIN"), reason="PHONOTOPE_BIN opts into native CUDA-unavailable evidence"))])
def test_cuda_request_returns_unavailable_aed_and_selects_all(audio, tmp_path, command_timeout, real):
    from ai_transcribe.local.assets import LocalPaths
    from ai_transcribe.region_pass import ReturnedRegionMap
    from ai_transcribe.region_policy import RegionPolicy
    from ai_transcribe.regions import RegionSegmenter
    from ai_transcribe.segment import segment_audio

    reference, writer = audio
    paths = LocalPaths(data=tmp_path / "data", cache=tmp_path / "cache", config=tmp_path / "config")
    pinned = (native_executable(command_timeout) if real else
              executable(tmp_path, paths, "cuda-unavailable"))
    speech_map = PhonotopeRegionsAdapter().classify(reference, pinned, work_directory=tmp_path,
        options={"device": "cuda", "threads": 1}, writer=writer)
    aed = speech_map.options["passes"][1]
    assert aed["outcome"] == {"status": "unavailable", "error_code": "provider-unavailable"}
    assert aed["track"] is None
    assert aed["options"]["values"]["requested_device"] == "cuda"
    assert aed["options"]["values"]["provider"] == "CUDAExecutionProvider"
    assert aed["options"]["values"]["device"] is None
    assert "cpu_identity" not in aed["options"]["values"]
    assert all(r.classification is Classification.UNKNOWN for r in speech_map.regions)
    detected = segment_audio(reference, writer, segmenter=ReturnedRegionMap(speech_map))
    selected = RegionSegmenter(detected, RegionPolicy(mode="gate"), {}).segment(reference)
    assert all(r.selection is Selection.SELECTED for r in selected.regions)
    writer.finish()
    assert verify_bundle(writer.directory) == ()


@pytest.mark.parametrize("mode", ["digest", "clock", "signed-zero", "count", "producer-name", "producer-version", "unknown-field", "duplicate-field", "verify-failure",
                                  "missing-device", "device-mismatch", "missing-smoothing", "zero-smoothing", "conflict-duplicate",
                                  "conflict-missing-label", "conflict-kind", "conflict-extra", "success-no-track", "unknown-failure-code",
                                  "cpu-identity-extra", "cpu-identity-empty", "cpu-identity-duplicate", "cpu-identity-unsorted",
                                  "cpu-identity-empty-features", "cpu-identity-type", "cpu-identity-missing",
                                  "missing-energy-rule", "unknown-energy-rule", "missing-class-rule", "unknown-class-rule",
                                  "missing-segment-rule", "unknown-segment-rule", "missing-resolved-device",
                                  "null-success-device", "empty-device", "null-device-cpu-identity", "gpu-device-cpu-identity"])
def test_invalid_identity_or_contract_refuses_dispatch(context, tmp_path, mode):
    request, policy, store = context
    install_assets(policy, tmp_path, profile="cpu")
    executable(tmp_path, policy.paths, mode)

    def forbidden(*args, **kwargs):
        pytest.fail("ASR after invalid region evidence")

    result = provide(replace(request, region_mode="observe"), store=store, policy=policy,
                     runner=FakeTools(duration=30), worker=forbidden)
    assert result.status.processing is Processing.FAILED
    problem = next(p for p in result.problems if p.code is ErrorCode.INVALID_REQUEST)
    if mode.startswith("producer-"):
        assert "producer name or version differs from pinned executable" in problem.recovery[0].arguments["integrity_reason"]
    assert verify_bundle(Path(request.bundle_dir)) == ()


@pytest.mark.parametrize("mode", ["schema", "schema-manifest", "schema-partition", "schema-cli", "schema-cli-error"])
@pytest.mark.parametrize("region_mode", [None, "observe", "gate"])
@pytest.mark.parametrize("required", [False, True])
def test_unsupported_contract_is_unavailable_with_recovery(context, tmp_path, mode, region_mode, required):
    request, policy, store = context
    install_assets(policy, tmp_path, profile="cpu")
    executable(tmp_path, policy.paths, mode)
    chunks = []

    def worker(path, *args, **kwargs):
        assert not required, "ASR with incompatible required region provider"
        chunks.extend(json.loads(read_bytes(path).decode("utf-8"))["chunks"])
        return fake_worker(path, *args, **kwargs)

    result = provide(replace(request, region_mode=region_mode, requires_regions=required, fallback=False),
                     store=store, policy=policy, runner=FakeTools(duration=100), worker=worker)
    assert result.status.processing is (Processing.UNAVAILABLE if required else Processing.SUCCEEDED)
    problem = next(p for p in result.problems if p.code is ErrorCode.REGIONS_UNAVAILABLE)
    assert "Unsupported phonotope contract" in problem.message and "/2; expected" in problem.message
    assert [r.operation for r in problem.recovery] == ["local register", "submit"]
    assert "compatible phonotope executable" in problem.recovery[0].arguments["recovery"]
    assert [(c["core_start"], c["core_end"]) for c in chunks] == ([] if required else [(0, 60), (60, 100)])
    layer = next(r.data["layers"]["regions"] for r in records(Path(request.bundle_dir)) if r.kind == "evidence-layers")
    assert layer["state"] == "unavailable"
    assert verify_bundle(Path(request.bundle_dir)) == ()


@pytest.mark.parametrize("mode", ["crash", "malformed-error", "signal", "verify-crash", "failure",
                                  "verify-execution-failure", "exit-mismatch", "invalid-scores-error"])
@pytest.mark.parametrize("region_mode", ["observe", "gate"])
@pytest.mark.parametrize("required", [False, True])
def test_execution_failure_falls_back_or_refuses_required_regions(context, tmp_path, mode, region_mode, required):
    request, policy, store = context
    install_assets(policy, tmp_path, profile="cpu")
    executable(tmp_path, policy.paths, mode)
    chunks = []

    def worker(path, *args, **kwargs):
        assert not required, "ASR without required regions"
        chunks.extend(json.loads(read_bytes(path).decode("utf-8"))["chunks"])
        return fake_worker(path, *args, **kwargs)

    result = provide(replace(request, region_mode=region_mode, requires_regions=required, fallback=False),
                     store=store, policy=policy, runner=FakeTools(duration=100), worker=worker)
    assert result.status.processing is (Processing.UNAVAILABLE if required else Processing.SUCCEEDED)
    problem = next(p for p in result.problems if p.code is ErrorCode.REGIONS_FAILED)
    assert "phonotope" in problem.message and "invalid-request" not in {p.code.value for p in result.problems}
    assert problem.recovery[0].operation == "submit"
    assert problem.recovery[0].arguments["request_changes"] == {"requires_regions": False, "region_mode": "off"}
    assert [(c["core_start"], c["core_end"]) for c in chunks] == ([] if required else [(0, 60), (60, 100)])
    if not required:
        assert result.status.result_kind is ResultKind.PARTIAL
        fallback = next(r for r in records(Path(request.bundle_dir)) if r.kind == "segmentation" and
                        r.data["speech_map"]["producer"]["package"] == "ai-transcribe.region-fallback")
        assert fallback.options["detector_failure"]["message"] == problem.message
        assert all(r["classification"] == "unknown" for r in fallback.data["speech_map"]["regions"])
    assert verify_bundle(Path(request.bundle_dir)) == ()


@pytest.mark.parametrize("operation", ["detect", "verify"])
@pytest.mark.parametrize("required", [False, True])
def test_timeout_kills_process_and_preserves_typed_cause(context, tmp_path, monkeypatch, command_timeout, operation,
                                                        required):
    request, policy, store = context
    install_assets(policy, tmp_path, profile="cpu")
    pinned = executable(tmp_path, policy.paths, "hang" if operation == "detect" else "verify-hang")
    hung = [pinned.identity["path"], operation]
    started = Path(pinned.identity["path"]).with_suffix(".pid")
    run = PinnedExecutable.run
    communicate = subprocess.Popen.communicate
    timeouts = []

    def limited(self, arguments, *, timeout):
        timeouts.append(timeout)
        return run(self, arguments, timeout=.25 if arguments[0] == operation else timeout)

    def after_startup(self, *args, **kwargs):
        # The short timeout must measure the hang, not how long a loaded machine takes to start the stub.
        if self.args[:2] == hung:
            deadline = time.monotonic() + command_timeout
            while not started.exists() and self.poll() is None and time.monotonic() < deadline:
                time.sleep(.01)
        return communicate(self, *args, **kwargs)

    monkeypatch.setattr(PinnedExecutable, "run", limited)
    monkeypatch.setattr(subprocess.Popen, "communicate", after_startup)
    calls = []

    def worker(*args, **kwargs):
        assert not required, "ASR after required region timeout"
        calls.append(True)
        return fake_worker(*args, **kwargs)

    result = provide(replace(request, region_mode="gate", requires_regions=required, fallback=False),
                     store=store, policy=policy, runner=FakeTools(duration=100), worker=worker)
    assert result.status.processing is (Processing.UNAVAILABLE if required else Processing.SUCCEEDED)
    assert bool(calls) is not required
    assert timeouts == [120 + 120 * 100 / 3600] * (1 if operation == "detect" else 2)
    problem = next(p for p in result.problems if p.code is ErrorCode.REGIONS_FAILED)
    assert f"phonotope {operation} timed out" in problem.message
    pid = int(read_bytes(started).decode("utf-8"))
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)
    assert verify_bundle(Path(request.bundle_dir)) == ()


def test_unavailable_execution_provider_refuses_required_regions(context, tmp_path):
    request, policy, store = context
    install_assets(policy, tmp_path, profile="cpu")
    executable(tmp_path, policy.paths, "provider-unavailable")

    def forbidden(*args, **kwargs):
        pytest.fail("ASR without required region execution provider")

    result = provide(replace(request, region_mode="gate", requires_regions=True, fallback=False),
                     store=store, policy=policy, runner=FakeTools(duration=30), worker=forbidden)
    assert result.status.processing is Processing.UNAVAILABLE
    assert any(p.code is ErrorCode.REGIONS_UNAVAILABLE for p in result.problems)
    assert verify_bundle(Path(request.bundle_dir)) == ()


@pytest.mark.parametrize("mode, kind, vocal", [("conflict", "silence-vs-learned", "speech"),
                                            ("conflict-singing", "silence-vs-learned", "singing"),
                                            ("presence", "presence", "speech")])
def test_conflicts_retain_typed_observations_and_review_text_and_empty_coverage(context, tmp_path, mode, kind, vocal):
    request, policy, store = context
    install_assets(policy, tmp_path, profile="cpu")
    executable(tmp_path, policy.paths, mode)
    tools = FakeTools(duration=30)
    tools.decode_offset = -3.25
    result = provide(replace(request, region_mode="observe"), store=store, policy=policy, runner=tools, worker=fake_worker)
    assert result.status.processing is Processing.SUCCEEDED, result.problems
    directory = Path(request.bundle_dir)
    speech_map = detection(directory)
    conflict = next(c for c in speech_map.options["disagreements"] if c["label"] == vocal)
    assert conflict["kind"] == kind and conflict["span"] == {"start": 0, "end": 80000}
    assert len({(o["pass_id"], o["label"]) for o in conflict["observations"]}) == len(conflict["observations"])
    if kind == "silence-vs-learned":
        assert {(o["pass_id"], o["label"]) for o in conflict["observations"]} == {
            ("energy", vocal), ("energy", "silence"), ("aed", vocal), ("aed", "silence")}
        assert {label.label for label in speech_map.regions[0].labels} >= {"silence", vocal}
    assert speech_map.options["region_observations"][str(speech_map.regions[0].id)]["disagreements"]
    rows = projections(directory)[0][1]
    text_reviews = [r for r in rows if r["kind"] == "review-flag" and r["utterance_id"] and r["reason"].startswith("region-conflict:")]
    assert any(f"{kind} for {vocal}" in r["reason"] for r in text_reviews)
    empty_reviews = [r for r in rows if r["kind"] == "review-flag" and r.get("coverage_id") and r["reason"].startswith("region-conflict:")]
    assert empty_reviews and all(r["utterance_id"] is None for r in empty_reviews)
    coverage = {r["id"]: r for r in rows if r["kind"] == "coverage"}
    assert all(coverage[r["coverage_id"]]["state"] == "transcribed-empty" for r in empty_reviews)
    output = tmp_path / "conflicts.md"
    convert(directory, format="md", output=output)
    assert "review: region conflict" in read_bytes(output).decode("utf-8")
    assert verify_conversion(directory, output) == () and verify_bundle(directory) == ()


def test_reference_clock_with_negative_origin_survives_detection(context, tmp_path):
    request, policy, store = context
    install_assets(policy, tmp_path, profile="cpu")
    executable(tmp_path, policy.paths, "energy")
    tools = FakeTools(duration=30)
    tools.decode_offset = -3.25
    result = provide(replace(request, region_mode="observe"), store=store, policy=policy,
                     runner=tools, worker=fake_worker)
    assert result.status.processing is Processing.SUCCEEDED
    directory = Path(request.bundle_dir)
    region_bundle = detection(directory).options["bundle"]
    evidence = json.loads(read_bytes(directory / region_bundle["files"]["evidence.json"]["path"]))
    assert evidence["input"]["clock"] == {"offset": -3.25, "rate": 1 / 16000}
    assert verify_bundle(directory) == ()


@pytest.mark.parametrize("mode", ["music", "singing"])
def test_region_projections_lyrics_and_empty_vocal_reviews(context, tmp_path, mode):
    request, policy, store = context
    install_assets(policy, tmp_path, profile="cpu")
    executable(tmp_path, policy.paths, mode)
    result = provide(replace(request, region_mode="observe"), store=store, policy=policy,
                     runner=FakeTools(duration=30), worker=fake_worker)
    assert result.status.processing is Processing.SUCCEEDED
    directory = Path(request.bundle_dir)
    rows = projections(directory)[0][1]
    utterances = [r for r in rows if r["kind"] == "utterance"]
    from ai_transcribe.convert import read_projection
    _, recovered = read_projection(directory)
    assert any(l.label == "singing" for u in recovered if u.kind == "utterance" for l in u.labels) == (mode == "singing")
    assert any(r["kind"] == "review-flag" and r["reason"].startswith("text-in-non-vocal-region") for r in rows) == (mode == "music")
    for format in ("md", "srt", "vtt"):
        output = tmp_path / ("transcript." + format)
        descriptor = convert(directory, format=format, output=output)
        assert descriptor.converter.version == "9"
        assert ("lyrics" in read_bytes(output).decode("utf-8")) == (mode == "singing")
        assert verify_conversion(directory, output) == ()
    assert verify_bundle(directory) == ()


def test_observe_empty_vocal_review_and_conversion_have_coverage_subject(context, tmp_path):
    request, policy, store = context
    install_assets(policy, tmp_path, profile="cpu")
    executable(tmp_path, policy.paths, "singing")

    def empty_worker(path, output_path, **kwargs):
        return fake_worker(path, output_path, text=None, **kwargs)

    result = provide(replace(request, region_mode="observe"), store=store, policy=policy,
                     runner=FakeTools(duration=30), worker=empty_worker)
    assert result.status.processing is Processing.SUCCEEDED
    directory = Path(request.bundle_dir)
    rows = projections(directory)[0][1]
    assert not any(r["kind"] == "utterance" for r in rows)
    review = next(r for r in rows if r["kind"] == "review-flag")
    assert review["utterance_id"] is None and review["coverage_id"]
    assert review["reason"].startswith("empty-output-in-vocal-region")
    output = tmp_path / "empty.md"
    convert(directory, format="md", output=output)
    assert "review: empty output in vocal region" in read_bytes(output).decode("utf-8")
    assert verify_conversion(directory, output) == () and verify_bundle(directory) == ()


@pytest.mark.skipif(not os.environ.get("PHONOTOPE_BIN"), reason="PHONOTOPE_BIN opts into real CPU detection")
def test_real_phonotope_and_synthetic_contract_bundles(audio, tmp_path, command_timeout):
    from ai_transcribe.local.assets import LocalPaths

    prepared, writer = audio
    paths = LocalPaths(data=tmp_path / "local", cache=tmp_path / "cache", config=tmp_path / "config", hub=tmp_path / "hub")
    binary = Path(os.environ["PHONOTOPE_BIN"]).absolute()
    pinned = native_executable(command_timeout)
    result = PhonotopeRegionsAdapter().classify(prepared, pinned, work_directory=tmp_path,
                                               options={"device": "cpu", "threads": 1}, writer=writer)
    assert result.duration == prepared.duration and prepared.record in result.references
    assert result.options["bundle"]["samples"] == prepared.samples
    energy, aed = result.options["passes"]
    assert energy["id"] == "energy" and aed["id"] == "aed"
    assert energy["outcome"]["status"] == aed["outcome"]["status"] == "succeeded"
    assert aed["options"]["values"]["requested_device"] == aed["options"]["values"]["device"] == "cpu"
    cpu = aed["options"]["values"]["cpu_identity"]
    assert set(cpu) == {"architecture", "models", "feature_sets"} and cpu["architecture"]
    assert all(c["smoothing_frames"] > 0 for c in aed["options"]["values"]["classes"])
    assert {c["label"] for c in aed["track"]["columns"]} == {"speech", "singing", "music"}
    assert {"energy.track", "aed.track"} <= result.options["bundle"]["files"].keys()
    assert {"firered:speech", "firered:singing", "firered:music", "speech", "singing", "music"} <= {
        label.label for r in result.regions for label in r.labels}
    replay = tmp_path / "retained-replay"
    replay.mkdir()
    for name, ref in {**result.options["bundle"]["files"], "manifest.json": result.options["bundle"]["manifest"]}.items():
        shutil.copyfile(writer.directory / ref["path"], replay / name)
    checked = subprocess.run([str(binary), "verify", str(replay), "--json"], capture_output=True, timeout=command_timeout)
    assert checked.returncode == 0, checked.stdout.decode()
    for mode in ("energy", "aed-only", "three-class", "singing", "music", "tail", "partial", "smoothing",
                 "conflict", "conflict-singing", "conflict-music", "presence", "sparse-spikes"):
        destination = tmp_path / ("synthetic-" + mode)
        bundle(destination, {"pcm_sha256": str(prepared.content.sha256), "samples": prepared.samples,
                            "sample_rate": 16000, "format": "s16le-mono", "clock": prepared.clock.to_dict()}, mode)
        checked = subprocess.run([str(binary), "verify", str(destination), "--json"], capture_output=True,
                                 timeout=command_timeout)
        assert checked.returncode == 0, checked.stdout.decode()


@pytest.mark.parametrize("mode", ["missing-energy-rule", "missing-class-rule", "missing-segment-rule", "missing-resolved-device"])
def test_retained_prerelease_document_is_refused_as_contract_mismatch(audio, tmp_path, mode):
    reference, writer = audio
    directory = tmp_path / "historical"
    bundle(directory, {"pcm_sha256": str(reference.content.sha256), "samples": reference.samples,
                       "sample_rate": 16000, "format": "s16le-mono", "clock": reference.clock.to_dict()}, mode)
    body = read_bytes(directory / "evidence.json")
    retain_evidence_document(writer, body)
    problems = verify_bundle(writer.directory)
    assert len(problems) == 1
    assert "phonotope-regions/1 contract mismatch" in problems[0].message
    assert "digest" not in problems[0].message


@pytest.mark.skipif(not os.environ.get("PHONOTOPE_BIN"), reason="PHONOTOPE_BIN opts into native energy-only evidence")
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_real_unrequested_aed_resolved_device(audio, tmp_path, command_timeout, device):
    from ai_transcribe.phonotope import _bundle, _invoke

    reference, _ = audio
    pinned = native_executable(command_timeout)
    directory = tmp_path / "energy-only"
    detected = _invoke(pinned, ["detect", "--pcm", str(reference.path), "--clock",
        json.dumps(reference.clock.to_dict()), "--sha256", str(reference.content.sha256),
        "--samples", str(reference.samples), "--out", str(directory), "--passes", "energy",
        "--device", device, "--json"], "detect", reference.duration)
    verified = _invoke(pinned, ["verify", str(directory), "--json"], "verify", reference.duration)
    assert verified == detected
    evidence, _, _ = _bundle(directory, verified, reference)
    aed = evidence["passes"][1]
    assert aed["outcome"]["status"] == "not-requested"
    values = aed["options"]["values"]
    assert values["requested_device"] == device
    if device == "cpu":
        assert values["device"] == "cpu"
        assert values["cpu_identity"]["architecture"]
    else:
        assert values["device"] is None
        assert "cpu_identity" not in values


@pytest.mark.parametrize("mode,code", [
    ("published-unsynced", None),
    ("published-unsynced-verify-failure", ErrorCode.INVALID_REQUEST),
    ("published-unsynced-summary-mismatch", ErrorCode.INVALID_REQUEST),
    ("published-unsynced-exit-mismatch", ErrorCode.REGIONS_FAILED),
    ("published-unsynced-extra", ErrorCode.REGIONS_FAILED),
    ("published-unsynced-error-code", ErrorCode.REGIONS_FAILED),
])
def test_published_unsynced_requires_verification_without_redetection(context, tmp_path, monkeypatch, mode, code):
    request, policy, store = context
    install_assets(policy, tmp_path, profile="cpu")
    executable(tmp_path, policy.paths, mode)
    operations = []
    run = PinnedExecutable.run

    def observed(self, arguments, *, timeout):
        operations.append(arguments[0])
        return run(self, arguments, timeout=timeout)

    monkeypatch.setattr(PinnedExecutable, "run", observed)

    def worker(*args, **kwargs):
        assert code is not ErrorCode.INVALID_REQUEST, "ASR after invalid published evidence"
        return fake_worker(*args, **kwargs)

    result = provide(replace(request, region_mode="observe"), store=store, policy=policy,
                     runner=FakeTools(duration=30), worker=worker)
    assert operations == (["detect"] if code is ErrorCode.REGIONS_FAILED else ["detect", "verify"])
    assert result.status.processing is (Processing.FAILED if code is ErrorCode.INVALID_REQUEST else Processing.SUCCEEDED)
    if code:
        assert any(p.code is code for p in result.problems)
    else:
        assert not result.problems
        facts = detection(Path(request.bundle_dir)).options["phonotope_execution"]
        assert facts == {"detect": {"status": "published-unsynced", "exit_code": 8,
                                   "error": {"code": "published-unsynced", "exit_code": 8, "message": "Example sync failure"}},
                         "verify": {"status": "ok", "exit_code": 0}}
        assert result.status.result_kind is ResultKind.NONEMPTY
    assert verify_bundle(Path(request.bundle_dir)) == ()


@pytest.mark.parametrize("mode,required", [("observe", False), ("gate", False), ("gate", True)])
def test_metadata_limit_makes_regions_unavailable_without_retry(context, tmp_path, monkeypatch, mode, required):
    request, policy, store = context
    install_assets(policy, tmp_path, profile="cpu")
    executable(tmp_path, policy.paths, "metadata-limit")
    operations = []
    run = PinnedExecutable.run

    def observed(self, arguments, *, timeout):
        operations.append(arguments[0])
        return run(self, arguments, timeout=timeout)

    monkeypatch.setattr(PinnedExecutable, "run", observed)
    chunks = []

    def worker(path, *args, **kwargs):
        assert not required, "ASR with required unavailable regions"
        chunks.extend(json.loads(read_bytes(path).decode("utf-8"))["chunks"])
        return fake_worker(path, *args, **kwargs)

    result = provide(replace(request, region_mode=mode, requires_regions=required, fallback=False),
                     store=store, policy=policy, runner=FakeTools(duration=100), worker=worker)
    assert operations == ["detect"]
    assert result.status.processing is (Processing.UNAVAILABLE if required else Processing.SUCCEEDED)
    problem = next(p for p in result.problems if p.code is ErrorCode.REGIONS_UNAVAILABLE)
    assert "metadata-limit" in problem.message
    assert "per-input limit" in problem.message
    assert not any(p.code in (ErrorCode.INVALID_REQUEST, ErrorCode.REGIONS_FAILED) for p in result.problems)
    assert [(c["core_start"], c["core_end"]) for c in chunks] == ([] if required else [(0, 60), (60, 100)])
    assert verify_bundle(Path(request.bundle_dir)) == ()


@pytest.mark.parametrize("mode", ["asset-integrity", "verify-asset-integrity"])
@pytest.mark.parametrize("required", [False, True])
def test_corrupt_embedded_assets_require_intact_registration_without_retry(context, tmp_path, monkeypatch, mode, required):
    request, policy, store = context
    install_assets(policy, tmp_path, profile="cpu")
    executable(tmp_path, policy.paths, mode)
    operations = []
    run = PinnedExecutable.run

    def observed(self, arguments, *, timeout):
        operations.append(arguments[0])
        return run(self, arguments, timeout=timeout)

    monkeypatch.setattr(PinnedExecutable, "run", observed)
    chunks = []

    def worker(path, *args, **kwargs):
        assert not required, "ASR after required provider asset failure"
        chunks.extend(json.loads(read_bytes(path).decode("utf-8"))["chunks"])
        return fake_worker(path, *args, **kwargs)

    result = provide(replace(request, region_mode="gate", requires_regions=required, fallback=False),
                     store=store, policy=policy, runner=FakeTools(duration=100), worker=worker)
    assert operations == (["detect"] if mode == "asset-integrity" else ["detect", "verify"])
    assert result.status.processing is (Processing.UNAVAILABLE if required else Processing.SUCCEEDED)
    problem = next(p for p in result.problems if p.code is ErrorCode.REGIONS_UNAVAILABLE)
    assert "asset-integrity" in problem.message
    assert "Register an intact phonotope executable" in problem.recovery[0].arguments["recovery"]
    assert [r.operation for r in problem.recovery] == ["local register", "submit"]
    assert not any(p.code in (ErrorCode.INVALID_REQUEST, ErrorCode.REGIONS_FAILED) for p in result.problems)
    assert [(c["core_start"], c["core_end"]) for c in chunks] == ([] if required else [(0, 60), (60, 100)])
    assert verify_bundle(Path(request.bundle_dir)) == ()


def test_intact_historical_bundle_is_readable_without_reingestion(context, tmp_path):
    from ai_transcribe.domain import ReferenceIntegrity
    from ai_transcribe.everyday import _records
    from ai_transcribe.enrich import enrich
    from ai_transcribe.surface import job_result
    from historical_phonotope_fixture import HistoricalAdapter

    request, policy, store = context
    install_assets(policy, tmp_path, profile="cpu")
    executable(tmp_path, policy.paths, "music")
    result = provide(replace(request, region_mode="observe"), store=store, policy=policy, runner=FakeTools(duration=100),
                     worker=fake_worker, region_adapter=HistoricalAdapter())
    directory = Path(request.bundle_dir)
    assert result.status.processing is Processing.SUCCEEDED, result.problems
    contracts = {}
    assert verify_bundle(directory, phonotope_contracts=contracts) == ()
    evidence_paths = {a["path"] for a in json.loads(read_bytes(directory / "manifest.json"))["files"]
                      if a["role"] == "phonotope-evidence"}
    assert contracts == {path: "historical" for path in evidence_paths}
    inspected = job_result(result.job_id, store=store)
    assert inspected.status.reference_integrity is not ReferenceIntegrity.CORRUPT
    assert inspected.data["phonotope_contracts"] == contracts
    convert(directory, format="md", output=tmp_path / "converted")
    assert _records(directory)[1]
    submitted = enrich(directory, align=True, language="pt", wait=False, store=store, policy=policy)
    assert not any(p.code is ErrorCode.BUNDLE_INVALID for p in submitted.problems)
    detected = detection(directory)
    from ai_transcribe.regions import RegionSegmenter
    from ai_transcribe.region_policy import RegionPolicy
    from ai_transcribe.segment import SegmentedAudio
    from ai_transcribe.domain import Reference, Sha256
    from types import SimpleNamespace
    reference = SimpleNamespace(samples=1600000, sample_rate=16000, duration=100,
                                record=detected.references[0])
    source = SegmentedAudio(detected, Reference(f"records/{detected.id}.json"), Sha256.parse(
        next(r for r in records(directory) if r.id == detected.id).data["reference_pcm"]["sha256"]), directory)
    gate = RegionSegmenter(source, RegionPolicy(mode="gate"), {}).segment(reference)
    assert any(r.selection is Selection.NOT_SELECTED for r in gate.regions)
    evidence_path = next(path for path, state in contracts.items() if state == "historical")
    (directory / evidence_path).write_bytes(read_bytes(directory / evidence_path) + b" ")
    assert verify_bundle(directory)
    assert job_result(result.job_id, store=store).status.reference_integrity is ReferenceIntegrity.CORRUPT


@pytest.mark.parametrize("damage", ["identity", "binding", "clock", "reference"])
def test_historical_bundle_verifies_identity_and_member_binding(audio, tmp_path, damage):
    from ai_transcribe.domain import Sha256
    from ai_transcribe.segment import segment_audio
    from test_regions import MapSegmenter
    from historical_phonotope_fixture import HistoricalAdapter

    reference, writer = audio
    speech_map = HistoricalAdapter().classify(reference, None, work_directory=tmp_path, options={}, writer=writer)
    segmented = segment_audio(reference, writer, segmenter=MapSegmenter(speech_map))
    writer.finish()
    path = writer.directory / segmented.record.path
    record = json.loads(read_bytes(path))
    if damage == "identity":
        record["data"]["samples"] += 1
    elif damage == "reference":
        record["references"] = []
    elif damage == "binding":
        record["options"]["bundle"]["files"]["evidence.json"] = record["options"]["bundle"]["files"]["partition.json"]
    else:
        prepared = writer.directory / reference.record.path
        data = json.loads(read_bytes(prepared))
        data["data"]["clock"]["offset"] += 1
        path, record = prepared, data
    body = json.dumps(record).encode()
    path.write_bytes(body)
    manifest_path = writer.directory / "manifest.json"
    manifest = json.loads(read_bytes(manifest_path))
    artifact = next(a for a in manifest["records"] if a["path"] == str(path.relative_to(writer.directory)))
    artifact.update(sha256=str(Sha256.of(body)), bytes=len(body))
    manifest_path.write_text(json.dumps(manifest))
    assert verify_bundle(writer.directory)


def test_generic_segmentation_bundle_options_do_not_claim_phonotope_identity(audio):
    from ai_transcribe.segment import FixedSegmenter, segment_audio
    from test_regions import MapSegmenter

    reference, writer = audio
    source = replace(FixedSegmenter().segment(reference), options={"bundle": {"opaque": "example"}})
    segment_audio(reference, writer, segmenter=MapSegmenter(source))
    writer.finish()
    assert verify_bundle(writer.directory) == ()


@pytest.mark.parametrize("status", ["succeeded", "failed", "unavailable", "not-requested"])
@pytest.mark.parametrize("device", ["cpu", "cuda", "auto", "CPU", "", None])
@pytest.mark.parametrize("identity", ["absent", "null", "present"])
def test_device_consistency_is_checked_by_the_document_reader(audio, tmp_path, status, device, identity):
    from ai_transcribe.phonotope import EVIDENCE, _json

    reference, _ = audio
    directory = tmp_path / "devices"
    bundle(directory, {"pcm_sha256": str(reference.content.sha256), "samples": reference.samples,
                       "sample_rate": 16000, "format": "s16le-mono", "clock": reference.clock.to_dict()}, "music")
    evidence = json.loads(read_bytes(directory / "evidence.json"))
    learned = evidence["passes"][1]
    learned["outcome"]["status"] = status
    learned["options"]["values"]["device"] = device
    if identity != "absent":
        learned["options"]["values"]["cpu_identity"] = CPU_IDENTITY if identity == "present" else None
    body = json.dumps(evidence).encode()
    valid = (device != "" and (device is not None or status != "succeeded")
             and (identity != "present" or device == "cpu"))
    if valid:
        assert _json(body, EVIDENCE) == evidence
    else:
        with pytest.raises(ValueError, match="resolved device or CPU identity"):
            _json(body, EVIDENCE)


@pytest.mark.parametrize("mode", ["unavailable-nonnull-device", "unrequested-nonnull-device", "null-device-null-cpu-identity"])
def test_resolved_devices_and_null_cpu_identity_survive_ingestion(context, tmp_path, mode):
    request, policy, store = context
    install_assets(policy, tmp_path, profile="cpu")
    executable(tmp_path, policy.paths, mode)
    result = provide(replace(request, region_mode="observe"), store=store, policy=policy,
                     runner=FakeTools(duration=30), worker=fake_worker)
    assert result.status.processing is Processing.SUCCEEDED, result.problems
    directory = Path(request.bundle_dir)
    contracts = {}
    assert verify_bundle(directory, phonotope_contracts=contracts) == ()
    evidence_path = detection(directory).options["bundle"]["files"]["evidence.json"]["path"]
    assert contracts == {evidence_path: "settled"}


@pytest.mark.parametrize("field", ["disagreement-kind", "requested-device", "smoothing-frames", "nullable-device"])
def test_earlier_prerelease_shapes_are_incompatible(audio, tmp_path, field):
    from ai_transcribe.phonotope import EVIDENCE, retained_document
    from historical_phonotope_fixture import historical_bundle

    reference, writer = audio
    directory = tmp_path / "prerelease"
    historical_bundle(directory, {"pcm_sha256": str(reference.content.sha256), "samples": reference.samples,
        "sample_rate": 16000, "format": "s16le-mono", "clock": reference.clock.to_dict()}, mode="conflict")
    evidence = json.loads(read_bytes(directory / "evidence.json"))
    values = evidence["passes"][1]["options"]["values"]
    if field == "disagreement-kind":
        assert evidence["disagreements"]
        for disagreement in evidence["disagreements"]:
            del disagreement["kind"]
    elif field == "requested-device":
        del values["requested_device"]
    elif field == "smoothing-frames":
        for cls in values["classes"]:
            del cls["smoothing_frames"]
    else:
        values["device"] = None
    body = json.dumps(evidence).encode()
    with pytest.raises(ValueError, match="phonotope-regions/1 contract mismatch"):
        retained_document(body, EVIDENCE)
    retain_evidence_document(writer, body)
    problems = verify_bundle(writer.directory)
    assert len(problems) == 1
    assert "phonotope-regions/1 contract mismatch" in problems[0].message
    assert "digest" not in problems[0].message


@pytest.mark.parametrize("mode", ["gpu-device-cpu-identity", "null-success-device", "empty-device"])
def test_retained_device_mismatch_reports_the_settled_error(audio, tmp_path, mode):
    from ai_transcribe.phonotope import EVIDENCE, _json, retained_document

    reference, writer = audio
    directory = tmp_path / "invalid-device"
    bundle(directory, {"pcm_sha256": str(reference.content.sha256), "samples": reference.samples,
        "sample_rate": 16000, "format": "s16le-mono", "clock": reference.clock.to_dict()}, mode)
    body = read_bytes(directory / "evidence.json")
    with pytest.raises(ValueError, match="resolved device or CPU identity") as strict:
        _json(body, EVIDENCE)
    with pytest.raises(ValueError) as retained:
        retained_document(body, EVIDENCE)
    assert str(retained.value) == str(strict.value)
    retain_evidence_document(writer, body)
    problems = verify_bundle(writer.directory)
    assert len(problems) == 1
    assert str(strict.value) in problems[0].message
