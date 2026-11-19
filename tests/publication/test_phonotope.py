import json
import os
import shutil
import subprocess
import time
from pathlib import Path
import pytest
from ai_transcribe.evidence import read_bytes
from ai_transcribe.domain import ErrorCode, Processing, ResultKind, Selection
from ai_transcribe.evidence import verify_bundle
from ai_transcribe.convert import convert, verify_conversion
from ai_transcribe.local.executable import PinnedExecutable
from ai_transcribe.region_pass import PhonotopeRegionsAdapter
from ai_transcribe.surface import provide
from support.media_stages import FakeTools
from support.provider_list import install_assets
from support.provider_surface import fake_worker, records
from support.region_pass import projections
from support.phonotope_fixture import bundle, CPU_IDENTITY
from support.phonotope import executable, detection
from support.phonotope import native_executable, retain_evidence_document


@pytest.mark.parametrize("interrupt", [False, True])
def test_job_releases_observed_vocal_track(context, tmp_path, monkeypatch, interrupt):
    from ai_transcribe.regions import RegionSegmenter

    request, policy, store = context
    install_assets(policy, tmp_path, profile="cpu")
    executable(tmp_path, policy.paths, "ok")
    tracks = []
    segment = RegionSegmenter.segment

    def observe_consumer(self, reference):
        track = self.detected.vocal_path
        assert track.is_file()
        tracks.append(track)
        if interrupt:
            raise KeyboardInterrupt
        return segment(self, reference)

    monkeypatch.setattr(RegionSegmenter, "segment", observe_consumer)
    result = provide(request.with_values({"regions.mode": "gate"}), store=store, policy=policy,
                     runner=FakeTools(duration=30), worker=fake_worker)
    assert result.status.processing is (Processing.CANCELLED if interrupt else Processing.SUCCEEDED)
    assert tracks and not any(track.parent.parent.exists() for track in tracks)
    directory = Path(request["output.bundle_dir"])
    assert verify_bundle(directory) == ()
    assert "aed.track" in detection(directory).options["bundle"]["files"]


@pytest.mark.parametrize("interrupt", [False, True])
def test_compat_classify_releases_only_its_detector_scratch(audio, tmp_path, interrupt):
    from ai_transcribe.local.assets import LocalPaths

    reference, writer = audio
    pinned = executable(tmp_path, LocalPaths(config=tmp_path / "config"), "ok")
    work = tmp_path / "caller-work"
    work.mkdir()
    marker = work / "caller-data"
    marker.write_bytes(b"keep")
    tracks = []

    class Adapter(PhonotopeRegionsAdapter):
        def observe(self, *args, **kwargs):
            speech_map, track = yield from super().observe(*args, **kwargs)
            assert track.is_file()
            tracks.append(track)
            if interrupt:
                raise KeyboardInterrupt
            return speech_map, track

    def classify():
        return Adapter().classify(reference, pinned, work_directory=work,
                                  options={"device": "cpu", "threads": 1}, writer=writer)

    if interrupt:
        with pytest.raises(KeyboardInterrupt):
            classify()
    else:
        retained = classify().options["bundle"]["files"]["aed.track"]
        assert (writer.directory / retained["path"]).is_file()
    assert tracks and not tracks[0].parent.parent.exists()
    assert list(work.iterdir()) == [marker]
    assert marker.read_bytes() == b"keep"


@pytest.mark.parametrize("mode", ["cpu-identity", "cpu-identity-null"])
def test_optional_cpu_identity_is_retained_with_classification_evidence(context, tmp_path, mode):
    request, policy, store = context
    install_assets(policy, tmp_path, profile="cpu")
    executable(tmp_path, policy.paths, mode)
    result = provide(request.with_values({"regions.mode": "observe"}), store=store, policy=policy,
                     runner=FakeTools(duration=30), worker=fake_worker)
    assert result.status.processing is Processing.SUCCEEDED
    directory = Path(request["output.bundle_dir"])
    speech_map = detection(directory)
    expected = CPU_IDENTITY if mode == "cpu-identity" else None
    assert speech_map.options["passes"][1]["options"]["values"]["cpu_identity"] == expected
    retained = speech_map.options["bundle"]["files"]["evidence.json"]
    raw = json.loads(read_bytes(directory / retained["path"]).decode("utf-8"))
    assert raw["passes"][1]["options"]["values"]["cpu_identity"] == expected
    entry = next(r for r in records(directory) if r.kind == "evidence-pass" and r.data["kind"] == "classify-regions")
    assert {"path": f"records/{speech_map.id}.json"} in entry.data["references"]
    assert verify_bundle(directory) == ()


@pytest.mark.parametrize("mode", ["schema", "schema-manifest", "schema-partition", "schema-cli", "schema-cli-error"])
@pytest.mark.parametrize("region_mode", ["auto", "observe", "gate"])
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

    result = provide(request.with_values({"regions.mode": region_mode, "regions.requires_regions": required, "routing.fallback": False}),
                     store=store, policy=policy, runner=FakeTools(duration=100), worker=worker)
    assert result.status.processing is (Processing.UNAVAILABLE if required else Processing.SUCCEEDED)
    problem = next(p for p in result.problems if p.code is ErrorCode.REGIONS_UNAVAILABLE)
    assert "Unsupported phonotope contract" in problem.message and "/2; expected" in problem.message
    assert [r.operation for r in problem.recovery] == ["local runtime register", "submit"]
    assert "compatible phonotope executable" in problem.recovery[0].arguments["recovery"]
    assert [(c["core_start"], c["core_end"]) for c in chunks] == ([] if required else [(0, 60), (60, 100)])
    layer = next(r.data["layers"]["regions"] for r in records(Path(request["output.bundle_dir"])) if r.kind == "evidence-layers")
    assert layer["state"] == "unavailable"
    assert verify_bundle(Path(request["output.bundle_dir"])) == ()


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

    result = provide(request.with_values({"regions.mode": region_mode, "regions.requires_regions": required, "routing.fallback": False}),
                     store=store, policy=policy, runner=FakeTools(duration=100), worker=worker)
    assert result.status.processing is (Processing.UNAVAILABLE if required else Processing.SUCCEEDED)
    problem = next(p for p in result.problems if p.code is ErrorCode.REGIONS_FAILED)
    assert "phonotope" in problem.message and "invalid-request" not in {p.code.value for p in result.problems}
    assert problem.recovery[0].operation == "submit"
    assert problem.recovery[0].arguments["request_changes"] == {"regions.requires_regions": False, "regions.mode": "off"}
    assert [(c["core_start"], c["core_end"]) for c in chunks] == ([] if required else [(0, 60), (60, 100)])
    if not required:
        assert result.status.result_kind is ResultKind.PARTIAL
        fallback = next(r for r in records(Path(request["output.bundle_dir"])) if r.kind == "segmentation" and
                        r.data["speech_map"]["producer"]["package"] == "ai-transcribe.region-fallback")
        assert fallback.options["detector_failure"]["message"] == problem.message
        assert all(r["classification"] == "unknown" for r in fallback.data["speech_map"]["regions"])
    assert verify_bundle(Path(request["output.bundle_dir"])) == ()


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

    result = provide(request.with_values({"regions.mode": "gate", "regions.requires_regions": required, "routing.fallback": False}),
                     store=store, policy=policy, runner=FakeTools(duration=100), worker=worker)
    assert result.status.processing is (Processing.UNAVAILABLE if required else Processing.SUCCEEDED)
    assert bool(calls) is not required
    assert timeouts == [120 + 120 * 100 / 3600] * (1 if operation == "detect" else 2)
    problem = next(p for p in result.problems if p.code is ErrorCode.REGIONS_FAILED)
    assert f"phonotope {operation} timed out" in problem.message
    pid = int(read_bytes(started).decode("utf-8"))
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)
    assert verify_bundle(Path(request["output.bundle_dir"])) == ()


@pytest.mark.parametrize("mode", ["music", "singing"])
def test_region_projections_lyrics_and_empty_vocal_reviews(context, tmp_path, mode):
    request, policy, store = context
    install_assets(policy, tmp_path, profile="cpu")
    executable(tmp_path, policy.paths, mode)
    result = provide(request.with_values({"regions.mode": "observe"}), store=store, policy=policy,
                     runner=FakeTools(duration=30), worker=fake_worker)
    assert result.status.processing is Processing.SUCCEEDED
    directory = Path(request["output.bundle_dir"])
    rows = projections(directory)[0][1]
    [r for r in rows if r["kind"] == "utterance"]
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

    result = provide(request.with_values({"regions.mode": "observe"}), store=store, policy=policy,
                     runner=FakeTools(duration=30), worker=empty_worker)
    assert result.status.processing is Processing.SUCCEEDED
    directory = Path(request["output.bundle_dir"])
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
    LocalPaths(data=tmp_path / "local", cache=tmp_path / "cache", config=tmp_path / "config", hub=tmp_path / "hub")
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


@pytest.mark.parametrize("mode", ["unavailable-nonnull-device", "unrequested-nonnull-device", "null-device-null-cpu-identity"])
def test_resolved_devices_and_null_cpu_identity_survive_ingestion(context, tmp_path, mode):
    request, policy, store = context
    install_assets(policy, tmp_path, profile="cpu")
    executable(tmp_path, policy.paths, mode)
    result = provide(request.with_values({"regions.mode": "observe"}), store=store, policy=policy,
                     runner=FakeTools(duration=30), worker=fake_worker)
    assert result.status.processing is Processing.SUCCEEDED, result.problems
    directory = Path(request["output.bundle_dir"])
    contracts = {}
    assert verify_bundle(directory, phonotope_contracts=contracts) == ()
    evidence_path = detection(directory).options["bundle"]["files"]["evidence.json"]["path"]
    assert contracts == {evidence_path: "settled"}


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


def test_sparse_native_spikes_do_not_select_whole_partition_cells(audio, tmp_path):
    from ai_transcribe.local.assets import LocalPaths
    from ai_transcribe.regions import RegionSegmenter
    from ai_transcribe.region_policy import RegionPolicy
    from ai_transcribe.segment import segment_audio
    from support.regions import MapSegmenter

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
    gate = RegionSegmenter(detected, RegionPolicy(mode="gate")).segment(reference)
    observe = RegionSegmenter(detected, RegionPolicy(mode="observe")).segment(reference)
    assert [(r.start, r.end) for r in gate.regions if r.selection is Selection.NOT_SELECTED] == [(1, 39), (41.01, 79)]
    assert gate.options["vocal_track"] == observe.options["vocal_track"]
    assert gate.options["would_skip"] == observe.options["would_skip"]
    assert all(r.selection is Selection.SELECTED for r in observe.regions)
    decision = next(d for d in gate.options["selection_decisions"].values() if d["vocal_score"] is not None)
    assert decision["frame_range"] == [100, 3900]
    assert decision["candidate_frame_range"] == [0, 4000]
    assert decision["vocal_score_statistics"]["mean"] == pytest.approx(.02)
    assert decision["vocal_score_statistics"]["samples"] == 38 * 16000


