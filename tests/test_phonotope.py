import json
from dataclasses import replace
from pathlib import Path
import pytest
from depose.evidence import read_bytes
from depose.domain import ErrorCode, Processing
from depose.evidence import verify_bundle
from depose.surface import provide
from support.media_stages import FakeTools
from support.provider_list import install_assets
from support.provider_surface import fake_worker
from support.phonotope_fixture import bundle
from support.phonotope import executable, detection
from depose.domain import ResultKind
from depose.local.executable import PinnedExecutable
from types import SimpleNamespace
from depose.domain import Selection
from depose.convert import convert
from support.provider_surface import records
import os
from depose.domain import Classification, CoverageState
from depose.convert import verify_conversion
from depose.region_pass import PhonotopeRegionsAdapter
from support.region_pass import projections
from support.phonotope_fixture import CPU_IDENTITY
from support.phonotope import native_executable, retain_evidence_document


def test_detector_bundle_accepts_the_supported_summary_and_evidence_shapes(tmp_path):
    from subprocess import CompletedProcess
    from depose.domain import SampleClock
    from depose.phonotope import _bundle, _invoke
    from support.phonotope_fixture import canonical, summary

    reference = SimpleNamespace(samples=80_001, sample_rate=16_000, clock=SampleClock(0, 1 / 16_000),
                                content=SimpleNamespace(sha256="ab" * 32))
    descriptor = {"samples": reference.samples, "sample_rate": reference.sample_rate, "format": "s16le-mono",
                  "pcm_sha256": reference.content.sha256, "clock": reference.clock.to_dict()}
    for mode in ("conflict", "cpu-identity", "energy", "partial", "aed-unavailable", "tail",
                 "aed-invalid-scores", "presence", "uncertain", "aed-input-changed", "aed-cancelled"):
        directory = tmp_path / mode
        bundle(directory, descriptor, mode)
        reported = summary(directory)
        envelope = canonical({"schema": "phonotope-cli/1", "status": "ok", "operation": "verify", "result": reported})

        def verify(arguments, *, timeout):
            assert arguments == ["verify", str(directory), "--json"]
            return CompletedProcess(arguments, 0, stdout=envelope)

        verified = _invoke(SimpleNamespace(run=verify), ["verify", str(directory), "--json"], "verify", 30)
        assert verified == reported
        document, body, inventory = _bundle(directory, verified, reference)
        assert document == json.loads(read_bytes(directory / "evidence.json"))
        assert body == read_bytes(directory / "manifest.json")
        assert inventory == json.loads(body)["files"]


def test_native_track_reader_checks_framing_scores_and_digest(tmp_path):
    from contextlib import closing
    import hashlib
    from struct import error as StructError
    from struct import pack
    from depose.phonotope import _native_rows

    path = tmp_path / "track.bin"

    def track(body, *, columns=1, frames=1, kind="sigmoid-uncalibrated", **overrides):
        path.write_bytes(body)
        record = {"columns": [{"kind": kind}] * columns, "frames": frames,
                  "bytes": len(body), "sha256": hashlib.sha256(body).hexdigest()}
        return _native_rows(path, {**record, **overrides})

    def header(columns):
        return b"PHTRK001" + pack("<I", columns)

    one = header(1) + pack("<QIf", 0, 1, 0)
    assert list(track(one)) == [(0, (0,))]
    assert list(track(header(256), columns=256, frames=0)) == []
    largest_block = header(1) + pack("<QI", 0, 1_048_576) + bytes(4_194_304)
    with closing(track(largest_block, frames=1_048_576)) as rows:
        assert next(rows) == (0, (0,))

    for body, columns in ((b"BADTRACK" + one[8:], 1), (header(0), 0), (header(257), 257)):
        with pytest.raises(ValueError, match="invalid phonotope track header"):
            list(track(body, columns=columns, frames=0))
    with pytest.raises((ValueError, StructError)) as block:
        list(track(header(1) + b"\x00"))
    assert type(block.value) is ValueError and str(block.value) == "truncated phonotope block"
    for first, count in ((1, 1), (0, 0), (0, 1_048_577)):
        with pytest.raises(ValueError, match="invalid phonotope block"):
            list(track(header(1) + pack("<QI", first, count)))
    with pytest.raises((ValueError, StructError)) as scores:
        list(track(one[:-1]))
    assert type(scores.value) is ValueError and str(scores.value) == "truncated phonotope scores"
    for score in (-0.5, 1.5, float("nan")):
        with pytest.raises(ValueError, match="invalid phonotope score"):
            list(track(header(1) + pack("<QIf", 0, 1, score)))
    with pytest.raises(ValueError, match="invalid phonotope binary indicator"):
        list(track(header(1) + pack("<QIf", 0, 1, 0.5), kind="binary"))
    with pytest.raises(ValueError, match="phonotope frame count differs"):
        list(track(one, frames=2))
    for changed in ({"bytes": len(one) + 1}, {"sha256": "0" * 64}):
        with pytest.raises(ValueError, match="phonotope native track digest differs"):
            list(track(one, **changed))

def test_native_bundle_reader_refuses_mismatched_bindings(tmp_path):
    from copy import deepcopy
    from depose.domain import SampleClock
    from depose.phonotope import _bundle
    from support.phonotope_fixture import canonical, digest, summary

    samples = 800
    offset = float(2 ** 53)
    reference = SimpleNamespace(samples=samples, sample_rate=16_000, clock=SampleClock(offset, 1 / 16_000),
                                content=SimpleNamespace(sha256="ab" * 32))
    descriptor = {"samples": samples, "sample_rate": 16_000, "format": "s16le-mono",
                  "pcm_sha256": reference.content.sha256, "clock": reference.clock.to_dict()}
    directory = tmp_path / "detector"
    bundle(directory, descriptor, "music")
    reported = summary(directory)
    manifest_path = directory / "manifest.json"
    evidence_path = directory / "evidence.json"
    partition_path = directory / "partition.json"
    original_manifest = json.loads(manifest_path.read_bytes())
    original_evidence = json.loads(evidence_path.read_bytes())
    original_partition = json.loads(partition_path.read_bytes())
    evidence_member = next(m for m in original_manifest["files"] if m["role"] == "evidence")
    partition_member = next(m for m in original_manifest["files"] if m["role"] == "partition")
    track_member = next(m for m in original_manifest["files"] if m["role"] == "track")

    for field, bad in (("manifest_sha256", "0" * 64), ("samples", samples + 1), ("passes", 0)):
        with pytest.raises(ValueError, match="summary binding differs"):
            _bundle(directory, {**reported, field: bad}, reference)
    evidence_path.write_bytes(canonical({**original_evidence, "producer": {**original_evidence["producer"], "commit": "updated"}}))
    with pytest.raises(ValueError, match="summary binding differs"):
        _bundle(directory, reported, reference)
    evidence_path.write_bytes(canonical(original_evidence))

    changed_input = deepcopy(original_partition["input"])
    changed_input["clock"]["offset"] = 2 ** 53 + 1
    changed_cells = deepcopy(original_partition["partition"])
    changed_cells[0]["labels"][0]["mean"] = 0.75
    for field, bad, expected in (
        ("evidence_sha256", "0" * 64, "summary binding differs"),
        ("input", changed_input, "partition differs"),
        ("fusion", {**original_partition["fusion"], "input_passes": []}, "partition differs"),
        ("partition", changed_cells, "partition differs"),
    ):
        partition_path.write_bytes(canonical({**original_partition, field: bad}))
        with pytest.raises(ValueError, match=expected):
            _bundle(directory, reported, reference)
    partition_path.write_bytes(canonical(original_partition))

    members = original_manifest["files"]

    def verify_members(changed, reason):
        body = canonical({**original_manifest, "files": changed})
        manifest_path.write_bytes(body)
        with pytest.raises(ValueError, match=reason):
            _bundle(directory, {**reported, "manifest_sha256": digest(body)}, reference)

    extra = directory / "unexpected"
    extra.touch()
    verify_members(members, "invalid phonotope inventory")
    extra.unlink()
    verify_members([*members, {**track_member, "path": "z-absent"}], "invalid phonotope inventory")
    verify_members(members[::-1], "invalid phonotope inventory")
    verify_members([members[0], *members], "invalid phonotope inventory")
    verify_members(sorted([*members, {**evidence_member, "path": "manifest.json"}], key=lambda m: m["path"]),
                   "invalid phonotope inventory")
    extra = directory / "!unexpected"
    extra.touch()
    verify_members([{**track_member, "path": extra.name}, *members], "invalid phonotope inventory")
    extra.unlink()
    for member in (evidence_member, partition_member):
        verify_members([{**m, "role": "track"} if m is member else m for m in members],
                       "missing phonotope documents")
    for member, expected in ((evidence_member, "evidence inventory differs"), (track_member, "track binding differs")):
        verify_members([{**m, "sha256": "0" * 64} if m is member else m for m in members], expected)
    manifest_path.write_bytes(canonical(original_manifest))

    for status, code, keep_track in (
        ("succeeded", "cancelled", True), ("failed", None, True), ("unavailable", None, True),
        ("not-requested", None, True), ("not-requested", "cancelled", False),
    ):
        changed = deepcopy(original_evidence)
        changed["passes"][1]["outcome"] = {"status": status, "error_code": code}
        if not keep_track:
            changed["passes"][1]["track"] = None
        evidence_bytes = canonical(changed)
        evidence_sha = digest(evidence_bytes)
        evidence_path.write_bytes(evidence_bytes)
        partition_path.write_bytes(canonical({**original_partition, "evidence_sha256": evidence_sha}))
        manifest_bytes = canonical({**original_manifest, "files": [
            {**m, "sha256": evidence_sha, "bytes": len(evidence_bytes)} if m is evidence_member else m
            for m in members
        ]})
        manifest_path.write_bytes(manifest_bytes)
        with pytest.raises(ValueError, match="pass outcome and track disagree"):
            _bundle(directory, {**reported, "evidence_sha256": evidence_sha,
                                "manifest_sha256": digest(manifest_bytes)}, reference)


def test_native_frame_view_rejects_changed_track_bytes(audio, tmp_path):
    from depose.phonotope import _map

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


def test_reference_clock_with_negative_origin_survives_detection(context, tmp_path):
    request, policy, store = context
    install_assets(policy, tmp_path, profile="cpu")
    executable(tmp_path, policy.paths, "energy")
    tools = FakeTools(duration=30)
    tools.decode_offset = -3.25
    result = provide(request.with_values({"regions.mode": "observe"}), store=store, policy=policy,
                     runner=tools, worker=fake_worker)
    assert result.status.processing is Processing.SUCCEEDED
    directory = Path(request["output.bundle_dir"])
    region_bundle = detection(directory).options["bundle"]
    evidence = json.loads(read_bytes(directory / region_bundle["files"]["evidence.json"]["path"]))
    assert evidence["input"]["clock"] == {"offset": -3.25, "rate": 1 / 16000}
    assert verify_bundle(directory) == ()


@pytest.mark.parametrize("damage", ["identity", "binding", "clock", "reference"])
def test_historical_bundle_verifies_identity_and_member_binding(audio, tmp_path, damage):
    from depose.domain import Sha256
    from depose.segment import segment_audio
    from support.regions import MapSegmenter
    from support.historical_phonotope_fixture import HistoricalAdapter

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


@pytest.mark.parametrize("options", [
    {"bundle": {"opaque": "example"}},
    {"schema": "phonotope-regions/1"},
], ids=["generic-bundle", "detector-map-without-native-bundle"])
def test_segmentation_without_native_binding_verifies(audio, options):
    from depose.segment import FixedSegmenter, segment_audio
    from support.regions import MapSegmenter

    reference, writer = audio
    source = replace(FixedSegmenter().segment(reference), options=options)
    segment_audio(reference, writer, segmenter=MapSegmenter(source))
    writer.finish()
    assert verify_bundle(writer.directory) == ()


@pytest.mark.landing_cases("digest", "clock", "producer-version", "unknown-field", "duplicate-field", "verify-failure", "device-mismatch",
                           "zero-smoothing", "conflict-duplicate", "success-no-track", "unknown-failure-code", "cpu-identity-empty",
                           "cpu-identity-duplicate", "cpu-identity-unsorted", "cpu-identity-empty-features")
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

    result = provide(request.with_values({"regions.mode": "observe"}), store=store, policy=policy,
                     runner=FakeTools(duration=30), worker=forbidden)
    assert result.status.processing is Processing.FAILED
    problem = next(p for p in result.problems if p.code is ErrorCode.INVALID_REQUEST)
    if mode.startswith("producer-"):
        assert "producer name or version differs from pinned executable" in problem.recovery[0].arguments["integrity_reason"]
    assert verify_bundle(Path(request["output.bundle_dir"])) == ()


@pytest.mark.landing_cases("published-unsynced-None", "published-unsynced-verify-failure-invalid-request",
                           "published-unsynced-summary-mismatch-invalid-request", "published-unsynced-exit-mismatch-regions-failed")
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

    result = provide(request.with_values({"regions.mode": "observe"}), store=store, policy=policy,
                     runner=FakeTools(duration=30), worker=worker)
    assert operations == (["detect"] if code is ErrorCode.REGIONS_FAILED else ["detect", "verify"])
    assert result.status.processing is (Processing.FAILED if code is ErrorCode.INVALID_REQUEST else Processing.SUCCEEDED)
    if code:
        assert any(p.code is code for p in result.problems)
    else:
        assert not result.problems
        facts = detection(Path(request["output.bundle_dir"])).options["phonotope_execution"]
        assert facts == {"detect": {"status": "published-unsynced", "exit_code": 8,
                                   "error": {"code": "published-unsynced", "exit_code": 8, "message": "Example sync failure"}},
                         "verify": {"status": "ok", "exit_code": 0}}
        assert result.status.result_kind is ResultKind.NONEMPTY
    assert verify_bundle(Path(request["output.bundle_dir"])) == ()


def test_intact_historical_bundle_is_readable_without_reingestion(context, tmp_path):
    from depose.domain import ReferenceIntegrity
    from depose.everyday import _records
    from depose.enrich import enrich
    from depose.surface import job_result
    from support.historical_phonotope_fixture import HistoricalAdapter

    request, policy, store = context
    install_assets(policy, tmp_path, profile="cpu")
    executable(tmp_path, policy.paths, "music")
    result = provide(request.with_values({"regions.mode": "observe"}), store=store, policy=policy, runner=FakeTools(duration=100),
                     worker=fake_worker, region_adapter=HistoricalAdapter())
    directory = Path(request["output.bundle_dir"])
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
    from depose.regions import RegionSegmenter
    from depose.region_policy import RegionPolicy
    from depose.segment import SegmentedAudio
    from depose.domain import Reference, Sha256
    reference = SimpleNamespace(samples=1600000, sample_rate=16000, duration=100,
                                record=detected.references[0])
    source = SegmentedAudio(detected, Reference(f"records/{detected.id}.json"), Sha256.parse(
        next(r for r in records(directory) if r.id == detected.id).data["reference_pcm"]["sha256"]), directory)
    gate = RegionSegmenter(source, RegionPolicy(mode="gate")).segment(reference)
    assert any(r.selection is Selection.NOT_SELECTED for r in gate.regions)
    evidence_path = next(path for path, state in contracts.items() if state == "historical")
    (directory / evidence_path).write_bytes(read_bytes(directory / evidence_path) + b" ")
    assert verify_bundle(directory)
    assert job_result(result.job_id, store=store).status.reference_integrity is ReferenceIntegrity.CORRUPT


@pytest.mark.landing_cases("singing")
@pytest.mark.parametrize("mode", ["energy", "three-class", "singing", "tail", "partial", "smoothing"])
def test_live_contract_and_shared_detection(context, tmp_path, mode):
    request, policy, store = context
    install_assets(policy, tmp_path, profile="cpu")
    executable(tmp_path, policy.paths, mode)
    request = request.with_values({"regions.mode": "observe", "routing.also": ("local:faster-whisper:cpu:large-v3",)})
    result = provide(request, store=store, policy=policy, runner=FakeTools(duration=30), worker=fake_worker)
    assert result.status.processing is Processing.SUCCEEDED, result.problems
    directory = Path(request["output.bundle_dir"])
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


@pytest.mark.landing_cases("conflict-expected5")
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

    result = provide(request.with_values({"regions.mode": "gate", "regions.requires_regions": True}), store=store, policy=policy,
                     runner=FakeTools(duration=40), worker=worker)
    assert result.status.processing is Processing.SUCCEEDED, result.problems
    assert [(c["core_start"], c["core_end"]) for c in chunks] == expected
    coverage = [r for _, rows in projections(Path(request["output.bundle_dir"])) for r in rows if r["kind"] == "coverage"]
    skipped = [r for r in coverage if r["state"] == CoverageState.NOT_SELECTED.value]
    assert bool(skipped) == (mode != "energy")
    assert all(r["reason"] == "not-transcribed-non-vocal" and r["decision"]["vocal_score"] == 0 for r in skipped)
    if skipped:
        assert all(d["package"].startswith("example:aed") for r in skipped for d in r["decision"]["detectors"])
    if mode == "aed-only":
        speech_map = detection(Path(request["output.bundle_dir"]))
        assert speech_map.options["passes"][0]["outcome"]["status"] == "not-requested"
        assert "energy.track" not in speech_map.options["bundle"]["files"]
    assert verify_bundle(Path(request["output.bundle_dir"])) == ()


@pytest.mark.landing_cases("False-partial-failed-detector-failed-True")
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

    result = provide(request.with_values({"regions.mode": "gate", "regions.requires_regions": required}), store=store, policy=policy,
                     runner=FakeTools(duration=100), worker=worker)
    assert result.status.processing is Processing.SUCCEEDED, result.problems
    assert result.status.result_kind is ResultKind.PARTIAL
    assert sum(c["core_end"] - c["core_start"] for c in chunks) == 100
    directory = Path(request["output.bundle_dir"])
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


@pytest.mark.landing_cases("False")
@pytest.mark.parametrize("real", [False, pytest.param(True, marks=pytest.mark.skipif(
    not os.environ.get("PHONOTOPE_BIN"), reason="PHONOTOPE_BIN opts into native CUDA-unavailable evidence"))])
def test_cuda_request_returns_unavailable_aed_and_selects_all(audio, tmp_path, command_timeout, real):
    from depose.local.assets import LocalPaths
    from depose.region_pass import ReturnedRegionMap
    from depose.region_policy import RegionPolicy
    from depose.regions import RegionSegmenter
    from depose.segment import segment_audio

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
    selected = RegionSegmenter(detected, RegionPolicy(mode="gate")).segment(reference)
    assert all(r.selection is Selection.SELECTED for r in selected.regions)
    writer.finish()
    assert verify_bundle(writer.directory) == ()


def test_unavailable_execution_provider_refuses_required_regions(context, tmp_path):
    request, policy, store = context
    install_assets(policy, tmp_path, profile="cpu")
    executable(tmp_path, policy.paths, "provider-unavailable")

    def forbidden(*args, **kwargs):
        pytest.fail("ASR without required region execution provider")

    result = provide(request.with_values({"regions.mode": "gate", "regions.requires_regions": True, "routing.fallback": False}),
                     store=store, policy=policy, runner=FakeTools(duration=30), worker=forbidden)
    assert result.status.processing is Processing.UNAVAILABLE
    assert any(p.code is ErrorCode.REGIONS_UNAVAILABLE for p in result.problems)
    assert verify_bundle(Path(request["output.bundle_dir"])) == ()


@pytest.mark.landing_cases("conflict-singing-silence-vs-learned-singing")
@pytest.mark.parametrize("mode, kind, vocal", [("conflict", "silence-vs-learned", "speech"),
                                            ("conflict-singing", "silence-vs-learned", "singing"),
                                            ("presence", "presence", "speech")])
def test_conflicts_retain_typed_observations_and_review_text_and_empty_coverage(context, tmp_path, mode, kind, vocal):
    request, policy, store = context
    install_assets(policy, tmp_path, profile="cpu")
    executable(tmp_path, policy.paths, mode)
    tools = FakeTools(duration=30)
    tools.decode_offset = -3.25
    result = provide(request.with_values({"regions.mode": "observe"}), store=store, policy=policy, runner=tools, worker=fake_worker)
    assert result.status.processing is Processing.SUCCEEDED, result.problems
    directory = Path(request["output.bundle_dir"])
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


@pytest.mark.landing_cases("gate-False")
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

    result = provide(request.with_values({"regions.mode": mode, "regions.requires_regions": required, "routing.fallback": False}),
                     store=store, policy=policy, runner=FakeTools(duration=100), worker=worker)
    assert operations == ["detect"]
    assert result.status.processing is (Processing.UNAVAILABLE if required else Processing.SUCCEEDED)
    problem = next(p for p in result.problems if p.code is ErrorCode.REGIONS_UNAVAILABLE)
    assert "metadata-limit" in problem.message
    assert "per-input limit" in problem.message
    assert not any(p.code in (ErrorCode.INVALID_REQUEST, ErrorCode.REGIONS_FAILED) for p in result.problems)
    assert [(c["core_start"], c["core_end"]) for c in chunks] == ([] if required else [(0, 60), (60, 100)])
    assert verify_bundle(Path(request["output.bundle_dir"])) == ()


@pytest.mark.landing_cases("True-asset-integrity")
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

    result = provide(request.with_values({"regions.mode": "gate", "regions.requires_regions": required, "routing.fallback": False}),
                     store=store, policy=policy, runner=FakeTools(duration=100), worker=worker)
    assert operations == (["detect"] if mode == "asset-integrity" else ["detect", "verify"])
    assert result.status.processing is (Processing.UNAVAILABLE if required else Processing.SUCCEEDED)
    problem = next(p for p in result.problems if p.code is ErrorCode.REGIONS_UNAVAILABLE)
    assert "asset-integrity" in problem.message
    assert "Register an intact phonotope executable" in problem.recovery[0].arguments["recovery"]
    assert [r.operation for r in problem.recovery] == ["local runtime register", "submit"]
    assert not any(p.code in (ErrorCode.INVALID_REQUEST, ErrorCode.REGIONS_FAILED) for p in result.problems)
    assert [(c["core_start"], c["core_end"]) for c in chunks] == ([] if required else [(0, 60), (60, 100)])
    assert verify_bundle(Path(request["output.bundle_dir"])) == ()


@pytest.mark.landing_cases("null--not-requested", "null-None-succeeded", "present-CPU-unavailable", "present-cpu-not-requested")
@pytest.mark.parametrize("status", ["succeeded", "failed", "unavailable", "not-requested"])
@pytest.mark.parametrize("device", ["cpu", "cuda", "auto", "CPU", "", None])
@pytest.mark.parametrize("identity", ["absent", "null", "present"])
def test_device_consistency_is_checked_by_the_document_reader(audio, tmp_path, status, device, identity):
    from depose.phonotope import EVIDENCE, _json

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


@pytest.mark.landing_cases("nullable-device")
@pytest.mark.parametrize("field", ["disagreement-kind", "requested-device", "smoothing-frames", "nullable-device"])
def test_earlier_prerelease_shapes_are_incompatible(audio, tmp_path, field):
    from depose.phonotope import EVIDENCE, retained_document
    from support.historical_phonotope_fixture import historical_bundle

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


def test_detector_schema_checks_wire_types_numeric_bounds_and_cpu_identity(tmp_path):
    from depose.domain import SampleClock
    from depose.phonotope import _json, EVIDENCE, retained_document
    from support.phonotope_fixture import canonical

    allowed = (
        (b"0", "score"), (b"1", "score"), (b"1", "positive-integer"),
        (b"0", int), (b'"' + b"ab" * 32 + b'"', "digest"),
    )

    def read(body, shape):
        return _json(b'{"value":' + body + b"}", {"value": shape})

    for body, shape in allowed:
        assert read(body, shape)["value"] == json.loads(body)
    invalid = (
        (b"[]", {"field": str}, "unsupported phonotope fields"),
        (b"{}", [str], "expected phonotope array"),
        (b"[]", {"speech"}, "unsupported phonotope value"),
        (b"true", "positive-integer", "expected positive phonotope integer"),
        (b"1.5", "positive-integer", "expected positive phonotope integer"),
        (b"0", "positive-integer", "expected positive phonotope integer"),
        (b"123", "digest", "invalid phonotope digest"),
        (b'"bad"', "digest", "invalid phonotope digest"),
        (b"true", "score", "invalid phonotope number"),
        (b"-0.5", "score", "invalid phonotope number"),
        (b"1.5", "score", "invalid phonotope number"),
        (b"1e400", float, "invalid phonotope number"),
        (b"-1", int, "invalid phonotope field type"),
        (b"123", str, "invalid phonotope field type"),
    )
    for body, shape, detail in invalid:
        with pytest.raises((ValueError, TypeError, AttributeError)) as refusal:
            read(body, shape)
        assert type(refusal.value) is ValueError and detail in str(refusal.value)

    descriptor = {"samples": 800, "sample_rate": 16_000, "format": "s16le-mono", "pcm_sha256": "ab" * 32,
                  "clock": SampleClock(0, 1 / 16_000).to_dict()}
    directory = tmp_path / "detector"
    bundle(directory, descriptor, "cpu-identity")
    body = read_bytes(directory / "evidence.json")
    assert retained_document(body, EVIDENCE)[1] == "settled"
    for field, changed in (("models", [""]), ("feature_sets", [[""]]), ("feature_sets", [["b", "a"]])):
        record = json.loads(body)
        record["passes"][1]["options"]["values"]["cpu_identity"][field] = changed
        with pytest.raises(ValueError, match="invalid phonotope CPU identity"):
            retained_document(canonical(record), EVIDENCE)
    record = json.loads(body)
    record["passes"][0]["options"]["values"]["cpu_identity"] = None
    with pytest.raises(ValueError, match="unsupported phonotope fields"):
        retained_document(canonical(record), EVIDENCE)

    historical = json.loads(body)
    historical["passes"][0]["options"]["values"].pop("rule")
    detector = historical["passes"][1]["options"]["values"]
    detector["device"] = ""
    detector["cpu_identity"] = None
    for item in detector["classes"]:
        item["hysteresis"].pop("rule")
    for item in historical["segments"]:
        item["hysteresis"].pop("rule")
    assert retained_document(canonical(historical), EVIDENCE) == (historical, "historical")


def test_detector_frame_maxima_follow_clipped_half_open_sample_cells(tmp_path):
    from depose.phonotope import _track_maxima
    from support.phonotope_fixture import track

    names = ("example:speech", "example:singing")
    columns = [{"native_name": name, "label": label, "kind": "sigmoid-uncalibrated"}
               for name, label in zip(names, ("speech", "singing"), strict=True)]
    rows = [(0.25, 0.5), (0.75, 0), (0, 1), (1, 0.25)]
    grid = {"origin_samples": 1, "hop_samples": 2, "window_samples": 3, "tail": "partial"}

    def read(*, frames=3, status="succeeded", frame_grid=grid, names=names, bounds=(0, 1, 3, 4, 5, 6)):
        selected_columns = [{**column, "native_name": name} for column, name in zip(columns, names, strict=True)]
        metadata = track(tmp_path, "detector.track", selected_columns, rows[:frames])
        value = {"track": metadata, "frame_grid": frame_grid, "outcome": {"status": status}}
        return _track_maxima({"detector.track": tmp_path / "detector.track"}, value, bounds, bounds[-1])

    first, second, third = (dict(zip(names, row, strict=True)) for row in rows[:3])
    assert read() == [{}, first, second, second, third]
    assert read(frames=2, status="failed") == [{}, first, second, second, {}]
    one = {"origin_samples": 0, "hop_samples": 1, "window_samples": 1, "tail": "snip"}
    assert read(frames=1, frame_grid=one, bounds=(0, 1)) == [first]
    for changed in ({"frame_grid": {**grid, "hop_samples": 0}},
                    {"frame_grid": {**grid, "window_samples": 0}},
                    {"names": (names[0], names[0])}, {"names": ("invalid", names[1])}):
        with pytest.raises((ValueError, ZeroDivisionError)) as refusal:
            read(**changed)
        assert type(refusal.value) is ValueError
        assert "invalid phonotope frame grid or columns" in str(refusal.value)
    for changed in ({"frames": 2}, {"frames": 4}, {"frames": 4, "status": "failed"}):
        with pytest.raises(ValueError, match="phonotope track differs from frame grid"):
            read(**changed)


def test_detector_disagreements_require_independent_observed_conflicts():
    from depose.phonotope import _conflict_span

    def row(name, label, state):
        return {"pass_id": name, "label": label, "state": state, "score": None}

    passes = {"a": {}, "b": {}}
    positive = row("a", "speech", "present")
    absent = row("b", "speech", "absent")
    silence = row("b", "silence", "present")
    value = {"label": "speech", "kind": "presence", "span": {"start": 0, "end": 8},
             "observations": [positive, absent]}
    cross = {**value, "kind": "silence-vs-learned", "observations": [positive, silence]}
    assert _conflict_span(value, passes, 8) == value["span"]
    assert _conflict_span(cross, passes, 8) == value["span"]
    same_label = {**value, "label": "silence",
                  "observations": [silence, row("a", "silence", "absent")]}
    assert _conflict_span(same_label, passes, 8) == value["span"]
    for changed, reason in (
        ({**value, "span": {"start": 0, "end": 0}}, "outside reference"),
        ({**value, "span": {"start": -1, "end": 8}}, "outside reference"),
        ({**value, "observations": [positive, positive, absent]}, "invalid or duplicate"),
        ({**value, "observations": [positive, {**absent, "pass_id": "not-retained"}]}, "invalid or duplicate"),
        ({**value, "observations": [positive, absent, row("b", "music", "present")]}, "labels differ"),
        ({**cross, "label": "other", "observations": [row("a", "other", "present"), silence]}, "labels differ"),
        ({**cross, "observations": [row("a", "silence", "present"), silence]}, "no evaluated conflict"),
        ({**cross, "observations": [row("a", "speech", "absent"), silence]}, "no evaluated conflict"),
        ({**cross, "observations": [positive, row("b", "speech", "present")]}, "no evaluated conflict"),
        ({**value, "observations": [positive, row("b", "speech", "present")]}, "no evaluated conflict"),
    ):
        with pytest.raises(ValueError, match=reason):
            _conflict_span(changed, passes, 8)


def test_native_map_retains_qualified_cells_and_disagreements(tmp_path):
    from copy import deepcopy
    from depose.domain import Reference, SampleClock
    from depose.phonotope import _map

    reference = SimpleNamespace(samples=320, sample_rate=16000, duration=.02, record=Reference("files/pcm.wav"))
    descriptor = {"samples": 320, "sample_rate": 16000, "format": "s16le-mono", "pcm_sha256": "ab" * 32,
                  "clock": SampleClock(0, 1 / 16000).to_dict()}
    retained_track = {"path": "files/aed.track"}
    supplied = Reference("files/detector.json")

    def fixture(mode):
        directory = tmp_path / mode
        bundle(directory, descriptor, mode)
        return {p.name: p for p in directory.iterdir()}, json.loads(read_bytes(directory / "evidence.json"))

    def read(paths, value):
        return _map(paths, value, reference, (supplied,), track_references={"aed.track": retained_track})

    for mode, classification, selection in (
        ("three-class", Classification.SPEECH, Selection.SELECTED),
        ("singing", Classification.SPEECH, Selection.SELECTED),
        ("music", Classification.NON_SPEECH, Selection.SELECTED),
        ("uncertain", Classification.UNCLASSIFIED, Selection.UNKNOWN),
        ("energy", Classification.UNKNOWN, Selection.SELECTED),
        ("partial", Classification.UNKNOWN, Selection.SELECTED),
        ("success-no-track", Classification.UNKNOWN, Selection.SELECTED),
    ):
        paths, evidence = fixture(mode)
        result = read(paths, evidence)
        assert {(r.classification, r.selection) for r in result.regions} == {(classification, selection)}
        assert result.references == (reference.record, supplied)
        assert result.duration == .02 and result.producer.package == "phonotope"
        if mode in {"three-class", "singing", "music", "uncertain"}:
            assert result.options["vocal_evidence"]["reference"] == retained_track

    paths, evidence = fixture("conflict")
    conflict = evidence["disagreements"][0]
    first = {**conflict, "span": {"start": 0, "end": 160}}
    second = {**conflict, "span": {"start": 160, "end": 320}}
    document = {**evidence, "disagreements": [first, second]}
    expected_labels = {"speech", "silence"}
    result = read(paths, document)
    assert [(r.start, r.end, r.classification) for r in result.regions] == [
        (0, .01, Classification.SPEECH), (.01, .02, Classification.SPEECH),
    ]
    for i, region in enumerate(result.regions):
        key = str(region.id)
        row = result.options["region_observations"][key]
        assert row["span"] == {"start": i * 160, "end": (i + 1) * 160}
        assert row["disagreements"] == [i]
        assert row["states"]["aed"]["speech"] == "present"
        assert row["states"]["energy"]["silence"] == "present"
        assert row["scores"]["aed"]["example:speech"] == 1
        assert set(result.options["active_labels"][key]) == expected_labels
        labels = {l.label: (l.detector.package, l.score) for l in region.labels}
        assert labels["speech"] == ("example:aed", 1)
        assert labels["silence"] == ("phonotope:energy-rms", 1)

    def reject(change, reason):
        altered = deepcopy(document)
        change(altered)
        with pytest.raises((ValueError, IndexError, KeyError)) as refusal:
            read(paths, altered)
        assert type(refusal.value) is ValueError and reason in str(refusal.value)

    reject(lambda d: d["passes"].append(d["passes"][0]), "duplicate phonotope pass")
    reject(lambda d: d["partition"][0]["span"].update(start=1), "partition does not cover reference")
    reject(lambda d: d["partition"][0]["span"].update(end=321), "partition does not cover reference")
    reject(lambda d: d["partition"][0]["span"].update(end=319), "partition has uncovered gaps")
    reject(lambda d: d["partition"][0]["labels"][0].update(pass_id="missing"), "unknown phonotope pass")
    reject(lambda d: d["passes"][0]["states"][0]["span"].update(start=-1), "state outside reference")
    reject(lambda d: d["passes"][0]["states"][0]["span"].update(start=1), "states do not partition")
    reject(lambda d: d["passes"][0]["states"][0]["span"].update(end=319), "missing phonotope label states")
    reject(lambda d: d["disagreements"][1]["span"].update(start=159), "ordered and disjoint")
    reject(lambda d: d["partition"].insert(0, {"span": {"start": 0, "end": 0}, "labels": []}),
           "partition does not cover reference")
    reject(lambda d: d["passes"][0]["states"].insert(0,
           {"label": "speech", "span": {"start": 0, "end": 0}, "state": "not-evaluated"}), "state outside reference")


def test_native_map_keeps_score_provenance_and_requires_each_vocal_observation(tmp_path):
    from copy import deepcopy
    from depose.domain import Reference, SampleClock
    from depose.phonotope import _map
    from support.phonotope_fixture import track

    reference = SimpleNamespace(samples=320, sample_rate=16000, duration=.02, record=Reference("files/pcm.wav"))
    fixture = tmp_path / "presence"
    bundle(fixture, {"samples": 320, "sample_rate": 16000, "format": "s16le-mono", "pcm_sha256": "ab" * 32,
                     "clock": SampleClock(0, 1 / 16000).to_dict()}, "presence")
    base = json.loads(read_bytes(fixture / "evidence.json"))
    _, learned, checker = base["passes"]
    columns = learned["track"]["columns"]
    learned["track"] = track(fixture, "aed.track", columns, [(.25, .5, .5), (.25, .5, .5)])
    checker["track"] = track(fixture, "aed-check.track", columns, [(.75, .5, .75), (.75, .5, .75)])
    base["disagreements"] = []
    active = base["partition"][0]["labels"]
    active[:] = [
        {"pass_id": "aed", "label": "speech", "mean": .375, "maximum": .375},
        {"pass_id": "aed-check", "label": "speech", "mean": .875, "maximum": .875},
        {"pass_id": "aed-check", "label": "music", "mean": .875, "maximum": .875},
        {"pass_id": "energy", "label": "other", "mean": .25, "maximum": .25},
        {"pass_id": "aed-check", "label": "other", "mean": .75, "maximum": .75},
    ]
    paths = {p.name: p for p in fixture.iterdir()}

    def observe(value):
        result = _map(paths, value, reference, ())
        [region] = result.regions
        labels = {entry.label: (entry.detector.package, entry.score) for entry in region.labels}
        return region, labels

    detected, labels = observe(base)
    assert detected.classification is Classification.SPEECH
    assert labels == {
        "energy:rms": ("phonotope:energy-rms", 1.0), "energy:below-floor": ("phonotope:energy-rms", 0.0),
        "energy:digital-zero": ("phonotope:energy-rms", 0.0), "silence": ("phonotope:energy-rms", 0.0),
        "example:speech": ("example:aed-check", .75), "example:singing": ("example:aed", .5),
        "example:music": ("example:aed-check", .75), "speech": ("example:aed-check", .875),
        "singing": ("example:aed", .5), "music": ("example:aed-check", .875),
        "other": ("example:aed-check", .75),
    }

    changed = deepcopy(base)
    changed["passes"][1]["uncovered"] = [{"start": 0, "end": 320}]
    next(s for s in changed["passes"][2]["states"] if s["label"] == "singing")["state"] = "uncertain"
    detected, _ = observe(changed)
    assert (detected.classification, detected.selection) == (Classification.UNKNOWN, Selection.SELECTED)

    changed = deepcopy(base)
    for p in changed["passes"][1:]:
        next(s for s in p["states"] if s["label"] == "speech")["state"] = "not-requested"
    detected, _ = observe(changed)
    assert detected.classification is Classification.UNKNOWN

    changed = deepcopy(base)
    aed = changed["passes"][1]
    aed["options"]["values"]["classes"] = [c for c in aed["options"]["values"]["classes"] if c["label"] != "singing"]
    next(s for s in aed["states"] if s["label"] == "singing")["state"] = "not-requested"
    detected, _ = observe(changed)
    assert detected.classification is Classification.SPEECH

    changed = deepcopy(base)
    aed = changed["passes"][1]
    aed["track"] = track(fixture, "aed-short-columns.track", columns[:1], [(.25,), (.25,)])
    paths[aed["track"]["path"]] = fixture / aed["track"]["path"]
    detected, _ = observe(changed)
    assert detected.classification is Classification.UNKNOWN



    no_active = deepcopy(base)
    no_active["partition"][0]["labels"] = []
    for state in ("present", "uncertain", "not-requested"):
        changed = deepcopy(no_active)
        for detector in changed["passes"][1:]:
            next(row for row in detector["states"] if row["label"] == "speech")["state"] = state
        _, labels = observe(changed)
        assert labels.get("speech") == (("example:aed-check", .75) if state != "not-requested" else None)
        assert labels["example:speech"] == ("example:aed-check", .75)

    tie = deepcopy(base)
    tie["partition"][0]["labels"][-1].update(mean=.25, maximum=.25)
    _, labels = observe(tie)
    assert labels["other"] == ("phonotope:energy-rms", .25)

    missing_family = deepcopy(no_active)
    for detector in missing_family["passes"][1:]:
        detector["options"]["values"]["classes"] = [
            column for column in detector["options"]["values"]["classes"] if column["label"] != "singing"
        ]
    missing, _ = observe(missing_family)
    assert missing.classification is Classification.UNKNOWN

    completed_track = deepcopy(no_active)
    completed_track["partition"] = [
        {"span": {"start": start, "end": end}, "labels": []} for start, end in ((0, 160), (160, 320))
    ]
    for detector in completed_track["passes"][1:]:
        detector["frame_grid"]["origin_samples"] = 160
        native = track(fixture, f"{detector['id']}-late.track", columns, [(.75, .5, .5)])
        detector["track"] = native
        paths[native["path"]] = fixture / native["path"]
    try:
        shifted = _map(paths, completed_track, reference, ())
    except (AttributeError, IndexError, KeyError, ValueError) as error:
        pytest.fail(f"Detector cells claimed semantic scores without native frame evidence: {error}")
    assert [region.classification for region in shifted.regions] == [Classification.UNKNOWN, Classification.SPEECH]
    assert [label.label for label in shifted.regions[0].labels if label.detector.package.startswith("example:")] == []

    distinct = deepcopy(no_active)
    for index, detector in enumerate(distinct["passes"][1:]):
        column = columns[index]
        detector["options"]["values"]["classes"] = [
            item for item in detector["options"]["values"]["classes"] if item["label"] == column["label"]
        ]
        measured = track(fixture, f"{detector['id']}-single.track", [column], [(.5,), (.5,)])
        detector["track"] = measured
        paths[measured["path"]] = fixture / measured["path"]
    assert observe(distinct)[0].classification is Classification.SPEECH


def test_detector_trusted_spans_require_whole_observed_vocal_cells():
    from copy import deepcopy
    from depose.phonotope import _intersect_ranges, _trusted_spans, _vocal_reference

    assert _intersect_ranges([(0, 1), (2, 4), (7, 9)], [(1, 3), (4, 7), (8, 9)]) == [(2, 3), (8, 9)]

    def state(label, status, start, end):
        return {"label": label, "state": status, "span": {"start": start, "end": end}}

    grid = {"origin_samples": 1, "hop_samples": 2, "window_samples": 3, "tail": "partial"}
    metadata = {"path": "vocal.bin", "frames": 6, "columns": [{"label": "speech"}, {"label": "singing"}]}
    p = {"id": "aed", "frame_grid": grid, "track": metadata, "outcome": {"status": "succeeded"},
         "states": [
             state("speech", "uncertain", 0, 2), state("speech", "present", 2, 7),
             state("speech", "absent", 7, 12),
             state("singing", "absent", 0, 6), state("singing", "not-evaluated", 6, 7),
             state("singing", "present", 7, 12),
         ],
         "uncovered": [{"start": 8, "end": 9}]}
    expected = [{"start": 3, "end": 5}, {"start": 9, "end": 12}]
    try:
        spans = _trusted_spans(p, 12)
    except (TypeError, ValueError) as error:
        pytest.fail(f"Qualified detector frame geometry was refused: {error}")
    assert spans == expected
    music = state("music", "present", 0, 12)
    only_music = [state(label, "uncertain", 0, 12) for label in ("speech", "singing")] + [music]
    assert _trusted_spans({**p, "states": only_music, "uncovered": []}, 12) == []
    assert _trusted_spans({**p, "outcome": {"status": "failed"}}, 12) == []

    change = deepcopy(p)
    change["states"] = [state("speech", "present", 0, 5), state("speech", "absent", 5, 12),
                        state("singing", "absent", 0, 12)]
    change["uncovered"] = []
    assert _trusted_spans(change, 12) == [{"start": 1, "end": 12}]

    reference = SimpleNamespace(samples=12, sample_rate=16000)
    assert _vocal_reference(None, reference, {}) is None
    assert _vocal_reference({**p, "track": None}, reference, {}) is None
    for label in ("speech", "singing"):
        restricted = {**metadata, "columns": [{"label": label}]}
        assert _vocal_reference({**p, "track": restricted}, reference, {}) is None
    bound = {"path": "files/retained.bin"}
    assert _vocal_reference(p, reference, {"vocal.bin": bound}) == {
        "schema": "phonotope-vocal-track/1", "pass_id": "aed", "track": metadata, "reference": bound,
        "frame_grid": grid, "samples": 12, "sample_rate": 16000, "trusted_spans": expected,
    }


def test_detector_invocation_preserves_exact_process_and_integrity_decisions():
    from subprocess import CalledProcessError, CompletedProcess, TimeoutExpired

    from depose.domain import json_bytes
    from depose.local.assets import LocalError
    from depose.phonotope import _invoke

    summary = {"manifest_sha256": "a" * 64, "evidence_sha256": "b" * 64, "samples": 16000, "passes": 2}

    def invoke(operation, body, *, exit_code=0, expires=False, execution=None):
        argv = [operation, "--json"]

        def run(args, *, timeout):
            assert args == argv and timeout == 180
            if expires:
                raise TimeoutExpired(argv, timeout)
            if exit_code:
                raise CalledProcessError(exit_code, argv, output=body)
            return CompletedProcess(argv, 0, body)

        return _invoke(SimpleNamespace(run=run), argv, operation, 1800, execution=execution)

    execution = {}
    ok = {"schema": "phonotope-cli/1", "status": "ok", "operation": "verify", "result": summary}
    assert invoke("verify", json_bytes(ok), execution=execution) == summary
    assert execution == {"verify": {"status": "ok", "exit_code": 0}}

    recoverable = {"code": "published-unsynced", "message": "Synthetic fsync refusal", "exit_code": 8}
    published = {**ok, "status": "published-unsynced", "operation": "detect", "error": recoverable}
    assert invoke("detect", json_bytes(published), exit_code=8, execution=execution) == summary
    assert execution["detect"] == {"status": "published-unsynced", "exit_code": 8, "error": recoverable}

    def failure(code, *, operation="verify", exit_code=5, reported=None):
        error = {"code": code, "message": "synthetic failure", "exit_code": exit_code if reported is None else reported}
        return json_bytes({"schema": "phonotope-cli/1", "status": "error", "operation": operation, "error": error})

    rejected = (
        (b"", 0, True, "regions-failed", "timed out after 180 seconds"),
        (b"{ malformed", 5, False, "regions-failed", "no valid error envelope"),
        (failure("other", reported=7), 5, False, "regions-failed", "exit status differs from its error envelope"),
        (failure("unrecognized", exit_code=8), 8, False, "regions-failed", "failed (unrecognized)"),
        (failure("arguments"), 5, False, "regions-unavailable", "does not support the detection interface"),
        (failure("asset-integrity"), 5, False, "regions-unavailable", "embedded assets are corrupt"),
        (failure("metadata-limit"), 5, False, "regions-unavailable", "exceeds the per-input limit"),
        (failure("provider-unavailable"), 5, False, "regions-unavailable", "CPU execution provider is unavailable"),
    )
    for body, status, expires, code, detail in rejected:
        with pytest.raises((LocalError, AttributeError, NameError, TypeError)) as caught:
            invoke("verify", body, exit_code=status, expires=expires)
        assert type(caught.value) is LocalError
        assert caught.value.code == code and detail in caught.value.detail

    for code in ("digest-mismatch", "sample-count-mismatch", "unsupported-format",
                 "invalid-json", "invalid-contract", "integrity"):
        with pytest.raises((ValueError, LocalError)) as refused:
            invoke("verify", failure(code), exit_code=5)
        assert type(refused.value) is ValueError
        assert str(refused.value) == f"phonotope refused input or evidence integrity ({code})"


def test_detector_wire_distinguishes_invalid_shape_from_incompatible_version():
    from depose.local.assets import LocalError
    from depose.phonotope import _json

    shape = {"schema": {"example.detector/1"}, "value": int}
    assert _json(b'{"schema":"example.detector/1","value":1}', shape) == {"schema": "example.detector/1", "value": 1}
    try:
        plain = _json(b'{"value":1}', {"value": int})
    except (KeyError, TypeError, ValueError) as error:
        pytest.fail(f"Qualified detector document without a version field was refused: {error}")
    assert plain == {"value": 1}
    with pytest.raises(LocalError, match="Unsupported phonotope contract example.detector/2"):
        _json(b'{"schema":"example.detector/2","value":1}', shape)
    for body in (b"[]", b'{"schema":4,"value":1}', b'{"schema":null,"value":1}',
                 b'{"schema":"other.detector/2","value":1}'):
        with pytest.raises((AttributeError, TypeError, ValueError)) as error:
            _json(body, shape)
        assert type(error.value) is ValueError and "example.detector/1 contract mismatch" in str(error.value)


def test_detector_rejects_each_mismatched_input_coordinate_before_mapping():
    from depose.domain import SampleClock
    from depose.phonotope import _identity

    reference = SimpleNamespace(samples=16000, sample_rate=16000, clock=SampleClock(0, 1 / 16000),
                                content=SimpleNamespace(sha256="ab" * 32))
    good = {"samples": 16000, "sample_rate": 16000, "format": "s16le-mono",
            "pcm_sha256": "ab" * 32, "clock": reference.clock.to_dict()}
    _identity(good, reference)
    for change in ({"samples": 16001}, {"sample_rate": 8000}, {"format": "f32le-mono"}):
        with pytest.raises(ValueError, match="input identity or clock differs"):
            _identity({**good, **change}, reference)


def test_detector_file_reader_preserves_the_exact_logical_limit(tmp_path):
    from depose.phonotope import MANIFEST, _document

    body = b'{"schema":"phonotope-bundle/1","files":[]}'
    limit = 64 * 1024 * 1024
    path = tmp_path / "manifest.json"
    with path.open("wb") as output:
        output.write(body)
        padding = b" " * (1024 * 1024)
        for _ in range(63):
            output.write(padding)
        output.write(padding[len(body):])
    try:
        stored, document = _document(path, MANIFEST)
    except ValueError as error:
        pytest.fail(f"A valid detector document at the exact limit was refused: {error}")
    assert len(stored) == limit and document == json.loads(body)
    del stored
    with path.open("ab") as output:
        output.write(b" ")
    with pytest.raises(ValueError, match="document exceeds contract limit"):
        _document(path, MANIFEST)


def test_detector_profile_distinguishes_successful_learned_passes_from_energy(tmp_path):
    from subprocess import CompletedProcess

    from depose.domain import IdKind, OpaqueId, Reference, SampleClock, Sha256
    from depose.phonotope import PhonotopeRegionsAdapter
    from depose.stage_tools import ByteObservation
    from support.evidence import writer
    from support.phonotope_fixture import canonical, summary

    samples, sample_rate = 80_001, 16_000
    pcm = tmp_path / "reference.pcm"
    pcm.write_bytes(b"\0" * (2 * samples))
    reference = SimpleNamespace(path=pcm, samples=samples, sample_rate=sample_rate, duration=samples / sample_rate,
        clock=SampleClock(0, 1 / sample_rate), content=ByteObservation(Sha256.of(pcm.read_bytes()), 2 * samples),
        record=Reference(f"records/{OpaqueId.mint(IdKind.RECORD)}.json"))

    for mode in ("conflict", "wrong-thread-count", "unexpected-accelerator"):
        case = tmp_path / mode
        case.mkdir()

        def run(argv, *, timeout):
            if argv[0] == "detect":
                detected = Path(argv[argv.index("--out") + 1])
                descriptor = {"samples": int(argv[argv.index("--samples") + 1]), "sample_rate": sample_rate,
                    "format": "s16le-mono", "pcm_sha256": argv[argv.index("--sha256") + 1],
                    "clock": json.loads(argv[argv.index("--clock") + 1])}
                bundle(detected, descriptor, mode)
            else:
                assert argv[0] == "verify"
                detected = Path(argv[1])
            return CompletedProcess(argv, 0, stdout=canonical({
                "schema": "phonotope-cli/1", "status": "ok", "operation": argv[0], "result": summary(detected),
            }))

        pinned = SimpleNamespace(identity={"version": "phonotope 2026.10.5"}, run=run)
        with writer(case / "published") as output:
            def observe():
                return PhonotopeRegionsAdapter().classify(reference, pinned, work_directory=case, writer=output,
                                                         options={"device": "cpu", "threads": 1})

            if mode == "conflict":
                options = observe().options
                assert [item["options"]["kind"] for item in options["passes"]] == ["energy", "detector"]
                assert {name: Path(ref["path"]).suffix for name, ref in options["bundle"]["files"].items()} == {
                    "energy.track": ".track", "aed.track": ".track", "evidence.json": ".json", "partition.json": ".json"}
            else:
                with pytest.raises(ValueError, match="execution profile differs from request"):
                    observe()


def test_phonotope_detect_runs_in_local_scratch_and_retains_vocal_track(tmp_path):
    from subprocess import CompletedProcess

    from depose.domain import IdKind, OpaqueId, Reference, SampleClock, Sha256
    from depose.phonotope import PhonotopeRegionsAdapter
    from depose.pipeline.retention import retain
    from depose.stage_tools import ByteObservation
    from support.evidence import writer
    from support.phonotope_fixture import canonical, summary

    samples, sample_rate = 80_001, 16_000
    pcm = tmp_path / "reference.pcm"
    pcm.write_bytes(b"\0" * (2 * samples))
    reference = SimpleNamespace(
        path=pcm,
        samples=samples,
        sample_rate=sample_rate,
        duration=samples / sample_rate,
        clock=SampleClock(0, 1 / sample_rate),
        content=ByteObservation(Sha256.of(pcm.read_bytes()), 2 * samples),
        record=Reference(f"records/{OpaqueId.mint(IdKind.RECORD)}.json"),
    )
    work = tmp_path / "remote-work"
    work.mkdir()
    detect_outs = []

    def run(argv, *, timeout):
        if argv[0] == "detect":
            detected = Path(argv[argv.index("--out") + 1])
            detect_outs.append(detected)
            descriptor = {
                "samples": int(argv[argv.index("--samples") + 1]),
                "sample_rate": sample_rate,
                "format": "s16le-mono",
                "pcm_sha256": argv[argv.index("--sha256") + 1],
                "clock": json.loads(argv[argv.index("--clock") + 1]),
            }
            bundle(detected, descriptor, "conflict")
        else:
            assert argv[0] == "verify"
            detected = Path(argv[1])
        return CompletedProcess(
            argv,
            0,
            stdout=canonical(
                {
                    "schema": "phonotope-cli/1",
                    "status": "ok",
                    "operation": argv[0],
                    "result": summary(detected),
                }
            ),
        )

    pinned = SimpleNamespace(identity={"version": "phonotope 2026.10.5"}, run=run)
    with writer(tmp_path / "published") as output:
        speech_map, vocal_path = retain(
            output,
            PhonotopeRegionsAdapter().observe(
                reference,
                pinned,
                work_directory=work,
                options={"device": "cpu", "threads": 1},
            ),
        )
    assert len(detect_outs) == 1
    assert not detect_outs[0].is_relative_to(work)
    assert not detect_outs[0].parent.exists()
    assert vocal_path is not None
    assert vocal_path.is_relative_to(work)
    assert vocal_path.is_file()
    assert vocal_path.stat().st_size > 0
    assert speech_map.options["vocal_evidence"]["track"]["path"] == "aed.track"
