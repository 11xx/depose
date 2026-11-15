import json
from dataclasses import replace
from pathlib import Path
import pytest
from ai_transcribe.evidence import read_bytes
from ai_transcribe.domain import ErrorCode, Processing
from ai_transcribe.evidence import verify_bundle
from ai_transcribe.surface import provide
from support.media_stages import FakeTools
from support.provider_list import install_assets
from support.provider_surface import fake_worker
from support.phonotope_fixture import bundle
from support.phonotope import executable, detection
from ai_transcribe.domain import ResultKind
from ai_transcribe.local.executable import PinnedExecutable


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


@pytest.mark.parametrize("damage", ["identity", "binding", "clock", "reference"])
def test_historical_bundle_verifies_identity_and_member_binding(audio, tmp_path, damage):
    from ai_transcribe.domain import Sha256
    from ai_transcribe.segment import segment_audio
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


def test_generic_segmentation_bundle_options_do_not_claim_phonotope_identity(audio):
    from ai_transcribe.segment import FixedSegmenter, segment_audio
    from support.regions import MapSegmenter

    reference, writer = audio
    source = replace(FixedSegmenter().segment(reference), options={"bundle": {"opaque": "example"}})
    segment_audio(reference, writer, segmenter=MapSegmenter(source))
    writer.finish()
    assert verify_bundle(writer.directory) == ()


@pytest.mark.landing_cases("digest", "clock", "producer-version", "verify-failure")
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


@pytest.mark.landing_cases("published-unsynced-None", "published-unsynced-verify-failure-invalid-request", "published-unsynced-exit-mismatch-regions-failed")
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
