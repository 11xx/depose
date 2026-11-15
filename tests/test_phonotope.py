import json
from types import SimpleNamespace
from dataclasses import replace
from pathlib import Path
import pytest
from ai_transcribe.evidence import read_bytes
from ai_transcribe.domain import ErrorCode, Processing, Selection
from ai_transcribe.evidence import verify_bundle
from ai_transcribe.convert import convert
from ai_transcribe.region_pass import PhonotopeRegionsAdapter
from ai_transcribe.surface import provide
from support.media_stages import FakeTools
from support.provider_list import install_assets
from support.provider_surface import fake_worker, records
from support.phonotope_fixture import bundle
from support.phonotope import executable, detection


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


def test_intact_historical_bundle_is_readable_without_reingestion(context, tmp_path):
    from ai_transcribe.domain import ReferenceIntegrity
    from ai_transcribe.everyday import _records
    from ai_transcribe.enrich import enrich
    from ai_transcribe.surface import job_result
    from support.historical_phonotope_fixture import HistoricalAdapter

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
