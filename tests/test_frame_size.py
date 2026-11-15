import json
import os
import struct
import subprocess

import numpy as np
import pytest

from ai_transcribe.acquire import acquire_local
from ai_transcribe.domain import EngineLimits, IdKind, OpaqueId, Producer, ProviderFailure
from ai_transcribe.evidence import EvidenceWriter, verify_bundle
from ai_transcribe.phonotope import _bundle, _map
from ai_transcribe.prepare import prepare_audio
from ai_transcribe.region_policy import RegionPolicy
from ai_transcribe.regions import RegionSegmenter
from ai_transcribe.segment import bound_plan, plan_chunks, segment_audio
from support.frame_parity_fixture import synthetic_bundle, write_documents
from support.phonotope_fixture import summary, track
from support.media_stages import FakeTools
from support.regions import MapSegmenter, low, selected

PRODUCER = Producer("example", "1")


def test_synthetic_hour_keeps_region_and_plan_records_compact(tmp_path, command_timeout):
    source = tmp_path / "example.webm"
    source.write_bytes(b"synthetic audio")
    tools = FakeTools(duration=3600)
    with EvidenceWriter(tmp_path / "media", job_id=OpaqueId.mint(IdKind.JOB), producer=PRODUCER) as writer:
        acquired = acquire_local(source, writer, runner=tools)
        reference = prepare_audio(acquired, writer, work_directory=tmp_path, runner=tools)
        try:
            directory = tmp_path / "native"
            synthetic_bundle(directory, {"samples": reference.samples})
            evidence = json.loads((directory / "evidence.json").read_bytes())
            evidence["input"].update(pcm_sha256=str(reference.content.sha256), clock=reference.clock.to_dict())
            aed = evidence["passes"][1]
            count = aed["track"]["frames"]
            indices = np.arange(count)
            speech = (.001 + indices % 997 / 100000).astype(np.float32)
            singing = (.015 + indices % 997 / 200000).astype(np.float32)
            speech[[90000, 180000, 270000]] = .43
            rows = np.column_stack((speech, singing, np.ones(count, dtype=np.float32)))
            aed["track"] = track(directory, "aed.track", aed["track"]["columns"], rows)
            write_documents(directory, evidence)
            if os.environ.get("PHONOTOPE_BIN"):
                checked = subprocess.run([os.environ["PHONOTOPE_BIN"], "verify", str(directory), "--json"],
                                         capture_output=True, text=True, timeout=command_timeout)
                assert checked.returncode == 0, checked.stdout + checked.stderr
            verified, _, members = _bundle(directory, summary(directory), reference)
            retained = {member["path"]: writer.add_file(directory / member["path"], extension="track"
                        if member["role"] == "track" else "json", role="synthetic-" + member["role"])
                        for member in members}
            refs = {name: ref.to_dict() for name, ref in retained.items()}
            paths = {name: writer.directory / ref.path for name, ref in retained.items()}
            detected_map = _map(paths, verified, reference, tuple(retained.values()), track_references=refs)
            detected = segment_audio(reference, writer, segmenter=MapSegmenter(detected_map))
            records = [detected.record]
            vocal = np.maximum(speech, singing)
            for mode in ("observe", "gate"):
                regions = segment_audio(reference, writer,
                    segmenter=RegionSegmenter(detected, RegionPolicy(mode=mode), {}))
                assert "vocal_evidence" not in regions.speech_map.options
                cells = regions.speech_map.options["vocal_track"]
                assert len(cells) == 7
                assert [c["decision"] for c in cells] == ["trusted-low", "trusted-high"] * 3 + ["trusted-low"]
                for span in regions.speech_map.options["would_skip"]:
                    first, last = span["frame_range"]
                    stats = span["vocal_score_statistics"]
                    assert stats["minimum"] == float(vocal[first:last].min())
                    assert stats["maximum"] == float(vocal[first:last].max())
                    assert stats["mean"] == pytest.approx(vocal[first:last].astype(np.float64).mean())
                plan = plan_chunks(reference, regions, writer, limits=EngineLimits(PRODUCER, max_input_seconds=35))
                bounded = bound_plan(reference, plan, writer, max_input_seconds=20)
                repeated = bound_plan(reference, bounded, writer, max_input_seconds=10)
                for planned in (plan, bounded, repeated):
                    assert "vocal_track" not in planned.plan.options
                    assert planned.plan.options["vocal_track_reference"] == regions.record.to_dict()
                records.extend((regions.record, plan.record, bounded.record, repeated.record))
            sizes = [(writer.directory / record.path).stat().st_size for record in records]
            assert max(sizes) < 200_000
            assert sum(sizes) < 500_000
            writer.finish()
            assert verify_bundle(writer.directory) == ()
        finally:
            reference.close()


def test_bound_plan_checks_the_referenced_region_record_digest(audio):
    reference, writer = audio
    regions = selected(audio, [low(100)], policy=RegionPolicy(mode="observe"))
    plan = plan_chunks(reference, regions, writer, limits=EngineLimits(PRODUCER, max_input_seconds=35))
    path = writer.directory / regions.record.path
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ProviderFailure, match="differs from its digest"):
        bound_plan(reference, plan, writer, max_input_seconds=20)


def test_planning_rechecks_the_native_sidecar_digest(audio):
    reference, writer = audio
    from support.regions import region_map
    detected_map = region_map(reference, [low(100)], writer=writer)
    detected = segment_audio(reference, writer, segmenter=MapSegmenter(detected_map))
    path = writer.directory / detected_map.options["vocal_evidence"]["reference"]["path"]
    body = bytearray(path.read_bytes())
    struct.pack_into("<f", body, 24, .1)
    path.write_bytes(body)
    with pytest.raises(ValueError, match="native track digest differs"):
        RegionSegmenter(detected, RegionPolicy(mode="gate"), {}).segment(reference)
