import struct
import pytest
from ai_transcribe.domain import EngineLimits, ProviderFailure
from ai_transcribe.region_policy import RegionPolicy
from ai_transcribe.regions import RegionSegmenter
from ai_transcribe.segment import bound_plan, plan_chunks, segment_audio
from support.regions import MapSegmenter, low, selected
from support.frame_size import PRODUCER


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
