from ai_transcribe.pipeline.effects import publish_bytes
from ai_transcribe.pipeline.retention import retain
from ai_transcribe.domain import Sha256

from math import gcd
import struct

import pytest

from ai_transcribe.acquire import acquire_local
from ai_transcribe.domain import (Classification, IdKind,
                                 OpaqueId, Producer, RegionLabel, Selection, SpeechMap, SpeechRegion)
from ai_transcribe.evidence import EvidenceWriter
from ai_transcribe.prepare import prepare_audio
from ai_transcribe.region_policy import RegionPolicy
from ai_transcribe.regions import RegionSegmenter
from ai_transcribe.segment import segment_audio
from support.media_stages import FakeTools


DETECTOR = Producer("example-detector", "1")


@pytest.fixture
def audio(tmp_path):
    source = tmp_path / "example.webm"
    source.write_bytes(b"example audio")
    tools = FakeTools(duration=100)
    with EvidenceWriter(tmp_path / "bundle", job_id=OpaqueId.mint(IdKind.JOB), producer=DETECTOR) as writer:
        acquired = acquire_local(source, writer, runner=tools)
        prepared = prepare_audio(acquired, writer, work_directory=tmp_path, runner=tools)
        yield prepared, writer
        prepared.close()


def region_map_stage(reference, cells, *, aggregation="maximum", keep_track=False, track_path=None):
    regions, runs, start = [], [], 0
    hop = gcd(160, *(round(end * reference.sample_rate) for end, scores, classification in cells))
    for end, scores, classification in cells:
        labels = tuple(RegionLabel(label, DETECTOR, score) for label, score in scores.items())
        regions.append(SpeechRegion(OpaqueId.mint(IdKind.RECORD), start, end, classification,
                                    Selection.SELECTED, "detector observation", labels))
        runs.append({"first_frame": round(start * reference.sample_rate) // hop,
                     "end_frame": round(end * reference.sample_rate) // hop,
                     "speech": struct.unpack("<f", struct.pack("<f", scores.get("speech", 0)))[0],
                     "singing": struct.unpack("<f", struct.pack("<f", scores.get("singing", 0)))[0],
                     "trusted": {"speech", "singing"} <= scores.keys() and classification is not Classification.UNKNOWN})
        start = end
    evidence, refs = None, (reference.record,)
    if keep_track and aggregation == "maximum":
        def chunks():
            yield b"PHTRK001" + struct.pack("<I", 2)
            for run in runs:
                row = struct.pack("<ff", run["speech"], run["singing"])
                for first in range(run["first_frame"], run["end_frame"], 4096):
                    count = min(4096, run["end_frame"] - first)
                    yield struct.pack("<QI", first, count)
                    yield row * count
        body = b"".join(chunks())
        retained = yield from publish_bytes(body, extension="track", role="synthetic-vocal-track")
        if track_path is not None:
            track_path.write_bytes(body)
        evidence = {"schema": "phonotope-vocal-track/1", "pass_id": "aed", "samples": reference.samples,
                    "sample_rate": reference.sample_rate, "reference": retained.to_dict(),
                    "frame_grid": {"origin_samples": 0, "hop_samples": hop, "window_samples": hop, "tail": "partial"},
                    "track": {"path": "example.track", "frames": runs[-1]["end_frame"],
                              "bytes": len(body), "sha256": str(Sha256.of(body)),
                              "columns": [{"label": label, "native_name": "example:" + label,
                                           "kind": "sigmoid-uncalibrated"} for label in ("speech", "singing")]},
                    "trusted_spans": [{"start": r["first_frame"] * hop, "end": r["end_frame"] * hop}
                                      for r in runs if r["trusted"]]}
        refs = (*refs, retained)
    return SpeechMap(OpaqueId.mint(IdKind.SEGMENTATION), reference.duration, DETECTOR,
                     refs, tuple(regions), {"score_aggregation": aggregation, "vocal_evidence": evidence})


def region_map(reference, cells, *, aggregation="maximum", writer=None):
    stage = region_map_stage(reference, cells, aggregation=aggregation, keep_track=writer is not None)
    if writer is not None:
        return retain(writer, stage)
    with pytest.raises(StopIteration) as finished:
        next(stage)
    return finished.value.value


class MapSegmenter:
    def __init__(self, speech_map):
        self.speech_map = speech_map

    def segment(self, reference):
        return self.speech_map


def selected(audio, cells, *, policy=None, aggregation="maximum"):
    reference, writer = audio
    detected = segment_audio(reference, writer, segmenter=MapSegmenter(region_map(reference, cells, aggregation=aggregation, writer=writer)))
    policy = policy or RegionPolicy(mode="gate")
    return segment_audio(reference, writer, segmenter=RegionSegmenter(detected, policy))


def low(end, speech=.01, singing=.02, music=.95):
    return end, {"speech": speech, "singing": singing, "music": music}, Classification.NON_SPEECH


def vocal(end, *, singing=False):
    return end, {"speech": .01 if singing else .9, "singing": .9 if singing else .01}, Classification.SPEECH
