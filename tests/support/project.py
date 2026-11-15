

from ai_transcribe.domain import (ChunkPlan, Classification, EngineLimits,
    IdKind, OpaqueId, PlanInterval, Producer, RegionLabel, SampleClock,
    Selection, Sha256, SpeechMap, SpeechRegion)
from ai_transcribe.project import project


P = Producer("example", "1")


def fixture(classifications=None, selections=None, clock=SampleClock(5, .01)):
    classifications = classifications or [Classification.UNCLASSIFIED] * 2
    selections = selections or [Selection.SELECTED] * len(classifications)
    regions = tuple(SpeechRegion(OpaqueId.mint(IdKind.RECORD), i * 2, (i + 1) * 2,
                                c, s, "example selection", (RegionLabel("music", P, .9),))
                    for i, (c, s) in enumerate(zip(classifications, selections)))
    speech_map = SpeechMap(OpaqueId.mint(IdKind.SEGMENTATION), len(regions) * 2, P, (), regions)
    chunks = tuple(PlanInterval(f"c{i}", r.id, r.start, r.end, max(0, r.start - 1),
                               min(speech_map.duration, r.end + 1)) for i, r in enumerate(regions)
                   if r.selection is Selection.SELECTED)
    plan = ChunkPlan(OpaqueId.mint(IdKind.PLAN), speech_map.id, P, (), {}, EngineLimits(P),
                     Sha256.of(b"example"), 100, len(regions) * 200, clock, chunks)
    return plan, speech_map


def start(chunk):
    return {"record": "chunk-start", "chunk": {"id": chunk.id}, "bounds": chunk.worker_chunk(),
            "sample_start": round(chunk.input_start * 100), "sample_end": round(chunk.input_end * 100)}


def segment(chunk, text=" Example", words=None, **diagnostics):
    return {"record": "segment", "chunk": {"id": chunk.id},
            "native": {"text": text, "start": .25, "end": .75, "words": words, **diagnostics}}


def end(chunk, status="complete"):
    return {"record": "chunk-end", "chunk": {"id": chunk.id}, "status": status}


def projection(plan, speech_map, rows, **kwargs):
    return project(({"record": "audio", "sample_rate": 100}, *rows), plan, speech_map,
                   job_id=OpaqueId.mint(IdKind.JOB), references=(), **kwargs)
