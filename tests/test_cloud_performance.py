import time
from dataclasses import replace

from ai_transcribe.catalog.presets import OPENROUTER_MAI_2
from ai_transcribe.cloud import OpenRouterEngine, _native
from ai_transcribe.convert import convert, verify_conversion
from ai_transcribe.domain import (Classification, EvidenceRecord, IdKind, OpaqueId, Producer,
                                 RegionLabel, SpeechRegion, Status)
from ai_transcribe.evidence import EvidenceWriter
from ai_transcribe.passes import select_layers
from test_project import end, fixture, projection, start


def test_diarized_response_projection_and_export_have_bounded_runtime(tmp_path):
    plan, speech_map = fixture([Classification.SPEECH])
    interval = replace(plan.chunks[0], core_end=30, input_end=30)
    producer = Producer("example-detector", "1")
    labels = [SpeechRegion(OpaqueId.mint(IdKind.RECORD), i / 20, (i + 1) / 20,
                          Classification.SPEECH, speech_map.regions[0].selection, "Example frame",
                          (RegionLabel("speech", producer, (i + 1) / 601),)) for i in range(600)]
    speech_map = replace(speech_map, duration=30,
                        regions=(replace(speech_map.regions[0], end=30),),
                        options={"label_regions": [r.to_dict() for r in labels]})
    plan = replace(plan, chunks=(interval,), samples=3000)
    segments, words = [], []
    for index in range(40):
        text = [f"token{index}_{word}" + ("." if word == 9 and index % 4 in (2, 3) else "")
                for word in range(10)]
        left = index * .75
        segments.append({"text": " ".join(text), "speaker": index % 2, "start": left, "end": left + .65})
        words.extend({"word": text[word], "start": left + word * .06, "end": left + (word + 1) * .06}
                     for word in range(10))
    raw = {"text": "\n".join(s["text"] for s in segments), "segments": segments, "words": words}
    directory = tmp_path / "bundle"
    job = OpaqueId.mint(IdKind.JOB)
    begin = time.perf_counter()
    assert sum(len(n["words"]) for n in _native(raw, interval)) == 400
    native = OpenRouterEngine(None).native(OPENROUTER_MAI_2, raw, interval, {})
    result = projection(plan, speech_map, [start(interval), *[
        {"record": "segment", "chunk": {"id": interval.id}, "native": n} for n in native], end(interval)])
    assert len(result.utterances) == 20
    assert all(len(u.labels) == 600 for u in result.utterances)
    with EvidenceWriter(directory, job_id=job, producer=producer) as writer:
        writer.add_record(EvidenceRecord(plan.id, "chunk-plan", producer, {}, Status(), (), {"plan": plan.to_dict()}))
        writer.add_record(EvidenceRecord(speech_map.id, "segmentation", producer, {}, Status(), (),
                                        {"speech_map": speech_map.to_dict()}))
        text_ref = writer.add_record(EvidenceRecord(OpaqueId.mint(IdKind.RECORD), "inference", producer, {}, Status()))
        result = replace(result, header=replace(result.header, job_id=job))
        result = select_layers(writer, result, text_ref=text_ref)
        writer.add_projection(result.header, result.records)
        writer.finish()
    for format, name in (("md", "transcript.md"), ("segments-jsonl", "segments.jsonl")):
        output = tmp_path / name
        convert(directory, projection=result.header.id, format=format, output=output)
        assert verify_conversion(directory, output) == ()
    assert time.perf_counter() - begin < 5
