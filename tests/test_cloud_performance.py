import time
from dataclasses import replace

from ai_transcribe.catalog.presets import OPENROUTER_MAI_2
from ai_transcribe.cloud import OpenRouterEngine, _native
from ai_transcribe.convert import convert, verify_conversion
from ai_transcribe.domain import (Classification, EvidenceRecord, IdKind, OpaqueId, Producer,
                                 RegionLabel, SpeechRegion, Status)
from ai_transcribe.evidence import EvidenceWriter
from ai_transcribe.passes import select_layers
from support.project import end, fixture, projection, start


def diarized_projection_and_export_cpu_seconds(tmp_path, segment_count):
    """CPU seconds to project, publish and export ten-word diarized segments at 20 detector frames a second."""
    duration, frames = segment_count * .75, segment_count * 15
    plan, speech_map = fixture([Classification.SPEECH])
    interval = replace(plan.chunks[0], core_end=duration, input_end=duration)
    producer = Producer("example-detector", "1")
    labels = [SpeechRegion(OpaqueId.mint(IdKind.RECORD), i / 20, (i + 1) / 20,
                          Classification.SPEECH, speech_map.regions[0].selection, "Example frame",
                          (RegionLabel("speech", producer, (i + 1) / (frames + 1)),)) for i in range(frames)]
    speech_map = replace(speech_map, duration=duration,
                        regions=(replace(speech_map.regions[0], end=duration),),
                        options={"label_regions": [r.to_dict() for r in labels]})
    plan = replace(plan, chunks=(interval,), samples=segment_count * 75)
    segments, words = [], []
    for index in range(segment_count):
        text = [f"token{index}_{word}" + ("." if word == 9 and index % 4 in (2, 3) else "")
                for word in range(10)]
        left = index * .75
        segments.append({"text": " ".join(text), "speaker": index % 2, "start": left, "end": left + .65})
        words.extend({"word": text[word], "start": left + word * .06, "end": left + (word + 1) * .06}
                     for word in range(10))
    raw = {"text": "\n".join(s["text"] for s in segments), "segments": segments, "words": words}
    directory = tmp_path / "bundle"
    job = OpaqueId.mint(IdKind.JOB)
    begin = time.process_time()
    assert sum(len(n["words"]) for n in _native(raw, interval)) == segment_count * 10
    native = OpenRouterEngine(None).native(OPENROUTER_MAI_2, raw, interval, {})
    result = projection(plan, speech_map, [start(interval), *[
        {"record": "segment", "chunk": {"id": interval.id}, "native": n} for n in native], end(interval)])
    assert len(result.utterances) == segment_count // 2
    assert all(len(u.labels) == frames for u in result.utterances)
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
    return time.process_time() - begin


def test_diarized_response_projection_and_export_cost_grows_subquadratically(tmp_path):
    # Process CPU time leaves out waiting on a loaded machine, and a fifth-size run cancels the machine's
    # speed: fivefold input costs at most fivefold when the work is linear and 25-fold when it is quadratic.
    fifth = diarized_projection_and_export_cpu_seconds(tmp_path / "fifth-before", 8)
    full = diarized_projection_and_export_cpu_seconds(tmp_path / "full", 40)
    fifth = min(fifth, diarized_projection_and_export_cpu_seconds(tmp_path / "fifth-after", 8))
    assert full < fifth * 5 ** 1.5
