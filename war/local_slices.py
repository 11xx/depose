"""Common sample windows and independently clipped scoring annotations."""
from __future__ import annotations

import re
import wave
from dataclasses import replace

from ai_transcribe.domain import EvidenceRecord, IdKind, OpaqueId, Processing, Producer, SampleClock, Status
from ai_transcribe.segment import FixedSegmenter, minimum_samples
from ai_transcribe.stage_tools import import_file, observe, record

from local_corpus import number


def recording_windows(corpus, settings, *, cloud=False):
    slices = settings.get("slices", {})
    if not isinstance(slices, dict) or set(slices) - {c["id"] for c in corpus["recordings"]}:
        raise ValueError("slices must map recording IDs to window selections")
    result = []
    identifiers = set()
    for clip in corpus["recordings"]:
        selection = slices.get(clip["id"])
        if selection is None:
            selection = {"first_seconds": 300} if cloud and not set(clip.get("tags", [])) & {
                "music", "silence-control"} else {"whole": True}
        if not isinstance(selection, dict) or len(selection) != 1:
            raise ValueError("a slice selects whole, first_seconds or windows")
        if selection.get("whole") is True:
            windows = [{"id": None, "start": 0, "end": clip["duration"]}]
        elif "first_seconds" in selection:
            seconds = number(selection["first_seconds"], "first_seconds", positive=True)
            windows = [{"id": None, "start": 0, "end": min(seconds, clip["duration"])}]
        elif "windows" in selection and isinstance(selection["windows"], list) and selection["windows"]:
            windows = selection["windows"]
        else:
            raise ValueError("a slice selects whole=true, first_seconds or nonempty windows")
        previous = 0
        for window in windows:
            if not isinstance(window, dict) or set(window) != {"id", "start", "end"}:
                raise ValueError("windows require id, start and end")
            name = window["id"]
            if name is not None and (not isinstance(name, str) or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,39}", name)):
                raise ValueError("window IDs must be safe names")
            start, end = number(window["start"], "window start"), number(window["end"], "window end")
            if not previous <= start < end <= clip["duration"]:
                raise ValueError("windows must be ordered, disjoint and inside the recording")
            previous = end
            identifier = clip["id"] + ("--" + name if name else "")
            if identifier in identifiers:
                raise ValueError("slice recording IDs must be unique")
            identifiers.add(identifier)
            result.append({**clip, "id": identifier, "recording_id": clip["id"],
                           "slice": {"id": name, "start": start, "end": end},
                           "source_duration": clip["duration"]})
    return result


def clip_annotations(clip, start, end):
    omitted, references, boundaries = [], [], []
    for span in clip.get("word_boundaries", []):
        if span["start"] < end and span["end"] > start:
            boundaries.append({**span, "start": max(start, span["start"]), "end": min(end, span["end"]),
                "words": [{**w, "start": max(start, w["start"]), "end": min(end, w["end"])}
                          for w in span["words"] if start <= (w["start"] + w["end"]) / 2 < end]})
    for span in clip.get("reference_segments", []):
        if span["start"] >= end or span["end"] <= start:
            continue
        if start <= span["start"] and span["end"] <= end:
            references.append(span)
            continue
        words = next((w["words"] for w in clip.get("word_boundaries", [])
                      if w["start"] == span["start"] and w["end"] == span["end"]), None)
        if not span["text"].strip():
            text = ""
        elif words is not None:
            from local_scores import units

            if units(" ".join(w["text"] for w in words), clip["language"]) != units(span["text"], clip["language"]):
                omitted.append(span)
                continue
            text = " ".join(w["text"] for w in words if start <= (w["start"] + w["end"]) / 2 < end)
        else:
            omitted.append(span)
            continue
        references.append({"start": max(start, span["start"]), "end": min(end, span["end"]), "text": text})
    return {**clip, "source_start": start, "duration": end - start, "reference_segments": references,
            "word_boundaries": boundaries, "excluded_partial_references": omitted}


def slice_reference(clip, reference, writer, directory):
    first = round(clip["slice"]["start"] * reference.sample_rate)
    last = min(reference.samples, round(clip["slice"]["end"] * reference.sample_rate))
    if last <= first:
        raise ValueError("slice contains no prepared samples")
    start = reference.clock.offset + first * reference.clock.rate
    end = reference.clock.offset + last * reference.clock.rate
    selected = clip_annotations(clip, start, end)
    selected["slice"] = {**clip["slice"], "first_sample": first, "last_sample": last}
    if first == 0 and last == reference.samples:
        return selected, reference
    path = directory / "slice.wav"
    with wave.open(str(reference.path), "rb") as source, wave.open(str(path), "wb") as target:
        target.setparams(source.getparams())
        source.setpos(first)
        remaining = last - first
        while remaining:
            count = min(remaining, reference.sample_rate * 60)
            target.writeframes(source.readframes(count))
            remaining -= count
    content = observe(path)
    pcm = import_file(writer, path, content, extension="wav", role="reference-pcm")
    path.unlink()
    clock = SampleClock(start, reference.clock.rate)
    evidence = record(writer, EvidenceRecord(OpaqueId.mint(IdKind.RECORD), "preparation",
        Producer("ai-transcribe.benchmark-slice", "1"), {"first_sample": first, "last_sample": last},
        Status(Processing.SUCCEEDED), tuple(ref for ref in (reference.record, reference.retained_record, reference.retained_audio, pcm) if ref),
        {"input": reference.retained_content.to_dict(), "source_pcm": reference.content.to_dict(),
         "output": content.to_dict(), "sample_rate": reference.sample_rate,
         "samples": last - first, "clock": clock.to_dict(), "pcm": pcm.to_dict()}))
    return selected, replace(reference, path=writer.directory.absolute() / pcm.path, content=content,
                             samples=last - first, clock=clock, record=evidence, pcm=pcm, _temporary=None)


def planned_seconds(duration, sample_rate=16000):
    segmenter = FixedSegmenter()
    samples = round(duration * sample_rate)
    bounds = [*range(0, samples, round(segmenter.region_seconds * sample_rate)), samples]
    if len(bounds) > 2 and bounds[-1] - bounds[-2] < minimum_samples(segmenter.min_region_seconds, sample_rate):
        bounds.pop(-2)
    return sum(min(samples, end + sample_rate) - max(0, start - sample_rate)
               for start, end in zip(bounds, bounds[1:])) / sample_rate
