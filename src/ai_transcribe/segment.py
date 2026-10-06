"""Engine-independent full-duration maps and sample-based chunk planning."""
from __future__ import annotations

import math
from bisect import bisect_right
from dataclasses import dataclass
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
from typing import Protocol

from .domain import (ChunkPlan, Classification, EngineLimits, EvidenceRecord, IdKind,
                     OpaqueId, PlanInterval, Processing, Producer, Reference,
                     Selection, Sha256, SpeechMap, SpeechRegion, Status)
from .evidence import EvidenceWriter
from .phonotope import _regular
from .local.worker import DECODING, WorkerRequest
from .prepare import PreparedAudio
from .stage_tools import invalid, observe, record

MIN_REGION_SECONDS = 2.0

PLANNER = Producer("ai-transcribe.chunk-planner", "1")


class Segmenter(Protocol):
    def segment(self, reference: PreparedAudio) -> SpeechMap:
        """Classify every reference sample, retaining labels and selection decisions."""
        ...


@dataclass(frozen=True)
class FixedSegmenter:
    region_seconds: float = 60.0
    min_region_seconds: float = MIN_REGION_SECONDS

    def segment(self, reference: PreparedAudio) -> SpeechMap:
        width = _sample_option(self.region_seconds, reference.sample_rate, "region_seconds")
        minimum = minimum_samples(self.min_region_seconds, reference.sample_rate)
        if width < minimum:
            raise invalid("region_seconds", "Fixed region width must meet the minimum duration")
        bounds = [*range(0, reference.samples, width), reference.samples]
        if len(bounds) > 2 and bounds[-1] - bounds[-2] < minimum:
            bounds.pop(-2)
        regions = tuple(SpeechRegion(OpaqueId.mint(IdKind.RECORD), start / reference.sample_rate,
                            end / reference.sample_rate,
                            Classification.UNCLASSIFIED, Selection.SELECTED,
                            "fixed full-duration selection")
                        for start, end in zip(bounds, bounds[1:]))
        return SpeechMap(OpaqueId.mint(IdKind.SEGMENTATION), reference.duration,
                         Producer("ai-transcribe.fixed-segmenter", "1"), (reference.record,), regions,
                         {"region_seconds": self.region_seconds, "region_samples": width,
                          "sample_rate": reference.sample_rate, "min_region_seconds": self.min_region_seconds,
                          "min_region_samples": minimum, "short_tail": "merge-into-previous-region"})


@dataclass(frozen=True)
class SegmentedAudio:
    speech_map: SpeechMap
    record: Reference
    reference_sha256: Sha256
    directory: Path | None = None


@dataclass(frozen=True)
class PlannedAudio:
    plan: ChunkPlan
    record: Reference

    def worker_request(self, reference: PreparedAudio, *, language: str | None = "auto") -> WorkerRequest:
        _same_reference(reference, self.plan.reference_sha256, self.plan.samples, self.plan.sample_rate)
        try:
            return WorkerRequest.from_dict({"audio_path": str(reference.path.absolute()), "language": language,
                                           "decoding": dict(DECODING),
                                           "chunks": [chunk.worker_chunk() for chunk in self.plan.chunks]})
        except (ValueError, TypeError) as exc:
            raise invalid("worker_request", "Plan requires valid worker request options") from exc


def segment_audio(reference: PreparedAudio, writer: EvidenceWriter, *,
                  segmenter: Segmenter | None = None) -> SegmentedAudio:
    _same_reference(reference, reference.content.sha256, reference.samples, reference.sample_rate)
    try:
        speech_map = (segmenter if segmenter is not None else FixedSegmenter()).segment(reference)
        if speech_map.duration != reference.duration or reference.record not in speech_map.references:
            raise ValueError("map must cover and reference the prepared audio")
        if len({region.id for region in speech_map.regions}) != len(speech_map.regions):
            raise ValueError("speech region IDs must be unique")
        SpeechMap.from_bytes(speech_map.to_bytes())
        for region in speech_map.regions:
            _bound(region.start, reference)
            _bound(region.end, reference)
    except (ValueError, TypeError, AttributeError) as exc:
        raise invalid("segmentation", "Segmenter must return a full-duration map of the prepared audio") from exc
    _same_reference(reference, reference.content.sha256, reference.samples, reference.sample_rate)
    evidence = record(writer, EvidenceRecord(speech_map.id, "segmentation", speech_map.producer,
        speech_map.options, Status(Processing.SUCCEEDED), speech_map.references,
        {"speech_map": speech_map.to_dict(), "reference_pcm": reference.content.to_dict(),
         "samples": reference.samples, "sample_rate": reference.sample_rate}))
    return SegmentedAudio(speech_map, evidence, reference.content.sha256, writer.directory)


def _same_reference(reference, digest, samples, sample_rate):
    if (str(reference.content.sha256) != str(digest) or reference.samples != samples
            or reference.sample_rate != sample_rate or observe(reference.path) != reference.content):
        raise invalid("reference_pcm", "Stage requires the unchanged prepared reference samples")


def _sample_option(seconds: float, sample_rate: int, field: str) -> int:
    if (isinstance(seconds, bool) or not isinstance(seconds, (float, int))
            or not math.isfinite(seconds) or seconds < 0):
        raise invalid(field, "Duration option must be finite and nonnegative")
    samples = seconds * sample_rate
    if not math.isfinite(samples):
        raise invalid(field, "Duration option exceeds the sample clock range")
    return round(samples)


def minimum_samples(seconds: float, sample_rate: int) -> int:
    minimum = _sample_option(seconds, sample_rate, "min_region_seconds")
    if minimum < 1:
        raise invalid("min_region_seconds", "Minimum region duration must contain reference samples")
    return minimum


def partition_samples(start: int, end: int, width: int, minimum: int):
    if width < minimum:
        raise invalid("engine_limits", "Input cap must fit the minimum core duration and padding margins")
    count = (end - start + width - 1) // width
    if end - start < count * minimum:
        raise invalid("engine_limits", "Input cap cannot partition the core without sub-minimum children")
    cursor = start
    for remaining in range(count - 1, -1, -1):
        right = min(cursor + width, end - remaining * minimum)
        yield cursor, right
        cursor = right


def partition_vocal_samples(start, end, width, minimum, track, starts=None):
    if width < minimum:
        raise invalid("engine_limits", "Input cap must fit the minimum core duration and padding margins")
    starts = starts if starts is not None else [cell["start"] for cell in track]
    cursor = start
    while end - cursor > width:
        latest = min(cursor + width, end - minimum)
        candidates = []
        for cell in track[max(0, bisect_right(starts, cursor + minimum) - 1):bisect_right(starts, latest)]:
            if cell["score"] is None:
                continue
            point = min(latest, cell["end"] - 1)
            remaining = end - point
            if (cell["start"] <= point < cell["end"] and
                    remaining >= ((remaining + width - 1) // width) * minimum):
                candidates.append((cell["score"], -point))
        if candidates:
            right = -min(candidates)[1]
        else:
            right = next(partition_samples(cursor, end, width, minimum))[1]
        yield cursor, right
        cursor = right
    if cursor < end:
        yield cursor, end


def _bound(seconds: float, reference: PreparedAudio) -> int:
    sample = round(seconds * reference.sample_rate)
    if not math.isclose(sample, seconds * reference.sample_rate, abs_tol=1e-6, rel_tol=0):
        raise invalid("segmentation", "Speech region bounds must lie on reference samples")
    return sample


def plan_chunks(reference: PreparedAudio, segmentation: SegmentedAudio, writer: EvidenceWriter, *,
                limits: EngineLimits, padding_seconds: float = 1.0) -> PlannedAudio:
    _same_reference(reference, segmentation.reference_sha256, reference.samples, reference.sample_rate)
    speech_map = segmentation.speech_map
    if speech_map.duration != reference.duration:
        raise invalid("segmentation", "Speech map duration differs from the prepared audio")
    min_seconds = speech_map.options.get("min_region_seconds", MIN_REGION_SECONDS)
    minimum = minimum_samples(min_seconds, reference.sample_rate)
    padding = _sample_option(padding_seconds, reference.sample_rate, "padding_seconds")
    try:
        limits = EngineLimits.from_bytes(limits.to_bytes())
    except (ValueError, TypeError, AttributeError) as exc:
        raise invalid("engine_limits", "Planner requires valid recorded engine limits") from exc
    caps = [reference.samples]
    if limits.max_input_seconds is not None:
        caps.append(int(Fraction(str(limits.max_input_seconds)) * reference.sample_rate))
    if limits.max_input_samples is not None:
        caps.append(limits.max_input_samples)
    cap = min(caps)
    if cap < 1:
        raise invalid("engine_limits", "Engine input limit contains no reference samples")

    def interval(identifier, region, start, end, parent=None):
        return PlanInterval(identifier, region.id, start / reference.sample_rate, end / reference.sample_rate,
                            max(0, start - padding) / reference.sample_rate,
                            min(reference.samples, end + padding) / reference.sample_rate, parent)

    chunks, parents = [], []
    track = speech_map.options.get("vocal_track")
    track_starts = [cell["start"] for cell in track] if track else None
    for index, region in enumerate(speech_map.regions, 1):
        if region.selection is not Selection.SELECTED:
            continue
        start, end = _bound(region.start, reference), _bound(region.end, reference)
        if start >= end:
            raise invalid("segmentation", "Selected region must contain reference samples")
        identifier = f"chunk-{index}"
        parent = interval(identifier, region, start, end)
        if min(reference.samples, end + padding) - max(0, start - padding) <= cap:
            chunks.append(parent)
            continue
        width = cap - 2 * padding
        parents.append(parent)
        partitions = (partition_vocal_samples(start, end, width, minimum, track, track_starts) if track else
                      partition_samples(start, end, width, minimum))
        for child_index, (left, right) in enumerate(partitions, 1):
            chunks.append(interval(f"{identifier}.{child_index}", region, left, right, identifier))
    region_options = {key: speech_map.options[key] for key in ("region_policy", "region_policy_sources")
                      if key in speech_map.options}
    if track:
        region_options["vocal_track_reference"] = segmentation.record.to_dict()
    plan = ChunkPlan(OpaqueId.mint(IdKind.PLAN), speech_map.id, PLANNER,
                     (reference.record, segmentation.record),
                     {"padding_seconds": padding_seconds, "padding_samples": padding,
                      "min_region_seconds": min_seconds, "min_region_samples": minimum,
                      "subdivision": "low-vocal-capped-cores" if speech_map.options.get("vocal_track") else
                                     "left-to-right-capped-cores-with-minimum-tail-reservation",
                      "sample_bounds": "round(seconds*sample_rate)", **region_options},
                     limits, reference.content.sha256, reference.sample_rate, reference.samples,
                     reference.clock, tuple(chunks), tuple(parents))
    evidence = record(writer, EvidenceRecord(plan.id, "chunk-plan", plan.producer, plan.options,
        Status(Processing.SUCCEEDED), plan.references, {"plan": plan.to_dict()}))
    return PlannedAudio(plan, evidence)


def _plan_vocal_track(plan, writer):
    reference = plan.options.get("vocal_track_reference")
    if reference is None:
        if not plan.options.get("vocal_track"):
            return None
        reference = {"path": f"records/{plan.segmentation_id}.json"}
    path = reference["path"]
    artifact = next((a for a in writer.manifest.records if a.path == path), None)
    if artifact is None or path != f"records/{plan.segmentation_id}.json":
        raise invalid("segmentation", "Plan vocal cells must reference its retained region map")
    with _regular(writer.directory / path) as handle:
        body = handle.read()
    if len(body) != artifact.bytes or Sha256.of(body) != artifact.sha256:
        raise invalid("segmentation", "Retained region map differs from its digest")
    evidence = EvidenceRecord.from_bytes(body)
    speech_map = SpeechMap.from_dict(evidence.data["speech_map"])
    if evidence.kind != "segmentation" or speech_map.id != plan.segmentation_id:
        raise invalid("segmentation", "Plan vocal cells must describe its region map")
    return speech_map.options.get("vocal_track")


def bound_plan(reference: PreparedAudio, base: PlannedAudio, writer: EvidenceWriter, *,
               max_input_seconds: float) -> PlannedAudio:
    source = base.plan
    _same_reference(reference, source.reference_sha256, source.samples, source.sample_rate)
    cap = _sample_option(max_input_seconds, source.sample_rate, "max_input_seconds")
    padding = source.options.get("padding_samples", 0)
    minimum = source.options.get("min_region_samples", minimum_samples(MIN_REGION_SECONDS, source.sample_rate))
    chunks, parents = [], list(source.parents)
    track = _plan_vocal_track(source, writer)
    track_starts = [cell["start"] for cell in track] if track else None
    for chunk in source.chunks:
        if round((chunk.input_end - chunk.input_start) * source.sample_rate) <= cap:
            chunks.append(chunk)
            continue
        if chunk.parent_id is None:
            parents.append(chunk)
        first, last = round(chunk.core_start * source.sample_rate), round(chunk.core_end * source.sample_rate)
        partitions = (partition_vocal_samples(first, last, cap - 2 * padding, minimum, track, track_starts) if track else
                      partition_samples(first, last, cap - 2 * padding, minimum))
        for index, (left, right) in enumerate(partitions, 1):
            chunks.append(PlanInterval(f"{chunk.id}.{index}", chunk.region_id,
                left / source.sample_rate, right / source.sample_rate,
                max(0, left - padding) / source.sample_rate, min(source.samples, right + padding) / source.sample_rate,
                chunk.parent_id or chunk.id))
    options = {key: value for key, value in source.options.items() if key != "vocal_track"}
    if track:
        options["vocal_track_reference"] = {"path": f"records/{source.segmentation_id}.json"}
    plan = replace(source, id=OpaqueId.mint(IdKind.PLAN), references=(*source.references, base.record),
                   engine_limits=EngineLimits(PLANNER, max_input_seconds=max_input_seconds),
                   chunks=tuple(chunks), parents=tuple(parents),
                   options={**options, "source_plan_id": str(source.id), "max_input_seconds": max_input_seconds})
    evidence = record(writer, EvidenceRecord(plan.id, "chunk-plan", PLANNER, plan.options, Status(Processing.SUCCEEDED),
                                           plan.references, {"plan": plan.to_dict()}))
    return PlannedAudio(plan, evidence)
