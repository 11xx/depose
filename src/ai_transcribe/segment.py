"""Engine-independent full-duration maps and sample-based chunk planning."""
from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction
from typing import Protocol

from .domain import (ChunkPlan, Classification, EngineLimits, EvidenceRecord, IdKind,
                     OpaqueId, PlanInterval, Processing, Producer, Reference,
                     Selection, Sha256, SpeechMap, SpeechRegion, Status)
from .evidence import EvidenceWriter
from .local.worker import DECODING, WorkerRequest
from .prepare import PreparedAudio
from .stage_tools import invalid, observe, record

PLANNER = Producer("ai-transcribe.chunk-planner", "1")


class Segmenter(Protocol):
    def segment(self, reference: PreparedAudio) -> SpeechMap:
        """Classify every reference sample, retaining labels and selection decisions."""
        ...


@dataclass(frozen=True)
class FixedSegmenter:
    region_seconds: float = 60.0

    def segment(self, reference: PreparedAudio) -> SpeechMap:
        width = _sample_option(self.region_seconds, reference.sample_rate, "region_seconds")
        if width < 1:
            raise invalid("region_seconds", "Fixed regions must contain at least one sample")
        regions = tuple(SpeechRegion(OpaqueId.mint(IdKind.RECORD), start / reference.sample_rate,
                            min(start + width, reference.samples) / reference.sample_rate,
                            Classification.UNCLASSIFIED, Selection.SELECTED,
                            "fixed full-duration selection")
                        for start in range(0, reference.samples, width))
        return SpeechMap(OpaqueId.mint(IdKind.SEGMENTATION), reference.duration,
                         Producer("ai-transcribe.fixed-segmenter", "1"), (reference.record,), regions,
                         {"region_seconds": self.region_seconds, "region_samples": width,
                          "sample_rate": reference.sample_rate})


@dataclass(frozen=True)
class SegmentedAudio:
    speech_map: SpeechMap
    record: Reference
    reference_sha256: Sha256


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
    return SegmentedAudio(speech_map, evidence, reference.content.sha256)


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
        if width < 1:
            raise invalid("engine_limits", "Input limit must allow a core sample plus both padding margins")
        parents.append(parent)
        for child_index, child_start in enumerate(range(start, end, width), 1):
            chunks.append(interval(f"{identifier}.{child_index}", region, child_start,
                                   min(end, child_start + width), identifier))
    plan = ChunkPlan(OpaqueId.mint(IdKind.PLAN), speech_map.id, PLANNER,
                     (reference.record, segmentation.record),
                     {"padding_seconds": padding_seconds, "padding_samples": padding,
                      "subdivision": "left-to-right-core-cap-minus-two-padding-margins",
                      "sample_bounds": "round(seconds*sample_rate)"},
                     limits, reference.content.sha256, reference.sample_rate, reference.samples,
                     reference.clock, tuple(chunks), tuple(parents))
    evidence = record(writer, EvidenceRecord(plan.id, "chunk-plan", plan.producer, plan.options,
        Status(Processing.SUCCEEDED), plan.references, {"plan": plan.to_dict()}))
    return PlannedAudio(plan, evidence)
