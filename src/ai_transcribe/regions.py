"""Consumer-owned selection over an independently attributed region partition."""
from __future__ import annotations

from dataclasses import dataclass, replace
from bisect import bisect_left, bisect_right
from pathlib import Path
import struct

from .domain import Classification, IdKind, OpaqueId, Producer, Selection, SpeechMap, SpeechRegion
from .region_policy import RegionPolicy
from .phonotope import _native_rows
from .segment import FixedSegmenter, SegmentedAudio, _bound, _sample_option

PRODUCER = Producer("ai-transcribe.region-policy", "1")


def _vocal_rows(detected):
    evidence = detected.speech_map.options["vocal_evidence"]
    if detected.directory is None:
        raise ValueError("native vocal evidence requires its bundle directory")
    relative = Path(evidence["reference"]["path"])
    root = Path(detected.directory).resolve()
    if relative.is_absolute() or ".." in relative.parts or not (root / relative).parent.resolve().is_relative_to(root):
        raise ValueError("native vocal reference must stay inside its bundle")
    columns = [c["label"] for c in evidence["track"]["columns"]]
    speech, singing = columns.index("speech"), columns.index("singing")
    origin, hop = (evidence["frame_grid"][key] for key in ("origin_samples", "hop_samples"))
    spans = evidence["trusted_spans"]
    starts = [s["start"] for s in spans]
    for frame, scores in _native_rows(root / relative, evidence["track"]):
        left, right = origin + frame * hop, min(evidence["samples"], origin + (frame + 1) * hop)
        index = bisect_right(starts, left) - 1
        trusted = index >= 0 and right <= spans[index]["end"]
        yield frame, left, right, max(scores[speech], scores[singing]), trusted


def _frame_track(detected, reference, policy, *, veto=True):
    source = detected.speech_map
    evidence = source.options.get("vocal_evidence")
    if not evidence or evidence.get("schema") != "phonotope-vocal-track/1":
        return []
    if evidence["samples"] != reference.samples or evidence["sample_rate"] != reference.sample_rate:
        raise ValueError("vocal frames must describe the prepared reference")
    origin, hop = (evidence["frame_grid"][key] for key in ("origin_samples", "hop_samples"))
    count = evidence["track"]["frames"]
    unsafe = []
    for region in source.regions:
        if (region.classification is Classification.UNKNOWN or region.selection is Selection.UNKNOWN
                or veto and region.classification is Classification.SPEECH):
            first = max(0, (_bound(region.start, reference) - origin) // hop)
            last = min(count, (_bound(region.end, reference) - origin + hop - 1) // hop)
            if first < last:
                if unsafe and first <= unsafe[-1][1]:
                    unsafe[-1] = (unsafe[-1][0], max(last, unsafe[-1][1]))
                else:
                    unsafe.append((first, last))
    unsafe_starts = [a for a, b in unsafe]
    threshold = struct.unpack("<f", struct.pack("<f", policy.vocal_threshold))[0]
    track = []
    for frame, left, right, score, trusted in _vocal_rows(detected):
        index = bisect_right(unsafe_starts, frame) - 1
        vetoed = index >= 0 and frame < unsafe[index][1]
        decision = ("untrusted-or-vetoed" if not trusted or vetoed else
                    "trusted-low" if score < threshold else "trusted-high")
        if track and track[-1]["decision"] == decision:
            cell = track[-1]
            cell.update(end=right, end_frame=frame + 1,
                        minimum=min(cell["minimum"], score), maximum=max(cell["maximum"], score))
        else:
            cell = {"start": left, "end": right, "first_frame": frame, "end_frame": frame + 1,
                    "decision": decision, "minimum": score, "maximum": score}
            track.append(cell)
        cell["score"] = cell["maximum"] if decision != "untrusted-or-vetoed" else None
    return track


def _skip_runs(track, policy, sample_rate):
    threshold = struct.unpack("<f", struct.pack("<f", policy.vocal_threshold))[0]
    minimum = _sample_option(policy.min_skip_seconds, sample_rate, "min_skip_seconds")
    bridge = _sample_option(policy.bridge_seconds, sample_rate, "bridge_seconds")
    padding = _sample_option(policy.padding_seconds, sample_rate, "padding_seconds")
    runs = []
    for cell in track:
        if cell["score"] is None or cell["score"] >= threshold:
            continue
        if runs and runs[-1]["end_frame"] == cell["first_frame"]:
            runs[-1].update(end=cell["end"], end_frame=cell["end_frame"])
        else:
            runs.append({key: cell[key] for key in ("start", "end", "first_frame", "end_frame")})
    return [{"start": run["start"] + padding, "end": run["end"] - padding,
             "candidate_span": {"start": run["start"], "end": run["end"]},
             "candidate_frame_range": [run["first_frame"], run["end_frame"]]}
            for run in runs if run["end"] - run["start"] >= minimum
            and run["end"] - run["start"] > 2 * padding
            and not (run["first_frame"] > 0 and run["end_frame"] < track[-1]["end_frame"]
                     and run["end"] - run["start"] <= bridge)]


def _score_statistics(detected, skipped):
    if not skipped:
        return
    grid = detected.speech_map.options["vocal_evidence"]["frame_grid"]
    origin, hop = grid["origin_samples"], grid["hop_samples"]
    statistics = [{"minimum": 1.0, "maximum": 0.0, "weighted": 0.0, "samples": 0} for _ in skipped]
    index = 0
    for frame, left, right, score, trusted in _vocal_rows(detected):
        while index < len(skipped) and skipped[index]["end"] <= left:
            index += 1
        if index == len(skipped):
            continue
        weight = min(right, skipped[index]["end"]) - max(left, skipped[index]["start"])
        if weight > 0:
            stats = statistics[index]
            stats.update(minimum=min(stats["minimum"], score), maximum=max(stats["maximum"], score),
                         weighted=stats["weighted"] + score * weight, samples=stats["samples"] + weight)
    for span, stats in zip(skipped, statistics):
        span.update(frame_range=[(span["start"] - origin) // hop, (span["end"] - origin + hop - 1) // hop],
                    vocal_score=stats["maximum"],
                    vocal_score_statistics={"minimum": stats["minimum"], "maximum": stats["maximum"],
                        "mean": stats["weighted"] / stats["samples"], "samples": stats["samples"],
                        "weighting": "clipped-hop-samples"})


def _labels(regions):
    labels = {}
    for region in regions:
        for label in region.labels:
            previous = labels.get(label.label)
            if previous is None or label.score > previous.score:
                labels[label.label] = label
    return tuple(labels.values())


@dataclass(frozen=True)
class RegionSegmenter:
    detected: SegmentedAudio | None
    policy: RegionPolicy
    policy_sources: dict
    region_seconds: float = 60.0

    def segment(self, reference):
        fixed = FixedSegmenter(self.region_seconds).segment(reference)
        options = {**fixed.options, "region_policy": self.policy.to_dict(),
                   "region_policy_sources": self.policy_sources, "selection_decider": PRODUCER.to_dict()}
        if self.detected is None or self.policy.mode == "off":
            return replace(fixed, options=options)
        source = self.detected.speech_map
        if source.duration != reference.duration or reference.record not in source.references:
            raise ValueError("region partition must describe the prepared reference")
        for region in source.regions:
            _bound(region.start, reference)
            _bound(region.end, reference)
        refs = (reference.record, self.detected.record)
        starts = [r.start for r in source.regions]

        def overlapping(left, right):
            return source.regions[max(0, bisect_right(starts, left) - 1):bisect_left(starts, right)]

        options.update(label_regions=[region.to_dict() for region in source.regions],
                       active_labels=source.options.get("active_labels", {}),
                       disagreements=source.options.get("disagreements", []),
                       source_segmentation_id=str(source.id))
        track = _frame_track(self.detected, reference, self.policy)
        skipped = _skip_runs(track, self.policy, reference.sample_rate)
        _score_statistics(self.detected, skipped)
        options.update(vocal_evidence_reference=self.detected.record.to_dict(), vocal_track=track,
                       would_skip=skipped,
                       gap_bridging="retain-interior-non-vocal-gaps-at-most-bridge-seconds",
                       padding_basis="retain-both-candidate-ends-including-recording-edges",
                       vocal_presence_veto="retain-frames-overlapping-detector-classified-vocal-presence")
        if self.policy.mode == "observe":
            regions = tuple(replace(region, labels=_labels(overlapping(region.start, region.end)),
                classification=Classification.UNKNOWN if any(r.classification is Classification.UNKNOWN
                    for r in overlapping(region.start, region.end))
                    else Classification.UNCLASSIFIED,
                selection_reason="observe: full-duration selection") for region in fixed.regions)
            return replace(fixed, producer=PRODUCER, references=refs, regions=regions, options=options)

        ranges, cursor = [], 0
        for span in skipped:
            left, right = span["start"], span["end"]
            if cursor < left:
                ranges.append((cursor, left, None))
            ranges.append((left, right, span))
            cursor = right
        if cursor < reference.samples:
            ranges.append((cursor, reference.samples, None))
        fixed_ends = [_bound(region.end, reference) for region in fixed.regions]
        preserved = []
        for left, right, span in ranges:
            bounds = ([left, *fixed_ends[bisect_right(fixed_ends, left):bisect_left(fixed_ends, right)], right]
                      if span is None else [left, right])
            preserved.extend((start, end, span) for start, end in zip(bounds, bounds[1:]))
        regions, decisions = [], {}
        for left, right, span in preserved:
            overlaps = overlapping(left / reference.sample_rate, right / reference.sample_rate)
            identifier = OpaqueId.mint(IdKind.RECORD)
            skip = span is not None
            classification = Classification.NON_SPEECH if skip else (
                Classification.UNKNOWN if any(r.classification is Classification.UNKNOWN for r in overlaps)
                else Classification.UNCLASSIFIED)
            reason = "not-transcribed-non-vocal" if skip else "vocal-or-uncertain: selected with bridged gaps and context"
            regions.append(SpeechRegion(identifier, left / reference.sample_rate, right / reference.sample_rate,
                classification, Selection.NOT_SELECTED if skip else Selection.SELECTED, reason, _labels(overlaps)))
            decisions[str(identifier)] = {"decider": PRODUCER.to_dict(), "policy": self.policy.to_dict(),
                "vocal_score": span["vocal_score"] if skip else None,
                "score_kind": "uncalibrated-native-frame-maximum",
                **({key: span[key] for key in ("frame_range", "candidate_frame_range", "candidate_span",
                                              "vocal_score_statistics")} if skip else {}),
                "detectors": list({label.detector.package: label.detector.to_dict()
                                   for r in overlaps for label in r.labels if label.label in ("speech", "singing")}.values()),
                "source_region_ids": [str(r.id) for r in overlaps]}
        options.update(selection_decisions=decisions, min_region_seconds=fixed.options["min_region_seconds"])
        return SpeechMap(OpaqueId.mint(IdKind.SEGMENTATION), reference.duration, PRODUCER, refs,
                         tuple(regions), options)
