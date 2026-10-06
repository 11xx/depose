"""Consumer-owned selection over an independently attributed region partition."""
from __future__ import annotations

from dataclasses import dataclass, replace
from bisect import bisect_left, bisect_right
import struct

from .domain import Classification, IdKind, OpaqueId, Producer, Selection, SpeechMap, SpeechRegion
from .region_policy import RegionPolicy
from .segment import FixedSegmenter, SegmentedAudio, _bound, _sample_option

PRODUCER = Producer("ai-transcribe.region-policy", "1")


def vocal_score(frame):
    if not frame["trusted"] or frame["veto"]:
        return None
    return max(frame["speech"], frame["singing"])


def _frame_track(source, reference):
    evidence = source.options.get("vocal_evidence")
    if not evidence or evidence.get("schema") != "phonotope-vocal-frames/1":
        return []
    if evidence["samples"] != reference.samples or evidence["sample_rate"] != reference.sample_rate:
        raise ValueError("vocal frames must describe the prepared reference")
    origin, hop = (evidence["frame_grid"][key] for key in ("origin_samples", "hop_samples"))
    count = evidence["track"]["frames"]
    unsafe = []
    for region in source.regions:
        if (region.classification in (Classification.UNKNOWN, Classification.SPEECH)
                or region.selection is Selection.UNKNOWN):
            first = max(0, (_bound(region.start, reference) - origin) // hop)
            last = min(count, (_bound(region.end, reference) - origin + hop - 1) // hop)
            if first < last:
                if unsafe and first <= unsafe[-1][1]:
                    unsafe[-1] = (unsafe[-1][0], max(last, unsafe[-1][1]))
                else:
                    unsafe.append((first, last))
    unsafe_starts = [a for a, b in unsafe]
    cuts = sorted({point for span in unsafe for point in span})
    track = []
    for run in evidence["runs"]:
        first, last = run["first_frame"], run["end_frame"]
        boundaries = [first, *cuts[bisect_right(cuts, first):bisect_left(cuts, last)], last]
        for a, b in zip(boundaries, boundaries[1:]):
            index = bisect_right(unsafe_starts, a) - 1
            veto = index >= 0 and a < unsafe[index][1]
            cell = {**run, "first_frame": a, "end_frame": b, "veto": veto,
                    "start": origin + a * hop, "end": min(reference.samples, origin + b * hop)}
            cell["score"] = vocal_score(cell)
            track.append(cell)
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


def _score_statistics(track, starts, span, grid):
    left, right = span["start"], span["end"]
    cells = track[max(0, bisect_right(starts, left) - 1):bisect_left(starts, right)]
    weights = [min(right, c["end"]) - max(left, c["start"]) for c in cells]
    scores = [c["score"] for c in cells]
    origin, hop = grid["origin_samples"], grid["hop_samples"]
    return {"frame_range": [(left - origin) // hop, (right - origin + hop - 1) // hop],
            "vocal_score": max(scores),
            "vocal_score_statistics": {"minimum": min(scores), "maximum": max(scores),
                "mean": sum(s * w for s, w in zip(scores, weights)) / sum(weights),
                "samples": sum(weights), "weighting": "clipped-hop-samples"}}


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
        track = _frame_track(source, reference)
        skipped = _skip_runs(track, self.policy, reference.sample_rate)
        track_starts = [cell["start"] for cell in track]
        for span in skipped:
            span.update(_score_statistics(track, track_starts, span, source.options["vocal_evidence"]["frame_grid"]))
        options.update(vocal_evidence=source.options.get("vocal_evidence"), vocal_track=track,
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
        regions, decisions = [], {}
        for left, right, span in ranges:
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
