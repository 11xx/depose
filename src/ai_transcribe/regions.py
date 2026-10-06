"""Consumer-owned selection over an independently attributed region partition."""
from __future__ import annotations

from dataclasses import dataclass, replace
from bisect import bisect_left, bisect_right

from .domain import Classification, IdKind, OpaqueId, Producer, Selection, SpeechMap, SpeechRegion
from .region_policy import RegionPolicy
from .segment import FixedSegmenter, SegmentedAudio, _bound, _sample_option

PRODUCER = Producer("ai-transcribe.region-policy", "1")


def vocal_score(region, *, aggregation):
    if (aggregation != "maximum" or region.classification in (Classification.UNKNOWN, Classification.SPEECH)
            or region.selection is Selection.UNKNOWN):
        return None
    scores = {label.label: label.score for label in region.labels}
    if not {"speech", "singing"} <= scores.keys():
        return None
    return max(scores["speech"], scores["singing"])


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
        if self.policy.mode == "observe":
            regions = tuple(replace(region, labels=_labels(overlapping(region.start, region.end)),
                classification=Classification.UNKNOWN if any(r.classification is Classification.UNKNOWN
                    for r in overlapping(region.start, region.end))
                    else Classification.UNCLASSIFIED,
                selection_reason="observe: full-duration selection") for region in fixed.regions)
            return replace(fixed, producer=PRODUCER, references=refs, regions=regions, options=options)

        track = [{"start": _bound(r.start, reference), "end": _bound(r.end, reference),
                  "score": vocal_score(r, aggregation=source.options.get("score_aggregation"))}
                 for r in source.regions]
        minimum = _sample_option(self.policy.min_skip_seconds, reference.sample_rate, "min_skip_seconds")
        bridge = _sample_option(self.policy.bridge_seconds, reference.sample_rate, "bridge_seconds")
        padding = _sample_option(self.policy.padding_seconds, reference.sample_rate, "padding_seconds")
        runs, start, end, score = [], None, None, 0.0
        for cell in track:
            if cell["score"] is not None and cell["score"] < self.policy.vocal_threshold:
                if start is None:
                    start = cell["start"]
                end, score = cell["end"], max(score, cell["score"])
            elif start is not None:
                runs.append((start, end, score))
                start, score = None, 0.0
        if start is not None:
            runs.append((start, end, score))
        skipped = []
        for start, end, score in runs:
            if end - start < minimum or end - start <= bridge:
                continue
            left = start + padding if start else 0
            right = end - padding if end < reference.samples else end
            if left < right:
                skipped.append((left, right, score))
        ranges, cursor = [], 0
        for left, right, score in skipped:
            if cursor < left:
                ranges.append((cursor, left, None))
            ranges.append((left, right, score))
            cursor = right
        if cursor < reference.samples:
            ranges.append((cursor, reference.samples, None))
        regions, decisions = [], {}
        for left, right, score in ranges:
            overlaps = overlapping(left / reference.sample_rate, right / reference.sample_rate)
            identifier = OpaqueId.mint(IdKind.RECORD)
            skip = score is not None
            classification = Classification.NON_SPEECH if skip else (
                Classification.UNKNOWN if any(r.classification is Classification.UNKNOWN for r in overlaps)
                else Classification.UNCLASSIFIED)
            reason = "not-transcribed-non-vocal" if skip else "vocal-or-uncertain: selected with bridged gaps and context"
            regions.append(SpeechRegion(identifier, left / reference.sample_rate, right / reference.sample_rate,
                classification, Selection.NOT_SELECTED if skip else Selection.SELECTED, reason, _labels(overlaps)))
            decisions[str(identifier)] = {"decider": PRODUCER.to_dict(), "policy": self.policy.to_dict(),
                "vocal_score": score, "score_kind": "uncalibrated-interval-maximum",
                "detectors": list({label.detector.package: label.detector.to_dict()
                                   for r in overlaps for label in r.labels if label.label in ("speech", "singing")}.values()),
                "source_region_ids": [str(r.id) for r in overlaps]}
        options.update(vocal_track=track, selection_decisions=decisions,
                       min_region_seconds=fixed.options["min_region_seconds"],
                       gap_bridging="retain-non-vocal-gaps-at-most-bridge-seconds",
                       padding_basis="retain-context-adjacent-to-selected-audio")
        return SpeechMap(OpaqueId.mint(IdKind.SEGMENTATION), reference.duration, PRODUCER, refs,
                         tuple(regions), options)
