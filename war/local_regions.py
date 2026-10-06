"""Shared region evidence, consumer selection and skipped-region audits."""
from __future__ import annotations

from dataclasses import replace
import json
import time

from ai_transcribe.domain import (EngineLimits, Processing, Producer, ResultKind,
                                 Selection, Status)
from ai_transcribe.passes import pass_record
from ai_transcribe.local.assets import LocalError
from ai_transcribe.region_pass import classify_regions
from ai_transcribe.region_policy import RegionPolicy
from ai_transcribe.regions import RegionSegmenter, _frame_track, _skip_runs
from ai_transcribe.segment import plan_chunks, segment_audio

from local_scores import interval_audit, score


def detect_regions(matrix, writer, reference, plan, segmentation, directory, *, paths, adapter, sampler_factory, interval):
    requested = [v for v in matrix if v["region_policy"]["mode"] != "off" and v["engine"] != "retained-cloud"]
    if not requested:
        return None, {"wall_seconds": 0, "resources": None}
    work = directory / "regions"
    work.mkdir()
    started = time.perf_counter()
    with sampler_factory(interval) as sampler:
        result = classify_regions(writer, reference, plan, segmentation,
            provider=requested[0]["region_policy"]["provider"], paths=paths, adapter=adapter, work_directory=work)
    return result, {"wall_seconds": time.perf_counter() - started, "resources": sampler.report()}


def selected(reference, writer, regions, policy):
    sources = {key: {"value": value, "source": "request"} for key, value in policy.to_dict().items()}
    return segment_audio(reference, writer, segmenter=RegionSegmenter(regions.detected, policy, sources))


def skipped_intervals(segmentation, reference):
    def source(seconds):
        return reference.clock.offset + seconds * reference.sample_rate * reference.clock.rate
    return [{"start": source(r.start), "end": source(r.end), "reason": r.selection_reason}
            for r in segmentation.speech_map.regions if r.selection is Selection.NOT_SELECTED]


def detector_tail_seconds(detected, reference):
    if detected is None:
        return None
    spans = [span for p in detected.speech_map.options.get("passes", [])
             if p["options"]["kind"] == "detector" and p["outcome"]["status"] == "succeeded"
             and any(c["label"] in {"speech", "singing"} for c in p["options"]["values"]["classes"])
             for span in p["uncovered"]]
    cursor = reference.samples
    for span in sorted(spans, key=lambda s: s["end"], reverse=True):
        if span["end"] < cursor:
            break
        cursor = min(cursor, span["start"])
    return (reference.samples - cursor) / reference.sample_rate


def untrusted_frame_floor_samples(detected, reference, policy):
    evidence = detected.speech_map.options.get("vocal_evidence") if detected is not None else None
    if not evidence or evidence.get("schema") != "phonotope-vocal-track/1":
        return None
    track = _frame_track(detected, reference, policy, veto=False)
    zero = [{**cell, "score": 0 if cell["score"] is not None else None} for cell in track]
    skipped = _skip_runs(zero, policy, reference.sample_rate)
    return reference.samples - sum(span["end"] - span["start"] for span in skipped)


def control_core_metrics(detected, reference, policy, selected_samples):
    floor = untrusted_frame_floor_samples(detected, reference, policy)
    tail = detector_tail_seconds(detected, reference)
    allowance = (2 * round(policy.padding_seconds * reference.sample_rate)
                 + round(tail * reference.sample_rate)) if tail is not None else None
    limit = floor + allowance if floor is not None and allowance is not None else None
    return {"untrusted_frame_floor_seconds": floor / reference.sample_rate if floor is not None else None,
            "false_positive_excess_seconds": max(0, selected_samples - floor) / reference.sample_rate
                if floor is not None else None,
            "control_core_limit_seconds": limit / reference.sample_rate if limit is not None else None,
            "control_core_passes": selected_samples <= limit if limit is not None else None}


def region_attempt(clip, variant, assets, reference, plan, segmentation, regions, directory, settings, preparation, *,
                   paths, launcher, sampler_factory, writer, runner):
    from local_benchmark import asset_key, resolve_assets, run_attempt, skipped_report, SCHEMA

    policy = RegionPolicy.from_dict(variant["region_policy"])
    available = regions is not None and regions.entry["status"]["processing"] == "succeeded"
    reason = None
    if policy.mode != "off" and variant["engine"] == "retained-cloud":
        reason = "retained cloud text cannot be redispatched under a region policy"
    elif (policy.mode != "off" or variant.get("auditor_only")) and not available:
        reason = (regions.problem.message if regions and regions.problem else "region pass unavailable")
    if reason:
        report = skipped_report(clip, variant, directory, preparation, reason)
        report["regions"] = {"policy": policy.to_dict(), "pass": regions.entry if regions else None,
                             "status": "unavailable", "reason": reason, "would_skip": None, "skipped": None,
                             "selected_core_seconds": None, "uncovered_detector_tail_seconds": None,
                             **{key: None for key in ("untrusted_frame_floor_seconds", "false_positive_excess_seconds",
                                                     "control_core_limit_seconds", "control_core_passes")}}
    else:
        would_skip = skipped_intervals(selected(reference, writer, regions, replace(policy, mode="gate")), reference) if available else None
        source_plan = plan
        if policy.mode != "off":
            segmentation = selected(reference, writer, regions, policy)
            skips_audio = any(r.selection is Selection.NOT_SELECTED for r in segmentation.speech_map.regions)
            plan = plan_chunks(reference, segmentation, writer,
                limits=EngineLimits(Producer("ai-transcribe.local-benchmark", "1"),
                                    max_input_seconds=35 if variant["engine"] == "cohere-transcribe" else
                                        60 if skips_audio else None),
                padding_seconds=policy.padding_seconds if skips_audio else source_plan.plan.options["padding_seconds"])
        if not plan.plan.chunks:
            directory.mkdir()
            entry, _ = pass_record(writer, "transcribe", variant["route"], plan, segmentation,
                                  status=Status(Processing.ABSTAINED, ResultKind.NONE))
            report = {"schema": SCHEMA, "recording": clip, "variant": variant, "status": "abstained", "error": None,
                "words": [], "scores": score(clip, []), "passes": [entry], "stages": [], "asr_seconds_dispatched": 0,
                "qualification_eligible": True, "identity_matches_request": None, "identity_basis": "region-exclusion-no-dispatch",
                "plan_id": str(plan.plan.id), "source_plan_id": str(source_plan.plan.id), "plan_record": plan.record.to_dict(),
                "reference_sha256": str(reference.content.sha256), "clock": reference.clock.to_dict(), "preparation": preparation,
                "wall_seconds": {"worker": 0, "load": None, "decode": None, "inference": 0}, "rtf": {"worker": 0},
                "resources": {"rss": {"peak_bytes": None}, "vram": {"devices": {}}}}
        else:
            key = asset_key(variant)
            try:
                if key not in assets:
                    assets[key] = resolve_assets(variant, paths)
            except LocalError as exc:
                report = skipped_report(clip, variant, directory, preparation, exc.detail)
            else:
                report = run_attempt(clip, variant, assets[key], reference, plan, directory, settings, preparation,
                    paths=paths, launcher=launcher, sampler_factory=sampler_factory, writer=writer,
                    segmentation=segmentation, runner=runner)
        report["regions"] = {"policy": policy.to_dict(), "pass": regions.entry if regions else None,
            "status": "available" if available else "not-requested", "reason": None,
            "would_skip": would_skip, "skipped": skipped_intervals(segmentation, reference) if policy.mode == "gate" else [],
            "source_plan_id": str(source_plan.plan.id)}
        core_samples = sum(round(r.end * reference.sample_rate) - round(r.start * reference.sample_rate)
                           for r in segmentation.speech_map.regions if r.selection is Selection.SELECTED)
        tail = detector_tail_seconds(regions.detected if regions else None, reference)
        control = score(clip, [])["controls"]["inserted_characters"] is not None
        metrics = (control_core_metrics(regions.detected if available else None, reference, policy, core_samples)
                   if control else {key: None for key in ("untrusted_frame_floor_seconds", "false_positive_excess_seconds",
                                                         "control_core_limit_seconds", "control_core_passes")})
        report["regions"].update(selected_core_seconds=core_samples / reference.sample_rate,
                                 uncovered_detector_tail_seconds=tail,
                                 **metrics)
    report["region_metrics"] = region_metrics(report)
    (directory / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    return report


def region_metrics(report, auditor=None):
    regions, clip = report["regions"], report["recording"]
    language = clip["language"]
    actual = regions["skipped"]
    hypothetical = regions["would_skip"]
    subtitles = clip.get("reference_segments")
    subtitle = interval_audit(subtitles, actual, language) if subtitles and actual is not None else None
    would_subtitle = interval_audit(subtitles, hypothetical, language) if subtitles and hypothetical is not None else None
    whisper = interval_audit(auditor["words"], hypothetical, language, word_timing=True) if auditor and hypothetical is not None else None
    return {"asr_seconds_dispatched": report["asr_seconds_dispatched"],
            **{key: regions.get(key) for key in ("selected_core_seconds", "uncovered_detector_tail_seconds",
                "untrusted_frame_floor_seconds", "false_positive_excess_seconds",
                "control_core_limit_seconds", "control_core_passes")},
            "control_inserted_characters": report["scores"]["controls"]["inserted_characters"] if report["status"] != "skipped" else None,
            "control_loops": report["scores"]["controls"]["repetition_loops"] if report["status"] != "skipped" else None,
            "subtitle_audit": subtitle, "would_skip_subtitle_audit": would_subtitle,
            "whisper_audit": whisper, "whisper_audit_reason": None if whisper is not None else
                "no available regions" if hypothetical is None else "no eligible ungated large-v3 word evidence",
            "whisper_auditor": {"variant": auditor["variant"], "plan_id": auditor["plan_id"]} if whisper is not None else None}


def finish_region_audits(reports, directory):
    for index, report in enumerate(reports, 1):
        candidates = [r for r in reports if r["variant"]["engine"] == "faster-whisper"
                      and r["variant"]["model"] == "large-v3" and r["variant"]["region_policy"]["mode"] == "off"
                      and r["variant"]["repeat"] == report["variant"]["repeat"] and r["qualification_eligible"]
                      and all(w["timing"] == "word" for w in r["words"])]
        auditor = next((r for r in candidates if r["variant"]["compute_type"] == "float16"), next(iter(candidates), None))
        report["region_metrics"] = region_metrics(report, auditor)
        (directory / f"run-{index:03}" / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
