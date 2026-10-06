#!/usr/bin/env python3
"""Recompute control selection criteria from retained benchmark evidence."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

from ai_transcribe.domain import ChunkPlan, EvidenceManifest, EvidenceRecord, Selection, SpeechMap
from ai_transcribe.evidence import verify_bundle
from ai_transcribe.region_policy import RegionPolicy

from local_regions import control_core_metrics, detector_tail_seconds
from local_scores import score


def selection_metrics(report, directory):
    issues = verify_bundle(directory)
    if issues:
        raise ValueError("retained bundle failed verification")
    manifest = EvidenceManifest.from_bytes((directory / "manifest.json").read_bytes())
    inventory = {artifact.path: artifact for artifact in manifest.records}
    def record(path):
        if path not in inventory:
            raise ValueError("control evidence must name a retained record")
        return EvidenceRecord.from_bytes((directory / path).read_bytes())
    region_pass = report["regions"]["pass"]
    if region_pass is None or region_pass["status"]["processing"] != "succeeded":
        raise ValueError("control has no successful retained region pass")
    pass_record = record(region_pass["record"]["path"])
    candidates = [record(output["path"]) for output in pass_record.data["outputs"]
                  if output["path"] in inventory and inventory[output["path"]].role == "segmentation"]
    detected_record, = [r for r in candidates if r.data["speech_map"]["options"].get("vocal_evidence")]
    detected_map = SpeechMap.from_dict(detected_record.data["speech_map"])
    plan_path = report.get("plan_record", {"path": f"records/{report['plan_id']}.json"})["path"]
    plan = ChunkPlan.from_dict(record(plan_path).data["plan"])
    selection_path = f"records/{plan.segmentation_id}.json"
    selection_record = record(selection_path)
    selection = SpeechMap.from_dict(selection_record.data["speech_map"])
    if (selection.id != plan.segmentation_id or selection.duration != plan.samples / plan.sample_rate
            or detected_map.duration != selection.duration
            or detected_record.data["reference_pcm"]["sha256"] != str(plan.reference_sha256)):
        raise ValueError("control plan and region evidence must describe the same PCM")
    reference = SimpleNamespace(samples=plan.samples, sample_rate=plan.sample_rate)
    detected = SimpleNamespace(speech_map=detected_map, directory=directory)
    samples = sum(round(r.end * plan.sample_rate) - round(r.start * plan.sample_rate)
                  for r in selection.regions if r.selection is Selection.SELECTED)
    policy = RegionPolicy.from_dict(report["regions"]["policy"])
    metrics = control_core_metrics(detected, reference, policy, samples)
    if metrics["untrusted_frame_floor_seconds"] is None:
        raise ValueError("control has no retained native vocal evidence")
    metrics.update(selected_core_seconds=samples / plan.sample_rate,
                   uncovered_detector_tail_seconds=detector_tail_seconds(detected, reference))
    return metrics, {"manifest_sha256": hashlib.sha256((directory / "manifest.json").read_bytes()).hexdigest(),
        "records": [inventory[path].to_dict() for path in
                    (region_pass["record"]["path"], plan_path, selection_path,
                     f"records/{detected_record.id}.json")],
        "vocal_evidence": detected_map.options["vocal_evidence"]}


def recompute_controls(run):
    reports = []
    for path in sorted(run.glob("*/run-*/report.json")):
        body = path.read_bytes()
        report = json.loads(body)
        if report.get("schema") not in ("ai-transcribe-local-benchmark/3", "ai-transcribe-local-benchmark/4"):
            raise ValueError("unsupported retained benchmark report")
        if score(report["recording"], [])["controls"]["inserted_characters"] is not None:
            reports.append((path, body, report))
    rows = []
    for path, body, report in reports:
        variant = report["variant"]
        row = {"report": path.relative_to(run).as_posix(), "report_sha256": hashlib.sha256(body).hexdigest(),
               "recording": report["recording"]["id"], "variant": variant,
               "original_status": report["status"], "qualification_eligible": report["qualification_eligible"]}
        try:
            metrics, provenance = selection_metrics(report, path.parent.parent / "media")
        except (OSError, ValueError, KeyError, TypeError) as exc:
            row.update(status="unavailable", reason=str(exc))
        else:
            baseline = next((r for _, _, r in reports if r["recording"]["id"] == row["recording"]
                and {k: v for k, v in r["variant"].items() if k != "region_policy"} ==
                    {k: v for k, v in variant.items() if k != "region_policy"}
                and r["variant"]["region_policy"]["mode"] == "off"), None)
            chars = report["region_metrics"]["control_inserted_characters"]
            off_chars = baseline["region_metrics"]["control_inserted_characters"] if baseline else None
            reduction = 1 - chars / off_chars if chars is not None and off_chars else None
            inserted_passes = reduction >= .95 if reduction is not None else None
            row.update(status="recomputed", metrics=metrics, provenance=provenance,
                       control_inserted_characters=chars, ungated_inserted_characters=off_chars,
                       inserted_character_reduction=reduction, inserted_character_passes=inserted_passes,
                       control_criteria_pass=(metrics["control_core_passes"] and inserted_passes)
                           if metrics["control_core_passes"] is not None and inserted_passes is not None else None)
        rows.append(row)
    if not rows:
        raise ValueError("run has no retained control reports")
    return {"schema": "ai-transcribe-control-audit/1", "source_run": run.name,
            "criterion": "selected <= untrusted-frame floor + 2 * padding + uncovered tail",
            "floor_basis": "trusted scores zeroed; uncertainty, minimum runs, bridging and padding retained; vocal-presence veto disabled",
            "rows": rows}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    result = recompute_controls(args.run)
    body = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(body)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
