#!/usr/bin/env python3
"""Recompute control selection criteria from retained benchmark evidence."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

from ai_transcribe.evidence import read_bytes
from ai_transcribe.attribution import read_map
from ai_transcribe.domain import ChunkPlan, EvidenceManifest, EvidenceRecord, Selection, ProviderFailure
from ai_transcribe.evidence import verify_bundle, _projection
from ai_transcribe.everyday import _artifact_bytes
from ai_transcribe.region_policy import RegionPolicy

from local_regions import control_core_metrics, detector_tail_seconds
from local_scores import score


def selection_metrics(report, directory):
    contracts = {}
    issues = verify_bundle(directory, phonotope_contracts=contracts)
    if issues:
        raise ValueError("retained bundle failed verification")
    manifest = EvidenceManifest.from_bytes(read_bytes(directory / "manifest.json"))
    inventory = {artifact.path: artifact for artifact in manifest.records}
    def record(path):
        if path not in inventory:
            raise ValueError("control evidence must name a retained record")
        return EvidenceRecord.from_bytes(read_bytes(directory / path))
    region_pass = report["regions"]["pass"]
    if region_pass is None or region_pass["status"]["processing"] != "succeeded":
        raise ValueError("control has no successful retained region pass")
    pass_record = record(region_pass["record"]["path"])
    candidates = [record(output["path"]) for output in pass_record.data["outputs"]
                  if output["path"] in inventory and inventory[output["path"]].role == "segmentation"]
    maps = [(r, read_map(f"records/{r.id}.json", lambda path: _artifact_bytes(directory, manifest, path)))
            for r in candidates]
    (detected_record, detected_map), = [(r, m) for r, m in maps if m.options.get("vocal_evidence")]
    plan_path = report.get("plan_record", {"path": f"records/{report['plan_id']}.json"})["path"]
    plan = ChunkPlan.from_dict(record(plan_path).data["plan"])
    selection_path = f"records/{plan.segmentation_id}.json"
    selection = read_map(selection_path, lambda path: _artifact_bytes(directory, manifest, path))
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
    return metrics, {"manifest_sha256": hashlib.sha256(read_bytes(directory / "manifest.json")).hexdigest(),
        "records": [inventory[path].to_dict() for path in
                    (region_pass["record"]["path"], plan_path, selection_path,
                     f"records/{detected_record.id}.json")],
        "vocal_evidence": detected_map.options["vocal_evidence"], "phonotope_contracts": contracts}


def inserted_characters(report, directory):
    fallback = report["region_metrics"]["control_inserted_characters"]
    source = {"basis": "report-sourced", "reason": "no unique retained projection for the report plan"}
    try:
        if verify_bundle(directory):
            raise ValueError("retained bundle failed verification")
        body = read_bytes(directory / "manifest.json")
        manifest = EvidenceManifest.from_bytes(body)
        expected = {p["record"]["path"] for p in report.get("passes", []) if p.get("record")}
        candidates = []
        for artifact in manifest.projections:
            header, rows = _projection(_artifact_bytes(directory, manifest, artifact.path))
            if str(header.plan_id) == report["plan_id"] and expected <= {r.path for r in header.references}:
                candidates.append((artifact, rows))
        if len(candidates) != 1:
            return fallback, source
        artifact, rows = candidates[0]
        from local_route import projection_words
        words = projection_words(SimpleNamespace(utterances=[r for r in rows if r.kind == "utterance"]))
        count = score(report["recording"], words)["controls"]["inserted_characters"]
        return count, {"basis": "retained-projection", "manifest_sha256": hashlib.sha256(body).hexdigest(),
                       "projection": artifact.to_dict()}
    except (OSError, ValueError, KeyError, TypeError, ProviderFailure) as exc:
        return fallback, {**source, "reason": str(exc)}


def recompute_controls(run):
    reports = []
    for path in sorted(run.glob("*/run-*/report.json")):
        body = read_bytes(path)
        report = json.loads(body)
        if report.get("schema") not in ("ai-transcribe-local-benchmark/3", "ai-transcribe-local-benchmark/4", "ai-transcribe-local-benchmark/5"):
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
            baseline = next(((p, b, r) for p, b, r in reports if r["recording"]["id"] == row["recording"]
                and {k: v for k, v in r["variant"].items() if k != "region_policy"} ==
                    {k: v for k, v in variant.items() if k != "region_policy"}
                and r["variant"]["region_policy"]["mode"] == "off"), None)
            chars, chars_source = inserted_characters(report, path.parent.parent / "media")
            chars_source["report_sha256"] = hashlib.sha256(body).hexdigest()
            if baseline:
                off_chars, off_source = inserted_characters(baseline[2], baseline[0].parent.parent / "media")
                off_source["report_sha256"] = hashlib.sha256(baseline[1]).hexdigest()
            else:
                off_chars, off_source = None, None
            reduction = 1 - chars / off_chars if chars is not None and off_chars else None
            inserted_passes = reduction >= .95 if reduction is not None else None
            row.update(status="recomputed", metrics=metrics, provenance=provenance,
                       control_inserted_characters=chars, ungated_inserted_characters=off_chars,
                       control_inserted_characters_source=chars_source, ungated_inserted_characters_source=off_source,
                       inserted_character_reduction=reduction, inserted_character_passes=inserted_passes,
                       control_criteria_pass=(metrics["control_core_passes"] and inserted_passes)
                           if metrics["control_core_passes"] is not None and inserted_passes is not None else None)
        rows.append(row)
    if not rows:
        raise ValueError("run has no retained control reports")
    return {"schema": "ai-transcribe-control-audit/1", "source_run": run.name,
            "criterion": "selected <= untrusted-frame floor",
            "floor_basis": "trusted scores zeroed; uncertainty, minimum runs, bridging and padding retained; trusted vocal-presence veto disabled",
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
