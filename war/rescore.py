#!/usr/bin/env python3
"""Recompute benchmark scores from retained reports without inference."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from ai_transcribe.evidence import read_bytes
from ai_transcribe.chunk_overlap import RULE, own_chunk_text
from ai_transcribe.domain import ChunkPlan

from local_benchmark import REPOSITORY, write_summary
from local_scores import rate, score


def retained_bytes(root, relative):
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("retained artifact must belong to the evidence directory")
    return read_bytes(path)


def overlap_words(report, path):
    if report.get("chunk_text_overlap", {}).get("rule") == RULE:
        return report["words"], report["chunk_text_overlap"]
    if not report.get("plan_record"):
        return report["words"], {"rule": RULE, "boundaries": [], "reason": "no-retained-plan"}
    root = path.parent.parent / "media"
    if report.get("rescoring"):
        origin = report["rescoring"]
        root = (Path(origin["source_directory"]) / origin["source_report"]).parent.parent / "media"
    reference = report["plan_record"]["path"]
    body = retained_bytes(root, reference)
    plan = ChunkPlan.from_dict(json.loads(body)["data"]["plan"])
    completed = set(c.id for c in plan.chunks) if report["status"] == "complete" else set()
    transcription = next((p for p in report.get("passes", []) if p["kind"] == "transcribe"), None)
    if transcription and transcription.get("inference"):
        expected = next((a["sha256"] for a in transcription.get("inputs", []) if a["path"] == reference), None)
        if expected and hashlib.sha256(body).hexdigest() != expected:
            raise ValueError("retained plan digest mismatch")
        manifest = json.loads(read_bytes(root / "manifest.json"))
        inference = json.loads(retained_bytes(root, transcription["inference"]["path"]))
        refs = {r["path"] for r in inference["references"]}
        raw = next((a for a in manifest["files"] if a["path"] in refs
                    and a["role"] in ("engine-output", "worker-output")), None)
        if raw:
            raw_body = retained_bytes(root, raw["path"])
            if hashlib.sha256(raw_body).hexdigest() != raw["sha256"]:
                raise ValueError("retained output digest mismatch")
            rows = [json.loads(line) for line in raw_body.splitlines()]
            completed = {r["chunk"]["id"] for r in rows
                         if r["record"] == "chunk-end" and r["status"] == "complete"}
    groups = {c.id: [] for c in plan.chunks}
    def source_time(seconds):
        return plan.clock.offset + seconds * plan.sample_rate * plan.clock.rate

    bounds = {(source_time(c.core_start), source_time(c.core_end)): c.id for c in plan.chunks}
    excluded = set()
    for index, word in enumerate(report["words"]):
        span = word if word["start"] is not None else word["scoring_span"]
        key = bounds.get((span["start"], span["end"]))
        if key is None or word.get("timing_origin") != "chunk-only":
            midpoint = (span["start"] + span["end"]) / 2
            excluded.update(c.id for c in plan.chunks
                if source_time(c.core_start) <= midpoint < source_time(c.core_end))
        else:
            groups[key].append(index)
    texts = {key: " ".join(report["words"][i]["text"] for i in indices)
             if indices and key not in excluded and key in completed else None
             for key, indices in groups.items()}
    cuts, boundaries = own_chunk_text(plan.chunks, texts, language=report["recording"]["language"])
    words = [dict(word) for word in report["words"]]
    for key, cut in cuts.items():
        for index in groups[key]:
            text = words[index]["text"]
            words[index]["text"] = text[min(cut, len(text)):]
            cut = max(0, cut - len(text) - 1)
    return words, {"rule": RULE, "boundaries": boundaries, "plan_sha256": hashlib.sha256(body).hexdigest()}


def overlap_summary(reports):
    arms = {}
    for report in reports:
        arm = report["variant"]["arm"]
        row = arms.setdefault(arm, {"arm": arm, "eligible_reports": 0, "merged": 0, "declined": 0,
                                   "before": {}, "after": {}, "comparison": {}})
        boundaries = report["rescoring"]["chunk_text_overlap"]["boundaries"]
        row["merged"] += sum(b["merged"] for b in boundaries)
        row["declined"] += sum(not b["merged"] for b in boundaries)
        if not report["qualification_eligible"]:
            continue
        row["eligible_reports"] += 1
        views = [("before", report["rescoring"]["baseline_scores"]), ("after", report["scores"])]
        if report["rescoring"].get("comparison_scores"):
            views.append(("comparison", report["rescoring"]["comparison_scores"]))
        for when, metrics in views:
            for name, metric in metrics["whole_recording"].items():
                if metric is not None:
                    counts = row[when].setdefault(name, dict.fromkeys(
                        ("reference_units", "substitution", "deletion", "insertion"), 0))
                    for key in counts:
                        counts[key] += metric[key]
    for row in arms.values():
        for when in ("before", "comparison", "after"):
            for counts in row[when].values():
                counts["rate"] = rate(counts)
    return {"rule": RULE, "aggregation": "eligible-whole-text-pooled-error-counts", "arms": list(arms.values())}


def boundary_samples(reports):
    samples = {"merged": [], "declined": []}
    for merged, name in ((True, "merged"), (False, "declined")):
        candidates = [(r, b) for r in reports if r["qualification_eligible"]
                      for b in r["rescoring"]["chunk_text_overlap"]["boundaries"]
                      if b["merged"] == merged and b.get("left_window") and b.get("right_window")]
        ordered, deferred, seen = [], [], set()
        for r, b in candidates:
            key = (r["recording"]["id"], b["reason"])
            (ordered if key not in seen else deferred).append((r, b))
            seen.add(key)
        samples[name] = [{"recording": r["recording"]["id"], "arm": r["variant"]["arm"],
                          "language": r["recording"]["language"], **b}
                         for r, b in (ordered + deferred)[:10]]
    return samples


def write_boundary_samples(output, reports):
    samples = boundary_samples(reports)
    (output / "boundary-samples.json").write_text(json.dumps(samples, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    lines = ["# Boundary text samples", "", "Deterministic samples from eligible recordings; original boundary windows are retained.", ""]
    for name, boundaries in samples.items():
        lines.extend((f"## {name.title()}", ""))
        for index, b in enumerate(boundaries, 1):
            lines.extend((f"{index}. {b['recording']} / {b['arm']} / {b['left']} → {b['right']} ({b['reason']})", "",
                          f"   Left: {b['left_window']}", "", f"   Right: {b['right_window']}", ""))
            if b["merged"]:
                lines.extend((f"   Omitted: {b['removed_right_prefix']}", ""))
    (output / "boundary-samples.md").write_text("\n".join(lines), encoding="utf-8")


def rescore(source, output, *, chunk_text_overlap=False, comparison=None):
    source, output = source.resolve(), output.resolve()
    if output.is_relative_to(source):
        raise ValueError("rescored output must be outside the input directory")
    if output.is_relative_to(REPOSITORY) and not output.is_relative_to(REPOSITORY / "war/runs"):
        raise ValueError("results must be outside the repository or under ignored war/runs")
    if output.exists():
        raise FileExistsError("results directory must not exist")
    if comparison is not None and not chunk_text_overlap:
        raise ValueError("comparison requires --chunk-text-overlap")
    reports = []
    for path in sorted(source.rglob("report.json")):
        body = read_bytes(path)
        report = json.loads(body)
        report["rescoring"] = {"source_directory": str(source), "source_report": str(path.relative_to(source)),
                               "source_sha256": hashlib.sha256(body).hexdigest(),
                               "previous_scores": report["scores"]}
        if chunk_text_overlap:
            report["rescoring"]["baseline_scores"] = score(report["recording"], report["words"])
            report["words"], evidence = overlap_words(json.loads(body), path)
            report["rescoring"]["chunk_text_overlap"] = evidence
            report["chunk_text_overlap"] = evidence
            if comparison is not None:
                prior_path = comparison.resolve() / path.relative_to(source)
                prior_body = read_bytes(prior_path)
                prior = json.loads(prior_body)
                if (prior["rescoring"]["source_sha256"] != report["rescoring"]["source_sha256"]
                        or prior["qualification_eligible"] != report["qualification_eligible"]):
                    raise ValueError("comparison must rescore the same retained reports with unchanged eligibility")
                report["rescoring"].update(comparison_directory=str(comparison.resolve()),
                    comparison_sha256=hashlib.sha256(prior_body).hexdigest(), comparison_scores=prior["scores"])
        report["scores"] = score(report["recording"], report["words"])
        reports.append((path.relative_to(source), report))
    if not reports:
        raise ValueError("input directory contains no retained reports")
    output.mkdir(parents=True)
    for relative, report in reports:
        target = output / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                          encoding="utf-8")
    write_summary(output / "summary.md", [report for _, report in reports])
    if chunk_text_overlap:
        (output / "overlap-summary.json").write_text(json.dumps(overlap_summary(
            [report for _, report in reports]), ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        write_boundary_samples(output, [report for _, report in reports])
    return [report for _, report in reports]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Read-only retained benchmark directory")
    parser.add_argument("--output", type=Path, required=True, help="Fresh private results directory")
    parser.add_argument("--chunk-text-overlap", action="store_true", help="Apply production chunk-text overlap ownership")
    parser.add_argument("--compare", type=Path, help="Read-only rescoring of the same input for an intermediate score view")
    args = parser.parse_args(argv)
    try:
        reports = rescore(args.input, args.output, chunk_text_overlap=args.chunk_text_overlap, comparison=args.compare)
    except (ValueError, OSError, KeyError) as exc:
        parser.exit(2, f"{exc}\n")
    print(json.dumps({"reports": len(reports), "output": str(args.output.resolve())}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
