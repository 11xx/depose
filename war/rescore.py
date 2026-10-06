#!/usr/bin/env python3
"""Recompute benchmark scores from retained reports without inference."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from local_benchmark import REPOSITORY, write_summary
from local_scores import score


def rescore(source, output):
    source, output = source.resolve(), output.resolve()
    if output.is_relative_to(source):
        raise ValueError("rescored output must be outside the input directory")
    if output.is_relative_to(REPOSITORY) and not output.is_relative_to(REPOSITORY / "war/runs"):
        raise ValueError("results must be outside the repository or under ignored war/runs")
    if output.exists():
        raise FileExistsError("results directory must not exist")
    reports = []
    for path in sorted(source.rglob("report.json")):
        body = path.read_bytes()
        report = json.loads(body)
        report["rescoring"] = {"source_directory": str(source), "source_report": str(path.relative_to(source)),
                               "source_sha256": hashlib.sha256(body).hexdigest(),
                               "previous_scores": report["scores"]}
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
    return [report for _, report in reports]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Read-only retained benchmark directory")
    parser.add_argument("--output", type=Path, required=True, help="Fresh private results directory")
    args = parser.parse_args(argv)
    try:
        reports = rescore(args.input, args.output)
    except (ValueError, OSError, KeyError) as exc:
        parser.exit(2, f"{exc}\n")
    print(json.dumps({"reports": len(reports), "output": str(args.output.resolve())}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
