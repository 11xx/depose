"""Read the transcription ledger and compare observed quantities."""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal
from math import isfinite

from . import keys
from .pipeline.usage import read_ledger
from .result import EXIT_CODES, STAGES

DIMENSIONS = {"route": "route", "model": "reported_model", "setup": "setup", "caller": "caller_tag"}
MEASURES = ("audio_seconds", "bytes_sent", "cloud_posts", "estimated_usd", "reported_usd", "provider_inference_seconds")
COSTS = ("estimated_usd", "reported_usd")


def _number(value):
    if type(value) in (int, Decimal) and value >= 0 and isfinite(value):
        return value
    return None


def _time(value):
    if not isinstance(value, str):
        raise ValueError("expected an ISO date or timestamp")
    moment = datetime.fromisoformat(value)
    return moment.replace(tzinfo=UTC) if moment.tzinfo is None else moment.astimezone(UTC)


def _bound(value):
    try:
        return _time(value)
    except (ValueError, OverflowError):
        raise argparse.ArgumentTypeError("expected an ISO date or timestamp") from None


@dataclass
class Sum:
    count: int = 0
    total: Decimal = Decimal(0)

    def add(self, value):
        if value is not None:
            self.count += 1
            self.total += value

    def document(self, calls):
        return {"sum": _output(self.total) if self.count else None, "known_calls": self.count,
                "missing_calls": calls - self.count}


@dataclass
class Rate:
    count: int = 0
    numerator: Decimal = Decimal(0)
    audio_seconds: Decimal = Decimal(0)

    def add(self, amount, seconds):
        if amount is not None and seconds is not None and seconds > 0:
            self.count += 1
            self.numerator += amount
            self.audio_seconds += seconds

    def document(self, scale=1):
        return {"value": _output(scale * self.numerator / self.audio_seconds) if self.count else None,
                "calls": self.count, "audio_seconds": _output(self.audio_seconds)}


def _output(value):
    if value == value.to_integral_value():
        return int(value)
    return float(value)


class Group:
    def __init__(self):
        self.calls = self.reused = self.route_excluded = 0
        self.outcomes = Counter()
        self.measures = {key: Sum() for key in MEASURES}
        self.timings = {stage: Sum() for stage in STAGES}
        self.speed = Rate()
        self.provider_speed = Rate()
        self.cost_rates = {key: Rate() for key in COSTS}

    def add(self, row, *, attributable):
        self.calls += 1
        outcome = row.get("outcome")
        self.outcomes[outcome if isinstance(outcome, str) and outcome in EXIT_CODES else "unknown"] += 1
        timings = row.get("timings")
        timings = timings if isinstance(timings, dict) else {}
        for stage, metric in self.timings.items():
            metric.add(_number(timings.get(stage)))
        measures = {key: _number(row.get(key)) for key in MEASURES}
        for key, metric in self.measures.items():
            metric.add(measures[key])
        if row.get("reused") is True:
            self.reused += 1
            return
        if not attributable:
            self.route_excluded += 1
            return
        seconds = measures["audio_seconds"]
        if outcome in ("succeeded", "partial"):
            self.speed.add(_number(timings.get("total")), seconds)
            self.provider_speed.add(measures["provider_inference_seconds"], seconds)
        for key, rate in self.cost_rates.items():
            rate.add(measures[key], seconds)

    def document(self):
        return {"calls": self.calls, "reused_calls": self.reused, "route_attribution_excluded": self.route_excluded,
                "outcomes": dict(self.outcomes),
                "call_totals": {key: metric.document(self.calls) for key, metric in self.measures.items()},
                "timings_seconds": {stage: metric.document(self.calls) for stage, metric in self.timings.items()},
                "wall_seconds_per_audio_second": self.speed.document(),
                "provider_seconds_per_audio_second": self.provider_speed.document(),
                **{f"{key}_per_audio_hour": rate.document(scale=3600) for key, rate in self.cost_rates.items()}}


def _dimension(row, dimension):
    value = row.get(DIMENSIONS[dimension])
    return value if isinstance(value, str) and value else None


def report(by, since, until, filters):
    groups = defaultdict(Group)
    invalid = 0
    with read_ledger() as lines:
        for line in lines:
            try:
                row = json.loads(line, parse_float=Decimal, parse_constant=lambda _: None)
                if not isinstance(row, dict) or not line.endswith(b"\n"):
                    raise ValueError("expected a complete JSON object")
                stamp = _time(row.get("time"))
            except (ValueError, OverflowError, RecursionError):
                invalid += 1
                continue
            if (since is not None and stamp < since) or (until is not None and stamp >= until):
                continue
            if any(value is not None and _dimension(row, key) != value for key, value in filters.items()):
                continue
            key = _dimension(row, by)
            attributable = by not in ("route", "model") or (
                key is not None and row.get("other_cloud_route") is False)
            groups[key].add(row, attributable=attributable)
    return {"schema": "ai-transcribe-usage/1", "by": by, "filters": filters,
            "since": since.isoformat() if since else None, "until": until.isoformat() if until else None,
            "invalid_rows": invalid,
            "groups": [{"key": key, **group.document()}
                       for key, group in sorted(groups.items(), key=lambda item: (item[0] is None, item[0]))]}


def _human(document):
    print("Usage by " + document["by"])
    print("Call totals show known sums and their call counts. Bytes are transcription HTTP request bodies.")
    print("Rates pair known values with audio duration, exclude reuse, and use end-to-end wall time for speed.")
    print("Provider inference seconds use reported generation time when the full call is observed.")
    if document["by"] in ("route", "model"):
        print("Route and model rates require attributable calls. Call totals include other routes and historical rows.")
    if not document["groups"]:
        print("No matching calls.")
    for group in document["groups"]:
        key = "unknown" if group["key"] is None else json.dumps(group["key"])
        outcomes = ", ".join(f"{status} {count}" for status, count in sorted(group["outcomes"].items()))
        print(f"{key}  {group['calls']} calls ({outcomes}), {group['reused_calls']} reused")
        measures = {**group["call_totals"], "client_elapsed_seconds": group["timings_seconds"]["total"]}
        for field, measure in measures.items():
            amount = "unknown" if measure["sum"] is None else str(measure["sum"])
            print(f"  {field}  {amount} ({measure['known_calls']} known, {measure['missing_calls']} missing)")
        for field in ("wall_seconds_per_audio_second", "provider_seconds_per_audio_second",
                      "estimated_usd_per_audio_hour", "reported_usd_per_audio_hour"):
            rate = group[field]
            amount = "unknown" if rate["value"] is None else f"{rate['value']:.8g}"
            print(f"  {field}  {amount} ({rate['calls']} paired calls, {rate['audio_seconds']} audio seconds)")
    if document["invalid_rows"]:
        print(f"Skipped {document['invalid_rows']} unreadable ledger rows.")


def main(argv):
    keys.adopt_environment()
    from .commands import Parser, emit, respond

    parser = Parser(prog="ai-transcribe usage", description="Report persisted transcription usage.",
                    epilog="Use --by to group rows or --json for the default report.")
    parser.add_argument("--by", choices=DIMENSIONS, default="route", help="Group by route (default), observed model, setup or caller tag")
    parser.add_argument("--since", type=_bound, help="Inclusive ISO date or timestamp (UTC if no offset)")
    parser.add_argument("--until", type=_bound, help="Exclusive ISO date or timestamp (UTC if no offset)")
    parser.add_argument("--route", help="Select a reading or single dispatched route ID")
    parser.add_argument("--model", help="Select an observed model")
    parser.add_argument("--setup", help="Select a setup name")
    parser.add_argument("--caller", help="Select a caller tag")
    parser.add_argument("--json", action="store_true", help="Print the ai-transcribe-usage/1 report")
    if not argv:
        parser.print_help()
        return 0

    def arguments():
        args = parser.parse_args(argv)
        if args.since is not None and args.until is not None and args.until <= args.since:
            parser.error("--until must follow --since")
        return args

    args = respond("usage", arguments)
    if not hasattr(args, "by"):
        return emit(args, "--json" in argv)
    try:
        document = report(args.by, args.since, args.until, {key: getattr(args, key) for key in DIMENSIONS})
    except OSError:
        print("ai-transcribe usage: the usage ledger could not be read", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(document, sort_keys=True, allow_nan=False))
    else:
        _human(document)
    return 0
