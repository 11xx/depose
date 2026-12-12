"""Summarize only numeric timings from native dictation events."""
from __future__ import annotations

import json
import math
import statistics
import subprocess
from collections import Counter

from .intake_client import IntakeError


_FIELDS = {
    "release_to_paste_ms": "Key release to paste",
    "start_to_audio_ms": "Press to recording",
    "release_to_worker_ms": "Delivery queue",
    "release_to_encoded_ms": "Release to encoded audio",
    "encoded_to_synced_ms": "Audio storage sync",
    "release_to_sealed_ms": "Release to sealed audio",
    "release_to_engine_ms": "Release to engine start",
    "engine_to_requested_ms": "Engine to upload request",
    "route_resolve_ms": "Route resolution",
    "observation_ms": "Source inspection",
    "prepare_ms": "Media preparation",
    "reserve_ms": "Daily cost reservation",
    "requested_to_authorized_ms": "Remaining custody wait",
    "authorized_to_admitted_ms": "Exposure record",
    "release_to_admitted_ms": "Release to admission",
    "admitted_to_text_ms": "Admission to text",
    "network_ms": "Cloud requests",
    "model_load_ms": "Local model load",
    "inference_ms": "Local inference",
    "usage_write_ms": "Usage receipt",
    "text_to_saved_ms": "Transcript storage",
    "saved_to_paste_ms": "Paste dispatch",
}


def _duration(value):
    return type(value) in (int, float) and 0 <= value < 10**12


def summarize(lines):
    samples = {key: [] for key in _FIELDS}
    counts = Counter()
    for line in lines:
        try:
            row = json.loads(line)
        except (ValueError, RecursionError):
            continue
        if not isinstance(row, dict) or "dictation_take" not in row or not _duration(row.get("release_to_paste_ms")):
            continue
        counts["pastes"] += 1
        attempts = row.get("cloud_attempts")
        if isinstance(attempts, list) and attempts:
            counts["cloud"] += 1
            if all(isinstance(a, dict) and _duration(a.get("elapsed_ms")) for a in attempts):
                samples["network_ms"].append(sum(a["elapsed_ms"] for a in attempts))
        for key, values in samples.items():
            if key != "network_ms" and _duration(value := row.get(key)):
                values.append(value)
    stages = {}
    for key, values in samples.items():
        if values:
            values.sort()
            stages[key] = {"count": len(values), "median": round(statistics.median(values), 1),
                           "p95": values[math.ceil(0.95 * len(values)) - 1], "max": values[-1]}
    return {"pastes": counts["pastes"], "with_cloud_attempts": counts["cloud"], "stages_ms": stages}


def report(limit, as_json):
    if not 1 <= limit <= 10000:
        raise IntakeError("Select between 1 and 10000 recent events")
    try:
        result = subprocess.run(["journalctl", "--user", "-u", "depose-intake.service", "--no-pager",
                                 "-o", "cat", "--grep", r'^\{"dictation_take":', "-n", str(limit)],
                                capture_output=True, timeout=30)
    except subprocess.TimeoutExpired as exc:
        raise IntakeError("The dictation journal did not respond in time") from exc
    if result.returncode and (result.returncode != 1 or result.stderr):
        raise IntakeError("Cannot read the user journal for depose-intake.service")
    data = summarize(result.stdout.splitlines())
    if as_json:
        print(json.dumps(data))
        return
    print(f"{data['pastes']} timed pastes, {data['with_cloud_attempts']} with cloud attempts")
    if data["pastes"]:
        print(f"{'Overlapping stages (ms)':<30}{'Count':>7}{'Median':>10}{'P95':>10}{'Max':>10}")
        for key, row in data["stages_ms"].items():
            print(f"{_FIELDS[key]:<30}{row['count']:>7}{row['median']:>10.1f}{row['p95']:>10.1f}{row['max']:>10.1f}")
