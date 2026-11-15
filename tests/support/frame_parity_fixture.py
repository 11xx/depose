"""Reproducible synthetic native tracks and qualification-oracle vectors."""
import argparse
import base64
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import tempfile
import wave
import zlib

import numpy as np

from support.phonotope_fixture import CPU_IDENTITY, LABELS, bundle, canonical, digest, disagreements, span, track

RATE = 16000
POLICIES = [
    {"threshold": .2, "minimum_seconds": 30, "bridge_seconds": 2, "padding_seconds": 1},
    {"threshold": .2, "minimum_seconds": 30, "bridge_seconds": 30, "padding_seconds": 1},
    {"threshold": .2, "minimum_seconds": 1, "bridge_seconds": 2, "padding_seconds": 0},
    {"threshold": .2, "minimum_seconds": 1, "bridge_seconds": 2, "padding_seconds": 1 / RATE},
    {"threshold": .5, "minimum_seconds": 30, "bridge_seconds": 2, "padding_seconds": 1},
    {"threshold": .2, "minimum_seconds": 30 + 1 / RATE, "bridge_seconds": 2, "padding_seconds": .5},
]
CASES = [
    {"id": "instrumental-sparse-spikes", "samples": 150 * RATE,
     "bands": [[4000, 4001, .43, .02], [8000, 8001, .43, .02], [12000, 12001, .43, .02]]},
    {"id": "speech-and-singing", "samples": 100 * RATE,
     "bands": [[3500, 4500, .9, .02], [7000, 8000, .01, .9]], "reverse_columns": True},
    {"id": "uncertain-low-band", "samples": 100 * RATE,
     "bands": [[3500, 4500, .1, .02]], "speech_off": .05},
    {"id": "uncovered-snip-tail", "samples": 100 * RATE + 73, "tail": "snip"},
    {"id": "clipped-edges-and-origin", "samples": 30 * RATE + 73, "origin": 37},
    {"id": "bridge-and-duration-boundaries", "samples": 40 * RATE,
     "bands": [[200, 300, .43, .02], [500, 501, .43, .02], [801, 802, .43, .02],
               [3800, 3801, .43, .02]]},
    {"id": "threshold-equality", "samples": 70 * RATE,
     "bands": [[3000, 3001, .25, .02]], "thresholds": [.25]},
    {"id": "binary32-threshold", "samples": 70 * RATE,
     "bands": [[3000, 3001, .2, .02]], "thresholds": [.200000003, .20000002]},
    {"id": "detector-presence-veto", "samples": 100 * RATE,
     "bands": [[0, 10000, .1, .02]], "speech_on": .05, "speech_off": .05,
     "presence_veto": True},
    {"id": "failed-native-prefix", "samples": 100 * RATE, "failed_prefix": True},
    {"id": "no-aed", "samples": 100 * RATE, "mode": "energy"},
    {"id": "zero-frame-snip", "samples": 399, "tail": "snip"},
]


def write_documents(directory, evidence):
    body = canonical(evidence)
    (directory / "evidence.json").write_bytes(body)
    partition = {key: evidence[key] for key in ("input", "fusion", "partition")}
    partition.update(schema="phonotope-partition/1", evidence_sha256=digest(body))
    (directory / "partition.json").write_bytes(canonical(partition))
    files = [{"path": p.name, "role": "track" if p.suffix == ".track" else p.stem,
              "sha256": digest(p.read_bytes()), "bytes": p.stat().st_size}
             for p in sorted(directory.iterdir()) if p.name != "manifest.json"]
    (directory / "manifest.json").write_bytes(canonical({"schema": "phonotope-bundle/1", "files": files}))


def _append_state(rows, label, left, right, state):
    if left >= right:
        return
    if rows and rows[-1]["label"] == label and rows[-1]["state"] == state:
        rows[-1]["span"]["end"] = right
    else:
        rows.append({"label": label, "span": span(left, right), "state": state})


def _float32(value):
    return float(np.float32(value))


def synthetic_bundle(directory, case):
    samples = case["samples"]
    descriptor = {"pcm_sha256": digest(b"synthetic frame parity"), "samples": samples,
                  "sample_rate": RATE, "format": "s16le-mono", "clock": {"offset": -2.0, "rate": 1 / RATE}}
    bundle(directory, descriptor, case.get("mode", "music"))
    if case.get("mode") == "energy":
        return
    evidence = json.loads((directory / "evidence.json").read_bytes())
    aed = evidence["passes"][1]
    origin, hop, window = case.get("origin", 0), 160, 400
    partial = case.get("tail", "partial") == "partial"
    count = max(0, math.ceil((samples - origin) / hop) if partial else 1 + (samples - origin - window) // hop)
    if case.get("failed_prefix"):
        count //= 2
        aed["outcome"] = {"status": "failed", "error_code": "detector-failed"}
    aed["frame_grid"].update(origin_samples=origin, tail="partial" if partial else "snip")
    rows = [(.01, .02, 1.0)] * count
    for first, last, speech, singing in case.get("bands", []):
        rows[first:min(last, count)] = [(speech, singing, 1.0)] * (min(last, count) - first)
    rows = [struct.unpack("<fff", struct.pack("<fff", *row)) for row in rows]
    columns = aed["track"]["columns"]
    if case.get("reverse_columns"):
        columns = list(reversed(columns))
        native = [tuple(reversed(row)) for row in rows]
    else:
        native = rows
    aed["track"] = track(directory, "aed.track", columns, native)
    covered = min(samples, origin + count * hop)
    aed["uncovered"] = ([span(0, origin)] if origin else []) + ([span(covered, samples)] if covered < samples else [])
    if not count:
        aed["uncovered"] = [span(0, samples)]
    states, segments = [], []
    for column, label in enumerate(LABELS):
        if label not in LABELS[:3]:
            _append_state(states, label, 0, samples, "not-evaluated")
            continue
        options = aed["options"]["values"]["classes"][column]["hysteresis"]
        if label == "speech":
            options.update(on=_float32(case.get("speech_on", .5)), off=_float32(case.get("speech_off", .5)))
        on, off = (float(np.float32(options[key])) for key in ("on", "off"))
        active, intervals = None, []
        for frame, row in enumerate(rows):
            value = row[column]
            if active is None and value >= on:
                active = frame
            if active is not None and value < off:
                intervals.append((active, frame))
                active = None
        if active is not None:
            intervals.append((active, count))
        for first, last in intervals:
            left, right = origin + first * hop, min(samples, origin + last * hop)
            weights = [min(samples, origin + (i + 1) * hop) - (origin + i * hop) for i in range(first, last)]
            values = [row[column] for row in rows[first:last]]
            segments.append({"pass_id": "aed", "label": label, "span": span(left, right),
                "score_mean": _float32(sum(v * w for v, w in zip(values, weights)) / sum(weights)),
                "score_max": _float32(max(values)), "hysteresis": dict(options)})
        _append_state(states, label, 0, origin, "not-evaluated")
        index = 0
        for frame, row in enumerate(rows):
            while index < len(intervals) and intervals[index][1] <= frame:
                index += 1
            present = index < len(intervals) and intervals[index][0] <= frame
            state = "present" if present else "absent" if row[column] < off else "uncertain"
            _append_state(states, label, origin + frame * hop, min(samples, origin + (frame + 1) * hop), state)
        _append_state(states, label, covered if count else 0, samples, "not-evaluated")
    aed["states"] = states
    evidence["segments"] = segments
    bounds = sorted({0, samples, *(s["span"][key] for s in segments for key in ("start", "end"))})
    cells = []
    for left, right in zip(bounds, bounds[1:]):
        labels = [{"pass_id": "aed", "label": s["label"], "mean": s["score_mean"], "maximum": s["score_max"]}
                  for s in segments if s["span"]["start"] <= left < s["span"]["end"]]
        if not labels:
            labels = [{"pass_id": "energy", "label": "other", "mean": 1.0, "maximum": 1.0}]
        if cells and cells[-1]["labels"] == labels:
            cells[-1]["span"]["end"] = right
        else:
            cells.append({"span": span(left, right), "labels": labels})
    evidence["partition"] = cells
    evidence["disagreements"] = disagreements(evidence["passes"], samples)
    write_documents(directory, evidence)


def replay_native(directory, files):
    directory.mkdir()
    for name, compressed in files.items():
        (directory / name).write_bytes(zlib.decompress(base64.b64decode(compressed)))


ORACLE = """
import json, sys
from pathlib import Path
import numpy as np
from detect import read_track
from policy import Policy, skip_spans
root = Path(sys.argv[1])
cases = json.loads(Path(sys.argv[2]).read_text())
result = []
for case in cases:
    directory = root / case['id']
    evidence = json.loads((directory / 'evidence.json').read_text())
    aed = next(p for p in evidence['passes'] if p['id'] == 'aed')
    scores = read_track(directory, aed['track']) if aed['track'] else np.empty((0, 0))
    policies = case['policies']
    result.append({**case, 'summary': json.loads((directory / 'verified.json').read_text()),
        'vectors': [{'policy': p, 'skipped': skip_spans(evidence, scores, Policy(**p))} for p in policies],
        'trusted_spans': skip_spans(evidence, scores, Policy(1, 0, 0, 0))})
print(json.dumps(result, allow_nan=False))
"""


def seconds(value):
    if not 0 < float(value) < math.inf:
        raise argparse.ArgumentTypeError(f"{value!r} is not a positive finite number of seconds")
    return float(value)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phonotope", required=True, type=Path)
    parser.add_argument("--qualification-directory", required=True, type=Path)
    parser.add_argument("--scratch", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--command-timeout", type=seconds, default=600.,
                        help="seconds each phonotope or oracle command may run (default 600)")
    args = parser.parse_args()
    binary, qualification = args.phonotope.resolve(), args.qualification_directory.resolve()
    timeout = args.command_timeout
    args.scratch.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.scratch) as temporary:
        root = Path(temporary)
        cases = []
        for recipe in CASES:
            case = {**recipe, "policies": POLICIES + [dict(POLICIES[0], threshold=t) for t in recipe.get("thresholds", [])]}
            directory = root / case["id"]
            synthetic_bundle(directory, case)
            cases.append(case)
        pcm = root / "synthetic-silence.wav"
        samples = 36 * RATE + 1
        with wave.open(str(pcm), "wb") as handle:
            handle.setparams((1, 2, RATE, samples, "NONE", "not compressed"))
            handle.writeframes(b"\0\0" * samples)
        directory = root / "native-silence"
        subprocess.run([str(binary), "detect", "--pcm", str(pcm), "--samples", str(samples),
            "--sha256", digest(pcm.read_bytes()), "--clock", '{"offset":0.0,"rate":0.0000625}',
            "--threads", "1", "--device", "cpu", "--out", str(directory), "--json"],
            check=True, capture_output=True, timeout=timeout)
        evidence = json.loads((directory / "evidence.json").read_bytes())
        for p in evidence["passes"]:
            if p["options"]["kind"] == "detector":
                p["options"]["values"]["cpu_identity"] = CPU_IDENTITY
        write_documents(directory, evidence)
        cases.append({"id": "native-silence", "samples": samples, "policies": POLICIES,
            "native_files": {p.name: base64.b64encode(zlib.compress(p.read_bytes(), 9)).decode()
                             for p in sorted(directory.iterdir())}})
        for case in cases:
            directory = root / case["id"]
            checked = subprocess.run([str(binary), "verify", str(directory), "--json"], capture_output=True, text=True,
                                     timeout=timeout)
            if checked.returncode:
                raise ValueError(f"{case['id']}: {checked.stdout} {checked.stderr}")
            (directory / "verified.json").write_text(json.dumps(json.loads(checked.stdout)["result"]))
        input_path = root / "cases.json"
        input_path.write_text(json.dumps(cases))
        env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "UV_CACHE_DIR": str(root / "uv-cache")}
        result = subprocess.run(["uv", "run", "--frozen", "--no-sync", "--offline", "python", "-c", ORACLE,
                                 str(root), str(input_path)], cwd=qualification, env=env,
                                check=True, capture_output=True, text=True, timeout=timeout)
        fixture = {"schema": "ai-transcribe-frame-parity/1",
                   "phonotope_version": subprocess.check_output([str(binary), "--version"], text=True,
                                                                timeout=timeout).strip(),
                   "phonotope_sha256": digest(binary.read_bytes()),
                   "bundle_phonotope_version": subprocess.check_output([str(binary), "--version"], text=True,
                                                                       timeout=timeout).strip(),
                   "bundle_phonotope_sha256": digest(binary.read_bytes()),
                   "oracle_sha256": {name: digest((qualification / name).read_bytes())
                                     for name in ("policy.py", "detect.py", "prepare.py")},
                   "cases": json.loads(result.stdout)}
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(fixture, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
