"""Synthetic, sample-addressed phonotope CLI bundles for consumer tests."""
import argparse
import hashlib
import json
import struct
from pathlib import Path

LABELS = ("speech", "singing", "music", "silence", "other")
HYSTERESIS = {"on": 0.5, "off": 0.5, "min_on_samples": 0, "min_off_samples": 0}


def canonical(value):
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
            .replace(':6.25e-05', ':0.0000625') + "\n").encode()


def digest(body):
    return hashlib.sha256(body).hexdigest()


def span(start, end):
    return {"start": start, "end": end}


def track(directory, name, columns, rows):
    body = b"PHTRK001" + struct.pack("<I", len(columns))
    for first in range(0, len(rows), 4096):
        block = rows[first:first + 4096]
        body += struct.pack("<QI", first, len(block))
        body += b"".join(struct.pack("<" + "f" * len(columns), *row) for row in block)
    (directory / name).write_bytes(body)
    return {"path": name, "sha256": digest(body), "bytes": len(body), "frames": len(rows), "columns": columns}


def bundle(directory, descriptor, mode):
    directory.mkdir()
    samples = descriptor["samples"]
    energy = {"id": "energy", "kind": "energy", "detector": {
        "name": "phonotope:energy-rms", "version": "2026.10.5", "revision": "example",
        "asset_manifest_digests": [], "preprocessing_digests": [], "lineage": []},
        "frame_grid": {"origin_samples": 0, "hop_samples": 160, "window_samples": 320, "tail": "partial"},
        "halo": {"left_frames": 0, "right_frames": 0},
        "options": {"kind": "energy", "values": {"threshold_dbfs": -60.0, "min_silence_samples": 3200}},
        "outcome": {"status": "succeeded", "error_code": None}, "uncovered": [],
        "states": [{"label": label, "span": span(0, samples),
                    "state": "absent" if label == "silence" else "not-evaluated"} for label in LABELS],
        "track": track(directory, "energy.track", [
            {"native_name": "energy:rms", "label": None, "kind": "rms-amplitude"},
            {"native_name": "energy:below-floor", "label": "silence", "kind": "binary"},
            {"native_name": "energy:digital-zero", "label": None, "kind": "binary"}],
            [(1.0, 0.0, 0.0)] * ((samples + 159) // 160))}
    passes, segments, cells = [energy], [], []
    if mode != "energy":
        learned = {**energy, "id": "aed", "kind": "learned",
            "detector": {**energy["detector"], "name": "example:aed"},
            "frame_grid": {**energy["frame_grid"], "window_samples": 400, "tail": "snip" if mode == "tail" else "partial"},
            "options": {"kind": "detector", "values": {"provider": "example", "device": "cpu",
                "runtime_version": "1", "threads": 1, "block_frames": 4096,
                "classes": [{"label": label, "hysteresis": HYSTERESIS} for label in LABELS[:3]]}},
            "states": []}
        count = (1 + (samples - 400) // 160 if samples >= 400 else 0) if mode == "tail" else (samples + 159) // 160
        if mode == "partial":
            count //= 2
            learned["outcome"] = {"status": "failed", "error_code": "detector-failed"}
        covered = min(samples, count * 160)
        split = min(5 * 16000, covered) if mode in ("three-class", "singing") else 0
        runs = [(0, split, "singing" if mode == "singing" else "speech"), (split, covered, "music")]
        runs = [(left, right, label) for left, right, label in runs if left < right]
        rows = [tuple(float(label == ("singing" if mode == "singing" else "speech") if i * 160 < split
                            else label == "music") for label in LABELS[:3]) for i in range(count)]
        learned["track"] = track(directory, "aed.track", [
            {"native_name": "example:" + label, "label": label, "kind": "sigmoid-uncalibrated"}
            for label in LABELS[:3]], rows)
        learned["uncovered"] = [span(covered, samples)] if covered < samples else []
        for label in LABELS:
            if label not in LABELS[:3]:
                learned["states"].append({"label": label, "span": span(0, samples), "state": "not-evaluated"})
                continue
            for left, right, active in runs:
                state = "present" if label == active else "absent"
                previous = learned["states"][-1] if learned["states"] else None
                if previous and previous["label"] == label and previous["state"] == state:
                    previous["span"]["end"] = right
                else:
                    learned["states"].append({"label": label, "span": span(left, right), "state": state})
            if covered < samples:
                learned["states"].append({"label": label, "span": span(covered, samples), "state": "not-evaluated"})
        for label in LABELS[:3]:
            for left, right, active in runs:
                if label == active:
                    segments.append({"pass_id": "aed", "label": label, "span": span(left, right),
                                     "score_mean": 1.0, "score_max": 1.0, "hysteresis": HYSTERESIS})
        for left, right, label in runs:
            cells.append({"span": span(left, right), "labels": [
                {"pass_id": "aed", "label": label, "mean": 1.0, "maximum": 1.0}]})
        if covered < samples:
            cells.append({"span": span(covered, samples), "labels": [
                {"pass_id": "energy", "label": "other", "mean": 1.0, "maximum": 1.0}]})
        passes.append(learned)
    else:
        cells = [{"span": span(0, samples), "labels": [
            {"pass_id": "energy", "label": "other", "mean": 1.0, "maximum": 1.0}]}]
    evidence = {"schema": "phonotope-regions/1", "input": descriptor,
        "producer": {"name": "phonotope", "version": "2026.10.5", "commit": "unknown", "dirty": False,
                     "asset_manifest_digests": []}, "passes": passes, "segments": segments,
        "partition": cells, "fusion": {"rule": "attributed-union-energy-remainder-v1",
                                      "input_passes": [p["id"] for p in passes]}, "disagreements": []}
    if mode == "schema":
        evidence["schema"] = "phonotope-regions/2"
    elif mode == "digest":
        descriptor["pcm_sha256"] = "0" * 64
    elif mode == "clock":
        descriptor["clock"]["offset"] += 1
    elif mode == "signed-zero":
        descriptor["clock"]["offset"] = -0.0
    elif mode == "count":
        descriptor["samples"] += 1
    elif mode == "unknown-field":
        passes[0]["detector"]["extra"] = True
    body = canonical(evidence)
    if mode == "duplicate-field":
        body = body.replace(b'"dirty":false', b'"dirty":false,"dirty":false')
    (directory / "evidence.json").write_bytes(body)
    partition = {key: evidence[key] for key in ("input", "fusion", "partition")}
    partition.update(schema="phonotope-partition/1", evidence_sha256=digest(body))
    (directory / "partition.json").write_bytes(canonical(partition))
    files = [{"path": p.name, "role": "track" if p.suffix == ".track" else p.stem,
              "sha256": digest(p.read_bytes()), "bytes": p.stat().st_size} for p in sorted(directory.iterdir())]
    (directory / "manifest.json").write_bytes(canonical({"schema": "phonotope-bundle/1", "files": files}))


def summary(directory):
    evidence = json.loads((directory / "evidence.json").read_bytes())
    return {"manifest_sha256": digest((directory / "manifest.json").read_bytes()),
            "evidence_sha256": digest((directory / "evidence.json").read_bytes()),
            "samples": evidence["input"]["samples"], "passes": len(evidence["passes"])}


def main(mode):
    import sys
    if sys.argv[1:] == ["--version"]:
        print("phonotope 2026.10.5 example")
        return
    operation = sys.argv[1]
    if mode == "failure" or mode == "verify-failure" and operation == "verify":
        print(canonical({"schema": "phonotope-cli/1", "status": "error", "operation": operation,
                         "error": {"code": "detector" if operation == "detect" else "integrity",
                                   "message": "Example failure", "exit_code": 6 if operation == "detect" else 4}}).decode(), end="")
        sys.exit(6 if operation == "detect" else 4)
    if operation == "detect":
        parser = argparse.ArgumentParser()
        for key in ("pcm", "clock", "sha256", "samples", "out"):
            parser.add_argument("--" + key, required=True)
        parser.add_argument("--json", action="store_true")
        args = parser.parse_args(sys.argv[2:])
        assert digest(Path(args.pcm).read_bytes()) == args.sha256
        directory = Path(args.out)
        bundle(directory, {"pcm_sha256": args.sha256, "samples": int(args.samples), "sample_rate": 16000,
                           "format": "s16le-mono", "clock": json.loads(args.clock)}, mode)
    else:
        assert operation == "verify" and sys.argv[-1] == "--json"
        directory = Path(sys.argv[2])
        for member in json.loads((directory / "manifest.json").read_bytes())["files"]:
            assert digest((directory / member["path"]).read_bytes()) == member["sha256"]
    print(canonical({"schema": "phonotope-cli/1", "operation": operation, "status": "ok",
                     "result": summary(directory)}).decode(), end="")
