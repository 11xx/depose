"""Synthetic, sample-addressed phonotope CLI bundles for consumer tests."""
import argparse
from copy import deepcopy
import hashlib
import json
import struct
from pathlib import Path

LABELS = ("speech", "singing", "music", "silence", "other")
RULE = "consecutive-on-hysteresis-v1"
HYSTERESIS = {"rule": RULE, "on": 0.5, "off": 0.5, "min_on_samples": 0, "min_off_samples": 0}
CPU_IDENTITY = {"architecture": "example-arch", "models": ["Example CPU"],
                "feature_sets": [["feature-a", "feature-b"]]}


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


def unrequested(p, samples):
    return {**p, "outcome": {"status": "not-requested", "error_code": None}, "track": None,
            "uncovered": [span(0, samples)],
            "states": [{"label": label, "span": span(0, samples), "state": "not-requested"} for label in LABELS]}


def disagreements(passes, samples):
    result = []
    for label in LABELS:
        for kind in ("presence", "silence-vs-learned") if label in LABELS[:3] else ("presence",):
            labels = (label, "silence") if kind == "silence-vs-learned" else (label,)
            bounds = sorted({0, samples, *(s["span"][key] for p in passes for s in p["states"]
                                           if s["label"] in labels for key in ("start", "end"))})
            projected = []
            for left, right in zip(bounds, bounds[1:]):
                observations = [{"pass_id": p["id"], "label": observed, "score": None,
                    "state": next(s["state"] for s in p["states"] if s["label"] == observed and
                                  s["span"]["start"] <= left < s["span"]["end"])}
                                for p in passes for observed in labels]
                positive = [o for o in observations if o["label"] == label and o["state"] == "present"]
                other = [o for o in observations if o["label"] == ("silence" if kind == "silence-vs-learned" else label)
                         and o["state"] == ("present" if kind == "silence-vs-learned" else "absent")]
                if any(a["pass_id"] != b["pass_id"] for a in positive for b in other):
                    if projected and projected[-1]["span"]["end"] == left and projected[-1]["observations"] == observations:
                        projected[-1]["span"]["end"] = right
                    else:
                        projected.append({"kind": kind, "label": label, "span": span(left, right), "observations": observations})
            result.extend(projected)
    return result


def bundle(directory, descriptor, mode):
    requested_mode = mode
    mode = {"unavailable-nonnull-device": "aed-unavailable",
            "unrequested-nonnull-device": "energy",
            "gpu-device-cpu-identity": "cpu-identity"}.get(mode, mode)
    directory.mkdir()
    samples = descriptor["samples"]
    energy = {"id": "energy", "kind": "energy", "detector": {
        "name": "phonotope:energy-rms", "version": "2026.10.5", "revision": "example",
        "asset_manifest_digests": [], "preprocessing_digests": [], "lineage": []},
        "frame_grid": {"origin_samples": 0, "hop_samples": 160, "window_samples": 320, "tail": "partial"},
        "halo": {"left_frames": 0, "right_frames": 0},
        "options": {"kind": "energy", "values": {"rule": RULE, "threshold_dbfs": -60.0, "min_silence_samples": 3200}},
        "outcome": {"status": "succeeded", "error_code": None}, "uncovered": [],
        "states": [{"label": label, "span": span(0, samples),
                    "state": "absent" if label == "silence" else "not-evaluated"} for label in LABELS],
        "track": track(directory, "energy.track", [
            {"native_name": "energy:rms", "label": None, "kind": "rms-amplitude"},
            {"native_name": "energy:below-floor", "label": "silence", "kind": "binary"},
            {"native_name": "energy:digital-zero", "label": None, "kind": "binary"}],
            [(1.0, 0.0, 0.0)] * ((samples + 159) // 160))}
    learned = {**energy, "id": "aed", "kind": "learned",
        "detector": {**energy["detector"], "name": "example:aed"},
        "frame_grid": {**energy["frame_grid"], "window_samples": 400, "tail": "snip" if mode == "tail" else "partial"},
        "options": {"kind": "detector", "values": {"provider": "example", "device": "cpu", "requested_device": "cpu",
            "runtime_version": "1", "threads": 1, "block_frames": 4096,
            "classes": [{"label": label, "smoothing_frames": 5 if mode == "smoothing" else 1,
                         "hysteresis": deepcopy(HYSTERESIS)} for label in LABELS[:3]]}}, "states": []}
    passes, segments, cells = [energy], [], []
    failures = {"aed-failed": ("failed", "detector-failed"),
                "aed-invalid-scores": ("failed", "invalid-scores"),
                "aed-input-changed": ("failed", "input-changed"),
                "aed-cancelled": ("failed", "cancelled"),
                "aed-unavailable": ("unavailable", "provider-unavailable"),
                "cuda-unavailable": ("unavailable", "provider-unavailable"),
                "success-no-track": ("succeeded", None)}
    if mode in failures:
        status, code = failures[mode]
        learned.update(outcome={"status": status, "error_code": code}, track=None, uncovered=[span(0, samples)],
            states=[{"label": label, "span": span(0, samples), "state": "not-evaluated"} for label in LABELS])
        if mode == "aed-unavailable":
            learned["options"]["values"]["device"] = None
        if mode == "cuda-unavailable":
            learned["options"]["values"].update(provider="CUDAExecutionProvider", device=None, requested_device="cuda")
        passes.append(learned)
        cells = [{"span": span(0, samples), "labels": [
            {"pass_id": "energy", "label": "other", "mean": 1.0, "maximum": 1.0}]}]
    elif mode != "energy":
        count = (1 + (samples - 400) // 160 if samples >= 400 else 0) if mode == "tail" else (samples + 159) // 160
        if mode in ("partial", "partial-invalid-scores"):
            count //= 2
            learned["outcome"] = {"status": "failed", "error_code": "invalid-scores" if mode == "partial-invalid-scores" else "detector-failed"}
        covered = min(samples, count * 160)
        vocal_label = "singing" if mode in ("singing", "conflict-singing") else "speech"
        split = min(5 * 16000, covered) if mode in ("three-class", "singing", "conflict", "conflict-singing", "presence") else 0
        runs = [(0, split, vocal_label), (split, covered, "music")]
        runs = [(left, right, label) for left, right, label in runs if left < right]
        rows = [tuple(float(label == vocal_label if i * 160 < split
                            else label == "music") for label in LABELS[:3]) for i in range(count)]
        if mode == "sparse-spikes":
            rows = [(.01, .02, 1.0)] * count
            for i in range(4000, count, 4000):
                rows[i] = (.43, .02, 1.0)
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
                                     "score_mean": 1.0, "score_max": 1.0, "hysteresis": deepcopy(HYSTERESIS)})
        for left, right, label in runs:
            cells.append({"span": span(left, right), "labels": [
                {"pass_id": "aed", "label": label, "mean": 1.0, "maximum": 1.0}]})
        if covered < samples:
            cells.append({"span": span(covered, samples), "labels": [
                {"pass_id": "energy", "label": "other", "mean": 1.0, "maximum": 1.0}]})
        passes.append(learned)
    else:
        if mode == "energy":
            learned["options"]["values"]["device"] = None
        passes.append(unrequested(learned, samples))
        cells = [{"span": span(0, samples), "labels": [
            {"pass_id": "energy", "label": "other", "mean": 1.0, "maximum": 1.0}]}]
    if mode == "uncertain":
        next(state for state in learned["states"] if state["label"] == "speech")["state"] = "uncertain"
    if mode == "aed-only":
        passes[0] = unrequested(energy, samples)
        (directory / "energy.track").unlink()
    elif mode.startswith("conflict"):
        energy["track"] = track(directory, "energy.track", energy["track"]["columns"],
                                [(0.0, 1.0, 1.0)] * ((samples + 159) // 160))
        energy["states"][3]["state"] = "present"
        segments.insert(0, {"pass_id": "energy", "label": "silence", "span": span(0, samples),
                            "score_mean": 1.0, "score_max": 1.0,
                            "hysteresis": {"rule": RULE, "on": 1.0, "off": 1.0, "min_on_samples": 3200, "min_off_samples": 0}})
        for cell in cells:
            cell["labels"].append({"pass_id": "energy", "label": "silence", "mean": 1.0, "maximum": 1.0})
    elif mode == "presence":
        checker = deepcopy(learned)
        checker["id"], checker["detector"]["name"] = "aed-check", "example:aed-check"
        checker["track"] = track(directory, "aed-check.track", [
            {**c, "native_name": "example-check:" + c["label"]} for c in learned["track"]["columns"]],
            [(0.0, 0.0, 1.0)] * ((samples + 159) // 160))
        checker["states"] = [{"label": label, "span": span(0, samples),
                              "state": "present" if label == "music" else "absent" if label in LABELS[:3] else "not-evaluated"}
                             for label in LABELS]
        passes.append(checker)
        segments.append({"pass_id": "aed-check", "label": "music", "span": span(0, samples),
                         "score_mean": 1.0, "score_max": 1.0, "hysteresis": deepcopy(HYSTERESIS)})
        for cell in cells:
            cell["labels"].append({"pass_id": "aed-check", "label": "music", "mean": 1.0, "maximum": 1.0})
            cell["labels"].sort(key=lambda s: (LABELS.index(s["label"]), s["pass_id"]))
    if mode.startswith("cpu-identity"):
        cpu = deepcopy(CPU_IDENTITY)
        if mode == "cpu-identity-extra":
            cpu["extra"] = "example"
        elif mode == "cpu-identity-empty":
            cpu["architecture"] = ""
        elif mode == "cpu-identity-duplicate":
            cpu["models"] *= 2
        elif mode == "cpu-identity-unsorted":
            cpu["feature_sets"] = [["feature-b"], ["feature-a"]]
        elif mode == "cpu-identity-empty-features":
            cpu["feature_sets"] = [[]]
        elif mode == "cpu-identity-type":
            cpu["models"] = "Example CPU"
        elif mode == "cpu-identity-missing":
            del cpu["feature_sets"]
        learned["options"]["values"]["cpu_identity"] = None if mode == "cpu-identity-null" else cpu
    evidence = {"schema": "phonotope-regions/1", "input": descriptor,
        "producer": {"name": "phonotope", "version": "2026.10.5", "commit": "unknown", "dirty": False,
                     "asset_manifest_digests": []}, "passes": passes, "segments": segments,
        "partition": cells, "fusion": {"rule": "attributed-union-energy-remainder-v1",
                                      "input_passes": [p["id"] for p in passes]}, "disagreements": disagreements(passes, samples)}
    if mode in ("missing-energy-rule", "unknown-energy-rule"):
        values = energy["options"]["values"]
        if mode.startswith("missing"):
            del values["rule"]
        else:
            values["rule"] = "example-rule"
    elif mode in ("missing-class-rule", "unknown-class-rule", "missing-segment-rule", "unknown-segment-rule"):
        values = (learned["options"]["values"]["classes"][0]["hysteresis"] if "class" in mode
                  else segments[0]["hysteresis"])
        if mode.startswith("missing"):
            del values["rule"]
        else:
            values["rule"] = "example-rule"
    elif mode == "missing-resolved-device":
        del learned["options"]["values"]["device"]
    elif mode in ("null-success-device", "empty-device", "null-device-cpu-identity", "null-device-null-cpu-identity"):
        learned["options"]["values"]["device"] = "" if mode == "empty-device" else None
        if "cpu-identity" in mode:
            learned["outcome"] = {"status": "failed", "error_code": "detector-failed"}
            learned["options"]["values"]["cpu_identity"] = None if "null-cpu" in mode else deepcopy(CPU_IDENTITY)
    elif mode == "schema":
        evidence["schema"] = "phonotope-regions/2"
    elif mode == "producer-version":
        evidence["producer"]["version"] = "2026.10.4"
    elif mode == "producer-name":
        evidence["producer"]["name"] = "example"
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
    elif mode == "missing-device":
        del learned["options"]["values"]["requested_device"]
    elif mode == "device-mismatch":
        learned["options"]["values"]["requested_device"] = "auto"
    elif mode == "wrong-thread-count":
        learned["options"]["values"]["threads"] = 2
    elif mode == "unexpected-accelerator":
        learned["options"]["values"]["device"] = "cuda"
    elif mode == "missing-smoothing":
        del learned["options"]["values"]["classes"][0]["smoothing_frames"]
    elif mode == "zero-smoothing":
        learned["options"]["values"]["classes"][0]["smoothing_frames"] = 0
    elif mode == "unknown-failure-code":
        learned["outcome"] = {"status": "failed", "error_code": "example-error"}
    if mode in ("conflict-duplicate", "conflict-missing-label", "conflict-kind", "conflict-extra"):
        conflict = evidence["disagreements"][0]
        if mode == "conflict-duplicate":
            conflict["observations"].append(dict(conflict["observations"][0]))
        elif mode == "conflict-missing-label":
            del conflict["observations"][0]["label"]
        elif mode == "conflict-kind":
            conflict["kind"] = "unknown"
        else:
            conflict["observations"][0]["extra"] = True
    if requested_mode in {"unavailable-nonnull-device", "unrequested-nonnull-device"}:
        learned["options"]["values"]["device"] = "cpu"
        learned["options"]["values"]["cpu_identity"] = deepcopy(CPU_IDENTITY)
    elif requested_mode == "gpu-device-cpu-identity":
        learned["options"]["values"]["device"] = "cuda"
    body = canonical(evidence)
    if mode == "duplicate-field":
        body = body.replace(b'"dirty":false', b'"dirty":false,"dirty":false')
    (directory / "evidence.json").write_bytes(body)
    partition = {key: evidence[key] for key in ("input", "fusion", "partition")}
    partition.update(schema="phonotope-partition/1", evidence_sha256=digest(body))
    if mode == "schema-partition":
        partition["schema"] = "phonotope-partition/2"
    (directory / "partition.json").write_bytes(canonical(partition))
    files = [{"path": p.name, "role": "track" if p.suffix == ".track" else p.stem,
              "sha256": digest(p.read_bytes()), "bytes": p.stat().st_size} for p in sorted(directory.iterdir())]
    (directory / "manifest.json").write_bytes(canonical({
        "schema": "phonotope-bundle/2" if mode == "schema-manifest" else "phonotope-bundle/1", "files": files}))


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
    if mode in ("crash", "malformed-error", "signal") or mode == "verify-crash" and operation == "verify":
        if mode == "signal":
            import os
            import signal
            os.kill(os.getpid(), signal.SIGKILL)
        if mode == "malformed-error":
            print("not a JSON envelope")
        sys.exit(101)
    if mode in ("hang", "verify-hang") and operation == ("verify" if mode == "verify-hang" else "detect"):
        import os
        import time
        started = Path(__file__).with_suffix(".pid")
        partial = started.with_name(started.name + ".partial")
        partial.write_text(str(os.getpid()))
        os.replace(partial, started)
        time.sleep(60)
    if mode in ("metadata-limit", "asset-integrity") or mode == "verify-asset-integrity" and operation == "verify":
        code = "asset-integrity" if "asset-integrity" in mode else "metadata-limit"
        exit_code = 9 if code == "asset-integrity" else 4
        print(canonical({"schema": "phonotope-cli/1", "status": "error", "operation": operation,
                         "error": {"code": code, "message": "Example failure", "exit_code": exit_code}}).decode(), end="")
        sys.exit(exit_code)
    if mode == "published-unsynced-verify-failure" and operation == "verify":
        print(canonical({"schema": "phonotope-cli/1", "status": "error", "operation": "verify",
                         "error": {"code": "integrity", "message": "Example failure", "exit_code": 4}}).decode(), end="")
        sys.exit(4)
    if mode in ("failure", "provider-unavailable", "invalid-scores-error", "exit-mismatch", "schema-cli-error") or mode in ("verify-failure", "verify-execution-failure") and operation == "verify":
        print(canonical({"schema": "phonotope-cli/2" if mode == "schema-cli-error" else "phonotope-cli/1", "status": "error", "operation": operation,
                         "error": {"code": "invalid-scores" if mode == "invalid-scores-error" else
                                   "provider-unavailable" if mode == "provider-unavailable" else
                                   "detector" if operation == "detect" or mode == "verify-execution-failure" else "integrity",
                                   "message": "Example failure", "exit_code": 7 if mode == "exit-mismatch" else
                                   6 if operation == "detect" else 4}}).decode(), end="")
        sys.exit(6 if operation == "detect" else 4)
    if operation == "detect":
        parser = argparse.ArgumentParser()
        for key in ("pcm", "clock", "sha256", "samples", "out"):
            parser.add_argument("--" + key, required=True)
        parser.add_argument("--json", action="store_true")
        parser.add_argument("--device", required=True)
        parser.add_argument("--threads", type=int, required=True)
        args = parser.parse_args(sys.argv[2:])
        assert args.device == ("cuda" if mode == "cuda-unavailable" else "cpu") and args.threads == 1
        assert digest(Path(args.pcm).read_bytes()) == args.sha256
        directory = Path(args.out)
        bundle(directory, {"pcm_sha256": args.sha256, "samples": int(args.samples), "sample_rate": 16000,
                           "format": "s16le-mono", "clock": json.loads(args.clock)}, mode)
    else:
        assert operation == "verify" and sys.argv[-1] == "--json"
        directory = Path(sys.argv[2])
        for member in json.loads((directory / "manifest.json").read_bytes())["files"]:
            assert digest((directory / member["path"]).read_bytes()) == member["sha256"]
    if mode.startswith("published-unsynced") and operation == "detect":
        result = summary(directory)
        if mode == "published-unsynced-summary-mismatch":
            result["samples"] += 1
        envelope = {"schema": "phonotope-cli/1", "operation": "detect", "status": "published-unsynced",
                    "result": result, "error": {"code": "published-unsynced", "message": "Example sync failure",
                                               "exit_code": 7 if mode == "published-unsynced-exit-mismatch" else 8}}
        if mode == "published-unsynced-extra":
            envelope["extra"] = True
        elif mode == "published-unsynced-error-code":
            envelope["error"]["code"] = "example"
        print(canonical(envelope).decode(), end="")
        sys.exit(8)
    print(canonical({"schema": "phonotope-cli/2" if mode == "schema-cli" else "phonotope-cli/1", "operation": operation, "status": "ok",
                     "result": summary(directory)}).decode(), end="")
