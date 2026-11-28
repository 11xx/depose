"""Verified phonotope bundles over the consumer's reference sample clock."""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import stat
import struct
import subprocess
import tempfile
from bisect import bisect_right
from dataclasses import replace
from pathlib import Path

from ._archive import open_reader
from .domain import (Classification, IdKind, OpaqueId, Producer, RegionLabel,
                     Selection, Sha256, SpeechMap, SpeechRegion)
from .local.assets import LocalError
from .stage_tools import ByteObservation
from .pipeline.effects import publish_bytes, publish_file

LABELS = {"speech", "singing", "music", "silence", "other"}
STATES = {"present", "absent", "uncertain", "not-evaluated", "not-requested"}
SPAN = {"start": int, "end": int}
CLOCK = {"offset": float, "rate": float}
INPUT = {"pcm_sha256": "digest", "samples": int, "sample_rate": int, "format": str, "clock": CLOCK}
RULE = {"consecutive-on-hysteresis-v1"}
HYSTERESIS = {"rule": RULE, "on": "score", "off": "score", "min_on_samples": int, "min_off_samples": int}
CPU_IDENTITY = {"architecture": str, "models": [str], "feature_sets": [[str]]}
FAILURE_CODES = {"detector-failed", "provider-unavailable", "invalid-scores", "input-changed", "cancelled"}
COLUMN = {"native_name": str, "label": (LABELS, None),
          "kind": {"sigmoid-uncalibrated", "rms-amplitude", "binary"}}
TRACK = {"path": str, "sha256": "digest", "bytes": int, "frames": int, "columns": [COLUMN]}
DETECTOR = {"name": str, "version": str, "revision": str, "asset_manifest_digests": ["digest"],
            "preprocessing_digests": ["digest"], "lineage": ["digest"]}
PASS = {"id": str, "kind": {"energy", "learned"}, "detector": DETECTOR,
        "frame_grid": {"origin_samples": int, "hop_samples": int, "window_samples": int,
                       "tail": {"partial", "snip"}},
        "halo": {"left_frames": int, "right_frames": int}, "options": "options",
        "outcome": {"status": {"succeeded", "failed", "unavailable", "not-requested"},
                    "error_code": (FAILURE_CODES, None)},
        "uncovered": [SPAN], "states": [{"span": SPAN, "label": LABELS, "state": STATES}],
        "track": (TRACK, None)}
CELL = {"span": SPAN, "labels": [{"label": LABELS, "pass_id": str, "mean": "score", "maximum": "score"}]}
FUSION = {"rule": {"attributed-union-energy-remainder-v1"}, "input_passes": [str]}
EVIDENCE = {"schema": {"phonotope-regions/1"}, "input": INPUT,
            "producer": {"name": str, "version": str, "commit": str, "dirty": bool,
                         "asset_manifest_digests": ["digest"]},
            "passes": [PASS], "segments": [{"pass_id": str, "label": LABELS, "span": SPAN,
                                           "score_mean": "score", "score_max": "score", "hysteresis": HYSTERESIS}],
            "fusion": FUSION, "partition": [CELL],
            "disagreements": [{"kind": {"presence", "silence-vs-learned"}, "span": SPAN, "label": LABELS,
                               "observations": [{"pass_id": str, "label": LABELS,
                                                 "state": STATES, "score": ("score", None)}]}]}
MANIFEST = {"schema": {"phonotope-bundle/1"},
            "files": [{"path": str, "role": {"evidence", "partition", "track"}, "bytes": int, "sha256": "digest"}]}
PARTITION = {"schema": {"phonotope-partition/1"}, "evidence_sha256": "digest",
             "input": INPUT, "fusion": FUSION, "partition": [CELL]}
SUMMARY = {"manifest_sha256": "digest", "evidence_sha256": "digest", "samples": int, "passes": int}


def _shape(value, shape, *, historical=False):
    if historical and shape is HYSTERESIS:
        shape = {key: child for key, child in shape.items() if key != "rule"}
    if isinstance(shape, tuple):
        if value is not None:
            _shape(value, shape[0], historical=historical)
    elif isinstance(shape, dict):
        if not isinstance(value, dict) or value.keys() != shape.keys():
            raise ValueError("unsupported phonotope fields")
        for key, child in shape.items():
            _shape(value[key], child, historical=historical)
        if not historical and shape is PASS and value["options"]["kind"] == "detector":
            execution = value["options"]["values"]
            device = execution["device"]
            if (device == "" or device is None and value["outcome"]["status"] == "succeeded"
                    or execution.get("cpu_identity") is not None and device != "cpu"):
                raise ValueError("invalid phonotope resolved device or CPU identity")
    elif isinstance(shape, list):
        if not isinstance(value, list):
            raise ValueError("expected phonotope array")
        for item in value:
            _shape(item, shape[0], historical=historical)
    elif isinstance(shape, set):
        if not isinstance(value, str) or value not in shape:
            raise ValueError("unsupported phonotope value")
    elif shape == "options":
        _shape(value, {"kind": {"energy", "detector"}, "values": dict}, historical=historical)
        options = ({"rule": RULE, "threshold_dbfs": float, "min_silence_samples": int} if value["kind"] == "energy" else
                   {"provider": str, "device": (str, None), "requested_device": str, "runtime_version": str,
                    "threads": "positive-integer", "block_frames": "positive-integer",
                    "classes": [{"label": LABELS, "smoothing_frames": "positive-integer", "hysteresis": HYSTERESIS}]})
        if historical:
            if value["kind"] == "energy":
                del options["rule"]
            else:
                options["device"] = str
        if value["kind"] == "detector" and "cpu_identity" in value["values"]:
            options["cpu_identity"] = (CPU_IDENTITY, None)
        _shape(value["values"], options, historical=historical)
        cpu = value["values"].get("cpu_identity")
        if cpu is not None and (not cpu["architecture"] or any(not model for model in cpu["models"])
                or cpu["models"] != sorted(set(cpu["models"]))
                or any(not features or any(not feature for feature in features)
                       or features != sorted(set(features)) for features in cpu["feature_sets"])
                or cpu["feature_sets"] != [list(features) for features in
                                          sorted({tuple(features) for features in cpu["feature_sets"]})]):
            raise ValueError("invalid phonotope CPU identity")
    elif shape == "positive-integer":
        if type(value) is not int or value <= 0:
            raise ValueError("expected positive phonotope integer")
    elif shape == "digest":
        if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
            raise ValueError("invalid phonotope digest")
    elif shape in (float, "score"):
        if type(value) not in (int, float) or not math.isfinite(value) or shape == "score" and not 0 <= value <= 1:
            raise ValueError("invalid phonotope number")
    elif type(value) is not shape or shape is int and value < 0:
        raise ValueError("invalid phonotope field type")


def _json(body, shape, *, historical=False):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError("duplicate phonotope field")
            result[key] = value
        return result

    def constant(value):
        raise ValueError("nonfinite phonotope number")

    value = json.loads(body, object_pairs_hook=pairs, parse_constant=constant)
    if isinstance(value, dict) and "schema" in shape:
        supported = next(iter(shape["schema"]))
        schema = value.get("schema")
        if (isinstance(schema, str) and schema != supported
                and re.fullmatch(re.escape(supported.split("/")[0]) + r"/[0-9]+", schema)):
            raise LocalError("regions-unavailable", f"Unsupported phonotope contract {schema}; expected {supported}",
                             "Register a compatible phonotope executable or submit with regions off.")
    try:
        _shape(value, shape, historical=historical)
    except ValueError as exc:
        if "schema" in shape:
            raise ValueError(f"{next(iter(shape['schema']))} contract mismatch: {exc}") from exc
        raise
    return value


def retained_document(body, shape):
    """Read settled or historical evidence without changing retained bytes."""
    try:
        return _json(body, shape), "settled"
    except ValueError as settled_error:
        if shape is not EVIDENCE:
            raise
        try:
            return _json(body, shape, historical=True), "historical"
        except ValueError:
            raise settled_error from None


def _invoke(executable, arguments, operation, duration, *, execution=None):
    timeout = 120 + 120 * duration / 3600
    try:
        result = executable.run(arguments, timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        raise LocalError("regions-failed", f"phonotope {operation} timed out after {timeout:g} seconds",
                         "Retry classification or submit with regions off.") from exc
    except subprocess.CalledProcessError as exc:
        try:
            if exc.returncode == 8 and operation == "detect":
                envelope = _json(exc.stdout, {"schema": {"phonotope-cli/1"}, "status": {"published-unsynced"},
                    "operation": {"detect"}, "result": SUMMARY,
                    "error": {"code": {"published-unsynced"}, "message": str, "exit_code": int}})
                error = envelope["error"]
            else:
                error = _json(exc.stdout, {"schema": {"phonotope-cli/1"}, "status": {"error"},
                    "operation": ({operation}, None), "error": {"code": str, "message": str, "exit_code": int}})["error"]
        except (ValueError, TypeError, UnicodeError) as invalid:
            raise LocalError("regions-failed",
                f"phonotope {operation} failed (exit {exc.returncode}; no valid error envelope)",
                "Retry classification or submit with regions off.") from invalid
        if error["exit_code"] != exc.returncode:
            raise LocalError("regions-failed", f"phonotope {operation} exit status differs from its error envelope",
                             "Retry classification or submit with regions off.") from exc
        if exc.returncode == 8 and operation == "detect":
            if execution is not None:
                execution[operation] = {"status": "published-unsynced", "exit_code": 8, "error": error}
            return envelope["result"]
        if error["code"] == "asset-integrity":
            raise LocalError("regions-unavailable", "phonotope embedded assets are corrupt (asset-integrity)",
                             "Register an intact phonotope executable.") from exc
        if error["code"] == "metadata-limit":
            raise LocalError("regions-unavailable", "phonotope metadata exceeds the per-input limit (metadata-limit)",
                             "Submit with regions off or split the input before classification.") from exc
        if error["code"] in {"digest-mismatch", "sample-count-mismatch", "unsupported-format",
                              "invalid-json", "invalid-contract", "integrity"}:
            raise ValueError(f"phonotope refused input or evidence integrity ({error['code']})") from exc
        if error["code"] == "arguments":
            raise LocalError("regions-unavailable", "phonotope does not support the detection interface",
                             "Register an executable supporting phonotope-regions/1.") from exc
        if error["code"] == "provider-unavailable":
            raise LocalError("regions-unavailable", "phonotope CPU execution provider is unavailable",
                             "Register an executable with its CPU execution provider.") from exc
        raise LocalError("regions-failed", f"phonotope {operation} failed ({error['code']})",
                         "Retry classification or submit with regions off.") from exc
    envelope = _json(result.stdout, {"schema": {"phonotope-cli/1"}, "status": {"ok"},
                                    "operation": {operation}, "result": SUMMARY})
    if execution is not None:
        execution[operation] = {"status": "ok", "exit_code": 0}
    return envelope["result"]


def _document(path, shape):
    with open_reader(path) as handle:
        body = handle.read(64 * 1024 * 1024 + 1)
    if len(body) > 64 * 1024 * 1024:
        raise ValueError("phonotope document exceeds contract limit")
    return body, _json(body, shape)


def _identity(value, reference):
    if (value["pcm_sha256"] != str(reference.content.sha256) or value["samples"] != reference.samples
            or value["sample_rate"] != reference.sample_rate or value["format"] != "s16le-mono"
            or any(struct.pack("!d", value["clock"][key]) != struct.pack("!d", getattr(reference.clock, key))
                   for key in CLOCK)):
        raise ValueError("phonotope input identity or clock differs from reference")


def _bundle(directory, summary, reference):
    manifest_bytes, manifest = _document(directory / "manifest.json", MANIFEST)
    evidence_bytes, evidence = _document(directory / "evidence.json", EVIDENCE)
    _, partition = _document(directory / "partition.json", PARTITION)
    if (hashlib.sha256(manifest_bytes).hexdigest() != summary["manifest_sha256"]
            or hashlib.sha256(evidence_bytes).hexdigest() != summary["evidence_sha256"]
            or partition["evidence_sha256"] != summary["evidence_sha256"]
            or summary["samples"] != reference.samples or summary["passes"] != len(evidence["passes"])):
        raise ValueError("phonotope summary binding differs")
    for document in (evidence, partition):
        _identity(document["input"], reference)
    if any(partition[key] != evidence[key] for key in ("input", "fusion", "partition")):
        raise ValueError("phonotope partition differs from evidence")
    members = manifest["files"]
    names = [m["path"] for m in members]
    if (names != sorted(set(names)) or "manifest.json" in names
            or any(not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name) for name in names)
            or set(os.listdir(directory)) != {"manifest.json", *names}):
        raise ValueError("invalid phonotope inventory")
    inventory = {m["path"]: m for m in members}
    if inventory.get("evidence.json", {}).get("role") != "evidence" or inventory.get("partition.json", {}).get("role") != "partition":
        raise ValueError("missing phonotope documents")
    if inventory["evidence.json"]["sha256"] != summary["evidence_sha256"]:
        raise ValueError("phonotope evidence inventory differs")
    for p in evidence["passes"]:
        track = p["track"]
        status, code = p["outcome"]["status"], p["outcome"]["error_code"]
        if (status == "succeeded" and (track is None or code is not None)
                or status in {"failed", "unavailable"} and code is None
                or status == "not-requested" and (track is not None or code is not None)):
            raise ValueError("phonotope pass outcome and track disagree")
        if track and inventory.get(track["path"]) != {key: track[key] for key in ("path", "bytes", "sha256")} | {"role": "track"}:
            raise ValueError("phonotope track binding differs")
    return evidence, manifest_bytes, members


def _native_rows(path, track):
    columns = track["columns"]
    with open_reader(path) as handle:
        header = handle.read(12)
        digest, size = hashlib.sha256(header), len(header)
        if header != b"PHTRK001" + struct.pack("<I", len(columns)) or not 1 <= len(columns) <= 256:
            raise ValueError("invalid phonotope track header")
        frame = 0
        while header := handle.read(12):
            if len(header) != 12:
                raise ValueError("truncated phonotope block")
            first, count = struct.unpack("<QI", header)
            if first != frame or not count or count * len(columns) > 1048576:
                raise ValueError("invalid phonotope block")
            body = handle.read(count * len(columns) * 4)
            if len(body) != count * len(columns) * 4:
                raise ValueError("truncated phonotope scores")
            digest.update(header)
            digest.update(body)
            size += len(header) + len(body)
            for scores in struct.iter_unpack("<" + "f" * len(columns), body):
                if any(not math.isfinite(score) or not 0 <= score <= 1 for score in scores):
                    raise ValueError("invalid phonotope score")
                if any(c["kind"] == "binary" and score not in (0, 1) for c, score in zip(columns, scores)):
                    raise ValueError("invalid phonotope binary indicator")
                yield frame, scores
                frame += 1
        if frame != track["frames"]:
            raise ValueError("phonotope frame count differs")
        if size != track["bytes"] or digest.hexdigest() != track["sha256"]:
            raise ValueError("phonotope native track digest differs")


def _track_maxima(paths, p, bounds, samples):
    track, grid = p["track"], p["frame_grid"]
    maxima = [{} for _ in bounds[:-1]]
    if track is None:
        return maxima
    columns = track["columns"]
    if (grid["hop_samples"] <= 0 or grid["window_samples"] <= 0
            or len({c["native_name"] for c in columns}) != len(columns)
            or any(not re.fullmatch(r"[A-Za-z0-9_.-]+:[A-Za-z0-9_.-]+", c["native_name"]) for c in columns)):
        raise ValueError("invalid phonotope frame grid or columns")
    available = max(0, samples - grid["origin_samples"])
    expected_frames = ((available + grid["hop_samples"] - 1) // grid["hop_samples"] if grid["tail"] == "partial" else
                       1 + (available - grid["window_samples"]) // grid["hop_samples"] if available >= grid["window_samples"] else 0)
    if track["frames"] > expected_frames or p["outcome"]["status"] == "succeeded" and track["frames"] != expected_frames:
        raise ValueError("phonotope track differs from frame grid")
    for frame, scores in _native_rows(paths[track["path"]], track):
        left = grid["origin_samples"] + frame * grid["hop_samples"]
        right = min(samples, left + grid["hop_samples"])
        index = max(0, bisect_right(bounds, left) - 1)
        while index < len(maxima) and bounds[index] < right:
            for column, score in zip(columns, scores):
                key = column["native_name"]
                maxima[index][key] = max(maxima[index].get(key, 0), score)
            index += 1
    return maxima


def _intersect_ranges(left, right):
    result, i, j = [], 0, 0
    while i < len(left) and j < len(right):
        a, b = max(left[i][0], right[j][0]), min(left[i][1], right[j][1])
        if a < b:
            result.append((a, b))
        if left[i][1] <= right[j][1]:
            i += 1
        else:
            j += 1
    return result


def _trusted_spans(p, samples):
    if p["outcome"]["status"] != "succeeded":
        return []
    origin, hop = (p["frame_grid"][key] for key in ("origin_samples", "hop_samples"))
    count = p["track"]["frames"]
    trusted = [(0, count)]
    for label in ("speech", "singing"):
        evaluated = []
        for state in p["states"]:
            if state["label"] == label and state["state"] in {"present", "absent"}:
                span = state["span"]
                first = max(0, (span["start"] - origin + hop - 1) // hop)
                last = count if span["end"] == samples else min(count, (span["end"] - origin) // hop)
                if first < last:
                    evaluated.append((first, last))
        trusted = _intersect_ranges(trusted, evaluated)
    for span in p["uncovered"]:
        first = max(0, (span["start"] - origin) // hop)
        last = min(count, (span["end"] - origin + hop - 1) // hop)
        if first < last:
            trusted = _intersect_ranges(trusted, [(0, first), (last, count)])
    spans = []
    for first, last in trusted:
        left, right = origin + first * hop, min(samples, origin + last * hop)
        if spans and spans[-1]["end"] == left:
            spans[-1]["end"] = right
        else:
            spans.append({"start": left, "end": right})
    return spans


def _vocal_reference(p, reference, track_references):
    track = p["track"] if p else None
    if track is None or not {"speech", "singing"} <= {c["label"] for c in track["columns"]}:
        return None
    return {"schema": "phonotope-vocal-track/1", "pass_id": p["id"], "track": track,
            "reference": track_references.get(track["path"], {"path": track["path"]}),
            "frame_grid": p["frame_grid"], "samples": reference.samples, "sample_rate": reference.sample_rate,
            "trusted_spans": _trusted_spans(p, reference.samples)}


def _conflict_span(conflict, passes, samples):
    span, observations = conflict["span"], conflict["observations"]
    if not 0 <= span["start"] < span["end"] <= samples:
        raise ValueError("phonotope disagreement outside reference")
    keys = {(o["pass_id"], o["label"]) for o in observations}
    if len(keys) != len(observations) or any(o["pass_id"] not in passes for o in observations):
        raise ValueError("invalid or duplicate phonotope disagreement observation")
    subject = conflict["label"]
    cross = conflict["kind"] == "silence-vs-learned"
    allowed = {subject, "silence"} if cross else {subject}
    if cross and subject not in {"speech", "singing", "music"} or any(o["label"] not in allowed for o in observations):
        raise ValueError("phonotope disagreement labels differ from kind")
    positive = [o for o in observations if o["label"] == subject and o["state"] == "present"]
    other = [o for o in observations if o["label"] == ("silence" if cross else subject)
             and o["state"] == ("present" if cross else "absent")]
    if not any(a["pass_id"] != b["pass_id"] for a in positive for b in other):
        raise ValueError("phonotope disagreement has no evaluated conflict")
    return span


def _map(paths, evidence, reference, references, *, track_references=None):
    passes = {p["id"]: p for p in evidence["passes"]}
    if len(passes) != len(evidence["passes"]):
        raise ValueError("duplicate phonotope pass")
    bounds = {0, reference.samples}
    cursor = 0
    for cell in evidence["partition"]:
        span = cell["span"]
        if span["start"] != cursor or not cursor < span["end"] <= reference.samples:
            raise ValueError("phonotope partition does not cover reference")
        cursor = span["end"]
        bounds.add(cursor)
        if any(label["pass_id"] not in passes for label in cell["labels"]):
            raise ValueError("unknown phonotope pass")
    if cursor != reference.samples:
        raise ValueError("phonotope partition has uncovered gaps")
    for p in passes.values():
        for item in (*p["states"], *p["uncovered"]):
            span = item.get("span", item)
            if not 0 <= span["start"] < span["end"] <= reference.samples:
                raise ValueError("phonotope state outside reference")
            bounds.update(span.values())
        for label in LABELS:
            cursor = 0
            for state in (s for s in p["states"] if s["label"] == label):
                if state["span"]["start"] != cursor:
                    raise ValueError("phonotope states do not partition reference")
                cursor = state["span"]["end"]
            if cursor != reference.samples:
                raise ValueError("missing phonotope label states")
    conflict_starts, conflict_ends, group_ends = {}, {}, {}
    for index, conflict in enumerate(evidence["disagreements"]):
        span = _conflict_span(conflict, passes, reference.samples)
        group = conflict["kind"], conflict["label"]
        if span["start"] < group_ends.get(group, 0):
            raise ValueError("phonotope disagreements must be ordered and disjoint per kind and label")
        group_ends[group] = span["end"]
        bounds.update(span.values())
        conflict_starts.setdefault(span["start"], []).append(index)
        conflict_ends.setdefault(span["end"], []).append(index)
    bounds = sorted(bounds)
    maxima = {key: _track_maxima(paths, p, bounds, reference.samples) for key, p in passes.items()}
    detectors = {key: Producer(p["detector"]["name"], p["detector"]["version"], p["detector"]["revision"])
                 for key, p in passes.items()}
    producer = Producer(evidence["producer"]["name"], evidence["producer"]["version"],
                        evidence["producer"]["commit"], evidence["producer"]["dirty"])
    regions, active_labels, observations = [], {}, {}
    partition_starts = [c["span"]["start"] for c in evidence["partition"]]
    state_rows = {key: {label: [s for s in p["states"] if s["label"] == label] for label in LABELS}
                  for key, p in passes.items()}
    state_starts = {key: {label: [s["span"]["start"] for s in rows] for label, rows in groups.items()}
                    for key, groups in state_rows.items()}

    active_conflicts = set()
    for index, (left, right) in enumerate(zip(bounds, bounds[1:])):
        active_conflicts.difference_update(conflict_ends.get(left, ()))
        active_conflicts.update(conflict_starts.get(left, ()))
        active = evidence["partition"][bisect_right(partition_starts, left) - 1]["labels"]
        states, scores, labels, evaluated = {}, {}, {}, {}
        for key, p in passes.items():
            states[key] = {label: rows[bisect_right(state_starts[key][label], left) - 1]["state"]
                           for label, rows in state_rows[key].items()}
            scores[key] = dict(maxima[key][index])
            evaluated[key] = (p["outcome"]["status"] == "succeeded" and p["track"] is not None
                              and not any(span["start"] < right and left < span["end"] for span in p["uncovered"]))
            for name, score in scores[key].items():
                if name not in labels or labels[name].score < score:
                    labels[name] = RegionLabel(name, detectors[key], score)
            for column in p["track"]["columns"] if p["track"] else ():
                label, name = column["label"], column["native_name"]
                if label and states[key][label] in {"present", "absent", "uncertain"} and name in scores[key]:
                    score = max(scores[key][name], max((s["maximum"] for s in active
                        if s["label"] == label and s["pass_id"] == key), default=0))
                    if label not in labels or labels[label].score < score:
                        labels[label] = RegionLabel(label, detectors[key], score)
        for item in active:
            label, key, score = item["label"], item["pass_id"], item["maximum"]
            if label not in labels or labels[label].score < score:
                labels[label] = RegionLabel(label, detectors[key], score)
        vocal = {label: [states[key][label] if evaluated[key] and
                        any(c["label"] == label and c["native_name"] in scores[key] for c in p["track"]["columns"])
                        else "not-evaluated" for key, p in passes.items() if p["options"]["kind"] == "detector" and
                        any(c["label"] == label for c in p["options"]["values"]["classes"])]
                 for label in ("speech", "singing")}
        unknown = any(not values or any(s in {"not-evaluated", "not-requested"} for s in values) for values in vocal.values())
        uncertain = any("uncertain" in values for values in vocal.values())
        present = any("present" in values for values in vocal.values())
        classification = (Classification.UNKNOWN if unknown else Classification.SPEECH if present else
                          Classification.UNCLASSIFIED if uncertain else Classification.NON_SPEECH)
        identifier = OpaqueId.mint(IdKind.RECORD)
        reason = "classification-unknown: selected" if unknown else "detector observation: consumer selects"
        regions.append(SpeechRegion(identifier, left / reference.sample_rate, right / reference.sample_rate,
            classification, Selection.UNKNOWN if uncertain and not unknown else Selection.SELECTED, reason, tuple(labels.values())))
        active_labels[str(identifier)] = sorted({item["label"] for item in active})
        observations[str(identifier)] = {"span": {"start": left, "end": right}, "states": states, "scores": scores,
                                        "disagreements": sorted(active_conflicts)}
    return SpeechMap(OpaqueId.mint(IdKind.SEGMENTATION), reference.duration, producer,
        (reference.record, *references), tuple(regions),
        {"schema": "phonotope-regions/1", "score_aggregation": "maximum", "passes": evidence["passes"],
         "fusion": evidence["fusion"], "disagreements": evidence["disagreements"],
         "active_labels": active_labels, "region_observations": observations,
         "vocal_evidence": _vocal_reference(passes.get("aed"), reference, track_references or {})})


class PhonotopeRegionsAdapter:
    def observe(self, reference, executable, *, work_directory, options):
        execution_facts = {}
        with tempfile.TemporaryDirectory(prefix="depose-phonotope-") as scratch:
            directory = Path(scratch) / "bundle"
            detected = _invoke(executable, ["detect", "--pcm", str(reference.path), "--clock",
                json.dumps(reference.clock.to_dict(), separators=(",", ":")), "--sha256", str(reference.content.sha256),
                "--samples", str(reference.samples), "--out", str(directory), "--device", options["device"],
                "--threads", str(options["threads"]), "--json"], "detect", reference.duration, execution=execution_facts)
            verified = _invoke(executable, ["verify", str(directory), "--json"], "verify", reference.duration, execution=execution_facts)
            if detected != verified:
                raise ValueError("phonotope verification differs from detection")
            evidence, manifest_bytes, members = _bundle(directory, verified, reference)
            producer = evidence["producer"]
            if executable.identity["version"].split()[:2] != [producer["name"], producer["version"]]:
                raise ValueError("phonotope producer name or version differs from pinned executable")
            for p in evidence["passes"]:
                if p["options"]["kind"] == "detector":
                    execution = p["options"]["values"]
                    if (execution["requested_device"] != options["device"]
                            or p["outcome"]["status"] == "succeeded" and execution["device"] != "cpu"
                            or execution["threads"] != options["threads"]):
                        raise ValueError("phonotope execution profile differs from request")
            references, retained = [], {}
            for member in members:
                saved = yield from publish_file(directory / member["path"],
                    extension="track" if member["role"] == "track" else "json",
                    role="phonotope-" + member["role"], field="regions",
                    expected=ByteObservation(Sha256.parse(member["sha256"]), member["bytes"]),
                    mismatch="phonotope member digest differs during retention")
                ref = saved.reference
                references.append(ref)
                retained[member["path"]] = ref.to_dict()
            manifest_ref = (yield from publish_bytes(manifest_bytes, extension="json", role="phonotope-manifest", field="regions"))
            paths = {name: directory / name for name in retained}
            speech_map = _map(paths, evidence, reference, (*references, manifest_ref), track_references=retained)
            vocal = speech_map.options.get("vocal_evidence")
            observed = replace(speech_map, options={**speech_map.options, "phonotope_execution": execution_facts,
                               "bundle": {"manifest": manifest_ref.to_dict(), "files": retained, **verified}})
            vocal_path = None
            if vocal:
                stage = Path(tempfile.mkdtemp(prefix="regions-", dir=work_directory))
                try:
                    vocal_path = stage / Path(vocal["track"]["path"]).name
                    shutil.copyfile(paths[vocal["track"]["path"]], vocal_path)
                except BaseException:
                    shutil.rmtree(stage, ignore_errors=True)
                    raise
            return observed, vocal_path

    def classify(self, reference, executable, *, work_directory, options, writer):
        from .pipeline.retention import retain

        with tempfile.TemporaryDirectory(prefix="regions-", dir=work_directory) as scratch:
            speech_map, _ = retain(writer, self.observe(
                reference, executable, work_directory=Path(scratch), options=options))
            return speech_map
