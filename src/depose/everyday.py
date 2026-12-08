"""Everyday exports over immutable provider jobs and evidence bundles."""
from __future__ import annotations

import fcntl
import json
import os
import re
import shlex
import stat
import sys
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from decimal import Decimal
from pathlib import Path
from uuid import uuid4
from urllib.parse import urlparse

from . import _durability as disk
from . import _archive as archive
from . import cloud_retry
from . import keys
from . import legacy_request
from .xdg import migration_path
from .convert import convert, descriptor_path
from .cloud import route_suppliers
from .cloud_generation import export_request
from .domain import (ErrorCode, EvidenceManifest, EvidenceRecord, OpaqueId, Problem, Processing,
                     ProviderEnvelope, ProviderFailure, Recovery, SchemaError, Sha256, json_bytes)
from .pipeline import usage
from .request import REGION_ENGINES, RETENTION, Request
from .result import Cost, Result, status_word
from .engines import reporting
from .evidence import _artifact_path, _verify
from .inputs import (
    _safe_name,
    inspect_source as _inspect_source,
    inspect_source_with_metadata,
    offline_source_id,
    output_directory,
)

inspect_source = _inspect_source
from .jobs import JobStore, default_job_directory
from .local.launch import launch_worker
from .provider import ProviderPolicy, job_result, run as run_job
from .stage_tools import invalid, observe, subprocess_runner
from .surface import admit, job_request, named_route, route_selector, submit

CURRENT = "current.json"
EXPORTS = "exports.json"
# Groups that say where a run writes and what it keeps of the source. A finished job is reused across
# them, across the retained reference audio, and across how cloud requests are retried and paced.
_UNSIGNED = ("output", "custody", "state")


@dataclass(frozen=True)
class Outcome:
    """What a run left: the job's envelope, its bundle, and what the transcript directory holds of it."""
    envelope: ProviderEnvelope
    request: Request
    bundle: Path | None = None
    transcript: Path | None = None
    reused: bool = False
    notes: tuple[str, ...] = ()
    records: tuple = ()
    verified: tuple[EvidenceManifest, tuple[EvidenceRecord, ...]] | None = None
    timings: dict = field(default_factory=dict)
    reading: Result | None = None
    call_cost: Cost | None = None
    call_duration: float | None = None
    provider_inference_seconds: float | None = None
    reused_prior_status: str | None = None


def _signature_fields(request):
    document = request.identity_document()
    for group in _UNSIGNED:
        document.pop(group, None)
    del document["evidence"]["reference_pcm"]
    for name in cloud_retry.OPTIONS:
        del document["cloud"][name]
    return document


def _source_hashes(request):
    source, info = request["source.location"], request["source.info_json"]
    hashes = {}
    if not source.startswith(("https://", "http://")):
        hashes["source_sha256"] = str(observe(Path(source)).sha256)
    if info:
        hashes["info_sha256"] = str(observe(Path(info)).sha256)
    return hashes


def _signature(request, hashes=None):
    """The digest a transcript directory reuses a job under: the request and the bytes of its source."""
    hashes = _source_hashes(request) if hashes is None else hashes
    document = _signature_fields(request)
    document["source"].update({("sha256" if key == "source_sha256" else key): value for key, value in hashes.items()})
    return str(Sha256.of(json_bytes(document)))


def _same_transcription(left, right):
    before, now = (_signature_fields(request) for request in (left, right))
    for document in (before, now):
        del document["regions"], document["routing"]["model"], document["routing"]["profile"]
    return (before == now and named_route(left) == named_route(right)
            and all(left.region_policy(engine) == right.region_policy(engine) for engine in REGION_ENGINES))


def _checkpoint_match(entry, snapshot, request, hashes, directory, store):
    saved = snapshot.submission.request
    # A finished checkpoint can reuse its verified reading under a built-in cloud order.
    builtin_order = request["routing.setup_order"] is not None
    historical = builtin_order and snapshot.status.processing is Processing.SUCCEEDED
    if historical:
        request = request.with_values({"routing.setup_order": None})
    if "schema" in saved:
        if not historical:
            return False
        try:
            previous = job_request(saved)
            return (previous["routing.setup_order"] is None
                    and _signature(previous, hashes) == _signature(request, hashes) == entry["request_sha256"])
        except (ValueError, TypeError, KeyError, ProviderFailure):
            return False
    same_source = saved.get("source") == request["source.location"] and saved.get("info_json") == request["source.info_json"]
    if not same_source:
        return False
    try:
        old_request = legacy_request.translate(saved)
        equivalent = _same_transcription(old_request, request)
    except (ValueError, TypeError, KeyError, AttributeError, ProviderFailure):
        equivalent = None
    if equivalent is False:
        return False
    if equivalent and legacy_request.signature(saved, hashes) == entry["request_sha256"]:
        return True

    # A verified acquisition can distinguish changed inputs from an unrecognized signature.
    bundle = _bundle_path(directory, entry)
    verified = _result_records(bundle, job_result(entry["job_id"], store=store))
    if verified is not None and hashes:
        manifest, records = verified
        acquisition = next((r for r in records if r.kind == "acquisition" and r.options.get("source_type") == "local"), None)
        if acquisition is not None:
            previous = {"source_sha256": acquisition.data["observation"]["content"]["sha256"]}
            supplied = acquisition.data.get("provenance")
            if supplied:
                info_digest = next((item.sha256 for item in manifest.files
                                    if item.path == supplied["info_json"]["path"]), None)
                if info_digest is not None:
                    previous["info_sha256"] = str(info_digest)
            if any(hashes.get(key) != value for key, value in previous.items()):
                return False
    raise ProviderFailure(Problem.make(ErrorCode.JOB_OUTDATED,
        "Cannot establish whether the checkpoint job can be reused; inspect it or use --force to submit a new job",
        arguments={"job_id": entry["job_id"], "flag": "--force"}))


def _v1_guard(directory):
    if os.path.lexists(directory / "transcript.bundle.json"):
        raise ProviderFailure(Problem.make(ErrorCode.PUBLICATION_CONFLICT,
            "Directory contains a v1 bundle; choose another --output-dir", field="output",
            arguments={"flag": "--output-dir"}))


@contextmanager
def _lock(directory):
    _v1_guard(directory)
    root = disk.open_directory(directory, create=True)
    try:
        descriptor = os.open(".everyday.lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600, dir_fd=root)
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX)
            _v1_guard(directory)
            yield
        finally:
            os.close(descriptor)
    finally:
        os.close(root)


def _replace(path, body):
    root = disk.open_directory(path.absolute().parent, create=True)
    try:
        disk.replace_bytes_at(root, path.name, body)
    finally:
        os.close(root)


def _current(directory):
    try:
        root = disk.open_directory(directory)
        try:
            return json.loads(disk.read_regular(root, CURRENT))
        finally:
            os.close(root)
    except FileNotFoundError:
        return None
    except (ValueError, OSError) as exc:
        raise invalid(CURRENT, "Output index must be readable JSON") from exc


def _bundle_path(directory, entry):
    relative = Path(entry["bundle"])
    if relative.is_absolute() or ".." in relative.parts or relative.parts[:1] != ("runs",):
        raise invalid(CURRENT, "Bundle handle must name a contained run")
    bundle = directory / relative
    disk_root = disk.open_directory(bundle.parent)
    os.close(disk_root)
    if os.path.lexists(bundle):
        disk_root = archive.open_bundle(bundle)
        os.close(disk_root)
    return bundle


def _artifact_bytes(bundle, manifest, path):
    artifact = next((item for item in (*manifest.files, *manifest.records, *manifest.projections)
                     if item.path == path), None)
    if artifact is None:
        raise invalid("bundle", "Consumer file must name an inventoried artifact")
    folder = path.split("/", 1)[0]
    if folder not in ("files", "records", "projections") or not _artifact_path(path, folder):
        raise ProviderFailure(Problem.make(ErrorCode.BUNDLE_INVALID, "Consumer artifact path is not contained", field=path))
    root = archive.open_bundle(bundle)
    try:
        parent = os.open(folder, disk._DIRECTORY_FLAGS, dir_fd=root)
    finally:
        os.close(root)
    try:
        body = archive.read_regular(parent, Path(path).name, limit=artifact.bytes)
    finally:
        os.close(parent)
    if len(body) != artifact.bytes or Sha256.of(body) != artifact.sha256:
        raise ProviderFailure(Problem.make(ErrorCode.BUNDLE_INVALID, "Consumer artifact changed after verification", field=path))
    return body


def _result_records(bundle, envelope):
    """Read only the bundle identified by a verified transcription result."""
    data = envelope.data or {}
    if not (data.get("manifest_sha256") and any(handle.path == "manifest.json" for handle in envelope.handles)):
        return None
    if (migration_path(Path(data.get("bundle_dir") or "")) != migration_path(bundle)
            or data.get("content_job_id") != str(envelope.job_id)):
        raise _bundle_invalid("Result bundle handle disagrees with the job")
    try:
        return _records(bundle, expected=(str(envelope.job_id), data.get("bundle_id"), data["manifest_sha256"]))
    except (OSError, SchemaError) as exc:
        raise _bundle_invalid("Verified result bundle is no longer readable") from exc


def _bundle_invalid(message):
    return ProviderFailure(Problem.make(ErrorCode.BUNDLE_INVALID, message, field="manifest.json"))


def _records(bundle, *, expected=None):
    root = archive.open_bundle(bundle)
    try:
        body = archive.read_manifest(root)
        manifest = EvidenceManifest.from_bytes(body)
        if expected is not None and (str(manifest.job_id), str(manifest.id), str(Sha256.of(body))) != expected:
            raise _bundle_invalid("Result bundle differs from the verified manifest")
        problems = _verify(root, manifest, require_manifest=True)
        if problems:
            raise ProviderFailure(problems[0])
        records = [EvidenceRecord.from_bytes(_artifact_bytes(bundle, manifest, item.path)) for item in manifest.records]
        if archive.read_manifest(root) != body:
            raise _bundle_invalid("Bundle changed during export")
        return manifest, records
    finally:
        os.close(root)


def _names(passes):
    def slug(value):
        return re.sub(r"[^a-z0-9.]+", "-", value.lower()).strip("-.") or "model"
    names = {p["projection_id"]: slug((p["route"] or "unavailable").rsplit(":", 1)[-1].rsplit("/", 1)[-1]) for p in passes}
    collisions = {name for name in names.values() if list(names.values()).count(name) > 1}
    names = {p["projection_id"]: re.sub(r"[^a-z0-9.]+", "-", (p["route"] or p["projection_id"]).lower()).strip("-.")
             if names[p["projection_id"]] in collisions else names[p["projection_id"]] for p in passes}
    if len(set(names.values())) != len(names):
        names = {identifier: f"{name}-{identifier[-8:]}" for identifier, name in names.items()}
    return names


def _dispatched(row):
    return bool(row.get("dispatched_at_utc") or row.get("http_status") is not None)


def _route_report(records):
    inferences = sorted((r for r in records if r.kind == "inference"),
                        key=lambda r: r.data.get("started_at", 0))
    plans = [p["route"] for r in records if r.kind == "route-plan" for p in r.data["routes"]]
    tried, attempted, requests = [], [], []
    for inference in inferences:
        data = inference.data
        matches = [r for r in plans if r["engine"] == data.get("engine") and r["model"] == data.get("model")
                   and (r["backend"] != "local" or r["profile"] == inference.options.get("requested_device"))]
        route = matches[0]["id"] if matches else f"{data.get('engine')}:{data.get('model')}"
        if route not in tried:
            tried.append(route)
        dispatches = data.get("requests", ())
        if route not in attempted and (data.get("route_kind") != "cloud" or any(_dispatched(row) for row in dispatches)):
            attempted.append(route)
        requests.extend({**r, "route": route} for r in dispatches)
    reconciled = {r.data.get("attempt_id"): r.data for r in records if r.kind == "cloud-generation-request"}
    requests = [export_request(reconciled.get(r.get("attempt_id"), r)) for r in requests]
    outcome = _cost_outcome(records)
    for fallback in outcome.fallbacks if outcome else ():
        if fallback.from_route not in tried:
            position = tried.index(fallback.to_route) if fallback.to_route in tried else len(tried)
            tried.insert(position, fallback.from_route)
        if fallback.to_route not in tried:
            tried.append(fallback.to_route)
    passes = [p for r in records if r.kind == "transcription-passes" for p in r.data["passes"]
              if p["kind"] == "transcribe" and p["projection_id"] and p["route"]]
    chunks = [{"projection_id": p["projection_id"], "chunk": chunk, "route": route}
              for p in passes for chunk, route in p.get("chunk_routes", {}).items()]
    final = list(dict.fromkeys(route for p in passes for route in
                              (p["chunk_routes"].values() if p.get("chunk_routes") else (p["route"],))))
    final = [route for route in tried if route in final] + [route for route in final if route not in tried]
    waits = [{"route": r["route"], "chunk": r["interval"]["id"], "attempt": r["attempt_number"],
              "seconds": r["wait_seconds"], "reason": r["wait_reason"],
              "state": r.get("wait_state", "completed"),
              "elapsed_seconds": r.get("wait_elapsed_seconds")}
             for r in requests if r.get("retry_scheduled") or r.get("wait_state") == "cancelled"]
    waits.extend(r["pacing_wait"] for r in requests if r.get("pacing_wait"))
    waits = [{"route": w["route"], "chunk": w.get("chunk", (w.get("interval") or {}).get("id")),
              "attempt": w.get("attempt", w.get("attempt_number")), "seconds": w.get("seconds", w.get("wait_seconds")),
              "reason": w.get("reason", w.get("wait_reason")), "state": w.get("state", w.get("wait_state")),
              "elapsed_seconds": w.get("elapsed_seconds", w.get("wait_elapsed_seconds"))} for w in waits]
    reported = [r["provider_reported_cost_usd"] for r in requests if r.get("provider_reported_cost_usd") is not None]
    cost_basis = "provider-reported" if any(r.data.get("route_kind") == "cloud" for r in inferences) else "local"
    diarized = any(r.data.get("features", {}).get("speakers") == "require" for r in records if r.kind == "request") or any(
        r.data.get("request", {}).get("query", {}).get("diarization") for r in records if r.kind == "route-plan")
    speaker_scope = "chunk-local" if (diarized and inferences or any(
        r.data.get("speaker_scope") == "chunk-local" for r in inferences)) else None
    return {"routes_tried": tried, "attempted_routes": attempted, "final_routes": final, "chunk_routes": chunks, "route_suppliers": route_suppliers(requests, final), "cost_basis": cost_basis,
            "route_warnings": [{"route": p["id"], "warning": warning} for p in plans for warning in p.get("warnings", ())],
            "selection_constraints": {p["id"]: p["selection_constraints"] for p in plans if p.get("selection_constraints")},
            "speaker_scope": speaker_scope,
            "retry_count": sum(r.get("retried", False) for r in requests),
            "wait_seconds": sum(w["seconds"] for w in waits), "waits": waits,
            "retry_wait_seconds": sum(w["seconds"] for w in waits if w["reason"] != "route-pacing"),
            "pacing_wait_seconds": sum(w["seconds"] for w in waits if w["reason"] == "route-pacing"),
            "pacing_allowance_seconds": outcome.data.get("pacing_allowance_seconds") if outcome else None,
            "cancelled": bool(outcome and outcome.status.processing is Processing.CANCELLED),
            "unbilled_error_count": sum(r.get("billing") == "documented-unbilled" for r in requests),
            "actual_cost_usd": outcome.data.get("actual_cost_usd") if outcome else None,
            "confirmed_cost_usd": outcome.data.get("confirmed_cost_usd") if outcome else None,
            "estimated_cost_usd": outcome.data.get("estimated_cost_usd") if outcome else None,
            "conservative_cost_usd": outcome.data.get("conservative_cost_usd") if outcome else None,
            "no_generation_created_unconfirmed_cost_usd": outcome.data.get("no_generation_created_unconfirmed_cost_usd", 0) if outcome else 0,
            "no_generation_created_unconfirmed_count": outcome.data.get("no_generation_created_unconfirmed_count", 0) if outcome else 0,
            "requests": requests,
            "reserved_unconfirmed_cost_usd": outcome.data.get("reserved_unconfirmed_cost_usd", 0) if outcome else 0,
            "reported_cost_subtotal_usd": float(sum(Decimal(str(c)) for c in reported)) if reported else None}


def _handle(bundle, directory):
    return str(bundle.relative_to(directory)) if bundle.is_relative_to(directory) else str(bundle)


def _exports(directory):
    """Read the export index: which bundle owns each visible file, and which pass is primary."""
    try:
        root = disk.open_directory(directory)
        try:
            prior = json.loads(disk.read_regular(root, EXPORTS))
        finally:
            os.close(root)
    except FileNotFoundError:
        prior = {}
    sources = prior.get("sources") or dict.fromkeys(prior.get("files", ()), prior.get("bundle"))
    for name in sources:
        if Path(name).name != name or not name.startswith(("transcript", "segments", "meta.", "usage.")):
            raise invalid(EXPORTS, "Export index must contain derived file basenames")
    primary = prior.get("primary")
    if primary is None and "transcript.md" in sources:
        primary = {"bundle": sources["transcript.md"], "projection_id": None}
    return {"sources": sources, "primary": primary}


def _reports(bundle, manifest, records, summary, passes, primary, export):
    info = summary.data["acquisition"]["info_json"]
    metadata = json.loads(_artifact_bytes(bundle, manifest, info["file"])) if info else summary.data["source"]
    outcome = _cost_outcome(records)
    primary_pass = next(p for p in passes if p["projection_id"] == primary)
    inference = next((r for r in records if primary_pass["inference"]
                      and f"records/{r.id}.json" == primary_pass["inference"]["path"]), None)
    report = _route_report(records)
    suppliers = report["route_suppliers"]
    if not suppliers and inference and primary_pass["route"]:
        suppliers = inference.data.get("route_suppliers") or route_suppliers(inference.data.get("requests", ()),
            primary_pass.get("chunk_routes", {}).values() or (primary_pass["route"],))
    backends = list(dict.fromkeys(s["backend"] for s in suppliers))
    backend = "mixed" if len(backends) > 1 else backends[0] if backends else None
    model = "mixed" if len(suppliers) > 1 else inference.data.get("model") if inference else None
    usage = {"backend": backend or (primary_pass["route"].split(":", 1)[0] if primary_pass["route"] else None),
             "route_suppliers": suppliers,
             "model": model,
             "chunks": inference.data.get("usage", []) if inference else [],
             "total_cost": outcome.data.get("actual_cost_usd"), "job_id": str(manifest.job_id), "bundle_id": str(manifest.id),
             "estimated_cost_usd": outcome.data.get("estimated_cost_usd"),
             "actual_cost_usd": outcome.data.get("actual_cost_usd"),
             "reserved_unconfirmed_cost_usd": outcome.data.get("reserved_unconfirmed_cost_usd", 0),
             **{key: outcome.data.get(key) for key in ("confirmed_cost_usd", "conservative_cost_usd",
                "no_generation_created_unconfirmed_cost_usd", "no_generation_created_unconfirmed_count")},
             "requests": report["requests"],
             "route_report": report,
             "references": [{"path": f"records/{outcome.id}.json"}],
             "passes": [{"route": p["route"], "projection_id": p["projection_id"], "inference": p["inference"],
                         "status": p["status"]} for p in passes]}
    for name, value in (("meta.json", metadata), ("usage.json", usage)):
        _replace(export / name, json_bytes(value))
    return [export / "meta.json", export / "usage.json"]


def render(bundle, directory, *, promote=False):
    manifest, records = _records(bundle)
    return _render(bundle, directory, manifest, records, promote=promote)


def _render(bundle, directory, manifest, records, *, promote):
    inventory = next((r for r in records if r.kind == "transcription-passes"), None)
    summary = next((r for r in records if r.kind == "transcription-summary"), None)
    if summary is None:
        raise invalid("bundle", "Everyday rendering requires a provider transcription summary")
    if inventory is None:
        primary = summary.data["projection"]["id"]
        inference = summary.data["inference"]
        route = f"{inference['engine']}:{inference['model']}" if inference["engine"] else None
        passes = [{"projection_id": primary, "route": route, "inference": None,
                   "status": manifest.status.to_dict()}] if primary else []
    else:
        passes = [p for p in inventory.data["passes"] if p["projection_id"]]
        primary = inventory.options["primary_projection_id"]
    contribution = next((r for r in reversed(records) if r.kind == "contribution"), None)
    if contribution:
        primary = contribution.data["projection"]["id"]
        summary = next(r for r in records if f"records/{r.id}.json" == contribution.data["summary"]["path"])
        from .evidence import _projection
        header, _ = _projection(_artifact_bytes(bundle, manifest, contribution.data["projection"]["path"]))
        route = header.options.get("route")
        source_pass = next((p for p in passes if p["route"] == route), None)
        merged = {"route": route, "projection_id": primary,
                  "inference": source_pass["inference"] if source_pass else None, "status": manifest.status.to_dict()}
        passes = [merged, *(p for p in passes if p["route"] != route)]
    if primary is None:
        return None
    _v1_guard(directory)
    index = _exports(directory)
    handle = _handle(bundle, directory)
    owns_primary = promote or index["primary"] is None or index["primary"]["bundle"] == handle
    export = bundle.parent / "exports" / f"render-{uuid4().hex}"
    names = _names(passes)
    parent = bundle.parent.name
    suffix = (parent.removeprefix("run-") if parent.startswith("run-") else bundle.name)[:8]
    for identifier, name in names.items():
        if any(index["sources"].get(f"{stem}-{name}.{extension}", handle) != handle
               for stem, extension in (("transcript", "md"), ("segments", "jsonl"))):
            names[identifier] = f"{name}-{suffix}"
    outputs = []
    for p in passes:
        for format, name in (("md", f"transcript-{names[p['projection_id']]}.md"),
                             ("segments-jsonl", f"segments-{names[p['projection_id']]}.jsonl")):
            convert(bundle, projection=p["projection_id"], format=format, output=export / name)
            outputs.extend((export / name, descriptor_path(export / name)))
    if owns_primary:
        for format, name in (("md", "transcript.md"), ("segments-jsonl", "segments.jsonl")):
            convert(bundle, projection=primary, format=format, output=export / name)
            outputs.extend((export / name, descriptor_path(export / name)))
    correction = contribution.data.get("correction") if contribution else None
    if correction:
        suffix = "" if owns_primary else f"-{names[primary]}"
        for format, name in (("md", f"transcript{suffix}.normalized.md"), ("segments-jsonl", f"segments{suffix}.normalized.jsonl")):
            convert(bundle, projection=correction["projection"]["id"], format=format, output=export / name)
            outputs.extend((export / name, descriptor_path(export / name)))
    others = tuple(p["projection_id"] for p in passes if p["projection_id"] != primary)
    diff_name = "transcript.diff.md" if owns_primary else f"transcript-{names[primary]}.diff.md"
    if others:
        output = export / diff_name
        convert(bundle, projection=primary, comparisons=others, format="diff-md", output=output)
        outputs.extend((output, descriptor_path(output)))
    if owns_primary:
        outputs.extend(_reports(bundle, manifest, records, summary, passes, primary, export))
    written = {output.name for output in outputs}
    for output in outputs:
        _replace(directory / output.name, output.read_bytes())
    stale = {name for name, source in index["sources"].items() if source == handle} - written
    if owns_primary and not others:
        stale |= {"transcript.diff.md", "transcript.diff.md.conversion.json"}
    for name in stale:
        (directory / name).unlink(missing_ok=True)
    sources = {name: source for name, source in index["sources"].items() if name not in stale}
    sources.update(dict.fromkeys(written, handle))
    if owns_primary:
        index["primary"] = {"bundle": handle, "projection_id": primary}
    _replace(directory / EXPORTS, json_bytes({"bundle": handle, "primary": index["primary"],
                                              "files": sorted(sources), "sources": sources}))
    return directory / ("transcript.md" if owns_primary else f"transcript-{names[primary]}.md")


def run_report(records):
    report = _route_report(records)
    requests = report.pop("requests")
    outcome = _cost_outcome(records)
    report["reconciled"] = bool(outcome and outcome.kind == "cloud-cost-reconciliation")
    report["has_cloud_requests"] = any(_dispatched(row) for row in requests)
    report["final_routes"] = [route for route in report["final_routes"] if route in report["attempted_routes"]]
    report["needs_reconciliation"] = any(r.get("response_headers", {}).get("x-generation-id") and
        (r.get("provider_reported_cost_usd") is None or
         r.get("provider_reported_cost_usd") == 0 and r.get("cost_source") != "generation-total-cost") for r in requests)
    report["fallbacks"] = [{"from": item.from_route, "to": item.to_route, "reason": item.reason.code.value}
                           for item in outcome.fallbacks] if outcome else []
    for key in ("routes_tried", "route_suppliers", "selection_constraints"):
        report.pop(key)
    from .custody import custody_lines
    report["custody"] = custody_lines(records)
    return report


def _cost(records, *, reused, bundle=None):
    for line in cost_lines(run_report(records), reused=reused, bundle=bundle):
        print(line, file=sys.stderr)


def cost_lines(report, *, reused, bundle=None, include_hint=True):
    lines = list(report["custody"])
    for warning in report["route_warnings"]:
        lines.append(f"{warning['route']}: {warning['warning']}")
    lines.append(("Recorded routes tried: " if reused else "Routes tried: ") + (" -> ".join(report["attempted_routes"]) or "none"))
    lines.append(("Recorded final routes: " if reused else "Final routes: ") + (", ".join(report["final_routes"]) or "none"))
    for chunk in report["chunk_routes"]:
        lines.append(f"  {chunk['chunk']}: {chunk['route']}")
    if report["speaker_scope"]:
        lines.append("Speaker labels: chunk-local")
    lines.append(f"Cloud retries: {report['retry_count']}; recorded waits: {report['wait_seconds']:g}s")
    if report["cancelled"]:
        lines.append("Job cancelled")
    for wait in report["waits"]:
        lines.append(f"  {wait['route']} / {wait['chunk']} / attempt {wait['attempt']}: "
              f"{wait['seconds']:g}s ({wait['reason']})"
              + (f"; cancelled after {wait['elapsed_seconds']:g}s" if wait["state"] == "cancelled" else ""))
    lines.append(f"Reserved but unconfirmed spend: ${report['reserved_unconfirmed_cost_usd']}")
    if report["confirmed_cost_usd"] is not None:
        incomplete = " (incomplete)" if report["actual_cost_usd"] is None else ""
        lines.append(f"Confirmed cost subtotal: ${report['confirmed_cost_usd']}{incomplete}; "
              f"conservative total: ${report['conservative_cost_usd']}")
    if report["no_generation_created_unconfirmed_count"]:
        lines.append(f"No generation created (unconfirmed): {report['no_generation_created_unconfirmed_count']} requests; "
              f"${report['no_generation_created_unconfirmed_cost_usd']} reserved")
    if report["actual_cost_usd"] is None and report["reported_cost_subtotal_usd"] is not None:
        lines.append(f"Reported cost subtotal: ${report['reported_cost_subtotal_usd']} (incomplete)")
    if reused:
        amount, detail = "$0", "reused job"
        if bundle is not None and report.get("reconciled"):
            lines.append(f"Latest reconciliation bundle: {bundle}")
        actual = report["actual_cost_usd"]
        lines.append(f"Recorded job cost: ${actual}" if actual is not None else "Recorded job cost: unavailable")
    else:
        actual = report["actual_cost_usd"]
        estimate = report["estimated_cost_usd"]
        if not report["attempted_routes"] and not report["has_cloud_requests"]:
            amount, detail = "$0", "no inference ran"
        elif actual is not None:
            rounded = f"{actual:.6f}"
            amount = "$" + (rounded if float(rounded) == actual else str(actual))
        else:
            amount = f"${estimate:.6f}" if estimate is not None else "unavailable"
        if report["attempted_routes"] or report["has_cloud_requests"]:
            detail = report["cost_basis"] if actual is not None else "estimated; reported cost unavailable"
        if report["unbilled_error_count"]:
            detail += f"; {report['unbilled_error_count']} failed requests assumed unbilled; reservations retained"
    lines.append(f"Task cost: {amount} ({detail})")
    if include_hint:
        lines.extend(reconcile_hint(report, bundle))
    return lines


def reconcile_hint(report, bundle):
    if not report["needs_reconciliation"]:
        return ()
    target = shlex.quote(str(bundle)) if bundle is not None else "<bundle>"
    return (f"Unconfirmed cost remains; run: depose evidence reconcile {target}",)


def _cost_outcome(records):
    return next((r for r in reversed(records) if r.kind == "cloud-cost-reconciliation"), None) or next(
        (r for r in records if r.kind == "provider-outcome"), None)


def _transcript_directories(output_dir):
    try:
        root = disk.open_directory(output_dir)
    except FileNotFoundError:
        return ()
    directories = []
    try:
        for domain in os.listdir(root):
            try:
                folder = os.open(domain, disk._DIRECTORY_FLAGS, dir_fd=root)
            except OSError:
                continue
            try:
                for name in os.listdir(folder):
                    if " [" not in name or not name.endswith("]"):
                        continue
                    try:
                        child = os.open(name, disk._DIRECTORY_FLAGS, dir_fd=folder)
                    except OSError:
                        continue
                    try:
                        try:
                            mode = os.stat(CURRENT, dir_fd=child, follow_symlinks=False).st_mode
                            if stat.S_ISREG(mode):
                                directories.append(output_dir / domain / name)
                        except FileNotFoundError:
                            pass
                    finally:
                        os.close(child)
            finally:
                os.close(folder)
        return tuple(sorted(directories))
    finally:
        os.close(root)


def _recorded_source_id(directory, source):
    entry = _current(directory)
    if entry is None:
        return None
    bundle = _bundle_path(directory, entry)
    root = archive.open_bundle(bundle)
    try:
        body = archive.read_manifest(root)
        manifest = EvidenceManifest.from_bytes(body)
        records = [EvidenceRecord.from_bytes(_artifact_bytes(bundle, manifest, item.path)) for item in manifest.records]
        if archive.read_manifest(root) != body:
            raise ProviderFailure(Problem.make(ErrorCode.BUNDLE_INVALID, "Bundle changed during source lookup", field="manifest.json"))
    finally:
        os.close(root)
    summary = next((r.data for r in records if r.kind == "transcription-summary"), None)
    if summary is None:
        return None
    identity = summary["source"]
    urls = {identity.get("url")}
    for record in records:
        if record.kind == "provider-acquisition":
            urls.add(record.data.get("url"))
    if source not in urls or identity.get("video_id") is None:
        return None
    return _safe_name(str(identity["video_id"]), limit=45)


def _resolve_render_source(source, output_dir, info_json):
    output_dir = Path(output_dir).expanduser().absolute()
    directories = _transcript_directories(output_dir)
    identifier = offline_source_id(source, info_json)
    identifiers = {identifier} if identifier is not None else set()
    if identifier is None:
        for directory in directories:
            try:
                observed = _recorded_source_id(directory, source)
            except OSError:
                continue
            if observed is not None:
                identifiers.add(observed)
    matches = tuple(directory for directory in directories
                    if any(directory.name.endswith(f" [{value}]") for value in identifiers))
    if len(matches) == 1:
        return matches[0]
    candidates = [str(directory) for directory in matches]
    available = [str(directory) for directory in directories]
    message = "Source matches multiple transcript directories" if matches else "No transcript directory matches the source offline"
    detail = "; ".join(candidates) if candidates else "none"
    if not candidates and available:
        detail += ". Available directories: " + "; ".join(available)
    raise ProviderFailure(Problem(ErrorCode.INVALID_REQUEST, f"{message}. Candidates: {detail}", "source",
        (Recovery("evidence export", {"output_dir": str(output_dir), "source_ids": sorted(identifiers),
                                  "candidates": candidates, "available": available}),)))


def render_only(source, *, output_dir, info_json=None, promote=False):
    if not source:
        raise invalid("source", "evidence export needs a source, output directory or evidence bundle")
    is_url = urlparse(source).scheme in ("http", "https")
    target = Path(source).expanduser().absolute()
    if not is_url and target.name == "transcript.bundle.json":
        raise invalid("bundle", "Rendering requires ai-transcribe-evidence/1")
    if not is_url and target.name == "manifest.json":
        target = target.parent
    elif is_url or not target.is_dir():
        target = _resolve_render_source(source, output_dir, info_json)
    if (target / "manifest.json").is_file():
        bundle = target
        directory = target.parents[2] if (target.parent / "run.json").is_file() and target.parents[1].name == "runs" else target.parent / "rendered"
    else:
        _v1_guard(target)
        entry = _current(target)
        if entry is None:
            raise invalid("bundle", "Output directory has no provider job")
        bundle, directory = None, target
    with _lock(directory):
        if bundle is None:
            entry = _current(directory)
            if entry is None:
                raise invalid("bundle", "Output directory has no provider job")
            bundle = _bundle_path(directory, entry)
            index = _exports(directory)
            handles = dict.fromkeys(h for h in index["sources"].values() if h and h != entry["bundle"])
            for handle in handles:
                prior = _bundle_path(directory, {"bundle": handle})
                if (prior / "manifest.json").is_file():
                    render(prior, directory)
        path = render(bundle, directory, promote=promote)
    if path is None:
        raise invalid("bundle", "Bundle has no transcript projection to render")
    print(path, flush=True)
    _cost(_records(bundle)[1], reused=True, bundle=bundle)
    return 0


def transcripts_directory() -> Path:
    """Where transcript directories go when a request names no `output.dir`."""
    from .xdg import root

    return root("DATA") / "transcripts"


def transcribe(request: Request, *, store=None, policy=None, runner=None, worker=None, http_transport=None,
               custodian_runner=None, progress=None, _usage=None) -> Outcome:
    """Run the request into the transcript directory of its source, reusing a finished job for the same request."""
    if request[RETENTION] != "evidence":
        from .engine import execute
        return execute(request, policy=policy, runner=runner, worker=worker, http_transport=http_transport,
                       **({"custodian_runner": custodian_runner} if custodian_runner is not None else {}),
                       progress=progress, surface="everyday")
    options = (store, policy, runner, worker, http_transport)
    extra = {"custodian_runner": custodian_runner} if custodian_runner is not None else {}
    if _usage is not None:
        return _transcribe(request, _usage, *options, **extra)
    with usage.account(request, "everyday", progress) as call:
        outcome = _transcribe(request, call, *options, **extra)
    timings = call.timer.timings()
    return replace(outcome, timings=timings, envelope=call.envelope(outcome.envelope, timings=timings),
                   call_cost=call.cost, call_duration=call.duration,
                   provider_inference_seconds=call.provider_inference_seconds)


def _verify_hold_pin(manifest, records, hold_pin):
    acquisition = next((r for r in records if r.kind == "acquisition"), None)
    hold_source = acquisition.data.get("hold_source") if acquisition else None
    if not isinstance(hold_source, dict):
        raise invalid("source.hold", "Executed hold bundle is missing hold_source metadata")
    observed = (
        hold_source.get("archive_id"),
        hold_source.get("acquisition_id"),
        hold_source.get("artifact_id"),
        hold_source.get("sha256"),
        hold_source.get("size"),
    )
    expected = (hold_pin.archive_id, hold_pin.acquisition_id, hold_pin.artifact_id, hold_pin.sha256, hold_pin.size)
    if observed != expected:
        raise invalid("source.hold", "Executed hold acquisition disagrees with the pinned hold artifact")
    info_member = next((item for item in manifest.files if item.role == "supplier-info-json"), None)
    actual_info_sha = str(info_member.sha256) if info_member is not None else None
    if actual_info_sha != hold_pin.supplier_info_sha256:
        raise invalid("source.hold", "Executed hold metadata disagrees with the pinned hold artifact")


def _transcribe(request, call, store, policy, runner, worker, http_transport, *, custodian_runner=None):
    runner, worker = runner or subprocess_runner, worker or launch_worker
    request = admit(request)
    if request["custody.hold_only"]:
        from .custody import keeping_client
        keeping_client(False, True, request.custody(), invoke=custodian_runner)
    resolved_hold = None
    prefetched_metadata = None
    if request["source.hold"] is not None:
        from .mediahold import resolve_hold_subject
        hold_root, hold_subject, hold_archive_id = request["source.hold"]
        resolved_hold = resolve_hold_subject(hold_root, hold_subject, expected_archive_id=hold_archive_id,
                                             invoke=custodian_runner, runner=runner)
        directory = output_directory(Path(request["output.dir"] or transcripts_directory()),
                                     resolved_hold.directory_metadata).absolute()
        hashes = {
            "source_sha256": str(resolved_hold.content.sha256),
            "hold_archive_id": resolved_hold.archive_id,
            "hold_acquisition_id": resolved_hold.acquisition_id,
            "hold_artifact_id": resolved_hold.artifact_id,
        }
        if resolved_hold.supplier_info_bytes is not None:
            hashes["info_sha256"] = str(Sha256.of(resolved_hold.supplier_info_bytes))
    else:
        if inspect_source is _inspect_source:
            source, info, metadata, prefetched_metadata = inspect_source_with_metadata(
                request["source.location"], request["source.info_json"], runner,
                cookies_from_browser=request["source.cookies_from_browser"],
            )
        else:
            source, info, metadata = inspect_source(
                request["source.location"], request["source.info_json"], runner,
                cookies_from_browser=request["source.cookies_from_browser"],
            )
        directory = output_directory(Path(request["output.dir"] or transcripts_directory()), metadata).absolute()
        request = request.with_values({"source.location": source, "source.info_json": info})
        hashes = _source_hashes(request)
    def transcribe_in(store):
        outcome = _run(request, hashes, directory, store, policy, runner, worker, http_transport, call,
                       custodian_runner=custodian_runner, resolved_hold=resolved_hold,
                       prefetched_metadata=prefetched_metadata)
        if not request.dictionary_rules or outcome.bundle is None:
            return outcome
        from .correct import dictionary_contribution
        return replace(outcome, envelope=dictionary_contribution(outcome.envelope, outcome.bundle,
                                                                 request.dictionary_rules, store))

    if store is None:
        with JobStore(default_job_directory(request)) as owned:
            return transcribe_in(owned)
    return transcribe_in(store)


def _run(request, hashes, directory, store, policy, runner, worker, http_transport, call, *,
         custodian_runner=None, resolved_hold=None, prefetched_metadata=None):
    progress = reporting(call.timer)
    notes = []
    reused_prior_status = None
    hold_pin = resolved_hold.pin() if resolved_hold is not None else None
    signature = _signature(request, hashes)
    with _lock(directory):
        entry = _current(directory)
        reused = False
        if entry is not None and not request["output.force"]:
            job_id = OpaqueId.parse(entry["job_id"])
            if store.has_job(job_id):
                reused = entry["request_sha256"] == signature or _checkpoint_match(
                    entry, store.job_status(job_id), request, hashes, directory, store)
        if reused:
            call.reused = True
            bundle = _bundle_path(directory, entry)
            result = job_result(entry["job_id"], store=store)
            if migration_path(Path(result.data["bundle_dir"])) != migration_path(bundle):
                raise invalid(CURRENT, "Job and bundle handles disagree")
            if result.problems and any(p.code is ErrorCode.BUNDLE_INVALID for p in result.problems):
                raise ProviderFailure(next(p for p in result.problems if p.code is ErrorCode.BUNDLE_INVALID))
            if result.status.processing is not Processing.NOT_RUN:
                reused_prior_status = status_word(result.status, result.problems)
            if hold_pin is not None and result.status.processing is not Processing.NOT_RUN:
                verified_reuse = _result_records(bundle, result)
                if verified_reuse is not None:
                    _verify_hold_pin(verified_reuse[0], verified_reuse[1], hold_pin)
            if request["custody.retain_source"] or request["custody.hold_only"] or request["evidence.reference_pcm"]:
                from .custody import deposit_bundle
                location = request["source.location"]
                source_path = (None if resolved_hold is not None
                               else location if location and not location.startswith(("https://", "http://"))
                               else None)
                kept = deposit_bundle(bundle, source_path=source_path,
                    custody=request.custody(), runner=runner,
                    **({"custodian_runner": custodian_runner} if custodian_runner is not None else {}),
                    store=store, only_hold=request["custody.hold_only"],
                    keep_source=request["custody.retain_source"] or request["custody.hold_only"],
                    keep_pcm=request["evidence.reference_pcm"])
                if kept.data.get("reused"):
                    notes.append("Source custody already satisfied; reused verified attachment")
                result = job_result(entry["job_id"], store=store)
                if kept.problems:
                    result = replace(result, status=kept.status, problems=(*result.problems, *kept.problems))
        else:
            bundle = directory / "runs" / f"run-{uuid4().hex}" / "evidence"
            created = submit(request, bundle_dir=migration_path(bundle, historical=True), store=store)
            entry = {"job_id": str(created.job_id), "bundle": str(bundle.relative_to(directory)),
                     "request_sha256": signature}
            _replace(bundle.parent / "run.json", json_bytes(entry))
            _replace(directory / CURRENT, json_bytes(entry))
        if not reused or result.status.processing is Processing.NOT_RUN:
            reused = False
            call.reused = False
            reused_prior_status = None
            if policy is None:
                backends = set()
                if not request["routing.offline"]:
                    engine = named_route(request)[0]
                    backends.update(keys.BACKENDS if request["routing.backend"] == "auto" and engine is None
                                    else (engine or request["routing.backend"],))
                    backends.update(route_selector(spec)[0] for spec in request["routing.also"])
                credentials = {backend: keys.configured(backend) for backend in backends if backend in keys.BACKENDS}
                policy = ProviderPolicy(request, credentials=credentials)
            result = run_job(entry["job_id"], store=store, policy=policy, runner=runner,
                             worker=worker, http_transport=http_transport,
                             **({"custodian_runner": custodian_runner} if custodian_runner is not None else {}),
                             **({"hold_pin": hold_pin} if hold_pin is not None else {}),
                             **({"prefetched_metadata": prefetched_metadata} if prefetched_metadata is not None else {}),
                             _usage=call)
        transcript, evidence = None, ()
        verified = _result_records(bundle, result)
        if verified is not None:
            manifest, evidence = verified
            if hold_pin is not None:
                _verify_hold_pin(manifest, evidence, hold_pin)
            progress("export")
            verified = (manifest, tuple(evidence))
            if reused:
                call.reuse(evidence)
            transcript = _render(bundle, directory, manifest, evidence, promote=request["output.primary"])
            from .custody import load_custody_evidence
            warnings = []
            attachments = load_custody_evidence(bundle, manifest, store.custody_locations(manifest.job_id), warnings=warnings)
            notes.extend(f"Custody warning: {warning['message']} ({warning['bundle_dir']})" for warning in warnings)
            evidence.extend(e for _, _, e in attachments)
        return Outcome(result, request, bundle if verified is not None else None, transcript, call.reused,
                       notes=tuple(notes), records=tuple(evidence), verified=verified,
                       reused_prior_status=reused_prior_status)
