"""Metadata-only reconciliation contributions over immutable local bundles."""
from __future__ import annotations

from dataclasses import replace
import os
from pathlib import Path

from . import _durability as disk
from . import _archive as archive
from .cloud import HTTPTransport
from .cloud_generation import PRODUCER, _cost, cost_report, reconcile
from .domain import (EvidenceManifest, EvidenceRecord, IdKind, OpaqueId, Processing, ProviderEnvelope,
                     Reference, ResultKind, Sha256, Status)
from .engines import CloudBudget
from .everyday import _cost_outcome, _records
from .evidence import EvidenceWriter
from .stage_tools import invalid, published, record


def _manifest_bytes(directory):
    root = disk.open_directory(directory)
    try:
        return archive.read_regular(root, "manifest.json")
    finally:
        os.close(root)


def _retained_budget(records):
    overlays = {r.data.get("attempt_id"): r for r in records if r.kind == "cloud-generation-request"}
    budget = CloudBudget()
    for original in records:
        if original.kind != "cloud-request" or not original.data.get("dispatched_at_utc"):
            continue
        selected = overlays.get(original.data.get("attempt_id"), original)
        data = selected.data
        if _cost(data.get("estimated_cost_usd")) is None or not isinstance(data.get("route"), str):
            raise invalid("source", "Retained request has no valid reservation or route")
        headers = data.get("response_headers", {})
        if (not isinstance(headers, dict) or headers.get("x-generation-id") is not None
                and not isinstance(headers["x-generation-id"], str)):
            raise invalid("source", "Retained generation headers must be a string-valued object")
        index = len(budget.reported_costs)
        budget.reported_costs.append(_cost(data.get("provider_reported_cost_usd")))
        budget.requests.append((index, data, Reference(f"records/{selected.id}.json")))
    return budget


def _confirmed_cache(records):
    cache = {}
    for r in records:
        if r.kind != "cloud-generation-lookup":
            continue
        data, metadata = r.data, r.data.get("metadata")
        identifier = data.get("generation_id")
        if (data.get("state") == "available" and isinstance(metadata, dict) and metadata.get("id") == identifier
                and metadata.get("api_type") == "stt" and _cost(metadata.get("total_cost")) is not None
                and isinstance(metadata.get("model"), str) and isinstance(metadata.get("provider_name"), str)):
            cache[identifier] = data, Reference(f"records/{r.id}.json")
    return cache


def reconcile_bundle(source, *, bundle_dir=None, transport=None, authinfo_path=None):
    from .enrich import _copy_source
    directory = Path(source).expanduser().resolve(strict=True)
    manifest, records = _records(directory)
    body = _manifest_bytes(directory)
    if EvidenceManifest.from_bytes(body) != manifest:
        raise invalid("source", "Source manifest changed before reconciliation")
    prior = _cost_outcome(records)
    if prior is None:
        raise invalid("source", "Reconciliation requires retained cloud request and outcome evidence")
    budget = _retained_budget(records)
    if not budget.requests and prior.data.get("estimated_cost_usd", 0):
        raise invalid("source", "Retained reservations have no corresponding request evidence")
    destination = (Path(bundle_dir).expanduser() if bundle_dir else directory.parent / "reconciliations" /
                   str(OpaqueId.mint(IdKind.BUNDLE))).resolve()
    if destination == directory or destination.is_relative_to(directory):
        raise invalid("bundle_dir", "Reconciliation storage must be outside the source bundle")
    transport = transport if transport is not None else HTTPTransport(authinfo_path=authinfo_path)
    with EvidenceWriter(destination, job_id=manifest.job_id, producer=PRODUCER, status=manifest.status) as writer:
        _copy_source(directory, manifest, writer)
        if _manifest_bytes(directory) != body:
            raise invalid("source", "Source manifest changed during reconciliation import")
        source_ref = published(writer.add_bytes(body, extension="json", role="source-manifest"), "source-manifest")
        cancelled = False
        try:
            reconcile(writer, budget, transport, cached=_confirmed_cache(records), max_seconds=None)
        except KeyboardInterrupt:
            cancelled = True
            record(writer, EvidenceRecord(OpaqueId.mint(IdKind.RECORD), "cloud-generation-error", PRODUCER,
                {}, Status(Processing.CANCELLED), tuple(budget.references),
                {"failure_type": "KeyboardInterrupt", "user_cancel": True}))
        status = Status(Processing.CANCELLED if cancelled else Processing.SUCCEEDED,
                        ResultKind.PARTIAL if cancelled else ResultKind.NONEMPTY)
        cost_status = (replace(manifest.status, processing=Processing.CANCELLED, result_kind=ResultKind.PARTIAL)
                       if cancelled else manifest.status)
        prior_ref = Reference(f"records/{prior.id}.json")
        outcome_data = {**prior.data, **cost_report(budget),
            "estimated_cost_usd": float(budget.committed_usd),
            "actual_cost_usd": budget.actual_cost_usd if budget.reported_costs else 0.0,
            "source": {"bundle_id": str(manifest.id), "manifest_sha256": str(Sha256.of(body)),
                       "manifest": source_ref.to_dict(), "outcome": prior_ref.to_dict()},
            "user_cancel": cancelled, "reconciliation_status": status.to_dict()}
        outcome_ref = record(writer, EvidenceRecord(OpaqueId.mint(IdKind.RECORD), "cloud-cost-reconciliation",
            PRODUCER, {}, cost_status, tuple(dict.fromkeys((source_ref, prior_ref, *budget.references))),
            outcome_data, prior.fallbacks))
        writer.manifest = replace(writer.manifest, fallbacks=manifest.fallbacks, status=cost_status)
        finished = writer.finish()
    return ProviderEnvelope("reconcile", manifest.job_id, status=status, handles=(Reference("manifest.json"),),
        data={"bundle_dir": str(destination), "bundle_id": str(finished.id), "source_bundle_id": str(manifest.id),
              "outcome": outcome_ref.to_dict(), **cost_report(budget), "actual_cost_usd": outcome_data["actual_cost_usd"]})


def main(argv):
    import signal
    from .provider_cli import Parser, _interrupt, exit_code
    from .domain import ErrorCode, Problem, ProviderFailure
    parser = Parser(prog="ai-transcribe reconcile", description="Look up unresolved generations from local evidence without transcription.")
    parser.add_argument("bundle")
    parser.add_argument("--bundle-dir", type=Path, help="Publish a separate reconciliation bundle")
    parser.add_argument("--authinfo", type=Path)
    parser.add_argument("--json", action="store_true")
    previous = signal.signal(signal.SIGTERM, _interrupt)
    try:
        args = parser.parse_args(argv)
        result = reconcile_bundle(args.bundle, bundle_dir=args.bundle_dir, authinfo_path=args.authinfo)
    except ProviderFailure as exc:
        result = ProviderEnvelope("reconcile", status=Status(Processing.FAILED), problems=(exc.problem,))
    except (ValueError, TypeError, OSError):
        result = ProviderEnvelope("reconcile", status=Status(Processing.FAILED), problems=(Problem.make(
            ErrorCode.INVALID_REQUEST, "Reconciliation requires readable local evidence and writable separate storage"),))
    except KeyboardInterrupt:
        result = ProviderEnvelope("reconcile", status=Status(Processing.CANCELLED))
    finally:
        signal.signal(signal.SIGTERM, previous)
    print(result.to_bytes().decode(), end="")
    return exit_code(result)
