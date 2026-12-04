"""Bounded metadata lookups and evidence-backed cloud cost reconciliation."""
from __future__ import annotations

import itertools
import math
import re
import threading
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from decimal import Decimal
from fractions import Fraction

from .pipeline.effects import publish_bytes, record_to
from .adapters.cloud import cloud_adapter, generation_route
from .adapters.openrouter import generation_identity
from .cloud_attempts import MAX_ATTEMPTS as MAX_DICTATION_ATTEMPTS
from .cloud_pacing import _seconds
from .domain import EvidenceRecord, IdKind, OpaqueId, Processing, Producer, ProviderFailure, Status, json_bytes
from .stage_tools import json_object
from .request import TABLE

PRODUCER = Producer("ai-transcribe.cloud-generation", "1")
MAX_BYTES = 256 * 1024
MAX_QUERIES = 512
JOB_SECONDS = 15.0
MAX_JOB_SECONDS = 300.0
SECONDS_PER_ID = 4.0
ATTEMPTS = 3
INTERVAL = .25
GENERATION_FIELDS = {"id", "api_type", "model", "provider_name", "total_cost", "latency",
                     "generation_time", "created_at", "request_id", "upstream_id", "finish_reason",
                     "native_finish_reason", "cancelled", "upstream_inference_cost"}
# Of a withheld answer the lookup keeps these fields and no other, each a number or a boolean it checked.
# `total_cost` decides the reconciled charge; the rest are exported beside it.
WITHHELD_FIELDS = {"total_cost": (int, float), "upstream_inference_cost": (int, float), "latency": (int, float),
                   "generation_time": (int, float), "cancelled": (bool,)}
_lock = threading.Lock()
_next_query = 0.0


def export_request(request):
    result = dict(request)
    actual = result.get("provider_reported_cost_usd")
    if (generation_route(result.get("route", "")) and actual == 0
            and result.get("cost_source") != "generation-total-cost"):
        actual = None
        result["cost_source"] = "estimate"
    result.update(provider_reported_cost_usd=actual,
                  cost_confirmation="confirmed" if actual is not None else "unconfirmed")
    result.setdefault("cost_source", "response-usage" if actual is not None else "estimate")
    if "generation" in result:
        generation = result["generation"]
        exported = {key: generation[key] for key in (
            "generation_id", "state", "lookup", "cached", "unconfirmed", "cost_unconfirmed_reason",
            "first_observed_available_at_utc", "first_observed_available_after_dispatch_seconds", "attempts")
            if key in generation}
        if isinstance(generation.get("metadata"), dict):
            metadata = generation["metadata"]
            exported["metadata"] = _export_fields(metadata, GENERATION_FIELDS)
            if isinstance(metadata.get("provider_responses"), list):
                exported["metadata"]["provider_responses"] = [
                    _export_fields(attempt, ("id", "model_permaslug", "provider_name", "status", "latency"))
                    for attempt in metadata["provider_responses"] if isinstance(attempt, dict)]
        result["generation"] = exported
    return result


def _export_fields(value, fields):
    return {key: value[key] for key in fields if key in value and
            (value[key] is None or type(value[key]) in (str, int, float, bool))}


class _BudgetExhausted(Exception):
    pass


@contextmanager
def _query_slot(remaining):
    if not _lock.acquire(timeout=max(0.0, remaining)):
        raise _BudgetExhausted
    try:
        yield
    finally:
        _lock.release()


def _utc():
    return datetime.fromtimestamp(time.time(), timezone.utc).isoformat()


def _cost(value):
    return value if type(value) in (int, float) and math.isfinite(value) and value >= 0 else None


def valid_generation_id(value):
    return isinstance(value, str) and len(value) <= 128 and re.fullmatch(r"gen-[0-9A-Za-z-]+", value)


class GenerationLookupStage:
    def __init__(self, transport, *, request_count=1, max_seconds=20.0, scaled=False, sleep=None, clock=None,
                 metadata_only=False):
        self.transport = transport
        self.sleep, self.clock = sleep or time.sleep, clock or time.monotonic
        if max_seconds is not None:
            TABLE["cloud.generation_lookup_max_seconds"].accept(max_seconds)
        scaled = max_seconds is None or scaled and max_seconds > 0
        allowance = min(MAX_JOB_SECONDS, max(JOB_SECONDS, request_count * SECONDS_PER_ID))
        self.job_seconds = max(max_seconds or 0, allowance) if scaled else max_seconds
        self.max_queries = min(MAX_QUERIES, max(64, request_count * ATTEMPTS)) if scaled else 64
        self.deadline = self.clock() + self.job_seconds
        self.queries, self.cache, self.cancelled = 0, {}, False
        self.metadata_only = metadata_only

    def get(self, generation_id, *, await_missing=False):
        """Look up one ID; `await_missing` keeps retrying a 404 past three attempts until the allowance ends."""
        global _next_query
        from .cloud import withheld
        if generation_id in self.cache:
            return self.cache[generation_id]
        attempts, refs, metadata = [], [], None
        state = "unavailable"
        fetch = getattr(self.transport, "generation", None)
        if self.job_seconds == 0:
            state = "lookup-disabled"
        elif not valid_generation_id(generation_id):
            state = "invalid-generation-id"
        elif fetch is None:
            state = "lookup-transport-unavailable"
        else:
            delay = 0.0
            for number in itertools.count(1):
                if number > ATTEMPTS and not (await_missing and attempts[-1].get("http_status") == 404):
                    break
                if self.cancelled:
                    state = "lookup-cancelled"
                    break
                entry = {"attempt": number}
                try:
                    with _query_slot(self.deadline - self.clock()):
                        wait = max(delay, _next_query - self.clock(), 0.0)
                        if self.queries >= self.max_queries or self.clock() + wait >= self.deadline:
                            state = "lookup-budget-exhausted"
                            break
                        if wait:
                            self.sleep(wait)
                        remaining = self.deadline - self.clock()
                        if remaining <= 0:
                            state = "lookup-budget-exhausted"
                            break
                        _next_query = self.clock() + INTERVAL
                        self.queries += 1
                        started = self.clock()
                        entry.update(started_at_utc=_utc(), wait_seconds=wait)
                        response = fetch(generation_id, timeout=min(2.0, remaining))
                        entry.update(http_status=response.status, observed_at_utc=_utc(),
                                     elapsed_seconds=max(0.0, self.clock() - started))
                        body = response.body[:MAX_BYTES]
                        held = withheld(response)
                        # Decisions read the headers in memory; a withheld answer records none of them.
                        headers = {k.lower(): v for k, v in response.headers.items()
                                   if k.lower() in {"retry-after", "x-request-id"}}
                        if held:
                            asked = _seconds(headers["retry-after"], time.time()) if "retry-after" in headers else None
                            entry.update(response=None, response_withheld="credential", response_bytes=len(body),
                                         response_headers={}, retry_after_seconds=asked)
                        elif not self.metadata_only:
                            ref = (yield from publish_bytes(body, extension="bin",
                                            role="generation-response-body", field="generation-response"))
                            refs.append(ref)
                            entry.update(response=ref.to_dict(), response_headers=headers)
                        entry.update(
                            response_truncated=response.truncated or len(response.body) > MAX_BYTES,
                            response_interrupted=response.interrupted)
                        attempts.append(entry)
                        if 200 <= response.status < 300 and not entry["response_truncated"] and not response.interrupted:
                            try:
                                data = json_object(body, "generation").get("data")
                            except ProviderFailure:
                                state = "invalid-generation-response"
                                break
                            if (isinstance(data, dict) and data.get("id") == generation_id
                                    and data.get("api_type") == "stt"):
                                if held:
                                    # The identity is the lookup's own; the rest is the fixed list, each value checked.
                                    data = {"id": generation_id, "api_type": "stt", **{
                                        name: data[name] for name, kinds in WITHHELD_FIELDS.items()
                                        if type(data.get(name)) in kinds and math.isfinite(data[name])}}
                                elif self.metadata_only:
                                    exported = _export_fields(
                                        data, {"model", "total_cost", "generation_time", "provider_name", "latency"})
                                    if isinstance(data.get("provider_responses"), list):
                                        exported["provider_responses"] = [
                                            _export_fields(attempt, ("id", "model_permaslug", "provider_name", "status", "latency"))
                                            for attempt in data["provider_responses"][:MAX_DICTATION_ATTEMPTS]
                                            if isinstance(attempt, dict)]
                                    data = exported
                                metadata, state = data, "available"
                                break
                            state = "invalid-generation-response"
                            break
                        state = "unavailable"
                        if response.status not in {404, 429, 500, 502, 503, 504}:
                            break
                        delay = float(number)
                        retry_after = headers.get("retry-after")
                        if response.status == 429 and retry_after:
                            try:
                                from email.utils import parsedate_to_datetime
                                delay = (float(retry_after) if retry_after.strip().isdigit() else
                                         parsedate_to_datetime(retry_after).timestamp() - time.time())
                                delay = max(0.0, delay) if math.isfinite(delay) else JOB_SECONDS
                            except (ValueError, TypeError, OverflowError):
                                delay = float(number)
                            _next_query = max(_next_query, self.clock() + delay)
                except _BudgetExhausted:
                    state = "lookup-budget-exhausted"
                    break
                except KeyboardInterrupt:
                    self.cancelled, state = True, "lookup-cancelled"
                    entry.update(observed_at_utc=_utc(), failure_type="KeyboardInterrupt")
                    if not attempts or attempts[-1] is not entry:
                        attempts.append(entry)
                    break
                except Exception as exc:
                    entry.update(observed_at_utc=_utc(), failure_type=type(exc).__name__)
                    if not attempts or attempts[-1] is not entry:
                        attempts.append(entry)
                    state, delay = "lookup-failed", float(number)
        data = {"generation_id": generation_id, "state": state, "attempts": attempts,
                "first_observed_available_at_utc": attempts[-1].get("observed_at_utc") if metadata else None,
                "metadata": metadata}
        ref = yield from record_to(EvidenceRecord(OpaqueId.mint(IdKind.RECORD), "cloud-generation-lookup",
            PRODUCER, {"max_attempts": ATTEMPTS, "await_missing": await_missing, "job_seconds": self.job_seconds,
                       "max_queries": self.max_queries, "min_interval_seconds": INTERVAL},
            Status(Processing.CANCELLED if self.cancelled else Processing.SUCCEEDED if metadata else Processing.UNAVAILABLE), tuple(refs), data))
        self.cache[generation_id] = data, ref
        if self.cancelled:
            raise KeyboardInterrupt
        return data, ref


def prepare_reconciliation(budget):
    for index, data, _ in budget.requests:
        if (generation_route(data["route"]) and budget.reported_costs[index] == 0
                and data.get("cost_source") != "generation-total-cost"):
            budget.reported_costs[index] = None
    _update_budget(budget)


def reconcile_stage(budget, transport, *, cached=None, max_seconds=20.0, scaled=False, metadata_only=False):
    """Finalize spend only after transcription dispatches have stopped."""
    try:
        prepare_reconciliation(budget)
        yield from _reconcile_requests(budget, transport, cached=cached, max_seconds=max_seconds, scaled=scaled,
                                       metadata_only=metadata_only)
    finally:
        _update_budget(budget)


def _reconcile_requests(budget, transport, *, cached=None, max_seconds, scaled, metadata_only):
    ids = {d.get("response_headers", {}).get("x-generation-id") for _, d, _ in budget.requests
           if generation_route(d["route"])}
    lookup = GenerationLookupStage(transport, request_count=len(ids - {None, ""}), max_seconds=max_seconds,
                              scaled=scaled, metadata_only=metadata_only)
    lookup.cache.update(cached or {})
    seen = set()
    for index, original, request_ref in sorted(budget.requests, key=_dispatch_order):
        data = dict(original)
        actual = budget.reported_costs[index]
        if (generation_route(data["route"]) and actual == 0
                and data.get("cost_source") != "generation-total-cost"):
            actual = None
            budget.reported_costs[index] = None
        source = data.get("cost_source", "response-usage") if actual is not None else "estimate"
        refs = [request_ref]
        if generation_route(data["route"]):
            generation_id = data.get("response_headers", {}).get("x-generation-id")
            if generation_id:
                was_cached = generation_id in lookup.cache
                evidence, ref = yield from lookup.get(generation_id, await_missing=scaled and data.get("status") == "succeeded")
                refs.append(ref)
                data["generation"] = {**{k: v for k, v in evidence.items() if k != "metadata"},
                                      "lookup": ref.to_dict(), "cached": was_cached}
                metadata = evidence["metadata"]
                if metadata:
                    data.update(generation_identity(metadata))
                    data["identity_source"] = "generation-lookup"
                    data["generation"]["metadata"] = metadata
                    charge = _cost(metadata.get("total_cost"))
                    if charge is not None and generation_id not in seen:
                        actual, source = charge, "generation-total-cost"
                    elif generation_id in seen and actual is None:
                        data["generation"]["cost_unconfirmed_reason"] = "generation-id-reused"
                    if data.get("dispatched_at_utc"):
                        available = datetime.fromisoformat(evidence["first_observed_available_at_utc"])
                        dispatched = datetime.fromisoformat(data["dispatched_at_utc"])
                        data["generation"]["first_observed_available_after_dispatch_seconds"] = max(
                            0.0, (available - dispatched).total_seconds())
                seen.add(generation_id)
            else:
                state = ("response-withheld" if data.get("response_withheld") else
                         "no-generation-created" if data.get("http_status") is not None else "response-unavailable")
                data["generation"] = {"state": state, "generation_id": None, "unconfirmed": True}
                if state in ("no-generation-created", "response-withheld") and actual == 0:
                    actual, source = None, "estimate"
        data.update(provider_reported_cost_usd=actual, cost_source=source,
                    cost_confirmation="confirmed" if actual is not None else "unconfirmed")
        if settle := budget.dispatch_costs.get(index):
            settle(actual)
        budget.reported_costs[index] = actual
        enriched = yield from record_to(EvidenceRecord(OpaqueId.mint(IdKind.RECORD), "cloud-generation-request",
            PRODUCER, {}, Status(Processing.SUCCEEDED), tuple(refs), data))
        budget.reconciled[data["attempt_id"]] = data, enriched
        budget.references.append(enriched)


def _dispatch_order(request):
    index, data, _ = request
    try:
        dispatched = datetime.fromisoformat(data["dispatched_at_utc"]).timestamp()
    except (KeyError, TypeError, ValueError, OverflowError):
        dispatched = math.inf
    return dispatched, index


def _update_budget(budget):
    estimates = [Fraction(str(data["estimated_cost_usd"])) for _, data, _ in budget.requests]
    budget.unconfirmed_usd = sum((estimate for estimate, actual in zip(estimates, budget.reported_costs)
                                 if actual is None), Fraction(0))
    budget.committed_usd = sum((estimate if actual is None else Fraction(str(actual))
                               for estimate, actual in zip(estimates, budget.reported_costs)), Fraction(0))


def cost_report(budget):
    confirmed = [c for c in budget.reported_costs if c is not None]
    missing = [data for data, _ in budget.reconciled.values()
               if data.get("generation", {}).get("state") == "no-generation-created"
               and data.get("provider_reported_cost_usd") is None]
    return {"confirmed_cost_usd": float(sum((Decimal(str(c)) for c in confirmed), Decimal(0))),
            "conservative_cost_usd": float(budget.committed_usd),
            "reserved_unconfirmed_cost_usd": float(budget.unconfirmed_usd),
            "no_generation_created_unconfirmed_cost_usd": float(sum(
                (Decimal(str(d["estimated_cost_usd"])) for d in missing), Decimal(0))),
            "no_generation_created_unconfirmed_count": len(missing)}


def enrich_result(result, context):
    from dataclasses import replace
    from . import catalog
    from .cloud import RESPONSE_MAX_BYTES, route_suppliers
    from .domain import Sha256
    from .stage_tools import json_object
    data = result.observation.data if result.observation else {}
    requests, refs, native = [], [result.evidence], {}
    chunks = {c.id: c for c in result.planned.plan.chunks}
    complete = {r["chunk"]["id"] for r in result.rows if r["record"] == "chunk-end" and r["status"] == "complete"}
    for original in data.get("requests", ()):
        request, ref = context.budget.reconciled.get(original.get("attempt_id"), (original, None))
        request = dict(request)
        if ref:
            refs.append(ref)
        identifier = request["interval"]["id"]
        if (identifier in complete and request.get("status") == "succeeded"
                and request.get("identity_source") == "generation-lookup"
                and not request.get("generation_reading_independent")
                and result.chunk_routes.get(identifier, request["route"]) == request["route"]):
            source = result.response_sources.get(request["attempt_id"])
            if source is None:
                raise OSError("Generation response is unavailable in job scratch")
            if source.reference.to_dict() != request["response"]:
                raise ValueError("Generation response reference differs from the attempt")
            with source.path.open("rb") as stream:
                body = stream.read(RESPONSE_MAX_BYTES + 1)
            if (len(body) > RESPONSE_MAX_BYTES or len(body) != request["response_bytes"]
                    or Sha256.of(body) != source.sha256):
                raise ValueError("Generation response bytes differ from the attempt")
            view = context.policy.catalog_view or catalog.read_view()
            backend, model = request["route"].split(":", 1)
            candidate = view.candidate(backend, model)
            reading = cloud_adapter(backend).read(request["route"], json_object(body, "response"), candidate=candidate,
                interval=chunks[identifier], request_data=request, context=context)
            request.update(reading.evidence)
            native[identifier] = reading.segment_rows(chunks[identifier])
            del body, reading
        requests.append(request)
    rows = []
    for row in result.rows:
        identifier = row.get("chunk", {}).get("id")
        if row["record"] == "segment" and identifier in native:
            continue
        if row["record"] == "chunk-end" and identifier in native:
            rows.extend(native[identifier])
        rows.append(row)
    if not any(ref != result.evidence for ref in refs):
        return result
    if tuple(rows) != result.rows:
        refs.append((yield from publish_bytes(b"".join(json_bytes(row) for row in rows),
            extension="jsonl", role="engine-output", field="generation-engine-output")))
    routes = result.chunk_routes.values() or [r["route"] for r in requests]
    enriched = {**data, **cost_report(context.budget), "requests": requests,
                "actual_cost_usd": context.budget.actual_cost_usd,
                "route_suppliers": route_suppliers(requests, routes),
                "reported_models": [r.get("reported_model") for r in requests],
                "reported_providers": [r.get("reported_provider") for r in requests],
                "timing_observations": [r["timing"] for r in requests if "timing" in r]}
    observation = EvidenceRecord(OpaqueId.mint(IdKind.RECORD), "cloud-generation-inference",
        PRODUCER, {}, Status(result.status), tuple(dict.fromkeys(refs)), enriched)
    ref = yield from record_to(observation)
    return replace(result, evidence=ref, rows=tuple(rows), observation=observation, response_sources={})


class GenerationLookup(GenerationLookupStage):
    def __init__(self, writer, transport, **options):
        from .pipeline.retention import EvidenceSink, Runner
        super().__init__(transport, **options)
        self.runner = Runner(EvidenceSink(writer))

    def get(self, *args, **options):
        return self.runner.run(super().get(*args, **options))


def reconcile(writer, budget, transport, **options):
    from .pipeline.retention import retain
    return retain(writer, reconcile_stage(budget, transport, **options))
