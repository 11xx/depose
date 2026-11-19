"""Production cloud engines with a persistent, run-wide spend reservation."""
from __future__ import annotations

import fcntl
import json
import os
import time
from datetime import datetime, timezone
import uuid
from contextlib import contextmanager
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory

import httpx

from ai_transcribe import catalog
from ai_transcribe.cloud import _response_headers, HTTPTransport, OpenAIEngine, OpenRouterEngine, TransportUnavailable, _reported_cost, inference_transport
from ai_transcribe.cloud_timing import normalize, observation
from ai_transcribe.cloud_generation import enrich_result, reconcile_stage
from ai_transcribe.pipeline.retention import EvidenceSink
from ai_transcribe.pipeline.runner import Runner
from ai_transcribe.evidence import read_bytes
from ai_transcribe.domain import (EngineLimits, ErrorCode, EvidenceRecord, IdKind, OpaqueId, PlanInterval,
                                 Problem, Processing, Producer, ProviderFailure, ResultKind, Selection, Status)
from ai_transcribe.engines import CloudBudget, EngineContext, EngineResult
from ai_transcribe.jobs import AttemptOutcome, JobStore
from ai_transcribe.passes import align, partial_windows, pass_record
from ai_transcribe.provider import ProviderPolicy, RouteObservation
from ai_transcribe.resolution import resolve_plan
from ai_transcribe.region_policy import RegionPolicy
from ai_transcribe.segment import plan_chunks
from ai_transcribe.stage_tools import record

from local_corpus import LANGUAGES, number
from local_route import MeasuredInference, finish_attempt, local_route, stage_identity
from local_slices import planned_seconds
from ai_transcribe.setups import resolve

LEDGER_SCHEMA = "ai-transcribe-benchmark-spend/1"
ATTEMPT_STATES = ("dispatching", "completed", "reconciled")


def candidate(route):
    try:
        return next(c for c in catalog.cloud_candidates() if f"{c.backend}:{c.model}" == route)
    except StopIteration:
        raise ValueError("cloud arm must name a catalog route") from None


def dollars(value):
    if isinstance(value, Decimal):
        if not value.is_finite() or value < 0:
            raise ValueError("cost is outside its finite numeric range")
        return value
    return Decimal(str(number(value, "cost")))


def catalog_rate(route):
    row = candidate(route)
    if row.usd_per_1000min is None:
        raise ValueError(f"duration-based cloud price unavailable for {route}")
    return dollars(row.usd_per_1000min) / 1000 / 60


def ledger_total(path):
    return ledger(path)[0]


def ledger(path):
    """Return the charged total and the generation IDs whose confirmed costs it includes."""
    if not path.exists():
        return Decimal(0), set()
    total = Decimal(0)
    attempts, generations = {}, set()
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row.get("schema") != LEDGER_SCHEMA:
                raise ValueError("unrecognized spend ledger schema")
            state = row.get("state")
            if state == "reconciled":
                cost = dollars(row["provider_reported_cost_usd"])
                generation = row.get("generation_id")
                if not isinstance(generation, str) or not generation or generation in generations:
                    raise ValueError("invalid or duplicate generation confirmation")
                generations.add(generation)
            else:
                cost = charged(row)
            if state is None:
                total += cost
            elif state in ATTEMPT_STATES:
                identifier = row["attempt_id"]
                if not isinstance(identifier, str) or not identifier:
                    raise ValueError("invalid spend attempt identifier")
                previous = attempts.get(identifier)
                if (previous is not None and ATTEMPT_STATES.index(previous[0]) >= ATTEMPT_STATES.index(state)
                        or state == "reconciled" and (previous is None or previous[0] != "completed")):
                    raise ValueError("duplicate or out-of-order spend attempt")
                attempts[identifier] = (state, dollars(row["estimate_usd"]) if state == "dispatching" else cost)
            else:
                raise ValueError("unrecognized spend attempt state")
    return total + sum((cost for _, cost in attempts.values()), Decimal(0)), generations


def charged(row):
    """A dispatch's charge: its reported cost, or its catalog estimate when that cost is missing or an unconfirmed zero."""
    reported = row["provider_reported_cost_usd"]
    if reported is None or (reported == 0 and row.get("http_status") is not None
                            and row.get("cost_source") != "generation-total-cost"):
        return dollars(row["estimate_usd"])
    return dollars(reported)


def estimates(matrix, windows):
    result = []
    for v in matrix:
        if v["engine"] not in ("openai", "openrouter"):
            continue
        rate = catalog_rate(v["route"])
        seconds = sum(planned_seconds(c["slice"]["end"] - c["slice"]["start"]) for c in windows)
        result.append({"arm": v["arm"], "route": v["route"], "repeat": v["repeat"],
                       "region_policy": v["region_policy"]["mode"], "audio_seconds": seconds,
                       "estimate_usd": float(rate * Decimal(str(seconds)))})
    return result


class SpendRun:
    def __init__(self, path, budget, transport=None, *, run_id=None):
        self.path = path
        self.budget = dollars(budget)
        if self.budget <= 0 or self.budget > 4:
            raise ValueError("--budget-usd must be positive and at most 4.00")
        self.transport = transport if transport is not None else HTTPTransport()
        self.run_id = run_id or str(uuid.uuid4())
        self.remaining = Decimal(0)
        self.stopped = False
        self.reservations = {}

    @contextmanager
    def locked(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.with_name(self.path.name + ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            yield

    def reserve(self, amount):
        self.remaining = dollars(amount)
        with self.locked():
            if ledger_total(self.path) + self.remaining > self.budget:
                raise ValueError("cloud estimate plus spend ledger exceeds --budget-usd")

    def append(self, entry):
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(entry, ensure_ascii=False, allow_nan=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        descriptor = os.open(self.path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)

    def confirm(self, requests, reconciled):
        """Charge dispatches at their confirmed generation costs; return attempts whose generation was already charged."""
        reused = set()
        with self.locked():
            _, generations = ledger(self.path)
            for request in requests:
                data = reconciled.get(request["job_attempt_id"], ({},))[0]
                if data.get("cost_source") != "generation-total-cost":
                    continue
                generation = data["generation"]["generation_id"]
                if generation in generations:
                    reused.add(request["attempt_id"])
                    continue
                self.append({**{key: request[key] for key in ("schema", "run_id", "route", "recording_id", "slice_id",
                    "attempt_id", "job_attempt_id", "audio_seconds", "estimate_usd", "dispatch_job_offset_seconds",
                    "dispatched_at_utc")}, "state": "reconciled",
                    "generation_id": generation, "provider_reported_cost_usd": data["provider_reported_cost_usd"],
                    "cost_source": "generation-total-cost"})
                generations.add(generation)
            if ledger_total(self.path) + self.remaining > self.budget:
                self.stopped = True
        return reused

    def arm_transport(self, clip, variant, plan, store, parent, *, job_started_monotonic=None):
        job_started_monotonic = time.monotonic() if job_started_monotonic is None else job_started_monotonic
        rate = catalog_rate(variant["route"])
        reserved = sum((Decimal(str(c.input_end - c.input_start)) * rate for c in plan.plan.chunks), Decimal(0))
        other = self.remaining - self.reservations[reservation_key(clip, variant)]
        self.remaining = other + reserved
        pending = {c.id: Decimal(str(c.input_end - c.input_start)) * rate for c in plan.plan.chunks}
        requests = []

        def transport(request):
            attempt = store.job_status(parent.job_id).attempts[-1]
            chunk = PlanInterval.from_dict(attempt.request["chunk"])
            seconds = chunk.input_end - chunk.input_start
            estimate = Decimal(str(seconds)) * rate
            source = next(c for c in plan.plan.chunks if c.core_start <= chunk.core_start
                          and chunk.core_end <= c.core_end)
            future = sum(pending.values(), Decimal(0)) - min(pending.get(source.id, Decimal(0)), estimate)
            with self.locked():
                if self.stopped or ledger_total(self.path) + other + future + estimate > self.budget:
                    self.stopped = True
                    raise TransportUnavailable("benchmark budget exhausted")
                started = time.perf_counter()
                dispatch_offset = max(0.0, time.monotonic() - job_started_monotonic)
                dispatched_at = datetime.fromtimestamp(time.time(), timezone.utc).isoformat()
                dispatch = {"schema": LEDGER_SCHEMA, "state": "dispatching", "run_id": self.run_id,
                    "route": variant["route"], "recording_id": clip.get("recording_id", clip["id"]),
                    "slice_id": clip["id"], "attempt_id": str(uuid.uuid4()), "job_attempt_id": str(attempt.id),
                    "audio_seconds": seconds, "provider_reported_cost_usd": None, "estimate_usd": float(estimate),
                    "dispatch_job_offset_seconds": dispatch_offset, "dispatched_at_utc": dispatched_at}
                self.append(dispatch)
                response, raw, error = None, {}, None
                undispatched = False
                try:
                    response = self.transport(request)
                    try:
                        value = json.loads(response.body)
                        raw = value if isinstance(value, dict) else {}
                    except (ValueError, UnicodeError):
                        pass
                except (TransportUnavailable, httpx.ConnectError, httpx.ConnectTimeout) as exc:
                    undispatched, error = True, type(exc).__name__
                    raise
                except BaseException as exc:
                    error = type(exc).__name__
                    raise
                finally:
                    if response is not None or error:
                        entry = {**dispatch, "state": "completed",
                            "provider_reported_cost_usd": 0 if undispatched else _reported_cost(raw),
                            "wall_seconds": time.perf_counter() - started,
                            "response_headers": _response_headers(response.headers) if response else {},
                            "http_status": response.status if response else None,
                            "retry_after": retry_after(response), "error": error,
                            "reported_model": raw.get("model") if isinstance(raw.get("model"), str) else None,
                            "reported_provider": raw.get("provider") if isinstance(raw.get("provider"), str) else None}
                        entry.update(timing_report(candidate(variant["route"]), raw, chunk, identity={}))
                        self.append(entry)
                        if not undispatched:
                            requests.append(entry)
                        if response is not None and 200 <= response.status < 300:
                            pending[source.id] = max(Decimal(0), pending.get(source.id, Decimal(0)) - estimate)
                            if chunk.core_end == source.core_end:
                                pending.pop(source.id, None)
                        self.remaining = other + sum(pending.values(), Decimal(0))
                        if ledger_total(self.path) + self.remaining > self.budget:
                            self.stopped = True
                return response

        def finish():
            self.remaining = other

        if callable(getattr(self.transport, "generation", None)):
            transport.generation = self.transport.generation
        return transport, requests, finish


def retry_after(response):
    headers = getattr(response, "headers", {}) or {}
    return next((str(value) for key, value in headers.items() if key.lower() == "retry-after"), None)


def timing_report(row, raw, chunk, *, identity):
    segments = raw.get("segments") if isinstance(raw.get("segments"), list) else []
    words = raw.get("words") if isinstance(raw.get("words"), list) else []
    nested_words = any(isinstance(s, dict) and isinstance(s.get("words"), list) and s["words"] for s in segments)
    carried = "word" if words or nested_words else "segment" if segments else "none"
    if row.backend == "openrouter":
        try:
            _, observed = normalize(row, raw, chunk, identity=identity)
        except (ValueError, TypeError, KeyError, ProviderFailure):
            observed = observation(row, raw, identity=identity, reason="invalid-response")
        return {"timing_structure": carried, "timing_observation": observed.to_dict()}
    return {"timing_structure": carried, "timing_observation": None}


def resolve_route(variant, seconds, policy, language):
    envelope = resolve_plan(policy.with_values({"hints.languages": (LANGUAGES[language],)}), seconds, route=variant["route"])
    if not envelope.data or not envelope.data["routes"]:
        raise ValueError(f"cloud route is ineligible: {variant['route']}: "
                         + "; ".join(p.message for p in envelope.problems))
    return RouteObservation.from_dict(envelope.data["routes"][0]["route"])


def reservation_key(clip, variant):
    return (clip["id"], variant["arm"], variant["compute_type"], variant["repeat"],
            json.dumps(variant["region_policy"], sort_keys=True))


def reserve_matrix(spend, matrix, prepared, paths):
    from local_regions import selected

    policy = ProviderPolicy(resolve(call={"routing.prefer": "cloud", "routing.fallback": False, "cloud.max_cost_usd": float(spend.budget)}), paths=paths, credentials={"openai": True, "openrouter": True})
    for clip, writer, reference, base, segmentation, regions, _, _ in prepared:
        for variant in matrix:
            if variant["engine"] not in ("openai", "openrouter"):
                continue
            plan = base
            region_policy = RegionPolicy.from_dict(variant["region_policy"])
            if region_policy.mode != "off":
                if regions is None or regions.entry["status"]["processing"] != "succeeded":
                    spend.reservations[reservation_key(clip, variant)] = Decimal(0)
                    continue
                segmentation = selected(reference, writer, regions, region_policy)
                skips = any(r.selection is Selection.NOT_SELECTED for r in segmentation.speech_map.regions)
                plan = plan_chunks(reference, segmentation, writer,
                    limits=EngineLimits(Producer("ai-transcribe.local-benchmark", "1"),
                                        max_input_seconds=60 if skips else None),
                    padding_seconds=region_policy.padding_seconds if skips else base.plan.options["padding_seconds"])
            seconds = sum(c.input_end - c.input_start for c in plan.plan.chunks)
            route = resolve_route(variant, seconds, policy, clip["language"])
            spend.reservations[reservation_key(clip, variant)] = catalog_rate(route.id) * Decimal(str(seconds))
    spend.reserve(sum(spend.reservations.values(), Decimal(0)))


def run_cloud(clip, variant, assets, reference, plan, directory, settings, preparation, *,
              paths, launcher, sampler_factory, writer, segmentation, runner):
    from local_benchmark import skipped_report

    spend = settings["_cloud_run"]
    if spend.stopped:
        return skipped_report(clip, variant, directory, preparation, "benchmark budget exhausted")
    directory.mkdir()
    policy = ProviderPolicy(resolve(call={"routing.prefer": "cloud", "routing.fallback": False, "cloud.max_cost_usd": float(spend.budget)}), paths=paths, credentials={"openai": True, "openrouter": True})
    seconds = sum(c.input_end - c.input_start for c in plan.plan.chunks)
    route = resolve_route(variant, seconds, policy, clip["language"])
    route_ref = record(writer, EvidenceRecord(OpaqueId.mint(IdKind.RECORD), "benchmark-cloud-route",
        Producer("ai-transcribe.cloud-benchmark", "1"), {}, Status(Processing.SUCCEEDED),
        (plan.record,), {"route": route.to_dict(), "run_id": spend.run_id}))
    stages = [stage_identity(asset) for asset in assets]
    measured = MeasuredInference(sampler_factory, settings.get("sample_interval_seconds", .5))
    with (JobStore(directory / "jobs") as store,
          TemporaryDirectory(prefix=".responses-", dir=directory) as response_work):
        receipt = store.submit({"route": route.id, "recording": clip["id"], "run_id": spend.run_id})
        requests = []
        result = None

        def execute(parent):
            nonlocal result, requests
            budget = CloudBudget()
            transport, requests, finish = spend.arm_transport(clip, variant, plan, store, parent,
                job_started_monotonic=budget.started_monotonic)
            context = EngineContext(policy, directory, plan, reference,
                route_ref, route_ref, runner, budget=budget, languages=(LANGUAGES[clip["language"]],),
                response_work=Path(response_work))
            pipeline = Runner(EvidenceSink(writer, store=store, attempt=parent))
            try:
                engine = (OpenAIEngine if route.backend == "openai" else OpenRouterEngine)(transport)
                try:
                    result = pipeline.run(engine.infer(route, context, None))
                except ProviderFailure as exc:
                    evidence = record(writer, EvidenceRecord(OpaqueId.mint(IdKind.RECORD), "inference",
                        Producer("ai-transcribe.cloud-benchmark", "1"), {}, Status(Processing.FAILED),
                        (route_ref, plan.record), {"engine": route.engine, "model": route.model,
                                                 "problem": exc.problem.to_dict()}))
                    result = EngineResult(plan, evidence, (), Processing.FAILED, exc.problem, (exc.problem,))
                if route.backend == "openrouter":
                    pipeline.run(reconcile_stage(budget, transport, max_seconds=policy.cloud_retry["generation_lookup_max_seconds"]))
                    reused = spend.confirm(requests, budget.reconciled)
                    result = pipeline.run(enrich_result(result, context))
                    finalized = EvidenceRecord.from_bytes(read_bytes(writer.directory / result.evidence.path)).data
                    by_attempt = {r["attempt_id"]: r for r in finalized.get("requests", ())}
                    for request in requests:
                        observed = by_attempt.get(request["job_attempt_id"], {})
                        for key in ("reported_model", "reported_provider"):
                            request[key] = observed.get(key, request[key])
                        request["timing_observation"] = observed.get("timing", request["timing_observation"])
                        request.update(reconciled_cost(request, budget.reconciled, reused))
                return AttemptOutcome(Status(result.status), (result.evidence,), result.problems)
            finally:
                finish()

        with (sampler_factory(settings.get("sample_interval_seconds", .5)) as sampler,
              inference_transport(spend.transport, HTTPTransport)):
            started = time.perf_counter()
            store.dispatch(receipt.job_id, route=route.id, request={"route": route.id}, executor=execute)
            partial = partial_windows(result.rows) or result.status is not Processing.SUCCEEDED
            nonempty = any(r["record"] == "segment" and r["native"]["text"].strip() for r in result.rows)
            kind = ResultKind.PARTIAL if partial else ResultKind.NONEMPTY if nonempty else ResultKind.SUCCESSFUL_EMPTY
            entry, text_ref = pass_record(writer, "transcribe", route.id, result.planned, segmentation,
                status=Status(result.status, kind), inference=result.evidence)
            entries, rows = [entry], result.rows
            if variant["passes"] and not partial:
                rows, entry, _, _ = align(writer, result.planned, segmentation, reference, rows, policy=policy,
                    work=directory, worker=launcher, infer_worker=measured, text_ref=text_ref,
                    language=(LANGUAGES[clip["language"]],), route=local_route(variant, stages, reference.duration),
                    explicit=True)
                entries.append(entry)
            elapsed = time.perf_counter() - started
    cloud = cloud_observations(requests, seconds, float(catalog_rate(route.id) * Decimal(str(seconds))))
    errors = [p.to_dict() for p in result.problems]
    if spend.stopped:
        errors.append(Problem.make(ErrorCode.COST_CEILING_EXCEEDED,
            "Benchmark spend plus remaining estimate exceeds --budget-usd",
            arguments={"budget_usd": float(spend.budget), "run_id": spend.run_id}).to_dict())
    return finish_attempt(clip, variant, reference, result.planned, plan,
        directory, preparation, settings, writer, segmentation, rows, text_ref, entries, stages, measured, sampler,
        elapsed, error=errors, cloud=cloud)


def reconciled_cost(request, reconciled, reused):
    """Report fields for one dispatch's cost after production reconciliation."""
    data = reconciled.get(request["job_attempt_id"], ({},))[0]
    if request["attempt_id"] in reused:
        posted = request["provider_reported_cost_usd"] or None  # a zero response charge is unconfirmed
        return {"provider_reported_cost_usd": posted, "cost_source": "response-usage" if posted else "estimate",
                "cost_confirmation": "confirmed" if posted else "unconfirmed",
                "cost_unconfirmed_reason": "generation-id-reused"}
    if "cost_source" not in data:
        return {}
    return {key: data[key] for key in ("provider_reported_cost_usd", "cost_source", "cost_confirmation")}


def cloud_observations(requests, seconds, estimate):
    costs = [r["provider_reported_cost_usd"] for r in requests]
    reported = sum(costs) if costs and all(c is not None for c in costs) else None
    audio = sum(r["audio_seconds"] for r in requests)
    return {"requests": requests, "estimated_cost_usd": estimate, "provider_reported_cost_usd": reported,
            "conservative_cost_usd": float(sum((charged(r) for r in requests), Decimal(0))),
            "planned_audio_seconds": seconds, "dispatched_audio_seconds": audio,
            "catalog_usd_per_audio_minute": estimate / seconds * 60 if seconds else None,
            "reported_usd_per_audio_minute": reported / audio * 60 if reported is not None and audio else None,
            "wall_seconds": sum(r["wall_seconds"] for r in requests),
            "http_status_history": [{"status": r["http_status"], "retry_after": r["retry_after"]} for r in requests],
            "failures": sum(r["error"] is not None or r["http_status"] is None or not 200 <= r["http_status"] < 300
                            for r in requests)}
