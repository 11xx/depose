"""The engine: one request in, one result out, whichever command or program asked."""
from __future__ import annotations

import math
import time
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
from urllib.parse import urlparse

from . import catalog, everyday
from .adapters.contract import join_utterances
from .acquire import probe_media_stage
from .domain import ErrorCode, Problem, Processing, ProviderEnvelope, ProviderFailure, ResultKind, Status, cost_upper_bound
from .evidence import _projection
from .everyday import Outcome
from .jobs import JobStore
from .provider import ProviderPolicy
from .pipeline import raw, usage
from .pipeline.retention import MemorySink
from .pipeline.runner import Runner
from .pipeline.scratch import scoped, spooled_source
from .request import RETENTION, Request
from .resolution import RoutePlan, resolve_pass
from .result import REFUSALS, Bundle, Cost, Result, refused, status_word
from .stage_tools import invalid, json_object, run as run_tool, subprocess_runner
from .surface import admit, execute_private, pass_selections, plan_digest, provide

# Progress events that mark the start of a stage; `chunk` reports progress inside one.
_WITHIN_STAGE = ("chunk",)


class StageTimer:
    """Times each stage from the progress events the pipeline reports, and passes every event on."""

    def __init__(self, progress=None):
        self._progress, self._started, self._stage, self._since = progress, time.monotonic(), None, None
        self._seconds = {}

    def __call__(self, phase, **detail):
        if phase not in _WITHIN_STAGE:
            self._close()
            self._stage, self._since = phase, time.monotonic()
        if self._progress is not None:
            self._progress(phase, **detail)

    def _close(self):
        if self._stage is not None:
            self._seconds[self._stage] = self._seconds.get(self._stage, 0.0) + time.monotonic() - self._since
            self._stage = None

    def timings(self) -> dict:
        self._close()
        return {**{stage: round(seconds, 6) for stage, seconds in self._seconds.items()},
                "total": round(time.monotonic() - self._started, 6)}


def execute(request: Request, *, store: JobStore | None = None, progress=None, setup=None, audio=None, **seams) -> Outcome:
    """Run the request.

    Evidence writes a bundle and job. With no explicit bundle directory it also renders exports
    and reuses finished jobs in the source's transcript directory.
    """
    timer = StageTimer(progress)
    seams = {name: value for name, value in seams.items() if value is not None}
    if request[RETENTION] != "evidence":
        return _private(request, timer, setup, audio, seams)
    with spooled_source(request, audio) as source:
        if source["output.bundle_dir"] is None:
            outcome = everyday.transcribe(source, store=store, progress=timer, **seams)
        else:
            source = admit(source)
            envelope = provide(source, store=store, progress=timer, **seams)
            outcome = Outcome(envelope, source, Path(source["output.bundle_dir"]))
    return replace(outcome, timings=timer.timings())


def _private(request, timer, setup, audio, seams):
    values = None
    try:
        with scoped(request) as work, spooled_source(request, audio) as spooled:
            source = admit(spooled)
            location = source["source.location"]
            if urlparse(location).scheme not in ("http", "https"):
                path, info, _ = everyday.inspect_source(location, source["source.info_json"], None)
                source = source.with_values({"source.location": path, "source.info_json": info})
            values = execute_private(source, work, progress=timer, **seams)
            status, problems = values.attempt.status, values.attempt.problems
            reading = _private_result(request if request["source.location"] == "-" else source, values)
    except ProviderFailure as exc:
        status, problems = None, (exc.problem,)
        reading = refused("run", *problems)
    except OSError:
        status, problems = None, (Problem.make(ErrorCode.STORAGE_FAILURE, "Private scratch could not be used"),)
        reading = refused("run", *problems)
    except KeyboardInterrupt:
        status, problems = Status(Processing.CANCELLED), ()
        reading = Result("run", "cancelled")
    timings = timer.timings()
    reading = replace(reading, timings=timings)
    if request[RETENTION] == "receipt":
        try:
            usage.append(reading, values, setup)
        except OSError:
            problem = Problem.make(ErrorCode.STORAGE_FAILURE, "Usage receipt could not be stored")
            reading = replace(reading, status="failed", problems=(*reading.problems, problem))
            problems = (*problems, problem)
    return Outcome(ProviderEnvelope("run", status=status, problems=problems), request, timings=timings, reading=reading)


def _private_result(request, values):
    status, problems = values.attempt.status, values.attempt.problems
    projection, inference = values.projection, values.inference
    plan = _plan_document(values.plans, str(plan_digest(values.plans))) if values.plans else None
    if plan is not None:
        plan.update(retention=request[RETENTION], processing="raw" if values.original_media else "staged",
                    require_zdr=request["routing.zdr"], max_cost_usd=request["cloud.max_cost_usd"])
    data = inference.data if inference else {}
    route = projection.header.options.get("route") if projection else None
    if route is None and data.get("backend") and data.get("model"):
        route = f"{data['backend']}:{data['model']}"
    reported = _reported_model(data, route)
    budget = values.budget
    estimate = (cost_upper_bound(budget.upload_estimate)
                if budget and (budget.upload_bytes is not None or budget.upload_size_unknown) else None)
    if estimate is None and plan:
        routes = plan["passes"][0]["routes"]
        estimate = routes[0]["estimated_usd"] if routes else None
    text = join_utterances(row.text for row in projection.utterances) if projection else None
    if not text and status.processing is Processing.FAILED:
        status = replace(status, result_kind=ResultKind.NONE)
    return Result("run", status_word(status, problems), problems=problems, request_sha256=request.digest(), text=text,
                  route=route, reported_model=reported, layers=values.layers, plan=plan,
                  cost=Cost(estimate, budget.actual_cost_usd if budget else None))


def _reported_model(data, route):
    if route and route.startswith("local:"):
        return data.get("model")
    models = {item["reported_model"] for item in data.get("requests", ())
              if item.get("route") == route and item.get("status") == "succeeded"
              and isinstance(item.get("reported_model"), str) and item["reported_model"].strip()}
    return models.pop() if len(models) == 1 else None


def result(operation: str, outcome: Outcome) -> Result:
    """The result document of a run, read from the job's envelope and the bundle it wrote."""
    if outcome.reading is not None:
        return replace(outcome.reading, operation=operation)
    envelope = outcome.envelope
    common = {"problems": envelope.problems, "timings": outcome.timings, "request_sha256": outcome.request.digest()}
    status = status_word(envelope.status, envelope.problems)
    if outcome.bundle is None:
        return Result(operation, status, **common)
    verified = everyday._result_records(outcome.bundle, envelope)
    if verified is None:
        return Result(operation, status, **common)
    manifest, records = verified
    data = envelope.data or {}
    bundle = Bundle(str(outcome.bundle), str(manifest.job_id), str(manifest.id), data.get("manifest_sha256"))
    cost = everyday._cost_outcome(records)
    passes = next((r for r in records if r.kind == "transcription-passes"), None)
    primary = passes and next((entry for entry in passes.data["passes"]
                               if entry["projection_id"] == passes.options["primary_projection_id"]), None)
    text = route = reported = None
    if primary:
        route = primary["route"]
        _, rows = _projection(everyday._artifact_bytes(outcome.bundle, manifest, primary["projection"]["path"]))
        text = join_utterances(row.text for row in rows if row.kind == "utterance")
        inference = primary["inference"] and next(
            (r for r in records if f"records/{r.id}.json" == primary["inference"]["path"]), None)
        if inference:
            reported = _reported_model(inference.data, route)
    layers = next((r.data["layers"] for r in records if r.kind == "evidence-layers"), {})
    plans = [r.data for r in records if r.kind == "route-plan"]
    return Result(operation, status, text=text, route=route, reported_model=reported,
                  layers=tuple(name for name, layer in layers.items() if layer.get("state") == "available"),
                  cost=Cost(cost.data.get("estimated_cost_usd"), cost.data.get("actual_cost_usd")) if cost else Cost(),
                  bundle=bundle, plan=_plan_document(plans, cost.data.get("plan_sha256") if cost else None) if plans else None,
                  **common)


def recorded_request(bundle: Path) -> Request | None:
    """The resolved request a bundle records, or None for a bundle written before bundles recorded one."""
    _, records = everyday._records(Path(bundle))
    record = next((r for r in records if r.kind == "request"), None)
    return Request.from_document(record.data) if record else None


def plan(request: Request, *, policy: ProviderPolicy | None = None, runner=None) -> Result:
    """Plan the request and dispatch nothing: each pass's routes in order, those not taken, and the estimated cost."""
    with scoped(request):
        return _plan(request, policy, runner or subprocess_runner)


def _plan(request, policy, runner):
    request = admit(request)
    policy = replace(policy, request=request) if policy else ProviderPolicy(request)
    policy = replace(policy, as_of=policy.scope()["as_of"], catalog_view=policy.catalog_view or catalog.read_view())
    facts = None
    if request[RETENTION] != "evidence" and urlparse(request["source.location"]).scheme not in ("http", "https"):
        path, _, _ = everyday.inspect_source(request["source.location"], request["source.info_json"], runner)
        facts, _ = Runner(MemorySink()).run(probe_media_stage(Path(path), runner=runner))
    duration = raw.quote_duration(request, policy, facts) if facts else source_duration(request, runner)
    plans, problems = [], []
    charged_routes = {}
    original = False
    for route, pass_policy in pass_selections(policy, duration):
        if route in charged_routes:
            continue
        resolved, pinned = resolve_pass(pass_policy, duration, route=route)
        problems.extend(resolved.problems)
        if resolved.data is not None:
            plans.append(resolved.data)
            if facts and raw.eligible(request, policy, facts):
                selected = RoutePlan.from_dict(resolved.data).routes
                original = bool(selected) and all(raw.source_format(facts, s, pinned.catalog_view) for s in selected)
            if resolved.data["routes"]:
                chosen = resolved.data["routes"][0]["route"]
                charged_routes[chosen["id"]] = chosen["cost"]["estimated_usd"]
    document = _plan_document(plans, str(plan_digest(plans)))
    document.update(retention=request[RETENTION], processing="raw" if original else "staged",
                    require_zdr=request["routing.zdr"], max_cost_usd=policy.max_cost_usd)
    planned = bool(plans) and all(entry["routes"] for entry in document["passes"])
    estimates = list(charged_routes.values())
    total = None
    if estimates and None not in estimates:
        total = cost_upper_bound(sum(Fraction(str(value)) for value in estimates))
    if total is not None and total > policy.max_cost_usd:
        if not math.isfinite(total):
            total = None
        problems.append(Problem.make(ErrorCode.COST_CEILING_EXCEEDED, "Combined cloud passes exceed --max-cost",
                                     arguments={"estimated_usd": total, "max_cost_usd": policy.max_cost_usd}))
        planned = False
    first = document["passes"][0]["routes"] if plans else ()
    status = "refused" if any(problem.code in REFUSALS for problem in problems) else "planned" if planned else "unavailable"
    return Result("plan", status, route=first[0]["route"] if first else None, problems=tuple(problems), request_sha256=request.digest(),
                  cost=Cost(total), plan=document)


def _plan_document(plans, digest) -> dict:
    def public_price(route):
        evidence = route["price_evidence"]
        return {"price_evidence": evidence} if "public_quote" in evidence else {}

    return {"sha256": digest, "passes": [{
        "selection": entry["route"] or f"preset:{entry['preset']}",
        "duration_seconds": entry["duration_seconds"],
        "routes": [{"route": planned["route"]["id"], "activation": planned["activation"],
                    "estimated_usd": planned["route"]["cost"]["estimated_usd"],
                    **public_price(planned["route"])} for planned in entry["routes"]],
        "skipped": [{"route": skipped["route"]["id"], "reason": skipped["reason"],
                     "eligibility_reasons": skipped["eligibility_reasons"],
                     **public_price(skipped["route"])} for skipped in entry["skipped"]],
    } for entry in plans]}


def source_duration(request: Request, runner) -> float:
    """The length of the request's audio in seconds, read without decoding or fetching it."""
    location = request["source.location"]
    if urlparse(location).scheme in ("http", "https"):
        _, _, metadata = everyday.inspect_source(location, None, runner,
                                                 cookies_from_browser=request["source.cookies_from_browser"])
        seconds = metadata.get("duration")
    else:
        path, _, _ = everyday.inspect_source(location, request["source.info_json"], runner)
        probe = json_object(run_tool(runner, ["ffprobe", "-v", "error", "-show_format", "-show_streams", "-of", "json",
                                              path]).stdout, "ffprobe")
        seconds = probe.get("format", {}).get("duration") or next(
            (stream.get("duration") for stream in probe.get("streams", ()) if stream.get("codec_type") == "audio"), None)
    try:
        seconds = float(seconds)
    except (TypeError, ValueError):
        seconds = None
    if seconds is None or not 0 < seconds < float("inf"):
        raise invalid("source.location", "The source states no audio length to plan a cost for")
    return seconds
