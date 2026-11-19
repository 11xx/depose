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
from .domain import ErrorCode, Problem, cost_upper_bound
from .evidence import _projection
from .everyday import Outcome
from .jobs import JobStore
from .provider import ProviderPolicy
from .request import Request
from .resolution import resolve_plan
from .result import REFUSALS, Bundle, Cost, Result, status_word
from .stage_tools import invalid, json_object, run as run_tool, subprocess_runner
from .surface import admit, pass_selections, plan_digest, provide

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


def execute(request: Request, *, store: JobStore | None = None, progress=None, **seams) -> Outcome:
    """Run the request.

    A request that names `output.bundle_dir` writes its bundle there. Any other writes into the
    transcript directory of its source, renders the exports, and reuses a finished job for the
    same request.
    """
    timer = StageTimer(progress)
    seams = {name: value for name, value in seams.items() if value is not None}
    if request["output.bundle_dir"] is None:
        outcome = everyday.transcribe(request, store=store, progress=timer, **seams)
    else:
        request = admit(request)
        envelope = provide(request, store=store, progress=timer, **seams)
        bundle = Path(request["output.bundle_dir"])
        outcome = Outcome(envelope, request, bundle)
    return replace(outcome, timings=timer.timings())


def result(operation: str, outcome: Outcome) -> Result:
    """The result document of a run, read from the job's envelope and the bundle it wrote."""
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
        if inference and route and route.startswith("local:"):
            reported = inference.data.get("model")
        elif inference and route:
            observed = {item["reported_model"] for item in inference.data.get("requests", ())
                        if item.get("route") == route and item.get("status") == "succeeded"
                        and isinstance(item.get("reported_model"), str) and item["reported_model"].strip()}
            if len(observed) == 1:
                reported = observed.pop()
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
    request = admit(request)
    policy = replace(policy, request=request) if policy else ProviderPolicy(request)
    policy = replace(policy, as_of=policy.scope()["as_of"], catalog_view=policy.catalog_view or catalog.read_view())
    duration = source_duration(request, runner or subprocess_runner)
    plans, problems = [], []
    charged_routes = {}
    for route, pass_policy in pass_selections(policy, duration):
        if route in charged_routes:
            continue
        resolved = resolve_plan(pass_policy, duration, route=route)
        problems.extend(resolved.problems)
        if resolved.data is not None:
            plans.append(resolved.data)
            if resolved.data["routes"]:
                chosen = resolved.data["routes"][0]["route"]
                charged_routes[chosen["id"]] = chosen["cost"]["estimated_usd"]
    document = _plan_document(plans, str(plan_digest(plans)))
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
