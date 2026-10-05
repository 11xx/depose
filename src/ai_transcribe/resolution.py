"""Explicit route plans over read-only provider observations."""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Literal

from . import catalog
from .domain import (
    ContextCurrency, ErrorCode, Problem, Processing, ProviderEnvelope, Recovery,
    ReferenceIntegrity, ResultKind, Sha256, Status, Wire,
)
from .provider import ProviderPolicy, ProviderQuery, RouteObservation, _observe


LOCAL_UNAVAILABILITY = (
    "engine-not-installed", "model-not-verified", "preflight-unavailable", "worker-start-failed",
    "local-resources-unavailable",
)


def cloud_fallback_allowed(reason: str) -> bool:
    return reason in LOCAL_UNAVAILABILITY


@dataclass(frozen=True)
class PlanRequest(Wire):
    query: ProviderQuery
    preset: str | None = None
    route: str | None = None
    backend: str = "auto"
    sort: str = "preset"
    use_case: str | None = None

    def __post_init__(self):
        if self.preset is not None and self.route is not None:
            raise ValueError("select a preset or an explicit route")
        if self.backend not in ("auto", "local", "openai", "openrouter"):
            raise ValueError("unknown backend")
        if self.sort not in ("preset", "speed") or self.use_case not in (None, *catalog.presets.USE_CASES):
            raise ValueError("unknown candidate ordering")


@dataclass(frozen=True)
class PlannedRoute(Wire):
    route: RouteObservation
    activation: Literal["initial", "local-unavailable", "cloud-route-unavailable"]
    rationale: str


@dataclass(frozen=True)
class SkippedRoute(Wire):
    route: RouteObservation
    reason: Literal["ineligible", "outside-preset", "not-requested"]
    eligibility_reasons: tuple[str, ...]


@dataclass(frozen=True)
class RoutePlan(Wire):
    request: PlanRequest
    policy: dict
    catalog_sha256: Sha256
    scope_sha256: Sha256
    routes: tuple[PlannedRoute, ...]
    skipped: tuple[SkippedRoute, ...]
    cloud_fallback_triggers: tuple[str, ...] = LOCAL_UNAVAILABILITY


def _invalid(message: str, **arguments) -> ProviderEnvelope:
    return ProviderEnvelope("plan resolve", status=Status(Processing.UNAVAILABLE),
                            problems=(Problem(ErrorCode.INVALID_REQUEST, message, None,
                                              (Recovery("plan resolve", arguments),)),))


def resolve_plan(request: PlanRequest, policy: ProviderPolicy) -> ProviderEnvelope:
    """Resolve a request without dispatch; cloud routes retain explicit activation conditions."""
    policy = replace(policy, as_of=policy.scope()["as_of"])
    if request.route is None:
        preset = request.preset or "balanced"
        if preset not in catalog.PRESETS:
            return _invalid("Unknown transcription preset", preset=preset)
        request = replace(request, preset=preset)
    observations, snapshot_digest, scope = _observe(request.query, policy)
    by_id = {route.id: route for route in observations}
    if request.route is not None:
        if request.route not in by_id:
            return _invalid("Explicit route is absent from provider observations", route=request.route)
        selected = (request.route,)
    else:
        candidates = catalog.PRESETS[request.preset].candidates
        if request.query.diarization:
            candidates = (catalog.SPECIAL_CANDIDATES["diarized"],)
        elif request.query.timing != "any":
            candidates = (*candidates, catalog.SPECIAL_CANDIDATES["timestamps"])
        if request.sort == "speed":
            candidates = tuple(sorted(candidates, key=lambda row: row.speed_factor or 0, reverse=True))
        if request.use_case:
            candidates = tuple(sorted(candidates, key=lambda row: row.use_cases.get(request.use_case, 0), reverse=True))
        selected = tuple(route.id for route in observations if route.backend == "local"
                         and request.backend in ("auto", "local")) + tuple(
            f"{row.backend}:{row.model}" for row in candidates if request.backend in ("auto", row.backend)
        )
    ordered = []
    local_count = 0
    cloud_count = 0
    for identifier in selected:
        route = by_id[identifier]
        if not route.eligible:
            continue
        if request.route is not None:
            activation, rationale = "initial", "Eligible explicit route; no preset expansion"
        elif route.backend == "local":
            activation = "local-unavailable" if local_count else "initial"
            rationale = "Eligible local assets precede cloud; catalog model and CUDA/CPU profile order"
            local_count += 1
        else:
            activation = "cloud-route-unavailable" if cloud_count else "local-unavailable"
            rationale = f"Eligible {request.preset} cloud candidate; sort={request.sort}, use_case={request.use_case}; verifiable cost within ceiling"
            cloud_count += 1
        ordered.append(PlannedRoute(route, activation, rationale))
    included = {entry.route.id for entry in ordered}
    skipped = []
    for route in observations:
        if route.id in included:
            continue
        if route.id in selected:
            reason = "ineligible"
        else:
            reason = "not-requested" if request.route is not None else "outside-preset"
        skipped.append(SkippedRoute(route, reason, route.reasons))
    plan = RoutePlan(request, policy.scope(), snapshot_digest, scope, tuple(ordered), tuple(skipped))
    problems = () if ordered else (
        Problem.make(ErrorCode.ROUTE_EXHAUSTED, "No requested route is eligible", arguments={"selection": request.to_dict()},
                     remaining_capabilities=("provider list", "local status", "models verify")),
    )
    return ProviderEnvelope(
        "plan resolve", status=Status(Processing.SUCCEEDED if ordered else Processing.UNAVAILABLE,
                                      ResultKind.NONEMPTY if ordered else ResultKind.NONE,
                                      ReferenceIntegrity.UNKNOWN, ContextCurrency.CURRENT),
        counts={"selected": len(ordered), "skipped": len(skipped)}, problems=problems, data=plan.to_dict(),
    )
