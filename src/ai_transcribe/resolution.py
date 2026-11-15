"""Explicit route plans over read-only provider observations."""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Literal

from . import catalog
from .domain import (
    ContextCurrency, ErrorCode, Problem, Processing, ProviderEnvelope, ProviderFailure, Recovery,
    ReferenceIntegrity, ResultKind, Sha256, Status, Wire, absent_when_none,
)
from .feature_requests import preferred as preferred_features, supports
from .settings import validate
from .region_policy import effective_region_policies, route_region_policy
from .provider import ProviderPolicy, ProviderQuery, RouteObservation, _observe, unverifiable_price


LOCAL_UNAVAILABILITY = (
    "engine-not-installed", "model-not-verified", "preflight-unavailable", "worker-start-failed",
    "local-resources-unavailable",
    "regions-unavailable",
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

    prefer: str | None = None
    fallback: bool | None = None
    region_policies: dict | None = None

    def __post_init__(self):
        object.__setattr__(self, "use_case", catalog.presets.canonical_use_case(self.use_case))
        if self.region_policies is not None:
            effective_region_policies(sources=self.region_policies)
        for key in ("prefer", "fallback"):
            if getattr(self, key) is not None:
                validate(key, getattr(self, key))
        if self.preset is not None and self.route is not None:
            raise ValueError("select a preset or an explicit route")
        if self.backend not in ("auto", "local", "openai", "openrouter"):
            raise ValueError("unknown backend")
        if self.sort not in ("preset", "speed"):
            raise ValueError("unknown candidate ordering")
        if self.use_case not in (None, *catalog.presets.USE_CASES):
            raise ValueError("unknown use case")


@dataclass(frozen=True)
class PlannedRoute(Wire):
    route: RouteObservation
    activation: Literal["initial", "local-unavailable", "cloud-route-unavailable"]
    rationale: str
    region_policy: dict | None = None
    features: dict | None = absent_when_none()


@dataclass(frozen=True)
class SkippedRoute(Wire):
    route: RouteObservation
    reason: Literal["ineligible", "outside-preset", "not-requested", "fallback-disabled"]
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
    policy = policy.with_overrides(prefer=request.prefer, fallback=request.fallback)
    request = replace(request, region_policies=effective_region_policies(sources=request.region_policies))
    if request.use_case is not None:
        try:
            designated = catalog.use_case_route(request.use_case)
        except ValueError as exc:
            return _invalid(str(exc), use_case=request.use_case)
        if request.route not in (None, designated):
            return _invalid("The use case designates another model than the explicit route",
                            use_case=request.use_case, route=request.route, designated=designated)
        if request.backend not in ("auto", designated.split(":", 1)[0]):
            return _invalid("The use case designates a model outside the requested backend",
                            use_case=request.use_case, backend=request.backend, designated=designated)
        request = replace(request, route=designated, preset=None)
    if request.backend != "auto" or request.route is not None:
        kind = ("local" if request.route.startswith("local:") else "cloud") if request.route else (
            "local" if request.backend == "local" else "cloud")
        policy = policy.with_overrides(prefer=kind, fallback=False)
    policy = replace(policy, as_of=policy.scope()["as_of"])
    if request.route is None:
        preset = request.preset or "balanced"
        if preset not in catalog.PRESETS:
            return _invalid("Unknown transcription preset", preset=preset)
        request = replace(request, preset=preset)
    try:
        observations, snapshot_digest, scope = _observe(request.query, policy,
                                                       include_local=policy.prefer == "local" or policy.fallback)
    except ProviderFailure as exc:
        return ProviderEnvelope("plan resolve", status=Status(Processing.UNAVAILABLE), problems=(exc.problem,))
    if request.route is None:
        from .provider import EligibilityCheck
        observations = [replace(route, checks=(*route.checks,
                            EligibilityCheck("automatic-selection", False, "language-hint-required")))
                        if route.selection_constraints and not route.selection_constraints["hint_accepted"]
                        else route for route in observations]
    by_id = {route.id: route for route in observations}
    if request.route is not None:
        if request.route == "local:cohere-transcribe":
            engine = request.route.split(":", 1)[1]
            matches = [route for route in observations if route.engine == engine and route.model == engine]
            if matches:
                chosen = next((route for route in matches if route.eligible), matches[0])
                request = replace(request, route=chosen.id)
        if request.route not in by_id:
            return _invalid("Explicit route is absent from provider observations", route=request.route)
        selected = (request.route,)
    else:
        candidates = catalog.PRESETS[request.preset].candidates
        if request.query.diarization:
            pool = (*candidates, *catalog.cloud_candidates())
            candidates = tuple({(row.backend, row.model): row for row in pool
                                if row.capabilities.diarization}.values())
        elif request.query.timing != "any":
            candidates = (*candidates, catalog.SPECIAL_CANDIDATES["timestamps"])
        if request.sort == "speed":
            candidates = tuple(sorted(candidates, key=lambda row: row.speed_factor or 0, reverse=True))
        local = tuple(route.id for route in observations if route.backend == "local"
                      and request.backend in ("auto", "local")
                      and next((row.auto_select for row in catalog.LOCAL_CANDIDATES if row.engine == route.engine
                                and row.model == route.model), route.engine == "faster-whisper"))
        cloud = tuple(f"{row.backend}:{row.model}" for row in candidates
                      if request.backend in ("auto", row.backend))
        prefer = preferred_features(request.query.features)
        if prefer:
            # Routes honoring more preferred features lead their kind; kinds keep their order.
            def honored(identifier):
                row = _candidate(by_id[identifier])
                return -sum(supports(row, name, spec, timing=request.query.timing) for name, spec in prefer.items())
            local, cloud = tuple(sorted(local, key=honored)), tuple(sorted(cloud, key=honored))
        preferred, alternative = (local, cloud) if policy.prefer == "local" else (cloud, local)
        selected = preferred + (alternative if policy.fallback else ())
        disabled = set(alternative) if not policy.fallback else set()
    ordered = []
    counts = {"local": 0, "cloud": 0}
    for identifier in selected:
        route = by_id[identifier]
        if not route.eligible:
            continue
        kind = "local" if route.backend == "local" else "cloud"
        if request.route is not None or kind == policy.prefer and not counts[kind]:
            activation = "initial"
        elif counts[kind]:
            activation = "local-unavailable" if kind == "local" else "cloud-route-unavailable"
        else:
            activation = "local-unavailable" if policy.prefer == "local" else "cloud-route-unavailable"
        rationale = (f"Eligible {kind} candidate; prefer={policy.prefer}, fallback={policy.fallback}; "
                     f"sort={request.sort}, use_case={request.use_case}")
        if request.use_case:
            rationale = f"Designated {request.use_case} model; prefer={policy.prefer}, fallback={policy.fallback}"
        if route.warnings:
            rationale += "; " + "; ".join(route.warnings)
        counts[kind] += 1
        ordered.append(PlannedRoute(route, activation, rationale,
                                   route_region_policy(request.region_policies, route.engine, paths=policy.paths),
                                   _feature_decisions(route, request.query)))
    included = {entry.route.id for entry in ordered}
    skipped = []
    for route in observations:
        if route.id in included:
            continue
        if route.id in selected:
            reason = "ineligible"
        elif request.route is None and route.id in disabled:
            reason = "fallback-disabled"
        else:
            reason = "not-requested" if request.route is not None else "outside-preset"
        skipped.append(SkippedRoute(route, reason, route.reasons))
    plan = RoutePlan(request, policy.scope(), snapshot_digest, scope, tuple(ordered), tuple(skipped))
    problems = () if ordered else (
        Problem.make(ErrorCode.ROUTE_EXHAUSTED, "No requested route is eligible", arguments={"selection": request.to_dict()},
                     remaining_capabilities=("provider list", "local status", "models verify")),
    )
    if not ordered and not policy.fallback and request.route is None:
        refusal = first_refusal(plan)
        problems = (with_routing_recovery(refusal[1] if refusal else problems[0], policy.prefer),)
    return ProviderEnvelope(
        "plan resolve", status=Status(Processing.SUCCEEDED if ordered else Processing.UNAVAILABLE,
                                      ResultKind.NONEMPTY if ordered else ResultKind.NONE,
                                      ReferenceIntegrity.UNKNOWN, ContextCurrency.CURRENT),
        counts={"selected": len(ordered), "skipped": len(skipped)}, problems=problems, data=plan.to_dict(),
    )


def _candidate(route):
    if route.backend == "local":
        return next((row for row in catalog.LOCAL_CANDIDATES if row.engine == route.engine and row.model == route.model),
                    None)
    return next((row for row in catalog.cloud_candidates() if row.backend == route.backend and row.model == route.model),
                None)


def _feature_decisions(route, query):
    """Each requested feature's mode and whether the route applies it; None without requested features."""
    if not query.features:
        return None
    row = _candidate(route)
    return {name: {"mode": spec.get("mode", "require"),
                   "decision": "apply" if supports(row, name, spec, timing=query.timing) else "unsupported"}
            for name, spec in query.features.items()}


def route_refusal(route):
    if "language-required" in route.reasons:
        return Problem.make(ErrorCode.LANGUAGE_REQUIRED, "The local stage requires an explicit supported language",
                            arguments={"route": route.id, "languages": list(route.languages or ())})
    for code in ("cost-ceiling-exceeded", "cost-unverifiable", *LOCAL_UNAVAILABILITY):
        if code in route.reasons:
            return Problem.make(ErrorCode(code),
                "Cloud estimate exceeds --max-cost; raise --max-cost or use local" if code == "cost-ceiling-exceeded" else
                unverifiable_price(route.id, route.price_evidence) if code == "cost-unverifiable" else
                "Requested local assets are unavailable",
                arguments={"route": route.id, "estimate": route.cost.to_dict(), "max_cost_usd": route.cost.ceiling_usd})
    if any(reason.startswith("credential-") for reason in route.reasons):
        # The problem dispatch would raise, when the resolver has one; a caller's own observation has none.
        from . import keys
        try:
            keys.check(route.id.split(":", 1)[0])
        except keys.KeyUnavailable as exc:
            return Problem.make(ErrorCode.CREDENTIAL_UNAVAILABLE, exc.problem.message,
                                arguments={**exc.problem.recovery[0].arguments, "route": route.id})
        except ValueError:
            pass
        return Problem.make(ErrorCode.CREDENTIAL_UNAVAILABLE, "Cloud credentials are unavailable",
                            arguments={"route": route.id})
    return Problem.make(ErrorCode.ROUTE_EXHAUSTED, "Requested route is unavailable",
                        arguments={"route": route.id, "reasons": list(route.reasons)})


def first_refusal(plan):
    preferred = plan.policy["prefer"]
    skipped = [entry.route for entry in plan.skipped if entry.reason == "ineligible"
               and (entry.route.backend == "local") == (preferred == "local")
               and not {"input-unsupported", "feature-unsupported"} & set(entry.eligibility_reasons)]
    return (skipped[0].id, route_refusal(skipped[0])) if skipped else None


def with_routing_recovery(problem, preferred):
    arguments = problem.recovery[0].arguments
    changes = {"engine": None, "model": None, "profile": None, "compute_type": None, "backend": "auto"}
    recovery = tuple(Recovery("submit", {**arguments, "request_changes": {**changes, **override},
                                        "bundle_dir": "fresh", "operation_key": "mint"}) for override in (
        {"fallback": True}, {"prefer": "cloud" if preferred == "local" else "local", "fallback": False}))
    return replace(problem, recovery=(*problem.recovery, *recovery))
