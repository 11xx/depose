"""Explicit route plans over read-only provider observations."""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Literal

from .adapters import fixture
from .adapters.local import composed_selector, local_adapter
from . import catalog
from .catalog import openrouter
from .catalog.rows import ModelCapabilities
from .domain import (
    ContextCurrency, CostEstimate, ErrorCode, Problem, Processing, ProviderEnvelope, ProviderFailure, Recovery,
    ReferenceIntegrity, ResultKind, Sha256, Status, Wire, absent_when_none, json_bytes,
)
from .feature_requests import preferred as preferred_features, required as required_features, supports_request
from .native_timing import timed
from .region_policy import route_region_policy
from .provider import ProviderPolicy, RouteObservation, _observe, unverifiable_price


LOCAL_UNAVAILABILITY = (
    "engine-not-installed", "model-not-verified", "preflight-unavailable", "worker-start-failed",
    "local-resources-unavailable",
    "regions-unavailable",
)


def cloud_fallback_allowed(reason: str) -> bool:
    return reason in LOCAL_UNAVAILABILITY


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
    """One pass: the routes it may take in order, and those it may not with the reason."""
    duration_seconds: float
    route: str | None
    preset: str | None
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


def resolve_plan(policy: ProviderPolicy, duration_seconds: float, *, route: str | None = None) -> ProviderEnvelope:
    """Plan one pass of the request without dispatch; cloud routes retain explicit activation conditions.

    `route` names the pass's route; without it the pass takes the use case's designated model
    when the request names one, and otherwise chooses among the preset's candidates.
    """
    return resolve_pass(policy, duration_seconds, route=route)[0]


@timed("route_resolve_ms")
def resolve_pass(policy: ProviderPolicy, duration_seconds: float, *, route: str | None, layer_pool=False,
                 observed=None):
    """Return the plan and the pinned policy dispatch must use for this pass."""
    policy = replace(policy, as_of=policy.scope()["as_of"],
                     catalog_view=policy.catalog_view or catalog.read_view())
    if policy.request["routing.backend"] == fixture.BACKEND or route == fixture.ROUTE:
        policy = policy.with_values({"routing.prefer": "local", "routing.fallback": False})
        return _fixture_pass(policy, duration_seconds), policy
    dynamic = bool(route and route.startswith("openrouter:") and
                   policy.catalog_view.candidate("openrouter", route.partition(":")[2]) is None)
    if dynamic:
        if policy.request["routing.for"] is not None or policy.request["routing.backend"] not in ("auto", "openrouter"):
            return _dynamic_refusal(policy, route, duration_seconds, "conflicts with the requested use case or backend"), policy
        policy = policy.with_values({"routing.prefer": "cloud", "routing.fallback": False})
        if policy.offline or not policy.allow_cloud:
            return _dynamic_refusal(policy, route, duration_seconds, "requires cloud access, which this request disables"), policy
        if policy.require_zdr:
            return _dynamic_refusal(policy, route, duration_seconds, "has no qualified zero-data-retention policy"), policy
        request = policy.request
        if (policy.timing != "any" or policy.features or policy.diarization or policy.languages
                or request["hints.prompt"] is not None or request["hints.keywords"]):
            return _dynamic_refusal(policy, route, duration_seconds,
                                    "supports only plain text here. Remove feature requests and hints"), policy
        if catalog.DYNAMIC_MEDIA is None:
            return _dynamic_refusal(policy, route, duration_seconds, "has no packaged plain-text media policy"), policy
        model = route.partition(":")[2]
        try:
            quote = openrouter.quote(model)
        except openrouter.PriceUnavailable as exc:
            code = ErrorCode.INVALID_REQUEST if isinstance(exc, openrouter.NotTranscription) else ErrorCode.COST_UNVERIFIABLE
            return _dynamic_refusal(policy, route, duration_seconds, str(exc), code=code), policy
        row = catalog.ModelCandidate("openrouter", model, model, "", "unranked", None,
                                     "Exact-ID plain transcription from public metadata",
                                     ModelCapabilities(), catalog.DYNAMIC_MEDIA,
                                     price_observed_on=quote.observed_on, explicit_only=True)
        policy = replace(policy, catalog_view=catalog.CatalogView((*policy.catalog_view.rows, quote.apply(row))))
    return _resolve_plan(policy, duration_seconds, route, dynamic, layer_pool=layer_pool, observed=observed), policy


def _fixture_pass(policy, duration):
    script = fixture.Script.from_environment(policy.request["routing.fixture_sha256"])
    layers = script.layers
    price = {"basis": "fixture-no-inference-charge", "fixture_sha256": script.digest,
             "fixture_layers": sorted(layers)}
    segment_timing = "native" if "segments" in layers else "chunk-only"
    word_timing = "native" if "words" in layers else "unavailable"
    route = RouteObservation(fixture.ROUTE, fixture.BACKEND, fixture.BACKEND, fixture.MODEL,
        None, None, None, None, None, segment_timing, word_timing, None,
        "unqualified", price, CostEstimate(duration, 0.0, 0.0, policy.max_cost_usd), ())
    needed = {"segment": "segments", "word": "words"}.get(policy.timing)
    required = set(required_features(policy.features))
    if needed:
        required.add(needed)
    if policy.diarization:
        required.add("speakers")
    problems = tuple(Problem.make(ErrorCode.INVALID_REQUEST, f"The fixture script cannot supply {name}")
                     for name in sorted(required - layers))
    scope = policy.scope()
    digest = policy.catalog_view.digest
    scope_digest = Sha256.of(json_bytes({"policy": scope, "duration_seconds": duration,
                                        "route": fixture.ROUTE, **price}))
    speaker_mode = policy.request["features.speakers"]
    features = ({"speakers": {"mode": speaker_mode, "decision": "apply"}}
                if speaker_mode != "off" and "speakers" in layers else None)
    selected = PlannedRoute(route, "initial", "explicit fixture backend", {"mode": "off"}, features)
    plan = RoutePlan(duration, fixture.ROUTE, None, scope, digest, scope_digest,
                     () if problems else (selected,), ())
    status = Status(Processing.UNAVAILABLE if problems else Processing.SUCCEEDED)
    return ProviderEnvelope("plan resolve", status=status, problems=problems, data=plan.to_dict())


def _dynamic_refusal(policy, route, duration, reason, *, code=ErrorCode.INVALID_REQUEST):
    digest = policy.catalog_view.digest
    scope = Sha256.of(json_bytes({"duration_seconds": duration, "request_sha256": str(policy.request.digest()),
                                 "policy": policy.scope(), "route": route, "catalog_sha256": str(digest)}))
    plan = RoutePlan(duration, route, None, policy.scope(), digest, scope, (), ())
    return ProviderEnvelope("plan resolve", status=Status(Processing.UNAVAILABLE), data=plan.to_dict(),
                            problems=(Problem.make(code, f"{route}: {reason}", arguments={"route": route}),))


def _resolve_plan(policy, duration_seconds, route, dynamic, *, layer_pool=False, observed=None):
    request = policy.request
    use_case = catalog.presets.canonical_use_case(request["routing.for"])
    backend, sort = request["routing.backend"], request["routing.sort"]
    preset = None
    if use_case is not None:
        try:
            designated = catalog.use_case_route(use_case)
        except ValueError as exc:
            return _invalid(str(exc), use_case=use_case)
        if route not in (None, designated):
            return _invalid("The use case designates another model than the explicit route",
                            use_case=use_case, route=route, designated=designated)
        if backend not in ("auto", designated.split(":", 1)[0]):
            return _invalid("The use case designates a model outside the requested backend",
                            use_case=use_case, backend=backend, designated=designated)
        route = designated
    if backend != "auto" or route is not None:
        kind = ("local" if route.startswith("local:") else "cloud") if route else (
            "local" if backend == "local" else "cloud")
        policy = policy.with_values({"routing.prefer": kind, "routing.fallback": False})
    if route is None:
        preset = request["routing.preset"]
        if preset not in catalog.PRESETS:
            return _invalid("Unknown transcription preset", preset=preset)
    try:
        observations, snapshot_digest, scope = observed if observed is not None else _observe(
            policy, duration_seconds, include_local=policy.prefer == "local" or policy.fallback)
    except ProviderFailure as exc:
        return ProviderEnvelope("plan resolve", status=Status(Processing.UNAVAILABLE), problems=(exc.problem,))
    if route is None:
        from .provider import EligibilityCheck
        observations = [replace(observed, checks=(*observed.checks,
                            EligibilityCheck("automatic-selection", False, "language-hint-required")))
                        if observed.selection_constraints and not observed.selection_constraints["hint_accepted"]
                        else observed for observed in observations]
    by_id = {observed.id: observed for observed in observations}
    explicit = route is not None
    if explicit:
        composed = composed_selector(route)
        if composed is not None:
            engine = composed.engine
            matches = [observed for observed in observations if observed.engine == engine and observed.model == engine]
            if matches:
                route = next((observed for observed in matches if observed.eligible), matches[0]).id
        if route not in by_id:
            return _invalid("Explicit route is absent from provider observations", route=route)
        selected = (route,)
    else:
        candidates = catalog.PRESETS[preset].candidates
        if policy.diarization:
            pool = (*candidates, *policy.catalog_view.rows)
            candidates = tuple({(row.backend, row.model): row for row in pool
                                if row.capabilities.diarization and not row.explicit_only}.values())
        elif policy.timing != "any":
            candidates = (*candidates, catalog.SPECIAL_CANDIDATES["timestamps"])
        if sort == "speed":
            candidates = tuple(sorted(candidates, key=lambda row: row.speed_factor or 0, reverse=True))
        local = tuple(observed.id for observed in observations if observed.backend == "local"
                      and backend in ("auto", "local")
                      and next((row.auto_select for row in catalog.LOCAL_CANDIDATES if row.engine == observed.engine
                                and row.model == observed.model), local_adapter(observed.engine).arbitrary_models))
        ranked = {f"{row.backend}:{row.model}": row for row in policy.catalog_view.rows}
        identifiers = [f"{row.backend}:{row.model}" for row in candidates]
        if layer_pool:
            identifiers += sorted(ranked, key=lambda key: (-(ranked[key].speed_factor or 0)
                                  if sort == "speed" else 0, key))
        cloud = tuple(key for key in dict.fromkeys(identifiers) if key in by_id
                      and backend in ("auto", by_id[key].backend)
                      and not ranked[key].explicit_only)
        setup_order = request["routing.setup_order"] if backend in ("auto", "openrouter") else None
        cloud_order = policy.cloud_route_order or catalog.presets.SETUP_ROUTES.get(setup_order, ())
        if cloud_order and layer_pool and setup_order == "evidence":
            cloud_order = (*cloud_order, *(key for key in cloud if key not in cloud_order))
        if cloud_order:
            cloud = tuple(key for key in cloud_order if key in by_id and not ranked[key].explicit_only
                          and backend in ("auto", by_id[key].backend))
        prefer = preferred_features(policy.features)
        if prefer:
            # Routes honoring more preferred features lead their kind; kinds keep their order.
            def honored(identifier):
                row = _candidate(by_id[identifier], policy.catalog_view)
                return -sum(supports_request(row, name, spec, policy) for name, spec in prefer.items())
            local = tuple(sorted(local, key=honored))
            if not policy.cloud_route_order:
                cloud = tuple(sorted(cloud, key=honored))
        preferred, alternative = (local, cloud) if policy.prefer == "local" else (cloud, local)
        selected = preferred + (alternative if policy.fallback else ())
        disabled = set(alternative) if not policy.fallback else set()
    ordered = []
    counts = {"local": 0, "cloud": 0}
    for identifier in selected:
        observed = by_id[identifier]
        if not observed.eligible:
            if policy.cloud_route_order and not explicit and _cost_only_refusal(observed):
                break
            continue
        kind = "local" if observed.backend == "local" else "cloud"
        if explicit or kind == policy.prefer and not counts[kind]:
            activation = "initial"
        elif counts[kind]:
            activation = "local-unavailable" if kind == "local" else "cloud-route-unavailable"
        else:
            activation = "local-unavailable" if policy.prefer == "local" else "cloud-route-unavailable"
        rationale = (f"Eligible {kind} candidate; prefer={policy.prefer}, fallback={policy.fallback}; "
                     f"sort={sort}, use_case={use_case}")
        if use_case:
            rationale = f"Designated {use_case} model; prefer={policy.prefer}, fallback={policy.fallback}"
        if observed.warnings:
            rationale += "; " + "; ".join(observed.warnings)
        counts[kind] += 1
        ordered.append(PlannedRoute(observed, activation, rationale,
                                   route_region_policy(request, observed.engine, paths=policy.paths),
                                   _feature_decisions(observed, policy)))
    included = {entry.route.id for entry in ordered}
    skipped = []
    for observed in observations:
        if observed.id in included:
            continue
        if observed.id in selected:
            reason = "ineligible"
        elif not explicit and observed.id in disabled:
            reason = "fallback-disabled"
        else:
            reason = "not-requested" if explicit else "outside-preset"
        skipped.append(SkippedRoute(observed, reason, observed.reasons))
    plan = RoutePlan(duration_seconds, route, preset, policy.scope(), snapshot_digest, scope, tuple(ordered), tuple(skipped))
    problems = () if ordered else (
        Problem.make(ErrorCode.ROUTE_EXHAUSTED, "No requested route is eligible",
                     arguments={"selection": {"route": route, "preset": preset, "backend": backend, "use_case": use_case}},
                     remaining_capabilities=("model list", "local runtime status", "local model verify")),
    )
    if explicit and not ordered and by_id[route].backend == "local":
        local = by_id[route]
        if "language-required" in local.reasons:
            problems = (route_refusal(local),)
        elif {"engine-not-installed", "model-not-verified"}.intersection(local.reasons):
            problems = (replace(problems[0], message=_asset_help(local)),)
    if explicit and not ordered and (dynamic or by_id[route].price_evidence["freshness"] == "stale"
                                     or "tariff" in by_id[route].price_evidence):
        problems = (route_refusal(by_id[route]),)
    if not ordered and not policy.fallback and not explicit:
        refusal = first_refusal(plan)
        problems = (with_routing_recovery(refusal[1] if refusal else problems[0], policy.prefer),)
    return ProviderEnvelope(
        "plan resolve", status=Status(Processing.SUCCEEDED if ordered else Processing.UNAVAILABLE,
                                      ResultKind.NONEMPTY if ordered else ResultKind.NONE,
                                      ReferenceIntegrity.UNKNOWN, ContextCurrency.CURRENT),
        counts={"selected": len(ordered), "skipped": len(skipped)}, problems=problems, data=plan.to_dict(),
    )


def _cost_only_refusal(route):
    return bool(route.reasons) and set(route.reasons) <= {"cost-ceiling-exceeded", "cost-unverifiable"}


def _candidate(route, view):
    if route.backend == "local":
        return next((row for row in catalog.LOCAL_CANDIDATES if row.engine == route.engine and row.model == route.model),
                    None)
    return view.candidate(route.backend, route.model)


def _feature_decisions(route, policy):
    """Each requested feature's mode and whether the route applies it; None without requested features."""
    if not policy.features:
        return None
    row = _candidate(route, policy.catalog_view)
    return {name: {"mode": spec.get("mode", "require"),
                   "decision": "apply" if supports_request(row, name, spec, policy) else "unsupported"}
            for name, spec in policy.features.items()}


def _asset_help(route):
    from .catalog.install import RELEASES
    if route.model in RELEASES and RELEASES[route.model][0] == route.engine:
        return f"Requested local assets are unavailable. Run depose model install {route.model} --profile {route.profile}"
    return "Requested local assets are unavailable"


def route_refusal(route):
    if "language-required" in route.reasons:
        message = ("Unsupported language. Omit --language for automatic selection or choose a supported code."
                   if route.engine and route.backend == "local" and local_adapter(route.engine).automatic_hint
                   else "The local stage requires an explicit supported language")
        return Problem.make(ErrorCode.LANGUAGE_REQUIRED, message,
                            arguments={"route": route.id, "languages": list(route.languages or ())})
    for code in ("cost-ceiling-exceeded", "cost-unverifiable", *LOCAL_UNAVAILABILITY):
        if code in route.reasons:
            return Problem.make(ErrorCode(code),
                "Cloud estimate exceeds --max-cost; raise --max-cost or use local" if code == "cost-ceiling-exceeded" else
                unverifiable_price(route.id, route.price_evidence) if code == "cost-unverifiable" else
                _asset_help(route),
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
    changes = {"routing.model": None, "routing.profile": None, "routing.compute_type": None, "routing.backend": "auto"}
    recovery = tuple(Recovery("submit", {**arguments, "request_changes": {**changes, **override},
                                        "bundle_dir": "fresh", "operation_key": "mint"}) for override in (
        {"routing.fallback": True},
        {"routing.prefer": "cloud" if preferred == "local" else "local", "routing.fallback": False}))
    return replace(problem, recovery=(*problem.recovery, *recovery))
