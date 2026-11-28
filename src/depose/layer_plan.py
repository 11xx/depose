"""Select independent readings and assign requested layers to executable passes."""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from fractions import Fraction
from itertools import product

from .adapters import fixture
from .adapters.cloud import cloud_adapter
from .adapters.local import local_adapter
from .catalog.features import AVAILABLE
from .content_observations import preferences
from .domain import ErrorCode, Problem, cost_upper_bound
from .feature_requests import supports, supports_request
from .local.assets import LocalError, LocalPaths
from .local.executable import verify_executable
from .provider import fixed_uploads, upload_reservation
from .resolution import RoutePlan, _candidate, resolve_pass
from .segment import MIN_REGION_SECONDS

TIME_BOUND = frozenset({"speakers", "language", "regions", "events"})
READING_BOUND = frozenset({"segments", "words", "confidence"})


def enabled(request):
    return bool(request["layers"]) or request["readings"] is not None or bool(request["source.observations"])


@dataclass(frozen=True)
class Candidate:
    plan: RoutePlan
    policy: object
    supplies: frozenset[str]
    rank: tuple
    cost: Fraction
    content_preferences: tuple = ()

    @property
    def selected(self):
        return self.plan.routes[0]

    @property
    def route(self):
        return self.selected.route.id

    @property
    def producer(self):
        route = self.selected.route
        return ((route.engine, route.model_digest or route.model) if route.backend == "local"
                else (route.backend, route.model))


@dataclass(frozen=True)
class LayerPlan:
    passes: tuple[Candidate, ...]
    layers: dict
    problems: tuple[Problem, ...]
    estimated_usd: float | None
    content: dict | None = None

    def document(self):
        regions = {c.selected.region_policy["provider"] for c in self.passes
                   if c.selected.region_policy["mode"] != "off"}
        speakers = self.layers.get("speakers", {})
        return {"schema": "ai-transcribe-layer-plan/1", "layers": self.layers,
                "passes": [{"route": c.route, "estimated_usd": cost_upper_bound(c.cost),
                            "timing": c.policy.timing,
                            "speaker_mode": (speakers["mode"] if speakers.get("reading") == c.route
                                             else c.policy.request["features.speakers"]),
                            "features": c.selected.features or {},
                            "region_policy": c.selected.region_policy,
                            "content_preferences": list(c.content_preferences),
                            "role": "primary" if index == 0 else "independent-reading"}
                           for index, c in enumerate(self.passes)],
                "auxiliary_passes": [{"kind": "classify-regions", "route": f"local:{provider}", "estimated_usd": 0}
                                     for provider in sorted(regions)],
                "joins": [{"layer": name, "supplier": choice["supplier"], "target": c.route,
                           "binding": "half-open-samples-on-shared-reference"}
                          for name, choice in self.layers.items() if name in TIME_BOUND and choice["supplier"]
                          for c in self.passes if c.route != choice["reading"]],
                "estimated_usd": self.estimated_usd, "content": self.content,
                "problems": [p.to_dict() for p in self.problems]}


def _supplies(route, row, policy, wanted, region_policy, region_available):
    supported = {"text"}
    if route.backend == fixture.BACKEND:
        supported.update(route.price_evidence["fixture_layers"])
    elif row is not None and route.backend == "local":
        if row.features["timing"].status in AVAILABLE:
            if row.segment_timing == "native":
                supported.add("segments")
            if row.word_timing == "native":
                supported.update(("segments", "words"))
                if supports(row, "word_confidence", {}):
                    supported.add("confidence")
        if (local_adapter(route.engine).native_language and not policy.languages
                and row.features["language"].status in AVAILABLE):
            supported.add("language")
    elif row is not None:
        spec = (policy.features or {}).get("speakers")
        speakers = policy.diarization or spec is not None and supports_request(row, "speakers", spec, policy)
        supported.update(cloud_adapter(route.backend).plannable_layers(
            row, timing=policy.timing, speakers=speakers, mai_diarization=policy.mai_diarization, policy=policy))
    if ("regions" in wanted and region_policy["mode"] != "off"
            and region_available(region_policy["provider"])):
        supported.add("regions")
    return supported


def _cost(route, duration, request, region_policy):
    if route.backend in ("local", fixture.BACKEND):
        return Fraction(0)
    rate = route.cost.usd_per_minute
    minimum = route.price_evidence.get("tariff", {}).get("minimum_billable_seconds", 0)
    uploads = fixed_uploads(duration, request["audio.chunk_seconds"]) or ((duration, 1),)
    cost = upload_reservation(uploads, rate, minimum)
    if region_policy["mode"] == "gate":
        # Before detection, every possible selected region may incur its own
        # padding and billing minimum. Count source time once across the regions.
        count = math.ceil(duration / MIN_REGION_SECONDS)
        overhead = max(2 * max(1, region_policy["padding_seconds"]), minimum)
        cost = max(cost, upload_reservation(((duration, 1), (overhead, count)), rate))
    return max(cost, Fraction(str(route.cost.estimated_usd)))


def _build(policy, duration, *, primary, pin_route, content):
    request = policy.request
    specs = dict(request["layers"])
    specs.setdefault("text", ("require", None))
    wanted = set(specs)
    if specs["text"][1]:
        pinned = pin_route(specs["text"][1])
        if primary and pinned != primary:
            return _refused("text", "conflicting reading and text pins")
        primary = pinned
    pins = {name: (pin if name == "regions" else pin_route(pin))
            for name, (_, pin) in specs.items() if pin and name != "text"}
    readings = request["readings"]
    named = tuple(pin_route(route) for route in (readings if isinstance(readings, tuple) else ()))
    named_routes = set(named)
    if len(named) != len(named_routes) or primary in named_routes:
        return _refused("readings", "each named extra reading must have a distinct producer")
    # Legacy extra routes are additive and duplicates are idempotent.
    legacy = tuple(dict.fromkeys(pin_route(route) for route in request["routing.also"]))
    fixed = named_routes.copy()
    if primary:
        fixed.add(primary)
    layer_pins = {pin for name, pin in pins.items() if name != "regions"}
    exact = tuple(sorted(fixed | layer_pins | set(legacy)))
    minimum = 1 + (readings if type(readings) is int else len(named))

    def supplier(name, candidate):
        return (candidate.selected.region_policy["provider"] if name == "regions" else candidate.route)

    region_verification = {}

    def region_available(provider):
        if provider not in region_verification:
            try:
                verify_executable(provider, paths=policy.paths or LocalPaths())
            except LocalError:
                region_verification[provider] = False
            else:
                region_verification[provider] = True
        return region_verification[provider]

    candidate_groups = {}
    ordinary = set()
    missing_routes, route_problems = {}, {}
    speakers = request["features.speakers"]
    timings = [request["features.timestamps"]]
    if timings == ["chunk"]:
        if wanted & {"segments", "speakers"}:
            timings.append("segment")
        if wanted & {"words", "confidence"}:
            timings.append("word")
    elif timings == ["segment"] and wanted & {"words", "confidence"}:
        timings.append("word")
    for timing, speaker_mode in product(timings, dict.fromkeys((speakers, "prefer")
            if "speakers" in wanted and speakers == "off" else (speakers,))):
        if timing == "word" and speaker_mode != "off" and speakers == "off":
            continue
        variant = policy.with_values({"features.timestamps": timing, "features.speakers": speaker_mode})
        auto = variant.with_values({"routing.for": None, "routing.model": None,
                                    "routing.profile": None, "routing.compute_type": None})
        resolved, _ = resolve_pass(auto, duration, route=None, layer_pool=True)
        if resolved.data is None:
            return LayerPlan((), {}, resolved.problems, None)
        pool = RoutePlan.from_dict(resolved.data)
        ordered = {selected.route.id: (index, selected) for index, selected in enumerate(pool.routes)}
        skipped = {entry.route.id: entry for entry in pool.skipped}
        for route_id in dict.fromkeys((*ordered, *exact)):
            pass_policy = auto
            route_plan = pool
            preferred = route_id in ordered
            if preferred:
                index, selected = ordered[route_id]
            elif route_id in skipped and (
                    set(skipped[route_id].eligibility_reasons) - {"language-hint-required"}):
                missing_routes[route_id] = skipped[route_id].eligibility_reasons
                continue
            else:
                resolved, pass_policy = resolve_pass(auto, duration, route=route_id)
                if resolved.data is None:
                    route_problems.setdefault(route_id, resolved.problems)
                    continue
                route_plan = RoutePlan.from_dict(resolved.data)
                if not route_plan.routes:
                    route_problems.setdefault(route_id, resolved.problems)
                    continue
                selected = route_plan.routes[0]
                index = len(ordered)
            route = selected.route
            if request["routing.backend"] not in ("auto", route.backend) and route_id not in legacy:
                continue
            if route_id == primary and primary and request["routing.model"]:
                pass_policy = replace(variant, catalog_view=pass_policy.catalog_view)
            row = _candidate(route, pass_policy.catalog_view)
            regions = selected.region_policy
            supplied = _supplies(route, row, pass_policy, wanted, regions, region_available)
            # A layer pin constrains only that layer; every pass still has its own text reading.
            matching_content = preferences(row, content, policy.as_of)
            selected_policy = {**route_plan.policy, "prefer": "local" if route.backend in ("local", fixture.BACKEND) else "cloud",
                               "fallback": False}
            candidate = Candidate(replace(route_plan, route=route.id, policy=selected_policy,
                                          routes=(replace(selected, activation="initial"),)),
                                  pass_policy,
                                  frozenset(supplied & wanted),
                                  ((route.backend == "local") != (policy.prefer == "local"), not matching_content, index, route.id,
                                   timings.index(timing), speaker_mode != speakers),
                                  _cost(route, duration, request, regions), matching_content)
            candidate = replace(candidate, supplies=frozenset(name for name in candidate.supplies
                                if name not in pins or supplier(name, candidate) == pins[name]))
            if (preferred or route_id in fixed or route_id in layer_pins) and request["routing.backend"] in (
                    "auto", route.backend):
                ordinary.add((route_id, candidate.rank))
            variants = candidate_groups.setdefault(candidate.producer, {})
            key = (route.id, candidate.supplies)
            if key not in variants or candidate.rank < variants[key].rank:
                variants[key] = candidate

    # A producer is selected at most once, even when it has several profiles or option sets.
    groups = list(candidate_groups.values())
    viable_routes = {c.route for variants in groups for c in variants.values()}
    for route in sorted((fixed | set(legacy)) - viable_routes):
        reasons = missing_routes.get(route, ())
        code = ErrorCode.COST_CEILING_EXCEEDED if "cost-ceiling-exceeded" in reasons else (
            ErrorCode.COST_UNVERIFIABLE if "cost-unverifiable" in reasons else ErrorCode.ROUTE_EXHAUSTED)
        problems = route_problems.get(route) or (Problem.make(code, f"Requested reading {route} is unavailable",
                                                              field="readings", arguments={"reasons": list(reasons)}),)
        if route == primary and specs["text"][1]:
            problems = (*problems, _missing("text", "pinned reading is unavailable"))
        return LayerPlan((), {}, problems, None)
    available = supplied_layers(c for variants in groups for c in variants.values())
    required = {"text"} | {name for name, (mode, _) in specs.items() if mode == "require"}
    if required - available:
        return LayerPlan((), {}, tuple(_missing(name, "no eligible qualified supplier")
                                       for name in sorted(required - available)), None)
    preferred = {name for name, (mode, _) in specs.items() if mode == "prefer"} - required
    optional = wanted - required - preferred
    if legacy and primary is None:
        # Resolve the primary with the same layer choices as a request without --also.
        base_groups = [{key: c for key, c in variants.items() if (c.route, c.rank) in ordinary}
                       for variants in groups]
        base_groups = [variants for variants in base_groups if variants]
        if fixed <= {c.route for variants in base_groups for c in variants.values()}:
            base, _ = select(base_groups, fixed, minimum, required, preferred, optional,
                             policy.max_cost_usd, primary=None, named=named_routes)
            if base:
                primary = next(c.route for c in base if c.route not in named_routes)
    fixed.update(legacy)
    if primary:
        fixed.add(primary)
    if minimum > len(groups) or any(len(fixed & {c.route for c in variants.values()}) > 1 for variants in groups):
        return _refused("readings", "insufficient distinct eligible producers")

    chosen, affordable = select(groups, fixed, minimum, required, preferred, optional, policy.max_cost_usd,
                                primary=primary, named=named_routes)
    if chosen is None:
        fields = sorted(required - {"text"}) or ["readings"]
        return LayerPlan((), {}, tuple(_missing(name, "no compatible set of passes") for name in fields), None)
    first = next(c for c in chosen if c.route == primary) if primary else next(
        c for c in chosen if c.route not in named_routes)
    chosen = (first, *(c for c in chosen if c != first))
    layers = {}
    for name, (mode, pin) in sorted(specs.items()):
        supplying = (first if name == "text" else
                     next((c for c in chosen if name in c.supplies), None))
        layers[name] = {"mode": mode, "pin": pin, "decision": "planned" if supplying else "omitted",
                        "supplier": supplier(name, supplying) if supplying else None,
                        "reading": supplying.route if supplying else None,
                        "binding": ("reference-clock" if name in TIME_BOUND else "own-reading"),
                        "reason": None if supplying else ("no eligible qualified supplier" if name not in available
                                                         else "outside selected passes or ceiling")}
    cost = cost_upper_bound(sum(c.cost for c in chosen))
    problems = () if affordable else (Problem.make(
        ErrorCode.COST_CEILING_EXCEEDED, "Combined cloud passes exceed --max-cost",
        arguments={"estimated_usd": cost, "max_cost_usd": policy.max_cost_usd}),)
    return LayerPlan(chosen, layers, problems, cost)


def build(policy, duration, *, primary, pin_route, content):
    return replace(_build(policy, duration, primary=primary, pin_route=pin_route, content=content), content=content)


def supplied_layers(candidates):
    return frozenset().union(*(c.supplies for c in candidates))


def _missing(name, why):
    return Problem.make(ErrorCode.INVALID_REQUEST, f"Required layer {name}: {why}", field=f"layers.{name}")


def _refused(field, why):
    return LayerPlan((), {}, (Problem.make(ErrorCode.INVALID_REQUEST, f"{field}: {why}", field=field),), None)


def select(groups, fixed, minimum, required, preferred, optional, ceiling, *, primary, named):
    """Keep the cost/rank frontier for each coverage and reading count."""
    states = {(frozenset(), 0, False): [(Fraction(0), ())]}
    limit = max(minimum, len(fixed)) + len(required | preferred | optional)
    for variants in groups:
        candidates = tuple(variants.values())
        forced = fixed & {c.route for c in candidates}
        updated = {} if forced else {key: list(values) for key, values in states.items()}
        for (coverage, count, primary_ok), values in states.items():
            if count >= limit:
                continue
            for candidate in candidates:
                if forced and candidate.route not in forced:
                    continue
                key = (coverage | candidate.supplies, count + 1,
                       primary_ok or candidate.route == primary or primary is None and candidate.route not in named)
                frontier = updated.setdefault(key, [])
                for cost, passes in values:
                    option = tuple(sorted((*passes, candidate), key=lambda c: c.rank))
                    rank = tuple(c.rank for c in option)
                    total = cost + candidate.cost
                    if any(old_cost <= total and tuple(c.rank for c in old) <= rank for old_cost, old in frontier):
                        continue
                    frontier[:] = [(old_cost, old) for old_cost, old in frontier
                                   if not (total <= old_cost and rank <= tuple(c.rank for c in old))]
                    frontier.append((total, option))
        states = updated
    feasible = [(cost, passes, coverage) for (coverage, count, primary_ok), values in states.items()
                if count >= minimum and primary_ok and required <= coverage for cost, passes in values]
    if not feasible:
        return None, False
    affordable = feasible if ceiling is None else [item for item in feasible if item[0] <= Fraction(str(ceiling))]
    if not affordable:
        return min(feasible, key=lambda item: (item[0], len(item[1]), tuple(c.rank for c in item[1])))[1], False
    return min(affordable, key=lambda item: (len(item[1]), -len(item[2] & preferred),
                                             tuple(c.rank for c in item[1]), -len(item[2] & optional)))[1], True
