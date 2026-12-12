"""Read-only route observations and eligibility without provider dispatch."""
from __future__ import annotations

import base64
import json
import math
from dataclasses import asdict, dataclass, replace
from datetime import date
from fractions import Fraction
from functools import cached_property
from typing import Literal, Mapping

from . import catalog
from . import keys
from .domain import (
    ContextCurrency, CostEstimate, ErrorCode, Problem, Processing, ProviderEnvelope,
    ProviderFailure, Recovery, ReferenceIntegrity, ResultKind, Sha256, Status, Wire, absent_when_none,
    cost_upper_bound, json_bytes,
)
from .adapters.cloud import CLOUD, input_error
from .adapters.local import ALIGNMENT_ENGINE, DEFAULT_ENGINE, LOCAL, local_adapter
from .adapters.openrouter_timing import matching_shape, wire_contract
from .cloud_retry import OPTIONS as RETRY_OPTIONS
from .cloud_turns import OPTIONS as TEXT_OPTIONS
from .feature_requests import requested as requested_features, required as required_features, supports_request
from .request import Request
from .local.assets import LocalError, LocalPaths
from .local.families import profiles as engine_profiles
from .local.models import model_status, resolve_model, verify_model
from .local.runtime import load_lock, runtime_status, verify_runtime
from .native_timing import timed
from .prepare import SAMPLE_RATE
from .segment import DEFAULT_PADDING_SECONDS, MIN_REGION_SECONDS, fixed_region_count


@dataclass(frozen=True)
class Audio:
    """What a plan knows of the audio it is priced for."""
    duration_seconds: float

    def __post_init__(self):
        if type(self.duration_seconds) not in (int, float) or not math.isfinite(self.duration_seconds) or self.duration_seconds < 0:
            raise ValueError("duration must be finite and nonnegative")


@dataclass(frozen=True)
class ProviderPolicy:
    """The request as planning and dispatch read it, with what was observed around it.

    `as_of`, `paths` and `credentials` are observations of the day and the machine. Every other
    attribute is read from the request, here and nowhere else.
    """
    request: Request
    as_of: str | None = None
    paths: LocalPaths | None = None
    credentials: Mapping[str, bool] | None = None
    catalog_view: catalog.CatalogView | None = None
    cloud_route_order: tuple[str, ...] = ()

    def __post_init__(self):
        if not isinstance(self.request, Request):
            raise ValueError("a policy is derived from a resolved request")
        if self.as_of is not None:
            date.fromisoformat(self.as_of)
        if self.credentials is not None and any(type(value) is not bool for value in self.credentials.values()):
            raise ValueError("credential observations must be booleans")

    price_max_age_days = property(lambda self: self.request["cloud.price_max_age_days"])
    max_cost_usd = property(lambda self: self.request["cloud.max_cost_usd"])
    offline = property(lambda self: self.request["routing.offline"])
    allow_cloud = property(lambda self: self.request["routing.cloud"])
    require_zdr = property(lambda self: self.request["routing.zdr"])
    prefer = property(lambda self: self.request["routing.prefer"])
    fallback = property(lambda self: self.request["routing.fallback"])
    gpu_memory_margin_mb = property(lambda self: self.request["local.gpu_memory_margin_mb"])
    languages = property(lambda self: self.request["hints.languages"])
    mai_diarization = property(lambda self: self.request["cloud.mai_diarization"])

    @property
    def timing(self) -> str:
        """The timing detail a route must supply: `any` when chunk timing is enough."""
        detail = self.request["features.timestamps"]
        return "any" if detail == "chunk" else detail

    @cached_property
    def cloud_retry(self) -> dict:
        return {name: self.request[f"cloud.{name}"] for name in RETRY_OPTIONS}

    @cached_property
    def cloud_text(self) -> dict:
        return {name: self.request[f"cloud.{name}"] for name in TEXT_OPTIONS}

    @cached_property
    def _requested(self):
        return requested_features(self.request)

    @property
    def features(self) -> dict | None:
        """The requested features in canonical form; required speakers are `diarization`."""
        return self._requested[0]

    @property
    def diarization(self) -> bool:
        return self._requested[1]

    def with_values(self, changes) -> ProviderPolicy:
        return replace(self, request=self.request.with_values(changes))

    def scope(self) -> dict:
        return {"price_max_age_days": self.price_max_age_days, "max_cost_usd": self.max_cost_usd,
                "offline": self.offline, "allow_cloud": self.allow_cloud, "require_zdr": self.require_zdr,
                "as_of": self.as_of or date.today().isoformat(),
                "prefer": self.prefer, "fallback": self.fallback, "gpu_memory_margin_mb": self.gpu_memory_margin_mb,
                "cloud_retry": self.cloud_retry}


@dataclass(frozen=True)
class ProviderBounds(Wire):
    limit: int = 20
    cursor: str | None = None

    def __post_init__(self):
        if type(self.limit) is not int or not 1 <= self.limit <= 100:
            raise ValueError("page limit must be in 1..100")


@dataclass(frozen=True)
class EligibilityCheck(Wire):
    dimension: str
    passed: bool
    reason: str | None = None


@dataclass(frozen=True)
class RouteObservation(Wire):
    id: str
    backend: str
    engine: str
    model: str
    profile: str | None
    model_digest: str | None
    model_repo: str | None
    model_revision: str | None
    runtime_digest: str | None
    segment_timing: str
    word_timing: str
    languages: tuple[str, ...] | None
    qualification: Literal["unqualified"]
    price_evidence: dict
    cost: CostEstimate
    checks: tuple[EligibilityCheck, ...]
    warnings: tuple[str, ...] = ()
    shutdown: dict | None = None
    stages: tuple[dict, ...] = ()
    selection_constraints: dict | None = None
    features: dict | None = None
    unsupported_features: tuple[str, ...] | None = absent_when_none()

    @property
    def eligible(self) -> bool:
        return all(check.passed for check in self.checks)

    @property
    def reasons(self) -> tuple[str, ...]:
        return tuple(check.reason for check in self.checks if not check.passed)


def _check(dimension: str, passed: bool, reason: str) -> EligibilityCheck:
    return EligibilityCheck(dimension, passed, None if passed else reason)


def _credentials(policy: ProviderPolicy) -> dict[str, str | None]:
    """Why each backend has no usable key, or None when it has one.

    The caller's observations decide when given. Otherwise the resolver is asked what dispatch would be
    told: `credential-absent`, or `credential-` and the reason its store cannot be asked.
    """
    if policy.credentials is not None:
        return {backend: None if policy.credentials.get(backend, False) else "credential-absent"
                for backend in keys.BACKENDS}
    registry, reasons = keys.read_registry(), {}
    for backend in keys.BACKENDS:
        try:
            keys.check(backend, registry=registry)
            reasons[backend] = None
        except keys.KeyUnavailable as exc:
            reasons[backend] = f"credential-{exc.reason}"
    return reasons


def estimate_usd(duration_seconds: float, usd_per_minute: float) -> float:
    return cost_upper_bound(Fraction(str(duration_seconds)) * Fraction(str(usd_per_minute)) / 60)


def upload_reservation(uploads, rate, minimum=0):
    """Sum the wire-decimal reservations that individual uploads commit."""
    amounts = [(estimate_usd(max(seconds, minimum), rate), count) for seconds, count in uploads]
    return (sum(Fraction(str(amount)) * count for amount, count in amounts)
            if all(math.isfinite(amount) for amount, _ in amounts) else math.inf)


def _price(rate: float | None, description: str, local: bool, query: Audio,
           policy: ProviderPolicy, snapshot: dict, snapshot_digest: Sha256, *,
           observed_on: str | None = None, sources: tuple[str, ...] = (),
           billable_seconds: float | None = None, reservation=None) -> tuple[dict, CostEstimate, EligibilityCheck]:
    observed = observed_on or snapshot["date"]
    try:
        age = (date.fromisoformat(policy.scope()["as_of"]) - date.fromisoformat(observed)).days
        fresh = 0 <= age <= policy.price_max_age_days
    except (ValueError, TypeError):
        fresh = False
    known = rate is not None and math.isfinite(rate) and rate >= 0
    verifiable = known and (local or fresh)
    estimate = None
    if verifiable:
        if reservation is not None:
            estimate = cost_upper_bound(reservation) if isinstance(reservation, Fraction) else math.inf
        else:
            estimate = estimate_usd(query.duration_seconds if billable_seconds is None else billable_seconds, rate)
    if estimate is not None and not math.isfinite(estimate):
        estimate, verifiable = None, False
    cost = CostEstimate(query.duration_seconds, rate if verifiable else None, estimate, policy.max_cost_usd)
    evidence = {"observed_on": observed, "catalog_sha256": str(snapshot_digest), "description": description,
                "sources": list(sources),
                "usd_per_minute": rate, "freshness": "invariant" if local else
                ("unknown" if not known else "fresh" if fresh else "stale")}
    within = verifiable and (policy.max_cost_usd is None or estimate <= policy.max_cost_usd)
    reason = "cost-ceiling-exceeded" if verifiable else "cost-unverifiable"
    return evidence, cost, _check("price", within, reason)


def fixed_uploads(duration, width_seconds):
    """Padded upload lengths and their counts on the fixed reference clock."""
    samples = math.ceil(Fraction(str(duration)) * SAMPLE_RATE)
    width = round(Fraction(str(width_seconds)) * SAMPLE_RATE)
    count = fixed_region_count(samples, width, round(MIN_REGION_SECONDS * SAMPLE_RATE))
    if count < 2:
        return ()
    pad = round(DEFAULT_PADDING_SECONDS * SAMPLE_RATE)
    lengths = [(width + pad, 1), (samples - (count - 1) * width + pad, 1)]
    if count > 2:
        lengths.append((width + 2 * pad, count - 2))
    return tuple((length / SAMPLE_RATE, copies) for length, copies in lengths)


def cloud_price(
    row, query: Audio, policy: ProviderPolicy, snapshot: dict, snapshot_digest: Sha256, *,
    upload_seconds=None, uploads=(), term_count=None,
) -> tuple[dict, CostEstimate, EligibilityCheck]:
    """A cloud row's price evidence, estimate and price check at the rate charged on the policy's date.

    A promotion is charged through its last day and the standard rate after it. The evidence of a row
    with a promotion states both rates and whether the promotional one was applied; its sources and
    observation date are those of the rate charged.
    """
    if row is None:
        return _price(None, "Route missing from the current catalog", False, query, policy, snapshot, snapshot_digest)
    charged = row.rate_on(policy.scope()["as_of"])

    def per_minute(usd_per_1000min):
        return cost_upper_bound(Fraction(str(usd_per_1000min)) / 1000) if usd_per_1000min is not None else None

    rate = per_minute(charged.usd_per_1000min)
    duration = query.duration_seconds
    adapter = CLOUD.get(row.backend)
    tariff = getattr(adapter, "tariff", None)
    details, reservation = {}, None
    if tariff is not None and charged.usd_per_1000min is not None:
        exact = Fraction(str(charged.usd_per_1000min)) / 1000
        if term_count is None:
            term_count = len(adapter.effective_keywords(row, policy.request))
        adjusted, duration, details = tariff(row, exact, duration, term_count)
        rate = cost_upper_bound(adjusted) if adjusted is not None else None
        reserve = details or getattr(adapter, "always_reserve_uploads", False)
        if reserve and upload_seconds is None:
            uploads = fixed_uploads(query.duration_seconds, policy.request["audio.chunk_seconds"])
        if uploads and rate is not None and reserve:
            minimum = details.get("minimum_billable_seconds", 0)
            reservation = upload_reservation(uploads, rate, minimum)
            billed = sum(float(max(seconds, minimum)) * count for seconds, count in uploads)
            duration = billed if math.isfinite(billed) else None
    evidence, cost, check = _price(rate, row.price, False, query, policy, snapshot,
                                   snapshot_digest, observed_on=charged.observed_on, sources=charged.sources,
                                   billable_seconds=duration, reservation=reservation)
    if details:
        evidence["tariff"] = {**details, "billable_seconds": duration}
        if uploads:
            evidence["tariff"]["upload_count"] = sum(count for _, count in uploads)
        if upload_seconds is not None:
            evidence["tariff"]["request_billable_seconds"] = max(upload_seconds, details["minimum_billable_seconds"])
    if row.public_quote is not None:
        evidence["public_quote"] = row.public_quote
    if row.promotion is not None:
        evidence["standard_usd_per_minute"] = per_minute(row.usd_per_1000min)
        evidence["promotion"] = {"usd_per_minute": per_minute(row.promotion.usd_per_1000min),
                                 "last_day": row.promotion.last_day, "sources": list(row.promotion.sources),
                                 "applied": charged.promotion is not None}
    return evidence, cost, check


def unverifiable_price(route_id: str, evidence: Mapping) -> str:
    """What a caller is told when a route's price cannot be used for an estimate."""
    if evidence.get("freshness") == "stale":
        recovery = ("run depose model refresh for public duration prices, or re-observe the manual rate"
                    if route_id.startswith("openrouter:") else "re-observe that catalog row")
        return (f"The price of {route_id} was observed on {evidence['observed_on']}, outside the age limit; "
                f"{recovery}, or raise --price-max-age-days")
    if evidence.get("tariff", {}).get("reason") == "uncorroborated-keyterm-tariff":
        return f"{route_id} has no corroborated keyterms tariff; verify the supplier and its audio-second add-on"
    if evidence.get("freshness") == "unknown":
        return f"{route_id} has no per-minute price in the catalog, so its cost cannot be estimated"
    return f"The price of {route_id} cannot be verified"


def _aligner_available(policy):
    from .passes import auxiliary_route
    try:
        auxiliary_route(policy, ALIGNMENT_ENGINE)
        return True
    except LocalError:
        return False


def _cloud_routes(query, policy, view):
    credentials = _credentials(policy)
    request, languages = policy.request, policy.languages
    routes = []
    for row in view.rows:
        capabilities = row.capabilities
        segment, word = timing_bases(row, policy)
        supported = (input_error(row.backend, request, row) is None
                     and (policy.timing != "segment" or segment != "chunk-only")
                     and (policy.timing != "word" or word == "native" or _aligner_available(policy))
                     and (request["hints.prompt"] is None or capabilities.prompt)
                     and (not request["hints.keywords"] or capabilities.keywords)
                     and (not policy.diarization or capabilities.diarization)
                     and (capabilities.language_hints is None or len(languages) <= capabilities.language_hints))
        evidence, cost, price = cloud_price(row, query, policy, view.snapshot, view.digest)
        unsupported = _unsupported_features(row, policy)
        checks = (
            _check("offline", not policy.offline, "offline-mode"),
            _check("installation", True, "engine-not-installed"),
            _check("verification", True, "model-not-verified"),
            _check("credentials", credentials[row.backend] is None, credentials[row.backend]),
            _check("input", supported, "input-unsupported"),
            *((_check("features", not unsupported, "feature-unsupported"),) if unsupported is not None else ()),
            _check("data-policy", policy.allow_cloud and (not policy.require_zdr or row.zdr is True), "data-policy-denied"),
            price,
        )
        shutdown = asdict(row.shutdown) if row.shutdown else None
        warnings = (f"{row.shutdown.service} shutdown announced for {row.shutdown.shutdown_on}",) if row.shutdown else ()
        constraint = None
        if row.auto_requires_language_hint:
            accepted = (bool(languages) and all(hint.strip() for hint in languages)
                        and (capabilities.language_hints is None or len(languages) <= capabilities.language_hints))
            constraint = {"auto_requires_language_hint": True, "hint_accepted": bool(accepted),
                          "observation": dict(row.language_hint_observation)}
            if not accepted:
                warnings += ("language-hint-required: automatic selection needs an explicit accepted language hint; "
                             "unhinted output may translate the speech",)
        routes.append(RouteObservation(f"{row.backend}:{row.model}", row.backend, row.backend, row.model,
                                       None, None, None, None, None, segment, word, None, "unqualified", evidence, cost, checks,
                                       warnings, shutdown, selection_constraints=constraint,
                                       features={k: v.to_dict() for k, v in row.features.items()},
                                       unsupported_features=unsupported or None))
    return routes


def timing_basis(row, detail, policy):
    """The timing basis available with the options the request forwards on this route."""
    segment, word = timing_bases(row, policy)
    return segment if detail == "segment" else word


def timing_bases(row, policy):
    if row.backend != "openrouter":
        return row.timing_basis("segment"), row.timing_basis("word")
    if row.structured_timing is None:
        return "chunk-only", "unavailable"
    adapter = CLOUD[row.backend]
    spec = (policy.features or {}).get("speakers")
    speakers = policy.diarization or spec is not None and supports_request(row, "speakers", spec, policy)
    payload = adapter.structured(row, policy, speakers=speakers, timing=policy.timing,
                                 keywords=adapter.effective_keywords(row, policy.request))
    shape = matching_shape(row, payload.get("provider", {}).get("options", {}), wire_contract(payload))
    granularities = shape.granularities if shape else ()
    return ("native" if "segment" in granularities else "chunk-only",
            "native" if "word" in granularities else "unavailable")


def _unsupported_features(row, policy):
    """Required features the route cannot honor; None when the request requires none."""
    required = required_features(policy.features)
    return tuple(name for name, spec in required.items()
                 if not supports_request(row, name, spec, policy)) if required else None


@dataclass(frozen=True)
class LocalTarget:
    engine: str
    model: str
    profile: str | None

    def profiles(self):
        return (self.profile,) if self.profile else ("cuda", "cpu")


def _selected_assets(paths, target, selectors, target_digest):
    models = {}
    digests = {digest for _, selected in selectors for _, _, digest in selected if digest}
    if target_digest:
        digests.add(target_digest)
    for digest in sorted(digests):
        try:
            models[digest] = {"verified": True, **verify_model(digest, paths=paths, force=False)}
        except LocalError:
            continue
    runtimes = []
    engines = {engine for _, stages in selectors for engine, _, _ in stages}
    if target_digest and target_digest in models:
        engines.add(models[target_digest]["manifest"]["engine"])
    for engine in sorted(engines):
        for profile in target.profiles():
            try:
                runtimes.append({"verified": True, **verify_runtime(profile, paths=paths, engine=engine)})
            except LocalError:
                continue
    return models, runtimes


def _local_routes(query, policy, snapshot, snapshot_digest, *, target=None):
    request, languages = policy.request, policy.languages
    paths = policy.paths or LocalPaths()
    target_digest = None
    if target:
        try:
            target_digest = resolve_model(target.model, paths)
        except LocalError:
            pass
    selectors = []
    assigned = set()
    for candidate in catalog.LOCAL_CANDIDATES:
        if target and candidate.engine != target.engine:
            continue
        if target and target_digest is None and candidate.model != target.model:
            continue
        stages = candidate.stages or (catalog.LocalStageCandidate(candidate.engine, candidate.model, candidate.gpu_memory),)
        selected = []
        for stage in stages:
            try:
                model_digest = resolve_model(stage.model, paths)
            except LocalError:
                model_digest = None
            selected.append((stage.engine, stage.model, model_digest))
        if not target or candidate.model == target.model or selected[0][2] == target_digest:
            selectors.append((candidate, selected))
            assigned.update(digest for _, _, digest in selected if digest)
    if target:
        models, runtimes = _selected_assets(paths, target, selectors, target_digest)
        arbitrary = {target_digest} if target_digest in models else set()
    else:
        runtimes = runtime_status(paths)
        models = {row["manifest_digest"]: row for row in model_status(paths)}
        arbitrary = models.keys()
    for key in sorted(arbitrary - assigned):
        manifest = models[key].get("manifest", {})
        adapter = LOCAL.get(manifest.get("engine", DEFAULT_ENGINE))
        if adapter is not None and adapter.arbitrary_models:
            selectors.append((catalog.LocalCandidate(key, key, languages=None, gpu_memory=catalog.UNKNOWN_MEMORY),
                                  [(DEFAULT_ENGINE, key, key)]))
    routes = []
    profiles = target.profiles() if target else ("cuda", "cpu")
    for candidate, selected in selectors:
        for profile in profiles:
            if profile not in engine_profiles(candidate.engine):
                continue
            stages = []
            for engine, name, model_digest in selected:
                model = models.get(model_digest, {})
                manifest = model.get("manifest", {})
                verified = model.get("verified", False) and manifest.get("engine") == engine
                try:
                    _, lock_digest, _ = load_lock(profile, engine=engine)
                except (OSError, ValueError, KeyError, TypeError) as exc:
                    raise LocalError("engine-not-installed", "packaged stage lock is invalid",
                                     "Restore the packaged runtime locks and requirements.") from exc
                runtime = next((row["record"] for row in runtimes if row["verified"]
                                and row["record"]["lock_digest"] == lock_digest), None)
                stages.append({"engine": engine, "model": name, "model_digest": model_digest,
                               "model_repo": manifest.get("repo"), "model_revision": manifest.get("revision"),
                               "runtime_digest": runtime["identity_digest"] if runtime else None,
                               "runtime_lock_digest": lock_digest, "verified": verified,
                               "storage_kind": model.get("storage_kind", "owned")})
            first = stages[0]
            evidence, cost, price = _price(0.0, "Local execution: no provider charge", True,
                                          query, policy, snapshot, snapshot_digest)
            adapter = local_adapter(candidate.engine)
            supported = (request["hints.prompt"] is None and not request["hints.keywords"] and not policy.diarization
                         and len(languages) <= 1
                         and (policy.timing == "any" or getattr(candidate, policy.timing + "_timing") == "native"
                              or policy.timing == "word" and adapter.composed))
            normalized = tuple(code.lower().split("-", 1)[0] for code in languages)
            explicit = not adapter.native_language
            language_ok = (not explicit or not normalized or adapter.automatic_hint and languages == ("auto",)
                           or all(code in candidate.languages for code in normalized))
            undeclared = any(code not in ("auto", *(candidate.languages or ())) for code in languages)
            unsupported = _unsupported_features(candidate, policy)
            checks = (
                _check("offline", True, "offline-mode"),
                _check("installation", all(stage["runtime_digest"] for stage in stages), "engine-not-installed"),
                _check("verification", all(stage["verified"] for stage in stages), "model-not-verified"),
                _check("credentials", True, "credential-absent"),
                _check("input", supported, "input-unsupported"),
                *((_check("features", not unsupported, "feature-unsupported"),) if unsupported is not None else ()),
                _check("language", language_ok, "language-required") if explicit else
                    EligibilityCheck("language", True, "undeclared-language" if undeclared else None),
                _check("data-policy", True, "data-policy-denied"), price,
            )
            routes.append(RouteObservation(f"local:{candidate.engine}:{profile}:{candidate.model}", "local", candidate.engine,
                                           candidate.model, profile, first["model_digest"], first["model_repo"],
                                           first["model_revision"], first["runtime_digest"], candidate.segment_timing,
                                           candidate.word_timing, candidate.languages, "unqualified", evidence, cost, checks,
                                           stages=tuple(stages) if adapter.composed else (),
                                           features={k: v.to_dict() for k, v in candidate.features.items()},
                                           unsupported_features=unsupported or None))
    return routes


@timed("observation_ms")
def _observe(policy: ProviderPolicy, duration_seconds: float, *, include_local: bool = True, local_target=None):
    """Every route the request could take for audio of this length, with why each is or is not eligible."""
    query = Audio(duration_seconds)
    policy = replace(policy, as_of=policy.scope()["as_of"])
    view = policy.catalog_view or catalog.read_view()
    snapshot, snapshot_digest = view.snapshot, view.digest
    try:
        local = _local_routes(query, policy, snapshot, snapshot_digest, target=local_target) if local_target else (
            _local_routes(query, policy, snapshot, snapshot_digest) if include_local else ())
        routes = (*local,
                  *_cloud_routes(query, policy, view))
    except LocalError as exc:
        raise ProviderFailure(Problem(ErrorCode.ENGINE_NOT_INSTALLED,
            "Packaged runtime locks could not be verified", "runtime.lock",
            (Recovery("manual", {"action": "Restore the packaged runtime locks and requirements."}),))) from exc
    scope = Sha256.of(json_bytes({"duration_seconds": query.duration_seconds, "request_sha256": str(policy.request.digest()),
                                 "as_of": policy.as_of,
                                 "catalog_sha256": str(snapshot_digest),
                                 "routes": [route.to_dict() for route in routes]}))
    return routes, snapshot_digest, scope


def _cursor(scope: Sha256, offset: int) -> str:
    return base64.urlsafe_b64encode(json_bytes({"scope_sha256": str(scope), "offset": offset})).decode("ascii")


def _failure(code: ErrorCode, message: str, **arguments) -> ProviderEnvelope:
    processing = Processing.FAILED if code is ErrorCode.INVALID_REQUEST else Processing.UNAVAILABLE
    return ProviderEnvelope("model list", status=Status(processing, context_currency=ContextCurrency.STALE
                            if code is ErrorCode.SCOPE_ADVANCED else ContextCurrency.UNKNOWN),
                            problems=(Problem(code, message, None, (Recovery("model list", arguments),)),))


def provider_list(policy: ProviderPolicy, duration_seconds: float = 0,
                  *, bounds: ProviderBounds = ProviderBounds()) -> ProviderEnvelope:
    """Observe local assets and credential presence; never construct a provider client."""
    try:
        routes, snapshot_digest, scope = _observe(policy, duration_seconds)
    except ProviderFailure as exc:
        return ProviderEnvelope("model list", status=Status(Processing.UNAVAILABLE), problems=(exc.problem,))
    offset = 0
    if bounds.cursor is not None:
        try:
            if len(bounds.cursor) > 512:
                raise ValueError("cursor too long")
            value = json.loads(base64.b64decode(bounds.cursor, altchars=b"-_", validate=True))
            if not isinstance(value, dict) or set(value) != {"scope_sha256", "offset"}:
                raise ValueError("invalid cursor fields")
            Sha256.parse(value["scope_sha256"])
            offset = value["offset"]
            if type(offset) is not int or offset <= 0:
                raise ValueError("invalid cursor offset")
        except (ValueError, TypeError, UnicodeError):
            return _failure(ErrorCode.INVALID_REQUEST, "Invalid provider cursor", operation="model list")
        if value["scope_sha256"] != str(scope):
            return _failure(ErrorCode.SCOPE_ADVANCED, "Provider scope changed; restart listing", scope_sha256=str(scope))
        if offset > len(routes):
            return _failure(ErrorCode.INVALID_REQUEST, "Invalid provider cursor offset", operation="model list")
    end = min(offset + bounds.limit, len(routes))
    page = routes[offset:end]
    return ProviderEnvelope(
        "model list", status=Status(Processing.SUCCEEDED, ResultKind.NONEMPTY if page else ResultKind.SUCCESSFUL_EMPTY,
                                       ReferenceIntegrity.UNKNOWN, ContextCurrency.CURRENT),
        counts={"total": len(routes), "returned": len(page), "omitted": len(routes) - len(page),
                "eligible": sum(route.eligible for route in routes)},
        data={"policy": policy.scope(), "bounds": {"limit": bounds.limit}, "catalog_sha256": str(snapshot_digest), "scope_sha256": str(scope),
              "offset": offset, "omitted_before": offset, "omitted_after": len(routes) - end,
              "routes": [{**route.to_dict(), "eligible": route.eligible, "reasons": list(route.reasons)} for route in page],
              "next_cursor": _cursor(scope, end) if end < len(routes) else None},
    )


def submit(request, *, operation_key=None, store=None):
    from .surface import submit as operation
    return operation(request, operation_key=operation_key, store=store)


def run(job_id, **options):
    from .surface import run as operation
    return operation(job_id, **options)


def job_status(job_id, *, store=None, setup=None, jobs_dir=None):
    from .surface import job_status as operation
    return operation(job_id, store=store, setup=setup, jobs_dir=jobs_dir)


def job_result(job_id, *, store=None, setup=None, jobs_dir=None):
    from .surface import job_result as operation
    return operation(job_id, store=store, setup=setup, jobs_dir=jobs_dir)


def provide(request, *, wait=True, operation_key=None, store=None, **options):
    from .surface import provide as operation
    return operation(request, wait=wait, operation_key=operation_key, store=store, **options)


def enrich(source, **options):
    from .enrich import enrich as operation
    return operation(source, **options)
