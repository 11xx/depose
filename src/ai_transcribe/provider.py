"""Read-only route observations and eligibility without provider dispatch."""
from __future__ import annotations

import base64
import json
import math
from dataclasses import asdict, dataclass, replace
from datetime import date
from fractions import Fraction
from typing import Literal, Mapping

from . import catalog
from . import keys
from .domain import (
    ContextCurrency, CostEstimate, ErrorCode, Problem, Processing, ProviderEnvelope,
    ProviderFailure, Recovery, ReferenceIntegrity, ResultKind, Sha256, Status, Wire, absent_when_none,
    cost_upper_bound, json_bytes,
)
from .cloud_timing import provider_options
from .feature_requests import canonical as canonical_features, required as required_features, supports
from .settings import effective_policy
from .local.assets import LocalError, LocalPaths
from .local.models import model_status, resolve_model
from .local.runtime import load_lock, runtime_status


@dataclass(frozen=True)
class ProviderQuery(Wire):
    duration_seconds: float
    capability: str = "transcribe"
    input_kind: str = "audio"
    timing: Literal["any", "segment", "word"] = "any"
    languages: tuple[str, ...] = ()
    prompt: bool = False
    keywords: bool = False
    diarization: bool = False
    features: dict | None = absent_when_none()
    # False when the request's text policy withholds MAI diarization; absent while MAI asks for it.
    mai_diarization: bool | None = absent_when_none()

    def __post_init__(self):
        features, diarization = canonical_features(self.features, diarization=self.diarization)
        object.__setattr__(self, "features", features)
        object.__setattr__(self, "diarization", diarization)
        if self.mai_diarization is not None and type(self.mai_diarization) is not bool:
            raise ValueError("mai_diarization: expected boolean")
        if self.mai_diarization:
            object.__setattr__(self, "mai_diarization", None)
        if not math.isfinite(self.duration_seconds) or self.duration_seconds < 0:
            raise ValueError("duration must be finite and nonnegative")
        if self.timing not in ("any", "segment", "word"):
            raise ValueError("unsupported timing detail")


@dataclass(frozen=True)
class ProviderPolicy:
    price_max_age_days: int = 90
    max_cost_usd: float | None = None
    offline: bool = False
    allow_cloud: bool = True
    require_zdr: bool = False
    as_of: str | None = None
    paths: LocalPaths | None = None
    credentials: Mapping[str, bool] | None = None

    prefer: str | None = None
    fallback: bool | None = None
    gpu_memory_margin_mb: int | None = None
    policy_sources: dict | None = None
    cloud_retry: dict | None = None

    def __post_init__(self):
        from .cloud_retry import policy as retry_policy
        object.__setattr__(self, "cloud_retry", retry_policy(self.cloud_retry))
        resolved = effective_policy(sources=self.policy_sources, prefer=self.prefer, fallback=self.fallback,
                                    max_cost_usd=self.max_cost_usd, gpu_memory_margin_mb=self.gpu_memory_margin_mb)
        for key, value in resolved.values.items():
            object.__setattr__(self, key, value)
        object.__setattr__(self, "policy_sources", resolved.evidence())
        if type(self.price_max_age_days) is not int or self.price_max_age_days < 0:
            raise ValueError("price age must be a nonnegative number of days")
        if not math.isfinite(self.max_cost_usd) or self.max_cost_usd < 0:
            raise ValueError("cost ceiling must be finite and nonnegative")
        if self.as_of is not None:
            date.fromisoformat(self.as_of)
        if self.credentials is not None and any(type(value) is not bool for value in self.credentials.values()):
            raise ValueError("credential observations must be booleans")

    def with_overrides(self, **values):
        values = {key: value for key, value in values.items() if value is not None}
        sources = {**self.policy_sources, **{key: {"value": value, "source": "request"}
                                            for key, value in values.items()}}
        return replace(self, **values, policy_sources=sources)

    def scope(self) -> dict:
        return {"price_max_age_days": self.price_max_age_days, "max_cost_usd": self.max_cost_usd,
                "offline": self.offline, "allow_cloud": self.allow_cloud, "require_zdr": self.require_zdr,
                "as_of": self.as_of or date.today().isoformat(),
                "prefer": self.prefer, "fallback": self.fallback, "gpu_memory_margin_mb": self.gpu_memory_margin_mb,
                "routing_policy": self.policy_sources, "cloud_retry": self.cloud_retry}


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


def _price(rate: float | None, description: str, local: bool, query: ProviderQuery,
           policy: ProviderPolicy, snapshot: dict, snapshot_digest: Sha256, *,
           observed_on: str | None = None, sources: tuple[str, ...] = ()) -> tuple[dict, CostEstimate, EligibilityCheck]:
    observed = observed_on or snapshot["date"]
    try:
        age = (date.fromisoformat(policy.scope()["as_of"]) - date.fromisoformat(observed)).days
        fresh = 0 <= age <= policy.price_max_age_days
    except (ValueError, TypeError):
        fresh = False
    known = rate is not None and math.isfinite(rate) and rate >= 0
    verifiable = known and (local or fresh)
    estimate = estimate_usd(query.duration_seconds, rate) if verifiable else None
    if estimate is not None and not math.isfinite(estimate):
        estimate, verifiable = None, False
    cost = CostEstimate(query.duration_seconds, rate if verifiable else None, estimate, policy.max_cost_usd)
    evidence = {"observed_on": observed, "catalog_sha256": str(snapshot_digest), "description": description,
                "sources": list(sources),
                "usd_per_minute": rate, "freshness": "invariant" if local else
                ("unknown" if not known else "fresh" if fresh else "stale")}
    within = verifiable and estimate <= policy.max_cost_usd
    reason = "cost-ceiling-exceeded" if verifiable else "cost-unverifiable"
    return evidence, cost, _check("price", within, reason)


def cloud_price(row, query: ProviderQuery, policy: ProviderPolicy, snapshot: dict,
                snapshot_digest: Sha256) -> tuple[dict, CostEstimate, EligibilityCheck]:
    """A cloud row's price evidence, estimate and price check at the rate charged on the policy's date.

    A promotion is charged through its last day and the standard rate after it. The evidence of a row
    with a promotion states both rates and whether the promotional one was applied; its sources and
    observation date are those of the rate charged.
    """
    charged = row.rate_on(policy.scope()["as_of"])

    def per_minute(usd_per_1000min):
        return cost_upper_bound(Fraction(str(usd_per_1000min)) / 1000) if usd_per_1000min is not None else None

    evidence, cost, check = _price(per_minute(charged.usd_per_1000min), row.price, False, query, policy, snapshot,
                                   snapshot_digest, observed_on=charged.observed_on, sources=charged.sources)
    if row.promotion is not None:
        evidence["standard_usd_per_minute"] = per_minute(row.usd_per_1000min)
        evidence["promotion"] = {"usd_per_minute": per_minute(row.promotion.usd_per_1000min),
                                 "last_day": row.promotion.last_day, "sources": list(row.promotion.sources),
                                 "applied": charged.promotion is not None}
    return evidence, cost, check


def unverifiable_price(route_id: str, evidence: Mapping) -> str:
    """What a caller is told when a route's price cannot be used for an estimate."""
    if evidence.get("freshness") == "stale":
        return (f"The price of {route_id} was observed on {evidence['observed_on']}, outside the age limit; "
                "re-observe that catalog row or raise --price-max-age-days")
    if evidence.get("freshness") == "unknown":
        return f"{route_id} has no per-minute price in the catalog, so its cost cannot be estimated"
    return f"The price of {route_id} cannot be verified"


def _aligner_available(policy):
    from .passes import auxiliary_route
    try:
        auxiliary_route(policy, "qwen3-align")
        return True
    except LocalError:
        return False


def _cloud_routes(query, policy, snapshot, snapshot_digest):
    credentials = _credentials(policy)
    routes = []
    for row in catalog.cloud_candidates():
        capabilities = row.capabilities
        segment = "native" if native_timing(row, "segment", query) else "chunk-only"
        word = "native" if native_timing(row, "word", query) else "unavailable"
        supported = (query.capability == "transcribe" and query.input_kind == "audio"
                     and (query.timing != "segment" or segment == "native")
                     and (query.timing != "word" or word == "native" or _aligner_available(policy))
                     and (not query.prompt or capabilities.prompt)
                     and (not query.keywords or capabilities.keywords)
                     and (not query.diarization or capabilities.diarization)
                     and (capabilities.language_hints is None or len(query.languages) <= capabilities.language_hints))
        evidence, cost, price = cloud_price(row, query, policy, snapshot, snapshot_digest)
        unsupported = _unsupported_features(row, query)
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
            accepted = (bool(query.languages) and all(hint.strip() for hint in query.languages)
                        and (capabilities.language_hints is None or len(query.languages) <= capabilities.language_hints))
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


def native_timing(row, detail, query):
    """Whether a cloud route returns native `detail` timing for the provider options the query forwards on it."""
    spec = (query.features or {}).get("speakers")
    speakers = query.diarization or spec is not None and supports(row, "speakers", spec, timing=query.timing)
    return row.supports_timing(detail, provider_options(row, speakers=speakers,
                                                        mai_diarization=query.mai_diarization is not False))


def _unsupported_features(row, query):
    """Required features the route cannot honor; None when the query requires none."""
    required = required_features(query.features)
    return tuple(name for name, spec in required.items()
                 if not supports(row, name, spec, timing=query.timing)) if required else None


def _local_routes(query, policy, snapshot, snapshot_digest):
    paths = policy.paths or LocalPaths()
    runtimes = runtime_status(paths)
    models = {row["manifest_digest"]: row for row in model_status(paths)}
    selectors = []
    assigned = set()
    for candidate in catalog.LOCAL_CANDIDATES:
        stages = candidate.stages or (catalog.LocalStageCandidate(candidate.engine, candidate.model, candidate.gpu_memory),)
        selected = []
        for stage in stages:
            try:
                model_digest = resolve_model(stage.model, paths)
                assigned.add(model_digest)
            except LocalError:
                model_digest = None
            selected.append((stage.engine, stage.model, model_digest))
        selectors.append((candidate, selected))
    for key in sorted(models.keys() - assigned):
        manifest = models[key].get("manifest", {})
        if manifest.get("engine", "faster-whisper") == "faster-whisper":
            selectors.append((catalog.LocalCandidate(key, key, languages=None, gpu_memory=catalog.UNKNOWN_MEMORY),
                                  [("faster-whisper", key, key)]))
    routes = []
    for candidate, selected in selectors:
        for profile in ("cuda", "cpu"):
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
            supported = (query.capability == "transcribe" and query.input_kind == "audio"
                         and not query.prompt and not query.keywords and not query.diarization
                         and len(query.languages) <= 1
                         and (query.timing == "any" or getattr(candidate, query.timing + "_timing") == "native"
                              or query.timing == "word" and candidate.engine == "cohere-transcribe"))
            normalized = tuple(code.lower().split("-", 1)[0] for code in query.languages)
            explicit = candidate.engine != "faster-whisper"
            language_ok = not explicit or not normalized or all(code in candidate.languages for code in normalized)
            undeclared = any(code not in ("auto", *(candidate.languages or ())) for code in query.languages)
            unsupported = _unsupported_features(candidate, query)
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
                                           stages=tuple(stages) if explicit else (),
                                           features={k: v.to_dict() for k, v in candidate.features.items()},
                                           unsupported_features=unsupported or None))
    return routes


def _observe(query: ProviderQuery, policy: ProviderPolicy, *, include_local: bool = True):
    policy = replace(policy, as_of=policy.scope()["as_of"])
    snapshot = catalog.catalog_snapshot()
    snapshot_digest = Sha256.of(json_bytes(snapshot))
    try:
        local = _local_routes(query, policy, snapshot, snapshot_digest) if include_local else ()
        routes = (*local,
                  *_cloud_routes(query, policy, snapshot, snapshot_digest))
    except LocalError as exc:
        raise ProviderFailure(Problem(ErrorCode.ENGINE_NOT_INSTALLED,
            "Packaged runtime locks could not be verified", "runtime.lock",
            (Recovery("manual", {"action": "Restore the packaged runtime locks and requirements."}),))) from exc
    scope = Sha256.of(json_bytes({"query": query.to_dict(), "policy": policy.scope(),
                                 "catalog_sha256": str(snapshot_digest),
                                 "routes": [route.to_dict() for route in routes]}))
    return routes, snapshot_digest, scope


def _cursor(scope: Sha256, offset: int) -> str:
    return base64.urlsafe_b64encode(json_bytes({"scope_sha256": str(scope), "offset": offset})).decode("ascii")


def _failure(code: ErrorCode, message: str, **arguments) -> ProviderEnvelope:
    return ProviderEnvelope("provider list", status=Status(Processing.UNAVAILABLE, context_currency=ContextCurrency.STALE
                            if code is ErrorCode.SCOPE_ADVANCED else ContextCurrency.UNKNOWN),
                            problems=(Problem(code, message, None, (Recovery("provider list", arguments),)),))


def provider_list(query: ProviderQuery = ProviderQuery(0), policy: ProviderPolicy | None = None,
                  *, bounds: ProviderBounds = ProviderBounds()) -> ProviderEnvelope:
    """Observe local assets and credential presence; never construct a provider client."""
    policy = policy or ProviderPolicy()
    try:
        routes, snapshot_digest, scope = _observe(query, policy)
    except ProviderFailure as exc:
        return ProviderEnvelope("provider list", status=Status(Processing.UNAVAILABLE), problems=(exc.problem,))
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
            return _failure(ErrorCode.INVALID_REQUEST, "Invalid provider cursor", operation="provider list")
        if value["scope_sha256"] != str(scope):
            return _failure(ErrorCode.SCOPE_ADVANCED, "Provider scope changed; restart listing", scope_sha256=str(scope))
        if offset > len(routes):
            return _failure(ErrorCode.INVALID_REQUEST, "Invalid provider cursor offset", operation="provider list")
    end = min(offset + bounds.limit, len(routes))
    page = routes[offset:end]
    return ProviderEnvelope(
        "provider list", status=Status(Processing.SUCCEEDED, ResultKind.NONEMPTY if page else ResultKind.SUCCESSFUL_EMPTY,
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


def job_status(job_id, *, store=None):
    from .surface import job_status as operation
    return operation(job_id, store=store)


def job_result(job_id, *, store=None):
    from .surface import job_result as operation
    return operation(job_id, store=store)


def provide(request, *, wait=True, operation_key=None, store=None, **options):
    from .surface import provide as operation
    return operation(request, wait=wait, operation_key=operation_key, store=store, **options)


def enrich(source, **options):
    from .enrich import enrich as operation
    return operation(source, **options)
