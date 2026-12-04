"""Engine inputs and native output shared by local and cloud execution."""
from __future__ import annotations

from contextlib import suppress
from dataclasses import dataclass, field
from decimal import Decimal
from fractions import Fraction
import math
import time
from pathlib import Path
from typing import Callable, Protocol

from .cloud_attempts import AttemptTelemetry
from .domain import EvidenceRecord, Problem, Processing, Reference, Sha256
from .prepare import PreparedAudio
from .provider import ProviderPolicy, RouteObservation
from .segment import PlannedAudio
from .stage_tools import Runner


def quiet(phase: str, **detail) -> None:
    """Progress callback that reports nothing."""


def reporting(progress: Callable[..., None] | None) -> Callable[..., None]:
    """Wrap a progress callback so its failures never reach the pipeline."""
    if progress is None:
        return quiet
    def report(phase: str, **detail) -> None:
        with suppress(Exception):
            progress(phase, **detail)
    return report


@dataclass
class CloudBudget:
    committed_usd: Fraction = Fraction(0)
    unconfirmed_usd: Fraction = Fraction(0)
    retry_wait_seconds: float = 0.0
    pacing_wait_seconds: float = 0.0
    pacing_chunks: int = 0
    started_monotonic: float = field(default_factory=lambda: time.monotonic())
    reported_costs: list[float | None] = field(default_factory=list)
    references: list[Reference] = field(default_factory=list)
    requests: list[tuple[int, dict, Reference]] = field(default_factory=list)
    reconciled: dict[str, tuple[dict, Reference]] = field(default_factory=dict)
    upload_bytes: int = 0
    upload_count: int = 0
    upload_routes: set[str] = field(default_factory=set)
    public_upload_routes: set[str] = field(default_factory=set)
    upload_size_unknown: bool = False
    upload_estimate: Fraction = Fraction(0)
    dispatch_guard: Callable | None = None
    dispatch_costs: dict[int, Callable] = field(default_factory=dict)
    defer_generation: bool = False
    generation_required: bool = False
    attempts: AttemptTelemetry | None = None

    @property
    def actual_cost_usd(self):
        if not self.reported_costs or any(c is None for c in self.reported_costs):
            return None
        return float(sum(Decimal(str(c)) for c in self.reported_costs))

    def exceeds(self, estimate, ceiling):
        if ceiling is None:
            return not math.isfinite(estimate)
        return not math.isfinite(estimate) or self.committed_usd + Fraction(str(estimate)) > Fraction(str(ceiling))

    def commit(self, estimate):
        self.committed_usd += Fraction(str(estimate))

    def refund(self, estimate):
        self.committed_usd -= Fraction(str(estimate))

    def observe(self, estimate, actual):
        if actual is None:
            self.unconfirmed_usd += Fraction(str(estimate))
        if actual is not None and actual > estimate:
            self.committed_usd += Fraction(str(actual)) - Fraction(str(estimate))


@dataclass(frozen=True)
class EngineContext:
    policy: ProviderPolicy
    work: Path
    planned: PlannedAudio
    prepared: PreparedAudio
    route_ref: Reference
    price_ref: Reference
    runner: Runner
    budget: CloudBudget = field(default_factory=CloudBudget)
    local_compute_type: str | None = None
    available_local_profiles: tuple[str, ...] = ()
    recovery_preset: str = "balanced"
    languages: tuple[str, ...] = ()
    prompt: str | None = None
    keywords: tuple[str, ...] = ()
    timing: str = "any"
    # Requested speaker mode applied on the route; None leaves provider labels hidden.
    speakers: str | None = None
    window_languages: dict | None = None
    language_ref: Reference | None = None
    request_retention: str = "digest"
    progress: Callable[..., None] = quiet
    response_work: Path | None = None
    original_format: str | None = None
    keep_original: bool = False


@dataclass(frozen=True)
class ResponseSource:
    path: Path
    reference: Reference
    sha256: Sha256


@dataclass(frozen=True)
class EngineResult:
    planned: PlannedAudio
    evidence: Reference
    rows: tuple[dict, ...]
    status: Processing
    unavailable: Problem | None = None
    problems: tuple[Problem, ...] = ()
    chunk_routes: dict[str, str] = field(default_factory=dict)
    observation: EvidenceRecord | None = None
    response_sources: dict[str, ResponseSource] = field(default_factory=dict)


class Engine(Protocol):
    def infer(self, route: RouteObservation, context: EngineContext,
              fallback_reason: Problem | None) -> EngineResult: ...


@dataclass(frozen=True)
class LocalEngine:
    infer_worker: Callable
    worker: Callable

    def infer(self, route, context, fallback_reason):
        failure, evidence, rows, status = yield from self.infer_worker(
            route, context.policy, self.worker, context.work,
            context.planned, context.prepared, context.route_ref, context.price_ref, fallback_reason,
            compute_type=context.local_compute_type, available_local_profiles=context.available_local_profiles,
            recovery_preset=context.recovery_preset, languages=context.languages, progress=context.progress)
        return EngineResult(context.planned, evidence, rows, status, failure, yield_problems(rows, route, context))


def yield_problems(rows, route, context):
    """Typed recovery for a local worker that yielded GPU memory between chunks."""
    terminal = next((row for row in reversed(rows) if row["record"] == "terminal"), {})
    error = terminal.get("error") or {}
    if terminal.get("stage") != "between-chunks" or error.get("code") != "local-resources-unavailable":
        return ()
    from .local.failures import load_problem
    loaded = next((row for row in rows if row["record"] == "loaded"), {})
    return (load_problem(error, route, context.local_compute_type or loaded.get("compute_type"), context.policy,
                         cpu_available="cpu" in context.available_local_profiles, preset=context.recovery_preset),)
