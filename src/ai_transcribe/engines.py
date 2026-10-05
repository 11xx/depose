"""Engine inputs and native output shared by local and cloud execution."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Protocol

from .domain import Problem, Processing, Reference
from .evidence import EvidenceWriter
from .jobs import AttemptRecord, DispatchAuthority, JobStore
from .prepare import PreparedAudio
from .provider import ProviderPolicy, RouteObservation
from .segment import PlannedAudio
from .stage_tools import Runner


@dataclass(frozen=True)
class EngineContext:
    policy: ProviderPolicy
    store: JobStore
    attempt: AttemptRecord
    authority: DispatchAuthority | None
    writer: EvidenceWriter
    work: Path
    planned: PlannedAudio
    prepared: PreparedAudio
    route_ref: Reference
    price_ref: Reference
    runner: Runner


@dataclass(frozen=True)
class EngineResult:
    planned: PlannedAudio
    evidence: Reference
    rows: tuple[dict, ...]
    status: Processing
    unavailable: Problem | None = None
    problems: tuple[Problem, ...] = ()


class Engine(Protocol):
    def infer(self, route: RouteObservation, context: EngineContext,
              fallback_reason: Problem | None) -> EngineResult: ...


@dataclass(frozen=True)
class LocalEngine:
    infer_worker: Callable
    worker: Callable

    def infer(self, route, context, fallback_reason):
        failure, evidence, rows, status = self.infer_worker(
            route, context.policy, self.worker, context.writer, context.work,
            context.planned, context.prepared, context.route_ref, context.price_ref, fallback_reason)
        return EngineResult(context.planned, evidence, rows, status, failure)
