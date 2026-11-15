"""Local and cloud transcription routes with deterministic catalog identity."""
from __future__ import annotations

from dataclasses import asdict
import math
from typing import Any

from ..domain import Sha256, json_bytes
from .presets import (_SHIPPED, CATALOG_CANDIDATES, PRESETS, PRESET_SNAPSHOT_DATE, SPECIAL_CANDIDATES,
                     USE_CASES, USE_CASE_ALIASES)
from .rows import GPUMemoryRequirement, LocalCandidate, LocalStageCandidate, ModelCandidate  # noqa: F401


UNKNOWN_MEMORY = _SHIPPED.unclassified_local_memory
ALIGNER_MODEL = _SHIPPED.aligner.model
ALIGNER_REFERENCE_SECONDS = _SHIPPED.aligner.reference_seconds
ALIGNER_MEASURED_MEMORY_MB = _SHIPPED.aligner.memory.peak_mb
ALIGNER_VARIABLE_MEMORY_MB = _SHIPPED.aligner.variable_memory_mb
ALIGNER_FIXED_MEMORY_MB = ALIGNER_MEASURED_MEMORY_MB - ALIGNER_VARIABLE_MEMORY_MB
ALIGNER_MEMORY = (_SHIPPED.aligner.memory,)
LOCAL_CANDIDATES = _SHIPPED.local


def aligner_memory_scaling(input_seconds):
    seconds = ALIGNER_REFERENCE_SECONDS if input_seconds is None else input_seconds
    if type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds < 0:
        raise ValueError("input duration must be finite and nonnegative")
    ratio = max(1.0, seconds / ALIGNER_REFERENCE_SECONDS)
    variable = math.ceil(ALIGNER_VARIABLE_MEMORY_MB * ratio ** 2)
    return {"method": "quadratic-above-reference", "input_seconds": seconds,
            "reference_seconds": ALIGNER_REFERENCE_SECONDS, "fixed_mb": ALIGNER_FIXED_MEMORY_MB,
            "variable_reference_mb": ALIGNER_VARIABLE_MEMORY_MB, "variable_mb": variable}


def gpu_memory_requirement(model: str, compute_type: str, *, input_seconds=None) -> GPUMemoryRequirement:
    if model == ALIGNER_MODEL and compute_type == ALIGNER_MEMORY[0].compute_type:
        scaling = aligner_memory_scaling(input_seconds)
        if scaling["input_seconds"] <= ALIGNER_REFERENCE_SECONDS:
            return ALIGNER_MEMORY[0]
        return GPUMemoryRequirement(compute_type, scaling["fixed_mb"] + scaling["variable_mb"], "estimated",
            f"Batch one, eager attention, {scaling['input_seconds']:g} second input; "
            f"{ALIGNER_MEASURED_MEMORY_MB} MiB measured at {ALIGNER_REFERENCE_SECONDS:g} seconds with its "
            f"{ALIGNER_VARIABLE_MEMORY_MB} MiB variable allowance scaled quadratically; unqualified")
    requirements = next((row.gpu_memory for row in LOCAL_CANDIDATES if row.model == model), UNKNOWN_MEMORY)
    return next(row for row in requirements if row.compute_type == compute_type)


def cloud_candidates() -> tuple[ModelCandidate, ...]:
    candidates = (*CATALOG_CANDIDATES, *SPECIAL_CANDIDATES.values(),
                  *(candidate for preset in PRESETS.values() for candidate in preset.candidates))
    unique = {(candidate.backend, candidate.model): candidate for candidate in candidates}
    return tuple(unique[key] for key in sorted(unique))


def use_case_route(use_case: str) -> str:
    """Route ID of the one candidate with the use case's highest positive leaning."""
    leanings = {f"{row.backend}:{row.model}": row.use_cases.get(use_case, 0) for row in cloud_candidates()}
    top = max(leanings.values())
    routes = sorted(route for route, leaning in leanings.items() if leaning == top)
    if top <= 0 or len(routes) != 1:
        raise ValueError(f"use case {use_case} needs one catalog model with its highest positive leaning; "
                         f"found {', '.join(routes) if top > 0 else 'none'}")
    return routes[0]


def use_case_routes() -> dict[str, str]:
    return {use_case: use_case_route(use_case) for use_case in USE_CASES}


def _json(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _json(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json(item) for item in value]
    if isinstance(value, (set, frozenset)):
        return sorted(value)
    return value


def catalog_snapshot() -> dict[str, Any]:
    return {
        "date": PRESET_SNAPSHOT_DATE,
        "cloud": [_json(asdict(candidate)) for candidate in cloud_candidates()],
        "local": [_json(asdict(candidate)) for candidate in LOCAL_CANDIDATES],
        "unclassified_local_gpu_memory": [_json(asdict(row)) for row in UNKNOWN_MEMORY],
        "presets": {name: [f"{candidate.backend}:{candidate.model}" for candidate in preset.candidates]
                    for name, preset in PRESETS.items()},
        "use_case_aliases": dict(USE_CASE_ALIASES),
    }


def catalog_digest() -> Sha256:
    return Sha256.of(json_bytes(catalog_snapshot()))


# A catalog without one designated model per use case fails at import.
use_case_routes()
