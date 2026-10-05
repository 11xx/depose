"""Local and cloud transcription routes with deterministic catalog identity."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from ..domain import Sha256, json_bytes
from .presets import CATALOG_CANDIDATES, PRESETS, PRESET_SNAPSHOT_DATE, SPECIAL_CANDIDATES, ModelCandidate


@dataclass(frozen=True)
class GPUMemoryRequirement:
    compute_type: str
    peak_mb: int
    provenance: str
    basis: str
    units: str = "MiB"


LARGE_V3_MEMORY = (
    GPUMemoryRequirement("float16", 4200, "measured", "Approximate 4.2 GB peak on RTX 3080; rounded upward in MiB"),
    GPUMemoryRequirement("int8_float16", 2300, "measured", "Approximate 2.3 GB peak on RTX 3080; rounded upward in MiB"),
)
TURBO_MEMORY = (
    GPUMemoryRequirement("float16", 3000, "estimated", "Conservative large-v3 scaling for fewer decoder layers"),
    GPUMemoryRequirement("int8_float16", 1800, "estimated", "Conservative large-v3 scaling for fewer decoder layers"),
)
UNKNOWN_MEMORY = (
    GPUMemoryRequirement("float16", 6000, "estimated", "Largest catalog Whisper peak plus headroom for unclassified manifests"),
    GPUMemoryRequirement("int8_float16", 3500, "estimated", "Largest catalog Whisper peak plus headroom for unclassified manifests"),
)
COHERE_MEMORY = (GPUMemoryRequirement("bfloat16", 6656, "estimated", "Batch one with at most 35 seconds of PCM; unqualified"),)
ALIGNER_MEMORY = (GPUMemoryRequirement("bfloat16", 3072, "estimated", "Batch one with at most 35 seconds of PCM; unqualified"),)


@dataclass(frozen=True)
class LocalStageCandidate:
    engine: str
    model: str
    gpu_memory: tuple[GPUMemoryRequirement, ...]


@dataclass(frozen=True)
class LocalCandidate:
    model: str
    label: str
    backend: str = "local"
    engine: str = "faster-whisper"
    usd_per_minute: float = 0.0
    qualification: str = "unqualified"
    segment_timing: str = "native"
    word_timing: str = "native"
    languages: tuple[str, ...] = ("en", "pt", "zh")
    gpu_memory: tuple[GPUMemoryRequirement, ...] = LARGE_V3_MEMORY
    stages: tuple[LocalStageCandidate, ...] = ()
    auto_select: bool = True


LOCAL_CANDIDATES = (
    LocalCandidate("large-v3", "Whisper Large V3"),
    LocalCandidate("turbo", "Whisper Large V3 Turbo", gpu_memory=TURBO_MEMORY),
    LocalCandidate("cohere-transcribe", "Cohere Transcribe", engine="cohere-transcribe",
                   segment_timing="unavailable", word_timing="unavailable", gpu_memory=COHERE_MEMORY,
                   auto_select=False),
    LocalCandidate("cohere+qwen3-align", "Cohere Transcribe with Qwen3 alignment", engine="cohere+qwen3-align",
                   segment_timing="aligned", word_timing="aligned", gpu_memory=COHERE_MEMORY,
                   stages=(LocalStageCandidate("cohere-transcribe", "cohere-transcribe", COHERE_MEMORY),
                           LocalStageCandidate("qwen3-align", "qwen3-align", ALIGNER_MEMORY)), auto_select=False),
)


def gpu_memory_requirement(model: str, compute_type: str) -> GPUMemoryRequirement:
    if model in ("cohere-transcribe", "qwen3-align") and compute_type == "bfloat16":
        return (COHERE_MEMORY if model == "cohere-transcribe" else ALIGNER_MEMORY)[0]
    requirements = next((row.gpu_memory for row in LOCAL_CANDIDATES if row.model == model), UNKNOWN_MEMORY)
    return next(row for row in requirements if row.compute_type == compute_type)


def cloud_candidates() -> tuple[ModelCandidate, ...]:
    candidates = (*CATALOG_CANDIDATES, *SPECIAL_CANDIDATES.values(),
                  *(candidate for preset in PRESETS.values() for candidate in preset.candidates))
    unique = {(candidate.backend, candidate.model): candidate for candidate in candidates}
    return tuple(unique[key] for key in sorted(unique))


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
    }


def catalog_digest() -> Sha256:
    return Sha256.of(json_bytes(catalog_snapshot()))
