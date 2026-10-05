"""Local and cloud transcription routes with deterministic catalog identity."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from ..domain import Sha256, json_bytes
from .presets import CATALOG_CANDIDATES, PRESETS, PRESET_SNAPSHOT_DATE, SPECIAL_CANDIDATES, ModelCandidate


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


LOCAL_CANDIDATES = (
    LocalCandidate("large-v3", "Whisper Large V3"),
    LocalCandidate("turbo", "Whisper Large V3 Turbo"),
)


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
        "presets": {name: [f"{candidate.backend}:{candidate.model}" for candidate in preset.candidates]
                    for name, preset in PRESETS.items()},
    }


def catalog_digest() -> Sha256:
    return Sha256.of(json_bytes(catalog_snapshot()))
