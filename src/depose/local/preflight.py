from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ..native_timing import timed
from .assets import HEX_DIGEST, LocalError, LocalPaths
from .models import verify_model
from .runtime import verify_runtime


@dataclass(frozen=True)
class LocalAssets:
    runtime: dict
    model: dict

    @property
    def python(self) -> Path:
        return Path(self.runtime["python"])

    @property
    def model_path(self) -> Path:
        return Path(self.model["path"])


@timed("preflight_ms")
def preflight(profile: str, model_digest: str, *, paths: LocalPaths | None = None,
              engine: str = "faster-whisper") -> LocalAssets:
    """Verify local bytes without importing engines or resolving remote aliases."""
    paths = paths or LocalPaths()
    if not HEX_DIGEST.fullmatch(model_digest):
        raise LocalError("model-not-verified", "transcription requires a pinned manifest digest",
                         "depose local model verify NAME")
    runtime = verify_runtime(profile, paths=paths, engine=engine)
    model = verify_model(model_digest, paths=paths, force=False)
    if model["manifest"]["engine"] != engine:
        raise LocalError("model-not-verified", "model format differs from the requested runtime family",
                         "Select a verified model for this runtime family.")
    return LocalAssets(runtime, model)
