from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .assets import LocalPaths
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


def preflight(profile: str, model_digest: str, *, paths: LocalPaths | None = None) -> LocalAssets:
    """Verify local bytes without importing engines or resolving remote aliases."""
    paths = paths or LocalPaths()
    runtime = verify_runtime(profile, paths=paths)
    model = verify_model(model_digest, paths=paths)
    return LocalAssets(runtime, model)
