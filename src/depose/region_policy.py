"""Region selection options as they apply to one route."""
from __future__ import annotations

import math
import re
from dataclasses import dataclass

from .domain import Wire
from .request import REGION_ENGINES

FAMILIES = REGION_ENGINES
THRESHOLDS = ("vocal_threshold", "min_skip_seconds", "bridge_seconds", "padding_seconds")
DEFAULT_QUALIFICATION = {"project": "phonotope", "document": "docs/qualification.md", "revision": "23345f3"}
QUALIFIED_DEFAULTS = {"23345f3": {"vocal_threshold": .20, "min_skip_seconds": 30.0,
                                  "bridge_seconds": 2.0, "padding_seconds": 1.0}}


@dataclass(frozen=True)
class RegionPolicy(Wire):
    mode: str = "observe"
    requires_regions: bool = False
    provider: str = "phonotope"
    vocal_threshold: float = 0.20
    min_skip_seconds: float = 30.0
    bridge_seconds: float = 2.0
    padding_seconds: float = 1.0

    def __post_init__(self):
        if self.mode not in ("off", "observe", "gate") or type(self.requires_regions) is not bool:
            raise ValueError("regions: invalid mode or requires_regions")
        if self.mode == "off" and self.requires_regions:
            raise ValueError("regions: off cannot require regions")
        if not isinstance(self.provider, str) or not re.fullmatch(r"[a-z][a-z0-9-]*", self.provider):
            raise ValueError("regions: provider requires a lowercase registered name")
        for key in THRESHOLDS:
            value = getattr(self, key)
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ValueError(f"regions.{key}: expected a finite nonnegative number")
        if not 0 <= self.vocal_threshold <= 1 or self.min_skip_seconds <= 0:
            raise ValueError("regions: invalid vocal threshold or minimum skip duration")


def route_region_policy(request, engine, *, paths=None) -> dict:
    """The region options one engine's routes run under.

    Mode `auto` observes when the region provider is registered or regions are required, and
    classifies nothing otherwise.
    """
    from .adapters.local import LOCAL
    from .local.assets import LocalPaths

    if engine in LOCAL and engine not in FAMILIES:
        values = {key: request[f"regions.{key}"] for key in RegionPolicy.__dataclass_fields__}
    else:
        values = request.region_policy(engine if engine in FAMILIES else "cloud")
    if values["mode"] == "auto":
        mode = "observe"
        if not values["requires_regions"]:
            try:
                ((paths or LocalPaths()).executables / f"{values['provider']}.json").lstat()
            except FileNotFoundError:
                mode = "off"
            except OSError:
                pass
        values = {**values, "mode": mode}
    return RegionPolicy(**values).to_dict()


def policy_values(options) -> RegionPolicy:
    return RegionPolicy.from_dict(options)


def qualification(policy: RegionPolicy) -> dict | None:
    """The document that qualified the thresholds, when they are the qualified ones."""
    qualified = QUALIFIED_DEFAULTS[DEFAULT_QUALIFICATION["revision"]]
    return dict(DEFAULT_QUALIFICATION) if all(getattr(policy, key) == value for key, value in qualified.items()) else None
