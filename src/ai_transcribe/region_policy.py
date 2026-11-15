"""Route-specific region selection options and frozen value provenance."""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, fields

from .domain import Wire

FAMILIES = ("faster-whisper", "cohere-transcribe", "cloud")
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


REGION_FIELDS = {field.name for field in fields(RegionPolicy)}


def validate_region_settings(value):
    if not isinstance(value, dict):
        raise ValueError("regions: expected a table")
    common = {key: item for key, item in value.items() if key in REGION_FIELDS}
    RegionPolicy(**common)
    for family, overrides in value.items():
        if family in REGION_FIELDS:
            continue
        if family not in FAMILIES or not isinstance(overrides, dict) or set(overrides) - REGION_FIELDS:
            from .settings import shown_name
            raise ValueError(f"regions.{shown_name(family)}: unknown family or option")
        RegionPolicy(**{**common, **overrides})
    return value


def region_overrides(*, region_mode=None, requires_regions=None, region_provider=None, region_options=None):
    if region_options is not None and (not isinstance(region_options, dict) or set(region_options) - set(THRESHOLDS)):
        raise ValueError("region_options: unknown threshold option")
    result = dict(region_options or {})
    result.update({key: value for key, value in (("mode", region_mode), ("requires_regions", requires_regions),
                                               ("provider", region_provider)) if value is not None})
    RegionPolicy(**result)
    return result


def effective_region_policies(*, sources=None, **request):
    overrides = region_overrides(**request)
    configured = {}
    if sources is None:
        from .settings import read_settings
        configured = read_settings().get("regions", {})
    elif not isinstance(sources, dict) or set(sources) != set(FAMILIES):
        raise ValueError("region_policy_sources: expected every engine family")
    common = {key: value for key, value in configured.items() if key in REGION_FIELDS}
    policies = {}
    for family in FAMILIES:
        defaults = RegionPolicy().to_dict()
        settings = {**common, **configured.get(family, {})}
        policy = {}
        if sources is not None and (not isinstance(sources[family], dict) or set(sources[family]) != REGION_FIELDS):
            raise ValueError(f"region_policy_sources.{family}: expected every option")
        for key, default in defaults.items():
            if sources is not None:
                prior = sources[family][key]
                if (not isinstance(prior, dict) or set(prior) not in ({"value", "source"}, {"value", "source", "qualification"})
                        or prior["source"] not in ("default", "settings", "request")):
                    raise ValueError(f"region_policy_sources.{family}.{key}: invalid provenance")
                value, origin = prior["value"], prior["source"]
                qualification = prior.get("qualification")
                if "qualification" in prior and (key not in THRESHOLDS or origin != "default"
                        or not isinstance(qualification, dict) or set(qualification) != set(DEFAULT_QUALIFICATION)
                        or any(not isinstance(item, str) or not item for item in qualification.values())):
                    raise ValueError(f"region_policy_sources.{family}.{key}: invalid qualification provenance")
                if qualification is not None:
                    qualified = QUALIFIED_DEFAULTS.get(qualification["revision"])
                    if (qualification["project"] != "phonotope" or qualification["document"] != "docs/qualification.md"
                            or qualified is None or value != qualified[key]):
                        raise ValueError(f"region_policy_sources.{family}.{key}: invalid qualification provenance")
            else:
                value, origin = settings.get(key, default), "settings" if key in settings else "default"
                qualification = DEFAULT_QUALIFICATION if key in THRESHOLDS and origin == "default" else None
            if key in overrides and overrides[key] != value:
                value, origin = overrides[key], "request"
            elif key in overrides and (sources is None or key == "mode"):
                origin = "request"
            policy[key] = {"value": value, "source": origin}
            if qualification is not None and origin == "default":
                policy[key]["qualification"] = dict(qualification)
        RegionPolicy.from_dict({key: item["value"] for key, item in policy.items()})
        policies[family] = policy
    return policies


def route_region_policy(policies, engine, *, paths=None):
    from .local.assets import LocalPaths

    evidence = policies[engine if engine in FAMILIES else "cloud"]
    if (evidence["mode"]["source"] != "default" or evidence["mode"]["value"] == "off"
            or evidence["requires_regions"]["value"]):
        return evidence
    registry = (paths or LocalPaths()).executables / f"{evidence['provider']['value']}.json"
    try:
        registry.lstat()
    except FileNotFoundError:
        return {**evidence, "mode": {"value": "off", "source": "default: no region provider registered"}}
    except OSError:
        pass
    return evidence


def policy_values(evidence):
    return RegionPolicy.from_dict({key: item["value"] for key, item in evidence.items()})


def add_region_arguments(parser):
    parser.add_argument("--regions", dest="region_mode", choices=("off", "observe", "gate"))
    requirement = parser.add_mutually_exclusive_group()
    requirement.add_argument("--requires-regions", action="store_true", default=None)
    requirement.add_argument("--no-requires-regions", dest="requires_regions", action="store_false")
    parser.add_argument("--region-provider", help="Registered executable provider name")
    for key in THRESHOLDS:
        parser.add_argument("--region-" + key.replace("_", "-"), type=float)


def region_arguments(args):
    options = {key: getattr(args, "region_" + key, None) for key in THRESHOLDS
               if getattr(args, "region_" + key, None) is not None}
    return {"region_mode": getattr(args, "region_mode", None),
            "requires_regions": getattr(args, "requires_regions", None),
            "region_provider": getattr(args, "region_provider", None), "region_options": options or None}
