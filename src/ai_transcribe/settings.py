"""Small, strict operator defaults with retained value provenance."""
from __future__ import annotations

import math
import os
import re
import tomllib
from dataclasses import dataclass
from pathlib import Path

DEFAULTS = {"prefer": "local", "fallback": True, "max_cost_usd": 0.20, "gpu_memory_margin_mb": 512}
SECTIONS = {"routing": ("prefer", "fallback"), "cloud": ("max_cost_usd", "retry_max_attempts", "retry_max_wait_seconds",
                      "retry_wait_cap_seconds", "retry_base_seconds", "retry_job_max_wait_seconds",
                      "retry_rate_limit_max_attempts", "pacing_max_interval_seconds", "pacing_wait_seconds_per_chunk", "rate_limit_chunk_fallback", "generation_lookup_max_seconds", "mai_diarization", "regroup_max_gap_seconds", "regroup_max_fragment_seconds"),
            "local": ("gpu_memory_margin_mb",)}
# Settings may default a feature but never require it, so no settings file makes every job refuse.
FEATURE_MODES = ("off", "optional", "prefer")
FEATURE_SOURCES = ("default", "settings", "request")


_PLAIN_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_-]{0,31}")


def shown_name(name) -> str:
    """A table or field name as a diagnostic may repeat it.

    A name in a settings file is untrusted text and may be a pasted key: only a short plain
    identifier with nothing key-shaped in it is repeated.
    """
    from .keys import looks_like_key
    plain = isinstance(name, str) and _PLAIN_NAME.fullmatch(name) and not looks_like_key(name)
    return name if plain else "(name withheld)"


def parse_position(error: Exception) -> str:
    """Where a parser stopped, as ` (line L, column C)`, or nothing.

    A parser's own message quotes the text it tripped on, which in a file a person wrote may be a key;
    only the numbers are taken from it.
    """
    line, column = getattr(error, "lineno", None), getattr(error, "colno", None)
    if type(line) is not int or type(column) is not int:
        found = re.search(r"\(at line (\d+), column (\d+)\)\Z", str(error))
        if not found:
            return ""
        line, column = found.groups()
    return f" (line {line}, column {column})"


def settings_path() -> Path:
    return Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config") / "ai-transcribe" / "settings.toml"


def validate(key, value):
    valid = {
        "prefer": lambda: value in ("local", "cloud") and isinstance(value, str),
        "fallback": lambda: type(value) is bool,
        "rate_limit_chunk_fallback": lambda: type(value) is bool,
        "mai_diarization": lambda: type(value) is bool,
        **{name: lambda: type(value) in (int, float) and 0 <= value <= 10
           for name in ("regroup_max_gap_seconds", "regroup_max_fragment_seconds")},
        "max_cost_usd": lambda: type(value) in (int, float) and math.isfinite(value) and value >= 0,
        "retry_job_max_wait_seconds": lambda: type(value) in (int, float) and 0 <= value <= 3600 and math.isfinite(value),
        "generation_lookup_max_seconds": lambda: type(value) in (int, float) and math.isfinite(value) and 0 <= value <= 20,
        **{name: lambda: type(value) is int and 1 <= value <= 20
           for name in ("retry_rate_limit_max_attempts",)},
        "retry_max_attempts": lambda: type(value) is int and 1 <= value <= 10,
        **{name: lambda: type(value) in (int, float) and math.isfinite(value) and 0 <= value <= 60
           for name in ("retry_max_wait_seconds", "retry_wait_cap_seconds", "retry_base_seconds", "pacing_max_interval_seconds", "pacing_wait_seconds_per_chunk")},
        "gpu_memory_margin_mb": lambda: type(value) is int and value >= 0,
    }[key]()
    if not valid:
        raise ValueError(f"{key}: invalid value")


def read_settings(path: Path | None = None) -> dict:
    path = path or settings_path()
    try:
        with path.open("rb") as stream:
            value = tomllib.load(stream)
    except FileNotFoundError:
        return {}
    except tomllib.TOMLDecodeError as exc:
        raise ValueError(f"{path}: settings: the file does not parse as TOML{parse_position(exc)}") from None
    except OSError as exc:
        raise ValueError(f"{path}: settings: {exc.strerror or type(exc).__name__}") from None
    if "keys" in value:
        # Refused before any other entry is read, and stated without the table's contents, which may be a key.
        raise ValueError(f"{path}: keys: settings hold nothing about keys; remove the table and run "
                         "`ai-transcribe key set BACKEND`, or `ai-transcribe key use BACKEND STORE` "
                         "for a key a store already holds")
    result = {}
    for section, fields in value.items():
        if section == "custody":
            from .custody import validate_settings
            try:
                result[section] = validate_settings(fields)
            except ValueError as exc:
                raise ValueError(f"{path}: {exc}") from exc
            continue
        if section == "regions":
            from .region_policy import validate_region_settings
            try:
                result[section] = validate_region_settings(fields)
            except ValueError as exc:
                raise ValueError(f"{path}: {exc}") from exc
            continue
        if section == "features":
            try:
                result[section] = validate_feature_settings(fields)
            except ValueError as exc:
                raise ValueError(f"{path}: {exc}") from exc
            continue
        if section not in SECTIONS or not isinstance(fields, dict):
            raise ValueError(f"{path}: {shown_name(section)}: unknown section or invalid table")
        for key, item in fields.items():
            if key not in SECTIONS[section]:
                raise ValueError(f"{path}: {section}.{shown_name(key)}: unknown key")
            try:
                validate(key, item)
            except ValueError as exc:
                raise ValueError(f"{path}: {section}.{key}: invalid value") from exc
            result[key] = item
    return result


@dataclass(frozen=True)
class EffectivePolicy:
    values: dict
    sources: dict

    def evidence(self):
        return {key: {"value": value, "source": self.sources[key]} for key, value in self.values.items()}


def effective_policy(*, sources=None, **overrides) -> EffectivePolicy:
    """Resolve request > settings > defaults; a retained snapshot freezes a job's policy."""
    if set(overrides) - DEFAULTS.keys():
        raise ValueError("unknown policy override")
    retained = sources is not None
    if retained and (not isinstance(sources, dict) or set(sources) != DEFAULTS.keys()):
        raise ValueError("policy_sources: expected every routing setting")
    configured = {} if retained else read_settings()
    values, origins = {}, {}
    for key, default in DEFAULTS.items():
        value = overrides.get(key)
        if value is not None:
            validate(key, value)
            origin = "request"
            if retained:
                prior = sources[key]
                if not isinstance(prior, dict) or set(prior) != {"value", "source"} or prior["source"] not in ("default", "settings", "request"):
                    raise ValueError(f"policy_sources.{key}: invalid provenance")
                if prior["value"] == value:
                    origin = prior["source"]
        else:
            if retained:
                raise ValueError(f"policy_sources.{key}: missing retained value")
            value = configured.get(key, default)
            origin = "settings" if key in configured else "default"
        values[key], origins[key] = value, origin
    return EffectivePolicy(values, origins)


def validate_feature_settings(fields):
    from .feature_requests import NEEDS_VALUE, PARAMETERS
    if not isinstance(fields, dict):
        raise ValueError("features: unknown section or invalid table")
    for name, mode in fields.items():
        if name not in PARAMETERS:
            raise ValueError(f"features.{shown_name(name)}: unknown key")
        if name in NEEDS_VALUE:
            raise ValueError(f"features.{name}: needs a value, which only a request sets")
        if mode not in FEATURE_MODES:
            raise ValueError(f"features.{name}: expected off, optional or prefer")
    return dict(fields)


def feature_defaults():
    """The mode and provenance of every feature the settings file can default."""
    from .feature_requests import NEEDS_VALUE, PARAMETERS
    configured = read_settings().get("features", {})
    return {name: {"mode": configured.get(name, "off"), "source": "settings" if name in configured else "default"}
            for name in sorted(PARAMETERS) if name not in NEEDS_VALUE}


def effective_features(features, diarization, *, sources=None, frozen=False):
    """Resolve each feature as request > settings > off; retained sources freeze a job's features.

    `features` is a canonical request, where mode `off` withdraws a settings default. A frozen
    request without sources resolves to no defaults.
    """
    from .feature_requests import PARAMETERS, canonical
    requested = {name: spec.get("mode", "require") for name, spec in (features or {}).items()}
    if diarization:
        requested["speakers"] = "require"
    resolved = {name: spec for name, spec in (features or {}).items() if requested[name] != "off"}
    if sources is not None:
        if not isinstance(sources, dict) or set(sources) - PARAMETERS.keys():
            raise ValueError("feature_sources: unknown feature or invalid table")
        for name in sources.keys() | requested.keys():
            entry = sources.get(name, {"mode": "off", "source": "default"})
            if (not isinstance(entry, dict) or set(entry) != {"mode", "source"}
                    or entry["mode"] != requested.get(name, "off") or entry["source"] not in FEATURE_SOURCES
                    or entry["source"] == "default" and entry["mode"] != "off"
                    or entry["source"] == "settings" and entry["mode"] not in FEATURE_MODES):
                raise ValueError(f"feature_sources.{name}: invalid provenance")
        return resolved or None, sources
    configured = {} if frozen else read_settings().get("features", {})
    origins = {}
    for name in sorted(PARAMETERS):
        mode, source = requested.get(name), "request"
        if mode is None:
            mode, source = configured.get(name, "off"), "settings" if name in configured else "default"
        if source == "settings" and mode != "off":
            try:
                canonical({**resolved, name: mode}, diarization=diarization)
            except ValueError:
                # A default the request's own features exclude, such as sound events under a clean text policy.
                mode, source = "off", "request"
            else:
                resolved[name] = {"mode": mode}
        origins[name] = {"mode": mode, "source": source}
    return canonical(resolved or None, diarization=diarization)[0], origins


def add_policy_arguments(parser):
    from .cloud_turns import add_arguments
    add_arguments(parser)
    add_retry_arguments(parser)
    parser.add_argument("--prefer", choices=("local", "cloud"), help="Preferred kind for automatic routing")
    fallback = parser.add_mutually_exclusive_group()
    fallback.add_argument("--fallback", action="store_true", default=None,
                          help="Allow the other kind after a preferred-kind refusal")
    fallback.add_argument("--no-fallback", dest="fallback", action="store_false",
                          help="Restrict automatic routing to the preferred kind")
    parser.add_argument("--max-cost", type=float, help="USD ceiling shared by all cloud passes; defaults from settings")
    parser.add_argument("--gpu-memory-margin-mb", type=int, help="Free GPU memory reserved beyond the model requirement")


def add_retry_arguments(parser):
    continuation = parser.add_mutually_exclusive_group()
    continuation.add_argument("--cloud-rate-limit-chunk-fallback", action="store_true", default=None,
                              help="Continue remaining chunks on another eligible cloud route after a safe OpenRouter 429 or OpenRouter edge status 520–524")
    continuation.add_argument("--no-cloud-rate-limit-chunk-fallback", dest="cloud_rate_limit_chunk_fallback", action="store_false",
                              help="Preserve a partial transcript after a safe OpenRouter 429 or OpenRouter edge status 520–524 exhausts retries")
    parser.add_argument("--cloud-retry-rate-limit-max-attempts", type=int, help="Maximum attempts for 429 with a short positive Retry-After (1–20)")
    parser.add_argument("--cloud-pacing-wait-seconds-per-chunk", type=float, help="Total pacing allowance per planned transport chunk (0–60 seconds)")
    parser.add_argument("--cloud-pacing-max-interval-seconds", type=float, help="Maximum learned route spacing and individual pacing wait; zero disables pacing")
    parser.add_argument("--cloud-retry-job-max-wait-seconds", type=float, help="Maximum total retry wait across all cloud routes and chunks")
    parser.add_argument("--cloud-retry-max-attempts", type=int, help="Maximum attempts per chunk (1–10)")
    parser.add_argument("--cloud-retry-max-wait-seconds", type=float, help="Maximum total retry wait per chunk")
    parser.add_argument("--cloud-retry-wait-cap-seconds", type=float, help="Maximum individual retry wait")
    parser.add_argument("--cloud-retry-base-seconds", type=float, help="Initial exponential retry wait")


def retry_arguments(args):
    from .cloud_retry import DEFAULTS, policy
    values = {key: getattr(args, "cloud_" + key, None) for key in DEFAULTS}
    overrides = {key: value for key, value in values.items() if value is not None}
    return {"cloud_retry": {**policy(), **overrides}} if overrides else {}
