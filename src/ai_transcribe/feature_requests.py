"""Requested transcription features: canonical modes and route support."""
from __future__ import annotations

from .catalog.features import AVAILABLE, MODES

# The features a request names beside timestamps, languages, keywords and prompt, with
# their typed parameters: int with a minimum, or an enumerated value.
PARAMETERS = {
    "speakers": {"max_speakers": 1},
    "sound_events": {},
    "text_policy": {"value": ("verbatim", "clean")},
    "seed": {"value": 0},
    "word_confidence": {},
}
NEEDS_VALUE = ("text_policy", "seed")
# Features ai-transcribe applies on a supporting route. A qualified descriptor without an
# applier leaves its feature unavailable to requests.
APPLIED = frozenset({"speakers", "word_confidence", "text_policy"})


def canonical(features):
    """Sorted, expanded features, and whether speakers are required; required speakers keep only their parameters."""
    diarization = False
    if features is None:
        return None, diarization
    if not isinstance(features, dict):
        raise ValueError("features: expected an object")
    result = {}
    for name in sorted(features):
        if name not in PARAMETERS:
            raise ValueError(f"features.{name}: unknown feature")
        spec = features[name]
        if isinstance(spec, str):
            spec = {"mode": spec}
        if not isinstance(spec, dict):
            raise ValueError(f"features.{name}: expected a mode or an object")
        spec = dict(spec)
        mode = spec.pop("mode", "require")
        if mode not in MODES:
            raise ValueError(f"features.{name}.mode: expected require, prefer or optional")
        for key, value in spec.items():
            if key not in PARAMETERS[name]:
                raise ValueError(f"features.{name}.{key}: unknown parameter")
            bound = PARAMETERS[name][key]
            if (type(value) is not int or value < bound) if type(bound) is int else value not in bound:
                raise ValueError(f"features.{name}.{key}: invalid value")
        if name in NEEDS_VALUE and "value" not in spec:
            raise ValueError(f"features.{name}: a value is required")
        if name == "speakers" and mode == "require":
            diarization = True
            if spec:
                result[name] = spec
            continue
        result[name] = {"mode": mode, **spec}
    if result.get("text_policy", {}).get("value") == "clean" and "sound_events" in result:
        raise ValueError("features: a clean text policy removes the sound events it requests")
    return result or None, diarization


def required(features):
    """Requested features selection must honor; parameters of required speakers included."""
    return {name: spec for name, spec in (features or {}).items() if spec.get("mode", "require") == "require"}


def preferred(features):
    return {name: spec for name, spec in (features or {}).items() if spec.get("mode") == "prefer"}


def supports(candidate, name, spec, *, timing="any"):
    """Whether ai-transcribe applies the requested feature on a catalog route."""
    if candidate is None or name not in APPLIED:
        return False
    parameters = {key: value for key, value in spec.items() if key != "mode"}
    descriptor = candidate.features[name]
    admitted = not parameters or descriptor.status == "qualified" and all(
        _admits(descriptor.parameters.get(key), value) for key, value in parameters.items())
    if name == "text_policy":
        return candidate.backend == "openrouter" and descriptor.status == "qualified" and admitted
    if name == "speakers":
        # The diarization request contract governs speakers, which are segment labels.
        return candidate.backend != "local" and candidate.capabilities.diarization and timing != "word" and admitted
    return descriptor.status in AVAILABLE and admitted


def supports_request(candidate, name, spec, policy):
    if not supports(candidate, name, spec, timing=policy.timing):
        return False
    from .adapters.cloud import CLOUD

    compatible = getattr(CLOUD.get(candidate.backend), "feature_compatible", None)
    return compatible is None or compatible(candidate, name, spec, policy)


def _admits(parameter, value):
    if parameter is None:
        return False
    if parameter.kind == "enum":
        return value in parameter.values
    return ((parameter.minimum is None or value >= parameter.minimum)
            and (parameter.maximum is None or value <= parameter.maximum))


def requested(request):
    """The request's feature fields in canonical form, and whether speakers are required."""
    features = {}
    for name in ("speakers", "sound_events", "word_confidence"):
        if request[f"features.{name}"] != "off":
            features[name] = {"mode": request[f"features.{name}"]}
    if request["features.max_speakers"] is not None:
        features["speakers"]["max_speakers"] = request["features.max_speakers"]
    for name in NEEDS_VALUE:
        if request[f"features.{name}"] is not None:
            features[name] = {"mode": request[f"features.{name}_mode"], "value": request[f"features.{name}"]}
    return canonical(features or None)
