"""Requested transcription features: canonical modes, route support and the CLI grammar."""
from __future__ import annotations

from .catalog.features import AVAILABLE, MODES

# Request features beside the legacy fields (timing, languages, keywords, prompt), with
# their typed parameters: int with a minimum, or an enumerated value.
PARAMETERS = {
    "speakers": {"max_speakers": 1},
    "sound_events": {},
    "text_policy": {"value": ("verbatim", "clean")},
    "seed": {"value": 0},
    "word_confidence": {},
}
NEEDS_VALUE = ("text_policy", "seed")
FLAGS = {"speakers": "--speakers", "sound_events": "--sound-events", "text_policy": "--text-policy",
         "seed": "--seed", "word_confidence": "--word-confidence"}
# Features ai-transcribe applies on a supporting route. A qualified descriptor without an
# applier leaves its feature unavailable to requests.
APPLIED = frozenset({"speakers", "word_confidence"})


def canonical(features, *, diarization=False):
    """Sorted, expanded features and diarization; a required `speakers` is `diarization`."""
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
        if name == "speakers" and (mode == "require" or diarization):
            if mode != "require":
                raise ValueError("features.speakers: --diarize already requires speakers")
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
    if name == "speakers":
        # The diarization request contract governs speakers, which are segment labels.
        return candidate.backend != "local" and candidate.capabilities.diarization and timing != "word" and admitted
    return descriptor.status in AVAILABLE and admitted


def _admits(parameter, value):
    if parameter is None:
        return False
    if parameter.kind == "enum":
        return value in parameter.values
    return ((parameter.minimum is None or value >= parameter.minimum)
            and (parameter.maximum is None or value <= parameter.maximum))


def add_arguments(parser):
    group = parser.add_argument_group("features", "A bare flag requires the feature; prefer reorders "
                                      "routes within a kind, optional changes no selection and off "
                                      "withdraws a settings default")
    for name, purpose in (("speakers", "Chunk-local speaker labels; --speakers alone equals --diarize"),
                          ("sound_events", "Provider-tagged non-speech events"),
                          ("word_confidence", "Producer-native, uncalibrated word confidence")):
        group.add_argument(FLAGS[name], dest="feature_" + name, nargs="?", const="require", choices=(*MODES, "off"),
                           metavar="MODE", help=purpose)
    group.add_argument("--max-speakers", dest="feature_max_speakers", type=int, metavar="N",
                       help="Upper bound on speakers per chunk; needs --speakers or --diarize")
    group.add_argument("--text-policy", dest="feature_text_policy", metavar="VALUE[@MODE]",
                       help="Provider transcription style: verbatim or clean")
    group.add_argument("--seed", dest="feature_seed", metavar="N[@MODE]", help="Best-effort reproducibility hint")
    group.add_argument("--feature", dest="feature_specs", action="append", default=[],
                       metavar="NAME[=VALUE][@MODE]|NAME.PARAM=VALUE")


def arguments(args):
    """The request fields that a parsed command line's feature flags select."""
    specs = [f"{name}@{getattr(args, 'feature_' + name)}" for name in ("speakers", "sound_events", "word_confidence")
             if getattr(args, "feature_" + name, None)]
    if getattr(args, "feature_max_speakers", None) is not None:
        specs.append(f"speakers.max_speakers={args.feature_max_speakers}")
    for name in ("text_policy", "seed"):
        if getattr(args, "feature_" + name, None):
            specs.append(f"{name}={getattr(args, 'feature_' + name)}")
    features = {}
    for spec in (*specs, *getattr(args, "feature_specs", ())):
        name, values = _parse(spec)
        entry = features.setdefault(name, {})
        for key, value in values.items():
            if entry.get(key, value) != value:
                raise ValueError(f"--feature {spec}: conflicts with another {name} setting")
            entry[key] = value
    if "mode" not in features.get("speakers", {"mode": None}) and not getattr(args, "diarize", False):
        raise ValueError("--max-speakers needs --speakers or --diarize")
    return {"features": features} if features else {}


def _parse(spec):
    head, at, mode = spec.partition("@")
    head, equals, value = head.partition("=")
    name, dot, parameter = head.partition(".")
    if not name or at and not mode or equals and not value or dot and not (parameter and value and not at):
        raise ValueError(f"--feature {spec}: expected NAME[=VALUE][@MODE] or NAME.PARAM=VALUE")
    value = int(value) if value.lstrip("-").isdigit() else value
    if dot:
        return name, {parameter: value}
    return name, {"mode": mode or "require", **({"value": value} if equals else {})}
