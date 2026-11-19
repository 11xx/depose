"""Transport-specific feature claims and exact retained request qualifications."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import date
from pathlib import PurePosixPath
from typing import Literal, Mapping

from ..adapters.openrouter_options import DOCUMENTED_HINTS
from ..domain import Sha256, json_bytes

FEATURES = ("speakers", "sound_events", "text_policy", "seed", "word_confidence",
            "timing", "language", "vocabulary", "prompt")
MODES = ("require", "prefer", "optional")
MAPPINGS = ("openrouter-structured/1", "openai-multipart/1", "local-native/1")


@dataclass(frozen=True)
class Documented:
    transport: str
    statement: str
    sources: tuple[str, ...]
    observed_on: str

    def __post_init__(self):
        date.fromisoformat(self.observed_on)
        if self.transport not in ("openrouter", "openai", "elevenlabs", "local") or not self.statement or not self.sources:
            raise ValueError("documentation needs a transport, statement and sources")
        if not all(source.startswith("https://") for source in self.sources):
            raise ValueError("documentation cites the documents read")


@dataclass(frozen=True)
class Parameter:
    kind: Literal["int", "enum", "terms", "text"]
    minimum: int | None = None
    maximum: int | None = None
    values: tuple[str, ...] = ()

    def __post_init__(self):
        if self.kind not in ("int", "enum", "terms", "text"):
            raise ValueError("unknown parameter kind")
        if any(type(v) is not int for v in (self.minimum, self.maximum) if v is not None):
            raise ValueError("parameter bounds must be integers")
        if self.minimum is not None and self.maximum is not None and self.minimum > self.maximum:
            raise ValueError("parameter bounds are inverted")
        if self.kind == "enum" and not self.values:
            raise ValueError("enum parameters need values")


@dataclass(frozen=True)
class Qualified:
    transport: str
    requested_model: str
    requested_provider: str
    reported_model: str
    reported_provider: str
    provider_options: Mapping[str, object]
    response_format: str | None
    granularities: tuple[str, ...]
    establishes: tuple[str, ...]
    observed_on: str
    fixture: str
    fixture_sha256: str
    top_level: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self):
        date.fromisoformat(self.observed_on)
        Sha256.parse(self.fixture_sha256)
        path = PurePosixPath(self.fixture)
        if (self.transport != "openrouter" or not all((self.requested_model, self.requested_provider,
                self.reported_model, self.reported_provider, self.establishes))
                or not self.fixture or path.is_absolute() or ".." in path.parts):
            raise ValueError("qualification needs an exact transport, supplier identity and retained fixture")
        json_bytes(dict(self.provider_options))

    def matches(self, *, transport, model, provider, options, response_format, granularities, top_level=None):
        return (transport == self.transport and model == self.reported_model and provider == self.reported_provider
                and json_bytes(options) == json_bytes(dict(self.provider_options))
                and json_bytes(top_level or {}) == json_bytes(dict(self.top_level))
                and response_format == self.response_format and tuple(granularities) == self.granularities)


# `contract` support is declared by ai-transcribe's own request contract with the route
# (ModelCapabilities and native timing for cloud routes, the engine contract for local
# ones) and applied by existing request fields; it rests on no document or fixture.
STATUSES = ("qualified", "contract", "documented", "unsupported", "unknown")
AVAILABLE = ("qualified", "contract")


@dataclass(frozen=True)
class FeatureSupport:
    feature: str
    transport: str
    status: Literal["qualified", "contract", "documented", "unsupported", "unknown"] = "unknown"
    documented: Documented | None = None
    qualifications: tuple[Qualified, ...] = ()
    parameters: Mapping[str, Parameter] = field(default_factory=dict)
    mapping: str | None = None
    output_scope: str | None = None
    affects: tuple[str, ...] = ()
    conflicts: tuple[str, ...] = ()
    note: str = ""

    def __post_init__(self):
        if self.feature not in FEATURES or self.status not in STATUSES:
            raise ValueError("unknown feature or support status")
        if self.transport not in ("openrouter", "openai", "elevenlabs", "local"):
            raise ValueError("unknown transport")
        if self.documented and self.documented.transport != self.transport:
            raise ValueError("documentation cannot cross transports")
        if self.status == "documented" and self.documented is None:
            raise ValueError("documented support needs its source")
        if self.status == "qualified" and (not self.qualifications or self.mapping not in MAPPINGS):
            raise ValueError("qualified support needs a registered mapping and fixture")
        if any(q.transport != self.transport for q in self.qualifications):
            raise ValueError("qualification cannot cross transports")
        if self.qualifications and self.status != "qualified":
            raise ValueError("qualified observations need qualified status")
        if self.status == "contract" and self.documented:
            raise ValueError("contract support rests on the request contract, not a document")

    def to_dict(self):
        data = asdict(self)
        for shape in data["qualifications"]:
            if not shape["top_level"]:
                del shape["top_level"]
        return {**data, "available": self.status in AVAILABLE and self.output_scope != "inline-text"}


@dataclass(frozen=True)
class Claim:
    """What the catalog records of one feature on one route beyond the route's request contract.

    A `qualified` claim rests on the route's retained timing request and names what that request
    establishes; it leaves a route without such a request as its contract describes it.
    """

    feature: str
    status: Literal["qualified", "documented", "unsupported", "unknown"]
    establishes: tuple[str, ...] = ()
    statement: str = ""
    sources: tuple[str, ...] = ()
    observed_on: str | None = None
    parameters: Mapping[str, Parameter] = field(default_factory=dict)
    mapping: str | None = None
    output_scope: str | None = None
    affects: tuple[str, ...] = ()
    conflicts: tuple[str, ...] = ()
    note: str = ""

    def __post_init__(self):
        if self.feature not in FEATURES or self.status not in ("qualified", "documented", "unsupported", "unknown"):
            raise ValueError("unknown feature or claim status")
        if (self.status == "qualified") != bool(self.establishes):
            raise ValueError("a qualified claim, and no other, names what its request establishes")
        if (self.status == "documented") != bool(self.statement or self.sources or self.observed_on):
            raise ValueError("a documented claim, and no other, cites a statement, its sources and their date")


@dataclass(frozen=True)
class Advertised:
    """Features a model page advertises for a route with no retained request-shape qualification."""

    observed_on: str
    features: tuple[str, ...]
    source: str

    def __post_init__(self):
        date.fromisoformat(self.observed_on)
        if not self.features or not set(self.features) <= set(FEATURES) or not self.source.startswith("https://"):
            raise ValueError("an advertisement names known features and the page read")


def _contract(name, transport, supported, **fields):
    return FeatureSupport(name, transport, "contract" if supported else "unsupported", **fields)


def _timing(transport, details):
    """Available timing details; the finest is its output scope."""
    return _contract("timing", transport, details, output_scope=details[-1] if details else None,
                     parameters={"detail": Parameter("enum", values=details)} if details else {})


def cloud_support(candidate):
    backend = candidate.backend
    result = {name: FeatureSupport(name, backend) for name in FEATURES}
    caps = candidate.capabilities
    for name, supported in (("prompt", caps.prompt), ("vocabulary", caps.keywords),
                            ("language", caps.language_hints != 0)):
        result[name] = _contract(name, backend, supported)
    if caps.diarization:
        result["speakers"] = _contract("speakers", backend, True, output_scope="chunk")
    details = tuple(detail for detail in ("segment", "word")
                    if candidate.timing_basis(detail) not in ("chunk-only", "unavailable"))
    result["timing"] = _timing(backend, details)
    def qualification(shape, establishes):
        return Qualified(backend, candidate.model, shape.requested_provider, shape.reported_model,
                         shape.reported_provider, shape.provider_options, shape.response_format,
                         shape.granularities, establishes, shape.observed_on, shape.fixture,
                         shape.fixture_sha256, shape.top_level)

    timing = candidate.structured_timing
    shapes = tuple(shape for shape in (timing, candidate.speaker_timing, candidate.clean_timing) if shape)
    if timing:
        result["timing"] = FeatureSupport("timing", backend, "qualified",
            qualifications=tuple(qualification(shape, ("native-timing",)) for shape in shapes),
            parameters={"detail": Parameter("enum", values=timing.granularities)},
            mapping="openrouter-structured/1", output_scope="word" if "word" in timing.granularities else "segment",
            affects=("words", "segments") if "word" in timing.granularities else ("segments",))
    for claim in candidate.claims:
        fields = dict(parameters=claim.parameters, mapping=claim.mapping, output_scope=claim.output_scope,
                      affects=claim.affects, conflicts=claim.conflicts, note=claim.note)
        if claim.status != "qualified":
            documented = (Documented(backend, claim.statement, claim.sources, claim.observed_on)
                          if claim.status == "documented" else None)
            result[claim.feature] = FeatureSupport(claim.feature, backend, claim.status, documented, **fields)
        elif timing:
            result[claim.feature] = FeatureSupport(claim.feature, backend, "qualified", qualifications=(
                qualification(timing, claim.establishes),), **fields)
    if candidate.speaker_timing:
        existing = result["speakers"].qualifications
        measured = qualification(candidate.speaker_timing, ("labels-present", "chunk-scope"))
        result["speakers"] = FeatureSupport("speakers", backend, "qualified",
            qualifications=(*existing, measured), mapping="openrouter-structured/1", output_scope="chunk",
            affects=("segments", "words"), note="One distinct word label on a two-voice clip; accuracy unmeasured.")
    if candidate.clean_timing:
        fields = result["text_policy"]
        result["text_policy"] = FeatureSupport("text_policy", backend, "qualified",
            qualifications=(qualification(candidate.clean_timing, ("filler-and-event-annotation-removed",)),),
            mapping="openrouter-structured/1", parameters=fields.parameters, affects=fields.affects,
            conflicts=fields.conflicts)
        confidence = result["word_confidence"]
        result["word_confidence"] = FeatureSupport("word_confidence", backend, "qualified",
            qualifications=(*confidence.qualifications, qualification(candidate.clean_timing, ("native-confidence-shape",))),
            mapping="openrouter-structured/1", output_scope="word", note=confidence.note)
    for name, measured in candidate.request_qualifications.items():
        original = result[name]
        result[name] = FeatureSupport(name, backend, "qualified", qualifications=(measured,),
            mapping="openrouter-structured/1", parameters=original.parameters,
            output_scope="inline-text" if name == "sound_events" else original.output_scope,
            affects=original.affects or ("text",), conflicts=original.conflicts,
            note="Inline annotation in transcript text." if name == "sound_events" else "")
    if candidate.advertised:
        for name in candidate.advertised.features:
            if result[name].status in AVAILABLE:
                continue
            result[name] = FeatureSupport(name, backend, "documented",
                Documented(backend, f"The model page advertises {name}; no request-shape qualification is retained.",
                           (candidate.advertised.source,), candidate.advertised.observed_on),
                note="Unavailable until the transport mapping, output shape and tariff are qualified.")
    mapping = DOCUMENTED_HINTS.get(candidate.model) if backend == "openrouter" else None
    if mapping:
        paths = {"prompt": (mapping.prompt,) if mapping.prompt else (), "vocabulary": mapping.vocabulary}
        for feature, path in paths.items():
            if path and result[feature].status not in (*AVAILABLE, "documented"):
                wire = ".".join(("provider", "options", mapping.provider, *path))
                result[feature] = FeatureSupport(feature, backend, mapping.status, Documented(
                    backend, f"The supplier option {wire} is documented for transcription.",
                    (mapping.source,), mapping.observed_on), affects=("text",),
                    note="Requires a qualified request shape, supplier and tariff.")
    return result


def local_support(candidate):
    """Local engines take one language and neither prompt, vocabulary nor speakers; timing is native or absent."""
    result = {name: FeatureSupport(name, "local") for name in FEATURES}
    details = tuple(detail for detail in ("segment", "word") if getattr(candidate, detail + "_timing") == "native")
    result["timing"] = _timing("local", details)
    result["language"] = _contract("language", "local", True)
    for name in ("prompt", "vocabulary", "speakers"):
        result[name] = _contract(name, "local", False)
    if candidate.engine == "faster-whisper":
        result["word_confidence"] = FeatureSupport("word_confidence", "local", "contract", output_scope="word",
            note="The packaged worker retains each engine-timed word's native probability; uncalibrated.")
    return result


def support_matrix():
    from . import cloud_candidates, LOCAL_CANDIDATES
    return {**{f"{r.backend}:{r.model}": {k: v.to_dict() for k, v in r.features.items()} for r in cloud_candidates()},
            **{f"local:{r.engine}:{r.model}": {k: v.to_dict() for k, v in r.features.items()} for r in LOCAL_CANDIDATES}}
