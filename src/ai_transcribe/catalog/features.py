"""Transport-specific feature claims and exact retained request qualifications."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import date
from pathlib import PurePosixPath
from typing import Literal, Mapping

from ..domain import Sha256, json_bytes

FEATURES = ("speakers", "sound_events", "text_policy", "seed", "word_confidence",
            "timing", "language", "vocabulary", "prompt")
MODES = ("require", "prefer", "optional")
MAPPINGS = ("openrouter-structured/1", "openai-multipart/1", "local-native/1")
SCRIBE_DOC = "https://openrouter.ai/blog/announcements/elevenlabs-on-openrouter/"
# Features an OpenRouter model page advertises for a route with no retained request-shape
# qualification, and the date the page was read.
ADVERTISED = {
    "mistralai/voxtral-mini-transcribe-3-0": ("2026-10-21", ("timing", "speakers", "vocabulary")),
    "mistralai/voxtral-small-transcribe-3-0": ("2026-10-21", ("timing", "speakers", "vocabulary")),
    "assemblyai/universal-3-6-pro": ("2026-10-21", ("timing", "prompt", "vocabulary")),
    "x-ai/grok-stt-2.0": ("2026-11-10", ("timing", "speakers")),
    "nvidia/nemotron-3.5-transcribe": ("2026-11-10", ("speakers", "prompt", "vocabulary")),
    "moondream/parakeet-ultra": ("2026-11-10", ("timing",)),
}


@dataclass(frozen=True)
class Documented:
    transport: str
    statement: str
    sources: tuple[str, ...]
    observed_on: str

    def __post_init__(self):
        date.fromisoformat(self.observed_on)
        if self.transport not in ("openrouter", "openai", "local") or not self.statement or not self.sources:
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
    response_format: str
    granularities: tuple[str, ...]
    establishes: tuple[str, ...]
    observed_on: str
    fixture: str
    fixture_sha256: str

    def __post_init__(self):
        date.fromisoformat(self.observed_on)
        Sha256.parse(self.fixture_sha256)
        path = PurePosixPath(self.fixture)
        if (self.transport != "openrouter" or not all((self.requested_model, self.requested_provider,
                self.reported_model, self.reported_provider, self.establishes, self.response_format))
                or not self.fixture or path.is_absolute() or ".." in path.parts):
            raise ValueError("qualification needs an exact transport, supplier identity and retained fixture")
        json_bytes(dict(self.provider_options))

    def matches(self, *, transport, model, provider, options, response_format, granularities):
        return (transport == self.transport and model == self.reported_model and provider == self.reported_provider
                and json_bytes(options) == json_bytes(dict(self.provider_options))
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
        if self.transport not in ("openrouter", "openai", "local"):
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
        return {**asdict(self), "available": self.status in AVAILABLE}


def _contract(name, transport, supported, **fields):
    return FeatureSupport(name, transport, "contract" if supported else "unsupported", **fields)


def _timing(transport, details):
    """Timing with its native details; the finest is its output scope."""
    return _contract("timing", transport, details, output_scope=details[-1] if details else None,
                     parameters={"detail": Parameter("enum", values=details)} if details else {})


def cloud_support(candidate):
    backend, model = candidate.backend, candidate.model
    result = {name: FeatureSupport(name, backend) for name in FEATURES}
    caps = candidate.capabilities
    for name, supported in (("prompt", caps.prompt), ("vocabulary", caps.keywords),
                            ("language", caps.language_hints != 0)):
        result[name] = _contract(name, backend, supported)
    if caps.diarization:
        result["speakers"] = _contract("speakers", backend, True, output_scope="chunk")
    details = tuple(detail for detail in ("segment", "word") if candidate.supports_timing(detail))
    result["timing"] = _timing(backend, details)
    timing = candidate.structured_timing
    if timing:
        q = Qualified(backend, model, timing.requested_provider, timing.reported_model, timing.reported_provider,
            timing.provider_options, timing.response_format, timing.granularities, ("native-timing",),
            timing.observed_on, timing.fixture, timing.fixture_sha256)
        result["timing"] = FeatureSupport("timing", backend, "qualified", qualifications=(q,),
            parameters={"detail": Parameter("enum", values=timing.granularities)},
            mapping="openrouter-structured/1", output_scope="word", affects=("words", "segments"))
        if model == "microsoft/mai-transcribe-2":
            result["speakers"] = FeatureSupport("speakers", backend, "qualified", qualifications=(
                Qualified(**{**asdict(q), "establishes": ("labels-present", "chunk-scope")}),),
                mapping="openrouter-structured/1", output_scope="chunk", affects=("segments", "words"))
        elif model.startswith("elevenlabs/"):
            result["word_confidence"] = FeatureSupport("word_confidence", backend, "qualified", qualifications=(
                Qualified(**{**asdict(q), "establishes": ("native-confidence-shape",)}),),
                mapping="openrouter-structured/1", output_scope="word", note="Native uncalibrated field; sidecar extraction is separate.")
    if model.startswith("elevenlabs/"):
        for name, params, statement in (
            ("speakers", {"max_speakers": Parameter("int", 1, 32)}, "diarize and num_speakers are listed for this transport"),
            ("sound_events", {}, "tag_audio_events is listed; a reliable event discriminator is unqualified"),
            ("seed", {"value": Parameter("int", 0, 2147483647)}, "seed is a best-effort request control"),
        ):
            result[name] = FeatureSupport(name, backend, "documented",
                Documented(backend, statement, (SCRIBE_DOC,), "2026-10-13"), parameters=params,
                output_scope="chunk" if name == "speakers" else None,
                affects=("text", "words", "segments"), note="Combined request shape and tariff need qualification.")
        result["vocabulary"] = FeatureSupport("vocabulary", backend, "unsupported", note="Direct-only keyterms is not an OpenRouter control.")
        result["text_policy"] = FeatureSupport("text_policy", backend,
            note="Medical clean policy is unverified on this transport." if model.endswith("medical") else
                 "Clean policy requires an effect fixture.",
            parameters={"value": Parameter("enum", values=("verbatim", "clean"))}, conflicts=("sound_events",))
        if not model.endswith("medical"):
            result["text_policy"] = FeatureSupport("text_policy", backend, "documented",
                Documented(backend, "no_verbatim is listed for this transport", (SCRIBE_DOC,), "2026-10-13"),
                parameters={"value": Parameter("enum", values=("clean",))},
                affects=("text", "words", "segments"), conflicts=("sound_events",),
                note="Effect and combined tariff are unqualified.")
    if backend == "openrouter" and model in ADVERTISED:
        observed_on, names = ADVERTISED[model]
        for name in names:
            result[name] = FeatureSupport(name, backend, "documented",
                Documented(backend, f"The model page advertises {name}; no request-shape qualification is retained.",
                           (f"https://openrouter.ai/{model}",), observed_on),
                note="Unavailable until the transport mapping, output shape and tariff are qualified.")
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
