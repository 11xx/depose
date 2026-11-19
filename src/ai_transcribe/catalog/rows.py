"""The typed objects a catalog is read into."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date
from pathlib import PurePosixPath
from typing import NamedTuple

from ..domain import Sha256, json_bytes
from .features import Advertised, Claim, FeatureSupport, Qualified, cloud_support, local_support


@dataclass(frozen=True)
class ModelCapabilities:
    """Verified request features; false or zero means unsupported or unknown."""

    prompt: bool = False
    keywords: bool = False
    language_hints: int | None = 0
    formatting_prompt: bool = False
    timestamps: bool = False
    diarization: bool = False
    segment_timing_from_words: bool = False


@dataclass(frozen=True)
class MediaPolicy:
    """Declared media contract plus a conservative recovery encoding."""

    copy_codecs: frozenset[str]
    # Upload cap for one chunk, whether stream-copied or re-encoded.
    max_chunk_bytes: int
    safe_codec: str
    safe_extension: str
    safe_segment_format: str
    safe_codec_args: tuple[str, ...]
    # Data rate of the safe encoding, which sizes re-encoded chunks.
    safe_bytes_per_second: int
    copy_webm_opus: bool = False

    @property
    def max_safe_chunk_seconds(self) -> int:
        return self.max_chunk_bytes // self.safe_bytes_per_second


@dataclass(frozen=True)
class StructuredTimingQualification:
    requested_model: str
    requested_provider: str
    response_format: str
    granularities: tuple[str, ...]
    reported_model: str
    reported_provider: str
    observed_on: str
    fixture: str
    fixture_sha256: str
    provider_options: Mapping[str, object] = field(default_factory=dict)
    top_level: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self):
        date.fromisoformat(self.observed_on)
        Sha256.parse(self.fixture_sha256)
        path = PurePosixPath(self.fixture)
        if (self.response_format != "verbose_json" or not self.granularities
                or len(set(self.granularities)) != len(self.granularities)
                or not set(self.granularities) <= {"word", "segment"}
                or not all(isinstance(value, str) and value.strip() for value in
                           (self.requested_model, self.requested_provider, self.reported_model, self.reported_provider))
                or not self.fixture or path.is_absolute() or ".." in path.parts):
            raise ValueError("invalid structured timing qualification")

    def admits(self, options: Mapping[str, object], *, top_level=None) -> bool:
        """Whether a request forwarding these provider options has the qualified shape."""
        return (json_bytes(dict(options)) == json_bytes(dict(self.provider_options))
                and json_bytes(top_level or {}) == json_bytes(dict(self.top_level)))


@dataclass(frozen=True)
class ShutdownAnnouncement:
    announced_on: str
    shutdown_on: str
    observed_on: str
    service: str
    source: str

    def __post_init__(self):
        for value in (self.announced_on, self.shutdown_on, self.observed_on):
            date.fromisoformat(value)
        if self.shutdown_on < self.announced_on:
            raise ValueError("shutdown must follow its announcement")


@dataclass(frozen=True)
class Promotion:
    """A rate below the standard one, charged through `last_day`."""

    usd_per_1000min: float
    last_day: str
    # The documents that state the rate and its last day.
    sources: tuple[str, ...]
    observed_on: str

    def __post_init__(self):
        if date.fromisoformat(self.observed_on) > date.fromisoformat(self.last_day):
            raise ValueError("a promotion is observed no later than its last day")
        if not self.sources or not all(source.startswith("https://") for source in self.sources):
            raise ValueError("a promotion cites the documents that state its rate and its last day")
        if not self.usd_per_1000min >= 0:
            raise ValueError("a promotion has a nonnegative rate")


class Rate(NamedTuple):
    """The price charged for a route on one day, with the observation it rests on."""

    usd_per_1000min: float | None
    observed_on: str
    sources: tuple[str, ...]
    promotion: Promotion | None


@dataclass(frozen=True)
class ContentPreference:
    """A measured preference for a known source observation under a recorded comparison."""

    source: str
    observed_on: str
    language: str | None = None
    singing_share: float | None = None
    music_share: float | None = None

    def __post_init__(self):
        date.fromisoformat(self.observed_on)
        if (not self.source or self.language is not None and not self.language.strip()
                or all(v is None for v in (self.language, self.singing_share, self.music_share))
                or any(v is not None and (type(v) not in (int, float) or not 0 < v <= 1)
                       for v in (self.singing_share, self.music_share))):
            raise ValueError("Content preference needs a source and observed conditions")


@dataclass(frozen=True)
class ModelCandidate:
    backend: str
    model: str
    label: str
    # The price as its sources state it, with its provenance.
    price: str
    aa_wer: str
    # Benchmark speed factor (audio seconds per wall-clock second) used by
    # --sort speed; None means unranked and sorts last.
    speed_factor: float | None
    note: str
    capabilities: ModelCapabilities
    media_policy: MediaPolicy
    # Use-case leanings, keyed by the catalog's use cases. Positive favors the
    # model for that use case, negative counts against it, absent means
    # unobserved. Dated quality observations, evidence capabilities or a dated
    # routing choice justify each, as use_case_note states. The highest positive
    # leaning designates the model --for selects; eligibility still applies to it.
    use_cases: Mapping[str, int] = field(default_factory=dict)
    use_case_note: str = ""
    # Standard price in USD per 1000 audio minutes, the rate routes are ranked,
    # sorted and listed by. None when the model bills per token with no clean
    # per-minute figure (e.g. diarization).
    usd_per_1000min: float | None = None
    # OpenRouter routes only: whether the model has a ZDR-flagged endpoint per
    # https://openrouter.ai/api/v1/endpoints/zdr. None means not applicable
    # (OpenAI direct). Workspaces with ZDR enforcement get HTTP 404 from
    # non-ZDR routes; the CLI then falls back to the next candidate.
    zdr: bool | None = None
    structured_timing: StructuredTimingQualification | None = None
    speaker_timing: StructuredTimingQualification | None = None
    clean_timing: StructuredTimingQualification | None = None
    request_qualifications: Mapping[str, Qualified] = field(default_factory=dict)
    price_observed_on: str = field(kw_only=True)
    price_sources: tuple[str, ...] = ()
    public_quote: Mapping[str, object] | None = None
    explicit_only: bool = False
    promotion: Promotion | None = None
    shutdown: ShutdownAnnouncement | None = None
    timing_qualification_attempt: Mapping[str, object] = field(default_factory=dict)
    auto_requires_language_hint: bool = False
    language_hint_observation: Mapping[str, object] = field(default_factory=dict)
    claims: tuple[Claim, ...] = ()
    advertised: Advertised | None = None
    content_preferences: tuple[ContentPreference, ...] = ()
    features: Mapping[str, FeatureSupport] = field(init=False, repr=False)

    def __post_init__(self):
        date.fromisoformat(self.price_observed_on)
        if self.promotion is not None and not (
                self.usd_per_1000min is not None and self.promotion.usd_per_1000min < self.usd_per_1000min):
            raise ValueError("a promotion undercuts a standard price")
        if self.auto_requires_language_hint:
            date.fromisoformat(self.language_hint_observation["observed_on"])
            if not self.language_hint_observation.get("languages_tested") or not self.language_hint_observation.get("provider"):
                raise ValueError("a language-hint constraint needs an attributed observation")
        object.__setattr__(self, "features", cloud_support(self))
        if any(key != value.feature or value.transport != self.backend for key, value in self.features.items()):
            raise ValueError("feature descriptors must match the route transport and key")
        if any(shape and (self.backend != "openrouter" or shape.requested_model != self.model)
               for shape in (self.structured_timing, self.speaker_timing, self.clean_timing)):
            raise ValueError("structured timing qualification must name its OpenRouter model")

    def rate_on(self, day: str) -> Rate:
        """The price charged on `day`: the promotion's through its last day, the standard one after it."""
        promotion = self.promotion
        try:
            promoted = promotion is not None and date.fromisoformat(day) <= date.fromisoformat(promotion.last_day)
        except (TypeError, ValueError):
            promoted = False
        if promoted:
            return Rate(promotion.usd_per_1000min, promotion.observed_on, promotion.sources, promotion)
        return Rate(self.usd_per_1000min, self.price_observed_on, self.price_sources, None)

    def supports_timing(self, detail: str, options: Mapping[str, object] | None = None) -> bool:
        """Whether the route returns native `detail` timing; `options` are the provider options a request forwards."""
        if self.backend == "openrouter":
            qualification = self.structured_timing
            return (qualification is not None and detail in qualification.granularities
                    and (options is None or qualification.admits(options)))
        if detail == "segment" and self.capabilities.segment_timing_from_words:
            return False
        return self.capabilities.timestamps or detail == "segment" and self.capabilities.diarization

    def timing_basis(self, detail: str, options: Mapping[str, object] | None = None) -> str:
        if self.supports_timing(detail, options):
            return "native"
        if (detail == "segment" and self.capabilities.segment_timing_from_words
                and self.supports_timing("word", options)):
            return "cloud-word-derived"
        return "chunk-only" if detail == "segment" else "unavailable"


@dataclass(frozen=True)
class Preset:
    name: str
    summary: str
    candidates: tuple[ModelCandidate, ...]


@dataclass(frozen=True)
class GPUMemoryRequirement:
    compute_type: str
    peak_mb: int
    provenance: str
    basis: str
    units: str = "MiB"


@dataclass(frozen=True)
class LocalStageCandidate:
    engine: str
    model: str
    gpu_memory: tuple[GPUMemoryRequirement, ...]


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
    gpu_memory: tuple[GPUMemoryRequirement, ...] = field(kw_only=True)
    stages: tuple[LocalStageCandidate, ...] = ()
    auto_select: bool = True
    features: dict[str, FeatureSupport] = field(default_factory=dict)
    content_preferences: tuple[ContentPreference, ...] = ()

    def __post_init__(self):
        if not self.features:
            object.__setattr__(self, "features", local_support(self))
        if any(key != value.feature or value.transport != "local" for key, value in self.features.items()):
            raise ValueError("local feature descriptors must match their key and transport")


@dataclass(frozen=True)
class Aligner:
    """The local forced aligner and the memory its one compute type needs.

    `memory` is the peak measured on an input of `reference_seconds`; `variable_memory_mb` is
    the part of that peak which grows with the input.
    """

    model: str
    reference_seconds: float
    variable_memory_mb: int
    memory: GPUMemoryRequirement

    def __post_init__(self):
        if not 0 < self.variable_memory_mb <= self.memory.peak_mb or not self.reference_seconds > 0:
            raise ValueError("the aligner's variable memory is part of its measured peak")


@dataclass(frozen=True)
class Catalog:
    """Everything the catalog knows, as read from one data file."""

    snapshot_date: str
    use_cases: tuple[str, ...]
    use_case_aliases: Mapping[str, str]
    presets: Mapping[str, Preset]
    # The route a special mode names, by mode.
    special: Mapping[str, ModelCandidate]
    # Rows no preset or special mode names, selectable by exact model or designation.
    listed: tuple[ModelCandidate, ...]
    local: tuple[LocalCandidate, ...]
    unclassified_local_memory: tuple[GPUMemoryRequirement, ...]
    aligner: Aligner
    # Lines printed under the model table.
    table_notes: tuple[str, ...]
    dynamic_media: MediaPolicy | None = None
    dictation_routes: tuple[str, ...] = ()
    evidence_routes: tuple[str, ...] = ()
