from __future__ import annotations

import re
import textwrap
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from datetime import date
from pathlib import PurePosixPath

from ..domain import Sha256, json_bytes
from .features import FeatureSupport, cloud_support


PRESET_SNAPSHOT_DATE = "2026-11-10"
OPENROUTER_PRICE_SOURCE = "https://openrouter.ai/api/v1/models?output_modalities=transcription"
OPENAI_PRICE_SOURCE = "https://developers.openai.com/api/docs/pricing"


@dataclass(frozen=True)
class ModelCapabilities:
    """Verified request features; false or zero means unsupported or unknown."""

    prompt: bool = False
    keywords: bool = False
    language_hints: int | None = 0
    formatting_prompt: bool = False
    timestamps: bool = False
    diarization: bool = False


# Each use case designates one catalog model, the candidate with its unique highest
# positive leaning; --for selects that model the way an explicit --model does.
USE_CASES = ("technical", "verbatim", "readable", "evidence", "medical")
USE_CASE_ALIASES = {"tech": "technical"}
USE_CASE_CHOICES = (*USE_CASES, *USE_CASE_ALIASES)


def canonical_use_case(value: str | None) -> str | None:
    return USE_CASE_ALIASES.get(value, value)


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

    @property
    def max_safe_chunk_seconds(self) -> int:
        return self.max_chunk_bytes // self.safe_bytes_per_second


MIB = 1024 * 1024
OPENAI_MEDIA_POLICY = MediaPolicy(
    copy_codecs=frozenset({"aac", "mp3"}),
    max_chunk_bytes=25 * MIB,
    safe_codec="aac",
    safe_extension="m4a",
    safe_segment_format="mp4",
    safe_codec_args=("-ac", "1", "-ar", "16000", "-c:a", "aac", "-b:a", "64k"),
    safe_bytes_per_second=64_000 // 8,
)
# AAC is re-encoded: MAI, the DeepInfra Voxtral routes, and Qwen3 ASR Flash
# reject M4A through OpenRouter.
OPENROUTER_MEDIA_POLICY = MediaPolicy(
    copy_codecs=frozenset({"opus", "vorbis", "mp3", "flac"}),
    max_chunk_bytes=10 * MIB,
    safe_codec="opus",
    safe_extension="ogg",
    safe_segment_format="ogg",
    safe_codec_args=("-ac", "1", "-ar", "16000", "-c:a", "libopus", "-b:a", "32k"),
    safe_bytes_per_second=32_000 // 8,
)
# AssemblyAI and Meta accept only RIFF/WAVE through OpenRouter. Uncompressed
# 16 kHz mono fills the conservative 10 MiB cap in about five minutes.
OPENROUTER_WAV_MEDIA_POLICY = MediaPolicy(
    copy_codecs=frozenset({"pcm_s16le"}),
    max_chunk_bytes=10 * MIB,
    safe_codec="pcm_s16le",
    safe_extension="wav",
    safe_segment_format="wav",
    safe_codec_args=("-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le"),
    safe_bytes_per_second=16_000 * 2,
)
# AssemblyAI answers 413 above about 3.75 MB of WAV (3.74 MB accepted, 4.0 MB
# rejected), so its chunks stop near two minutes.
OPENROUTER_ASSEMBLYAI_MEDIA_POLICY = replace(OPENROUTER_WAV_MEDIA_POLICY, max_chunk_bytes=7 * MIB // 2)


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

    def admits(self, options: Mapping[str, object]) -> bool:
        """Whether a request forwarding these provider options has the qualified shape."""
        return json_bytes(dict(options)) == json_bytes(dict(self.provider_options))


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


WHISPER_SHUTDOWN = ShutdownAnnouncement(
    "2026-08-26", "2027-02-26", "2026-10-05", "OpenAI API",
    "https://developers.openai.com/api/docs/deprecations")


@dataclass(frozen=True)
class ModelCandidate:
    backend: str
    model: str
    label: str
    price: str
    aa_wer: str
    speed: str
    # Benchmark speed factor (audio seconds per wall-clock second) used by
    # --sort speed; None means unranked and sorts last.
    speed_factor: float | None
    note: str
    capabilities: ModelCapabilities
    media_policy: MediaPolicy
    # Use-case leanings, keyed by USE_CASES. Positive favors the model for that
    # use case, negative counts against it, absent means unobserved. Dated
    # quality observations, evidence capabilities or a dated routing choice
    # justify each, as use_case_note states. The highest positive leaning
    # designates the model --for selects; eligibility still applies to it.
    use_cases: Mapping[str, int] = field(default_factory=dict)
    use_case_note: str = ""
    # Comparable price in USD per 1000 audio minutes, for the --list-presets
    # table. None when the model bills per token with no clean per-minute
    # figure (e.g. diarization). The verbose `price` field keeps provenance.
    usd_per_1000min: float | None = None
    # OpenRouter routes only: whether the model has a ZDR-flagged endpoint per
    # https://openrouter.ai/api/v1/endpoints/zdr. None means not applicable
    # (OpenAI direct). Workspaces with ZDR enforcement get HTTP 404 from
    # non-ZDR routes; the CLI then falls back to the next candidate.
    zdr: bool | None = None
    structured_timing: StructuredTimingQualification | None = None
    price_observed_on: str = "2026-10-02"
    price_sources: tuple[str, ...] = ()
    shutdown: ShutdownAnnouncement | None = None
    timing_qualification_attempt: Mapping[str, object] = field(default_factory=dict)
    auto_requires_language_hint: bool = False
    language_hint_observation: Mapping[str, object] = field(default_factory=dict)
    features: Mapping[str, FeatureSupport] = field(init=False, repr=False)

    def __post_init__(self):
        date.fromisoformat(self.price_observed_on)
        if self.auto_requires_language_hint:
            date.fromisoformat(self.language_hint_observation["observed_on"])
            if not self.language_hint_observation.get("languages_tested") or not self.language_hint_observation.get("provider"):
                raise ValueError("a language-hint constraint needs an attributed observation")
        object.__setattr__(self, "features", cloud_support(self))
        if any(key != value.feature or value.transport != self.backend for key, value in self.features.items()):
            raise ValueError("feature descriptors must match the route transport and key")
        if self.structured_timing is not None and (
                self.backend != "openrouter" or self.structured_timing.requested_model != self.model):
            raise ValueError("structured timing qualification must name its OpenRouter model")

    def supports_timing(self, detail: str, options: Mapping[str, object] | None = None) -> bool:
        """Whether the route returns native `detail` timing; `options` are the provider options a request forwards."""
        if self.backend == "openrouter":
            qualification = self.structured_timing
            return (qualification is not None and detail in qualification.granularities
                    and (options is None or qualification.admits(options)))
        return self.capabilities.timestamps or detail == "segment" and self.capabilities.diarization


@dataclass(frozen=True)
class Preset:
    name: str
    summary: str
    candidates: tuple[ModelCandidate, ...]


OPENAI_GPT_TRANSCRIBE = ModelCandidate(
    backend="openai",
    model="gpt-transcribe",
    label="OpenAI GPT Transcribe",
    price="$0.0045/min; $4.50/1000 min",
    aa_wer="3.31%",
    speed="~44x",
    speed_factor=44.1,
    note="High-accuracy OpenAI direct transcription with context, keyword, and language hints.",
    capabilities=ModelCapabilities(prompt=True, keywords=True, language_hints=None, formatting_prompt=True),
    media_policy=OPENAI_MEDIA_POLICY,
    use_cases={"technical": 1, "readable": 1, "verbatim": -1},
    use_case_note=(
        "2026-08-07, one tech interview against MAI-Transcribe 1.5: kept product and person "
        "names (Sol, Tailscale, xAI, Theo, 'open weight') the other route lost, and "
        "normalized disfluencies. Mis-split one sentence boundary. 2026-10-22, one "
        "140-minute AI and developer-tools podcast: third behind MAI-Transcribe 2 and "
        "Scribe v2, with fluent substitutions of another model or company (Opus as "
        "OpenAI, Sol as Sonnet) and dropped short turns. See docs/stt-technical-2026-10-22.md."
    ),
    usd_per_1000min=4.5,
    price_observed_on="2026-10-05",
    price_sources=(OPENAI_PRICE_SOURCE,),
)

OPENAI_GPT4O_MINI = ModelCandidate(
    backend="openai",
    model="gpt-4o-mini-transcribe-2025-12-15",
    label="OpenAI GPT-4o Mini Transcribe",
    price="~$3/1000 min benchmark estimate; $1.25/$5 per 1M input/output tokens",
    aa_wer="4.47%",
    speed="~50x",
    speed_factor=49.6,
    note="OpenAI direct fallback with the best cost/speed balance in the 4o family.",
    capabilities=ModelCapabilities(prompt=True, language_hints=1, formatting_prompt=True),
    media_policy=OPENAI_MEDIA_POLICY,
    usd_per_1000min=3.0,
    price_observed_on="2026-10-05",
    price_sources=(OPENAI_PRICE_SOURCE,),
)

OPENAI_GPT4O = ModelCandidate(
    backend="openai",
    model="gpt-4o-transcribe",
    label="OpenAI GPT-4o Transcribe",
    price="~$6/1000 min benchmark estimate; $2.50/$10 per 1M input/output tokens",
    aa_wer="3.96%",
    speed="~36x",
    speed_factor=36.1,
    note="Best OpenAI direct plain-transcription fallback.",
    capabilities=ModelCapabilities(prompt=True, language_hints=1, formatting_prompt=True),
    media_policy=OPENAI_MEDIA_POLICY,
    usd_per_1000min=6.0,
    price_observed_on="2026-10-05",
    price_sources=(OPENAI_PRICE_SOURCE,),
)

OPENAI_WHISPER_1 = ModelCandidate(
    backend="openai",
    model="whisper-1",
    label="OpenAI Whisper 1",
    price="$0.006/min",
    aa_wer="not preferred for quality",
    speed="medium",
    speed_factor=None,
    note="Native segment and word timing through the OpenAI adapter.",
    capabilities=ModelCapabilities(prompt=True, language_hints=1, timestamps=True),
    media_policy=OPENAI_MEDIA_POLICY,
    usd_per_1000min=6.0,
    price_observed_on="2026-10-05",
    price_sources=("https://developers.openai.com/api/docs/models/whisper-1",),
    shutdown=WHISPER_SHUTDOWN,
)

OPENAI_GPT4O_DIARIZE = ModelCandidate(
    backend="openai",
    model="gpt-4o-transcribe-diarize",
    label="OpenAI GPT-4o Transcribe Diarize",
    price="$2.50/$10 per 1M input/output tokens",
    aa_wer="4o-family",
    speed="medium",
    speed_factor=None,
    note="Used only when speaker diarization is requested.",
    capabilities=ModelCapabilities(diarization=True),
    media_policy=OPENAI_MEDIA_POLICY,
)

OPENROUTER_MAI_2 = ModelCandidate(
    backend="openrouter",
    model="microsoft/mai-transcribe-2",
    label="Microsoft MAI-Transcribe 2",
    price="2026-10-05: promotional $0.10/audio hour; ~$1.666667/1000 min",
    aa_wer="2.04%",
    speed="~374x",
    speed_factor=373.9,
    note="Lowest AA-WER, fastest, and cheapest MAI route; ZDR-eligible (Azure).",
    capabilities=ModelCapabilities(language_hints=1, diarization=True),
    media_policy=OPENROUTER_MEDIA_POLICY,
    use_cases={"technical": 2, "verbatim": 2},
    use_case_note=(
        "2026-10-19 routing choice, not a verbatim observation of this model: preferred "
        "over MAI-Transcribe 1.5 as cheaper (~$1.67 promotional vs $6/1000 min), faster "
        "(~374x vs ~195x) and lower in AA-WER (2.04% vs 2.38%), catalog figures observed "
        "2026-10-05. 2026-10-22, one 140-minute AI and developer-tools podcast against "
        "Scribe v2, GPT Transcribe and local large-v3: first in blind range judgments and "
        "in a whole-recording token consensus, with the fewest technical tokens no other "
        "source supports (1.3% vs about 4%). Its slips stay local (Soul for Sol). See "
        "docs/stt-technical-2026-10-22.md."
    ),
    zdr=True,
    usd_per_1000min=5 / 3,
    price_observed_on="2026-10-05",
    price_sources=(OPENROUTER_PRICE_SOURCE, "https://microsoft.ai/models/mai-transcribe-2/"),
    structured_timing=StructuredTimingQualification(
        requested_model="microsoft/mai-transcribe-2", requested_provider="azure",
        response_format="verbose_json", granularities=("segment", "word"),
        reported_model="microsoft/mai-transcribe-2-20260903", reported_provider="Azure",
        observed_on="2026-10-06", fixture="tests/fixtures/cloud/mai-qualification-2026-10-06.json",
        fixture_sha256="46e40a632f98934a47722141b31a89433eb9f03def75267ae171d3af8af80a66",
        provider_options={"azure": {"diarization": {"enabled": True}}},
    ),
    timing_qualification_attempt={
        "status": "unavailable", "reason": "http-429", "observed_on": "2026-10-05",
        "requested_model": "microsoft/mai-transcribe-2", "requested_provider": "azure",
        "response_format": "verbose_json", "granularities": ("segment", "word"),
        "reported_model": None, "reported_provider": None,
        "fixture": "tests/fixtures/cloud/mai-qualification-429.json",
        "fixture_sha256": "c11bb39d70e0a56bd60f98f54c2405a3854daa5b0c5f861aedd4c4278781bf73",
    },
)

OPENROUTER_MAI = ModelCandidate(
    backend="openrouter",
    model="microsoft/mai-transcribe-1.5",
    label="Microsoft MAI-Transcribe 1.5",
    price="$0.36/hour; $6/1000 min",
    aa_wer="2.38%",
    speed="~195x",
    speed_factor=194.6,
    note=(
        "Older MAI generation; MAI-Transcribe 2 is cheaper, faster and lower in AA-WER. "
        "ZDR-eligible (Azure)."
    ),
    capabilities=ModelCapabilities(language_hints=1),
    media_policy=OPENROUTER_MEDIA_POLICY,
    use_cases={"technical": -1},
    use_case_note=(
        "2026-08-07, one tech interview against GPT Transcribe: kept hesitations and "
        "parsed a sentence boundary the other route mis-split, but homophoned product "
        "and person names ('Saul', 'open wait', 'tail scaled') and truncated a sentence."
    ),
    zdr=True,
    usd_per_1000min=6.0,
    price_observed_on="2026-10-05",
    price_sources=(OPENROUTER_PRICE_SOURCE,),
)

# Azure MAI hides container and size failures behind a generic HTTP 400, so
# these routes treat 400 as a media rejection. Observed on both models.
AZURE_MAI_MODELS = frozenset({OPENROUTER_MAI_2.model, OPENROUTER_MAI.model})

OPENROUTER_VOXTRAL_SMALL = ModelCandidate(
    backend="openrouter",
    model="mistralai/voxtral-small-24b-2507-stt",
    label="Mistral Voxtral Small 24B STT",
    price="$0.003/min; $3/1000 min on OpenRouter, $4/1000 min in AA benchmark",
    aa_wer="2.77%",
    speed="~65x",
    speed_factor=64.7,
    note=(
        "Open-weight Voxtral Small served by DeepInfra; AA measured Mistral's own API. Without "
        "a language hint it returned French speech in English on 2026-10-02. ZDR-eligible "
        "(DeepInfra)."
    ),
    capabilities=ModelCapabilities(language_hints=1),
    media_policy=OPENROUTER_MEDIA_POLICY,
    zdr=True,
    usd_per_1000min=3.0,
    price_observed_on="2026-10-05",
    price_sources=(OPENROUTER_PRICE_SOURCE,),
    auto_requires_language_hint=True,
    language_hint_observation={"observed_on": "2026-10-02", "languages_tested": ["fr"],
                               "provider": "DeepInfra", "outcome": "Unhinted French speech returned in English"},
)

OPENROUTER_VOXTRAL = ModelCandidate(
    backend="openrouter",
    model="mistralai/voxtral-mini-transcribe",
    label="Mistral Voxtral Mini Transcribe 2",
    price="$0.003/min; $3/1000 min on OpenRouter and in AA benchmark",
    aa_wer="3.59%",
    speed="~81x",
    speed_factor=80.6,
    note=(
        "Voxtral fallback; OpenRouter serves voxtral-mini-transcribe-2602, AA's Voxtral Mini "
        "Transcribe 2. ZDR-eligible through Mistral's EU endpoint ($3.30/1000 min)."
    ),
    capabilities=ModelCapabilities(language_hints=1),
    media_policy=OPENROUTER_MEDIA_POLICY,
    zdr=True,
    usd_per_1000min=3.0,
    price_observed_on="2026-10-05",
    price_sources=(OPENROUTER_PRICE_SOURCE,),
)

OPENROUTER_PARAKEET = ModelCandidate(
    backend="openrouter",
    model="nvidia/parakeet-tdt-0.6b-v3",
    label="NVIDIA Parakeet TDT 0.6B v3",
    price="$1.00/1000 min on Prime Intellect; $1.50 on Together; budget estimate uses the highest listed rate",
    aa_wer="4.5%",
    speed="~656x",
    speed_factor=655.5,
    note=(
        "Fastest route AA measures in this catalog; AA measured Together direct, not "
        "OpenRouter, on 2026-11-10. ZDR-eligible (Prime Intellect, Together)."
    ),
    capabilities=ModelCapabilities(language_hints=1),
    media_policy=OPENROUTER_MEDIA_POLICY,
    zdr=True,
    usd_per_1000min=1.5,
    price_observed_on="2026-11-10",
    price_sources=(OPENROUTER_PRICE_SOURCE,
                   "https://openrouter.ai/api/v1/models/nvidia/parakeet-tdt-0.6b-v3/endpoints"),
)

OPENROUTER_WHISPER_TURBO = ModelCandidate(
    backend="openrouter",
    model="openai/whisper-large-v3-turbo",
    label="OpenAI Whisper Large V3 Turbo via OpenRouter",
    price="$0.1998/1000 min on OpenRouter; $0.666667/1000 min on Groq",
    aa_wer="4.62%",
    speed="~131x",
    speed_factor=131.5,
    note=(
        "Cheapest broadly usable OpenRouter route; OpenRouter served every 2026-10-02 request "
        "from DeepInfra at $0.20/1000 min, while AA measured Groq. ZDR-eligible (both)."
    ),
    capabilities=ModelCapabilities(language_hints=1),
    media_policy=OPENROUTER_MEDIA_POLICY,
    zdr=True,
    usd_per_1000min=0.1998,
    price_observed_on="2026-10-05",
    price_sources=(OPENROUTER_PRICE_SOURCE,),
)


def _openrouter_candidate(
    model: str,
    label: str,
    usd_per_1000min: float,
    zdr: bool,
    note: str,
    *,
    price: str | None = None,
    aa_wer: str = "unranked",
    speed_factor: float | None = None,
    media_policy: MediaPolicy = OPENROUTER_MEDIA_POLICY,
    shutdown: ShutdownAnnouncement | None = None,
    auto_requires_language_hint: bool = False,
    price_observed_on: str = "2026-10-05",
    price_sources: tuple[str, ...] = (OPENROUTER_PRICE_SOURCE,),
) -> ModelCandidate:
    """A plain OpenRouter route: one language hint, the only field every route accepts."""
    return ModelCandidate(
        backend="openrouter",
        model=model,
        label=label,
        price=price or f"${usd_per_1000min:g}/1000 min on OpenRouter",
        aa_wer=aa_wer,
        speed=f"~{speed_factor:.0f}x" if speed_factor else "unranked",
        speed_factor=speed_factor,
        note=note,
        capabilities=ModelCapabilities(language_hints=1),
        media_policy=media_policy,
        zdr=zdr,
        usd_per_1000min=usd_per_1000min,
        price_observed_on=price_observed_on,
        price_sources=price_sources,
        shutdown=shutdown,
        auto_requires_language_hint=auto_requires_language_hint,
        language_hint_observation=({"observed_on": "2026-10-02", "languages_tested": ["fr"],
                                   "provider": "DeepInfra", "outcome": "Unhinted French speech returned in English"}
                                  if auto_requires_language_hint else {}),
    )


OPENROUTER_VOXTRAL_MINI_3B = _openrouter_candidate(
    "mistralai/voxtral-mini-3b-2507", "Mistral Voxtral Mini 3B 2507", 1.0, True,
    "Open-weight Voxtral Mini; AA measured this exact DeepInfra route. Without a language "
    "hint it returned an English translation of French speech on 2026-10-02. ZDR-eligible "
    "(DeepInfra).",
    aa_wer="3.84%",
    speed_factor=48.0,
    auto_requires_language_hint=True,
)

OPENROUTER_GEMINI_35 = _openrouter_candidate(
    "google/gemini-3.5-transcribe", "Google Gemini 3.5 Transcribe", 3.0, False,
    "AA measured Google's own API. Across eight 2026-10-02 clips it returned an empty "
    "transcript for a sung one and reordered two sentences in another. OpenRouter billed 25 "
    "input tokens per audio second and no output tokens, while AA's $5/1000 min counts output. "
    "Not ZDR-eligible (Google AI Studio).",
    price="$2/$12 per 1M input/output tokens; ~$3/1000 min observed on 2026-10-02",
    aa_wer="2.6%",
    speed_factor=88.9,
)

SCRIBE_PRICE = (
    "2026-10-10: promotional $0.00003055555555555/second; ~$1.833333/1000 min; "
    "50% discount through 2026-10-19 08:00 PT; "
    "catalog budget estimate uses undiscounted ~$3.666667/1000 min"
)
SCRIBE_SOURCE = "https://openrouter.ai/blog/announcements/elevenlabs-on-openrouter/"
SCRIBE_NOTE = (
    "2026-10-10: short live probes accepted WAV, Ogg, MP3, FLAC, M4A and WebM; "
    "Portuguese without a hint remained Portuguese. Native segment/word timing is "
    "qualified with ElevenLabs generation identity. Audio-event tags are disabled "
    "for speech-only projections; diarization and event tracks are not exposed. "
    "Entity detection and keyterms are not accepted OpenRouter options. "
    "ZDR-eligible (ElevenLabs)."
)
OPENROUTER_SCRIBE_V2 = replace(
    _openrouter_candidate(
        "elevenlabs/scribe-v2", "ElevenLabs Scribe v2", 11 / 3, True,
        "AA measured ElevenLabs' direct API: 2.2% WER, 67.3x on 2026-10-10. " + SCRIBE_NOTE,
        price=SCRIBE_PRICE, aa_wer="2.2%", speed_factor=67.3,
    ),
    price_observed_on="2026-10-10",
    price_sources=(OPENROUTER_PRICE_SOURCE, SCRIBE_SOURCE),
    use_cases={"evidence": 2, "technical": 1},
    use_case_note=(
        "Native word confidence and qualified word/segment timing favor attributed "
        "transcription evidence; speaker and event tracks remain unsupported. "
        "2026-10-10, 17 EN/PT/ZH speech/song/control recordings with subtitle references: "
        "English song text was more accurate than MAI-2 and Voxtral Mini; Portuguese "
        "lyrics favored MAI. Speech did not show a general Scribe advantage. "
        "OpenRouter short-chunk HTTP speed was 23.1x median, separate from AA's "
        "10-minute direct-provider measurement. See docs/stt-presets-2026-10-10.md. "
        "2026-10-22, one 140-minute AI and developer-tools podcast: second to "
        "MAI-Transcribe 2, with the widest conversational recall but mangled version "
        "numbers (GLM 53, Mimo 2 6) and a flipped negation. See "
        "docs/stt-technical-2026-10-22.md."
    ),
    structured_timing=StructuredTimingQualification(
        requested_model="elevenlabs/scribe-v2", requested_provider="elevenlabs",
        response_format="verbose_json", granularities=("segment", "word"),
        reported_model="elevenlabs/scribe-v2-20260929", reported_provider="ElevenLabs",
        observed_on="2026-10-10", fixture="tests/fixtures/cloud/scribe-v2-qualification-2026-10-10.json",
        provider_options={"elevenlabs": {"tag_audio_events": False}},
        fixture_sha256="f7b87c463b6f109ed3fec42d09b54b00adfc5c75ed0e1942cfc7d5df6d3a6854",
    ),
)
OPENROUTER_SCRIBE_V2_MEDICAL = replace(
    _openrouter_candidate(
        "elevenlabs/scribe-v2-medical", "ElevenLabs Scribe v2 Medical", 11 / 3, True,
        "No independent AA-WER or speed result. Local OpenRouter speed: 29.4x median "
        "over 78 short-chunk requests, 17 EN/PT/ZH speech/song/control recordings, "
        "zero HTTP failures (2026-10-10). This speed is not comparable to AA's "
        "10-minute direct-provider measurement. Vendor MedDictate WER: 4.9% versus "
        "base Scribe's 7.6%; Common Voice WER: both 5.3% (2026-10-06). " + SCRIBE_NOTE,
        price=SCRIBE_PRICE, speed_factor=29.4,
    ),
    price_observed_on="2026-10-10",
    price_sources=(OPENROUTER_PRICE_SOURCE, SCRIBE_SOURCE),
    use_cases={"medical": 2},
    use_case_note=(
        "2026-10-06, ElevenLabs MedDictate evaluation: Medical WER 4.9% versus "
        "base Scribe's 7.6% on EN/FR/DE clinical dictation. This is vendor evidence; "
        "no independent clinical qualification is implied. "
        "https://elevenlabs.io/blog/scribe-v2-medical-generally-available"
    ),
    structured_timing=StructuredTimingQualification(
        requested_model="elevenlabs/scribe-v2-medical", requested_provider="elevenlabs",
        response_format="verbose_json", granularities=("segment", "word"),
        reported_model="elevenlabs/scribe-v2-medical-20260929", reported_provider="ElevenLabs",
        observed_on="2026-10-10", fixture="tests/fixtures/cloud/scribe-v2-medical-qualification-2026-10-10.json",
        provider_options={"elevenlabs": {"tag_audio_events": False}},
        fixture_sha256="7c2de9c7d08c8b88a9e0cd50a148a03fd9cb39f26a15956bc0bffa421873bc04",
    ),
)

# Explicit models and designated use-case models can select catalog-only routes.
# Together with preset routes these cover the dated OpenRouter roster.
CATALOG_CANDIDATES: tuple[ModelCandidate, ...] = (
    _openrouter_candidate(
        "x-ai/grok-stt-2.0", "xAI Grok STT 2.0", 5 / 3, False,
        "2026-11-10: AA measured xAI direct, not OpenRouter, as Grok Voice Transcribe 2.0: 2.3% WER, 196.4x. "
        "Word timestamps and diarization are advertised but unqualified on this route. "
        "Media and transcript quality are unprobed; conservative WAV uploads. "
        "Sole xAI endpoint is not ZDR-listed.",
        price="$0.10/audio hour; ~$1.666667/1000 min",
        aa_wer="2.3%", speed_factor=196.4, media_policy=OPENROUTER_WAV_MEDIA_POLICY,
        price_observed_on="2026-11-10",
        price_sources=(OPENROUTER_PRICE_SOURCE,
                       "https://openrouter.ai/api/v1/models/x-ai/grok-stt-2.0/endpoints"),
    ),
    _openrouter_candidate(
        "nvidia/nemotron-3.5-transcribe", "NVIDIA Nemotron 3.5 Transcribe", 1.998, True,
        "2026-11-10: open-weight. AA measured DeepInfra direct, not OpenRouter: 3.4% WER, 63.9x. "
        "OpenRouter also routes to Prime Intellect, which AA did not measure. Speaker attribution "
        "and prompt-guided vocabulary are advertised but unqualified on this route. "
        "Media and transcript quality are unprobed; conservative WAV uploads. ZDR-listed (both).",
        price="$1.00/1000 min on Prime Intellect; $1.998 on DeepInfra; budget estimate uses the highest listed rate",
        aa_wer="3.4%", speed_factor=63.9, media_policy=OPENROUTER_WAV_MEDIA_POLICY,
        price_observed_on="2026-11-10",
        price_sources=(OPENROUTER_PRICE_SOURCE,
                       "https://openrouter.ai/api/v1/models/nvidia/nemotron-3.5-transcribe/endpoints"),
    ),
    _openrouter_candidate(
        "moondream/parakeet-ultra", "Moondream Parakeet Ultra", 1.0, True,
        "2026-11-10: open-weight post-training of Parakeet TDT 0.6B v3 for the same 25 European "
        "languages. No independent AA result. Vendor Open ASR Leaderboard English WER: 5.80% versus "
        "the base model's 6.26%. Segment and word timestamps are advertised but unqualified on this "
        "route. Media and transcript quality are unprobed; conservative WAV uploads. "
        "ZDR-listed (Prime Intellect).",
        media_policy=OPENROUTER_WAV_MEDIA_POLICY, price_observed_on="2026-11-10",
        price_sources=(OPENROUTER_PRICE_SOURCE,
                       "https://openrouter.ai/api/v1/models/moondream/parakeet-ultra/endpoints",
                       "https://huggingface.co/moondream/parakeet-ultra"),
    ),
    _openrouter_candidate(
        "mistralai/voxtral-mini-transcribe-3-0", "Mistral Voxtral Mini Transcribe 3", 3.850002, True,
        "2026-10-21: AA measured Mistral direct, not OpenRouter: 2.2% WER, 72.4x. "
        "Timestamps, diarization and context biasing are advertised but unqualified on this route. "
        "Media and transcript quality are unprobed; conservative WAV uploads. ZDR-listed (Mistral).",
        price="$3.50/1000 min global; $3.85 regional; budget estimate uses the highest listed rate",
        aa_wer="2.2%", speed_factor=72.4, media_policy=OPENROUTER_WAV_MEDIA_POLICY,
        price_observed_on="2026-10-21",
        price_sources=(OPENROUTER_PRICE_SOURCE,
                       "https://openrouter.ai/api/v1/models/mistralai/voxtral-mini-transcribe-3-0/endpoints"),
    ),
    _openrouter_candidate(
        "mistralai/voxtral-small-transcribe-3-0", "Mistral Voxtral Small Transcribe 3", 4.4, True,
        "2026-10-21: AA measured Mistral direct, not OpenRouter: 2.1% WER, 67.8x. "
        "Timestamps, diarization and context biasing are advertised but unqualified on this route. "
        "Media and transcript quality are unprobed; conservative WAV uploads. ZDR-listed (Mistral).",
        price="$4.00/1000 min global; $4.40 regional; budget estimate uses the highest listed rate",
        aa_wer="2.1%", speed_factor=67.8, media_policy=OPENROUTER_WAV_MEDIA_POLICY,
        price_observed_on="2026-10-21",
        price_sources=(OPENROUTER_PRICE_SOURCE,
                       "https://openrouter.ai/api/v1/models/mistralai/voxtral-small-transcribe-3-0/endpoints"),
    ),
    _openrouter_candidate(
        "assemblyai/universal-3-6-pro", "AssemblyAI Universal-3.6 Pro", 5.0, True,
        "2026-10-21: OpenRouter advertises word timing, prompting and keyterms, all unqualified here. "
        "No independent AA result retained. Media and quality are unprobed; conservative WAV "
        "policy retains the AssemblyAI 3.5 MiB cap. Prompted tariff is separate and unsupported. "
        "ZDR-listed (AssemblyAI).",
        price="$5/1000 min base; prompted requests have a separate tariff",
        media_policy=OPENROUTER_ASSEMBLYAI_MEDIA_POLICY, price_observed_on="2026-10-21",
        price_sources=(OPENROUTER_PRICE_SOURCE,
                       "https://openrouter.ai/assemblyai/universal-3-6-pro"),
    ),
    OPENROUTER_SCRIBE_V2_MEDICAL,
    OPENROUTER_MAI,
    OPENROUTER_GEMINI_35,
    OPENROUTER_VOXTRAL_SMALL,
    OPENROUTER_VOXTRAL_MINI_3B,
    _openrouter_candidate(
        "assemblyai/universal-3-5-pro", "AssemblyAI Universal-3.5 Pro", 7.5, True,
        "AA measured AssemblyAI's own API and lists no speed. Accepts WAV only, up to about "
        "3.75 MB, which caps chunks near two minutes. ZDR-eligible (AssemblyAI).",
        aa_wer="3.02%",
        media_policy=OPENROUTER_ASSEMBLYAI_MEDIA_POLICY,
    ),
    _openrouter_candidate(
        "openai/gpt-transcribe", "OpenAI GPT Transcribe via OpenRouter", 4.5, False,
        "OpenRouter ignores prompts, so only one language hint applies; the OpenAI backend "
        "carries keywords and context. Bills whole seconds. Not ZDR-eligible.",
        aa_wer="3.31%",
        speed_factor=44.1,
    ),
    _openrouter_candidate(
        "openai/gpt-4o-transcribe", "OpenAI GPT-4o Transcribe via OpenRouter", 3.0, False,
        "Token-billed, so cost follows transcript length. Not ZDR-eligible.",
        price="$2.50/$10 per 1M input/output tokens; ~$3/1000 min observed on 2026-10-02",
        aa_wer="3.96%",
        speed_factor=36.1,
    ),
    _openrouter_candidate(
        "openai/gpt-4o-mini-transcribe", "OpenAI GPT-4o Mini Transcribe via OpenRouter", 1.5, False,
        "Token-billed, so cost follows transcript length. Not ZDR-eligible.",
        price="$1.25/$5 per 1M input/output tokens; ~$1.50/1000 min observed on 2026-10-02",
        aa_wer="4.47%",
        speed_factor=49.6,
    ),
    _openrouter_candidate(
        "openai/whisper-1", "OpenAI Whisper 1 via OpenRouter", 6.0, False,
        "Plain text through OpenRouter; --timestamps passes use OpenAI direct. Not ZDR-eligible.",
        shutdown=WHISPER_SHUTDOWN,
        aa_wer="4.06%",
        speed_factor=28.7,
    ),
    _openrouter_candidate(
        "openai/whisper-large-v3", "OpenAI Whisper Large V3", 0.45, True,
        "AA's figure spans hosts it measured, none of them OpenRouter's. OpenRouter spread "
        "2026-10-02 requests over DeepInfra ($0.45), Together ($1.50), and Groq ($1.85), "
        "about $0.95/1000 min blended. ZDR-eligible (all three).",
        price="$0.45-$1.85/1000 min by OpenRouter provider",
        aa_wer="4.07-10.06%",
    ),
    _openrouter_candidate(
        "x-ai/grok-stt-1.0", "xAI Grok STT 1.0", 1.67, False,
        "AA listed it as Grok Voice Transcribe 1.0 on 2026-10-05; Grok STT 2.0 succeeds it. "
        "Sole xAI endpoint is not ZDR-eligible.",
        aa_wer="4.03%",
        speed_factor=175.2,
    ),
    _openrouter_candidate(
        "deepgram/nova-3", "Deepgram Nova-3", 4.3, True,
        "ZDR-eligible (Deepgram).",
        aa_wer="5.18%",
        speed_factor=570.5,
    ),
    _openrouter_candidate(
        "google/chirp-3", "Google Chirp 3", 16.0, True,
        "Priced above every other route without a WER advantage. OpenRouter reported zero "
        "billed seconds and $0 for every 2026-10-02 request. ZDR-eligible (Google Vertex).",
        aa_wer="4.32%",
        speed_factor=29.2,
    ),
    _openrouter_candidate(
        "meta/muse-voice-transcribe-1.0", "Meta Muse Voice Transcribe 1.0", 3.0, False,
        "Not benchmarked by AA; sole Meta endpoint is moderated and not ZDR-eligible. Accepts WAV only.",
        media_policy=OPENROUTER_WAV_MEDIA_POLICY,
    ),
    _openrouter_candidate(
        "fish-audio/transcribe-1", "Fish Audio Transcribe 1", 6.0, True,
        "Not benchmarked by AA; ZDR-eligible (Fish Audio).",
    ),
    _openrouter_candidate(
        "fish-audio/transcribe-1-pro", "Fish Audio Transcribe 1 Pro", 6.0, True,
        "Not benchmarked by AA; ZDR-eligible (Fish Audio). "
        "Inline speaker and vocal-event markers remain transcript text.",
    ),
    _openrouter_candidate(
        "qwen/qwen3-asr-1.7b", "Qwen3 ASR 1.7B", 0.45, True,
        "Open-weight; listed by AA without a WER; ZDR-eligible (DeepInfra).",
    ),
    _openrouter_candidate(
        "qwen/qwen3-asr-0.6b", "Qwen3 ASR 0.6B", 0.1998, True,
        "Open-weight; listed by AA without a WER; ZDR-eligible (DeepInfra).",
    ),
    _openrouter_candidate(
        "nvidia/nemotron-3.5-asr-streaming-multilingual-0.6b", "NVIDIA Nemotron 3.5 ASR Streaming 0.6B", 0.1998, True,
        "Open-weight streaming model; not benchmarked by AA; ZDR-eligible (DeepInfra).",
    ),
)


PRESETS: dict[str, Preset] = {
    "balanced": Preset(
        name="balanced",
        summary="Cost/quality balance for agent-readable transcripts.",
        candidates=(
            OPENROUTER_MAI_2,
            OPENROUTER_VOXTRAL,
            OPENROUTER_SCRIBE_V2,
            OPENAI_GPT_TRANSCRIBE,
            OPENAI_GPT4O_MINI,
            OPENAI_GPT4O,
        ),
    ),
    "best": Preset(
        name="best",
        summary="Best plain transcript quality available to configured providers.",
        candidates=(
            OPENROUTER_MAI_2,
            OPENROUTER_SCRIBE_V2,
            OPENAI_GPT_TRANSCRIBE,
            OPENAI_GPT4O,
            OPENROUTER_VOXTRAL,
            OPENAI_GPT4O_MINI,
        ),
    ),
    "cheap": Preset(
        name="cheap",
        summary="Lowest cost with acceptable general-purpose transcript quality.",
        candidates=(
            OPENROUTER_WHISPER_TURBO,
            OPENROUTER_PARAKEET,
            OPENROUTER_MAI_2,
            OPENAI_GPT4O_MINI,
        ),
    ),
    "fast": Preset(
        name="fast",
        summary="Fastest practical cloud transcription path.",
        candidates=(
            OPENROUTER_PARAKEET,
            OPENROUTER_MAI_2,
            OPENAI_GPT4O_MINI,
        ),
    ),
}


SPECIAL_CANDIDATES: dict[str, ModelCandidate] = {
    "timestamps": OPENAI_WHISPER_1,
    "diarized": OPENAI_GPT4O_DIARIZE,
}


def preset_names() -> tuple[str, ...]:
    return tuple(PRESETS)


def builtin_candidate(model: str) -> ModelCandidate | None:
    for candidate in (*_listed_candidates(), *SPECIAL_CANDIDATES.values()):
        if candidate.model == model:
            return candidate
    return None


def get_preset(name: str) -> Preset:
    return PRESETS[name]


def _wer_value(aa_wer: str) -> float:
    """Leading percentage in an AA-WER string, for sorting; unranked sorts last."""
    match = re.search(r"\d+(?:\.\d+)?", aa_wer)
    return float(match.group()) if match else float("inf")


def _model_preset_roles() -> dict[str, list[str]]:
    """model id -> ["best·1", "balanced·2", ...] across every preset it is in."""
    roles: dict[str, list[str]] = {}
    for preset in PRESETS.values():
        for rank, candidate in enumerate(preset.candidates, start=1):
            roles.setdefault(candidate.model, []).append(f"{preset.name}·{rank}")
    return roles


def _unique_preset_candidates() -> list[ModelCandidate]:
    seen: dict[str, ModelCandidate] = {}
    for preset in PRESETS.values():
        for candidate in preset.candidates:
            seen.setdefault(candidate.model, candidate)
    return sorted(seen.values(), key=lambda c: (_wer_value(c.aa_wer), c.model))


def _listed_candidates() -> list[ModelCandidate]:
    """Preset models ranked by WER, then catalog-only models by price."""
    catalog = sorted(
        CATALOG_CANDIDATES,
        key=lambda c: (c.usd_per_1000min is None, c.usd_per_1000min or 0.0, c.model),
    )
    return [*_unique_preset_candidates(), *catalog]


def _wrap(text: str, width: int) -> list[str]:
    return textwrap.wrap(text, width=width) or [text]


def _use_case_tags(candidate: ModelCandidate) -> str:
    """Render use-case leanings, strongest first, counted-against ones as -tag."""
    ranked = sorted(
        (use_case for use_case in USE_CASES if candidate.use_cases.get(use_case, 0) > 0),
        key=lambda use_case: candidate.use_cases[use_case],
        reverse=True,
    )
    against = [use_case for use_case in USE_CASES if candidate.use_cases.get(use_case, 0) < 0]
    tags = [*ranked, *(f"-{use_case}" for use_case in against)]
    return ",".join(tags) or "—"


def _capability_tags(candidate: ModelCandidate) -> str:
    capabilities = candidate.capabilities
    tags: list[str] = []
    if capabilities.prompt:
        tags.append("prompt")
    if capabilities.keywords:
        tags.append("keywords")
    if capabilities.language_hints is None:
        tags.append("languages")
    elif capabilities.language_hints:
        tags.append("language")
    if capabilities.formatting_prompt:
        tags.append("format")
    if (candidate.backend == "openrouter" and candidate.structured_timing is not None
            or candidate.backend != "openrouter" and capabilities.timestamps):
        tags.append("timestamps")
    if capabilities.diarization:
        tags.append("diarize")
    if candidate.auto_requires_language_hint:
        tags.append("auto:language-required")
    tags.extend(name for name, support in candidate.features.items()
                if support.status == "qualified" and name not in ("timing",))
    return ",".join(tags) or "plain"


def _render_table(headers: list[str], rows: list[list[str]], indent: str = "  ") -> list[str]:
    widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))
    # Right-align the numeric score columns; left-align identifiers and notes.
    right = {"WER", "SPEED", "PRICE"}

    def fmt(cells: list[str]) -> str:
        parts = [
            cell.rjust(widths[i]) if headers[i] in right else cell.ljust(widths[i])
            for i, cell in enumerate(cells)
        ]
        return (indent + "  ".join(parts)).rstrip()

    out = [fmt(headers), fmt(["-" * w for w in widths])]
    out.extend(fmt(row) for row in rows)
    return out


def format_presets() -> str:
    lines = [f"STT preset snapshot: {PRESET_SNAPSHOT_DATE}", ""]

    lines.append("PRESETS (each --preset picks the first reachable model in its list)")
    for preset in PRESETS.values():
        lines.append(f"  {preset.name:<9} {preset.summary}")
    lines.append("")

    roles = _model_preset_roles()
    headers = ["MODEL", "BACKEND", "WER", "SPEED", "PRICE", "ZDR", "FEATURES", "SUITS", "PRESETS"]
    rows: list[list[str]] = []
    for candidate in _listed_candidates():
        speed = f"{candidate.speed_factor:g}x" if candidate.speed_factor else "—"
        price = (
            f"${candidate.usd_per_1000min:.2f}"
            if candidate.usd_per_1000min is not None else candidate.price
        )
        zdr = "—" if candidate.zdr is None else ("yes" if candidate.zdr else "no")
        rows.append(
            [
                candidate.model,
                candidate.backend,
                candidate.aa_wer,
                speed,
                price,
                zdr,
                _capability_tags(candidate),
                _use_case_tags(candidate),
                " ".join(roles.get(candidate.model, [])) or "—",
            ]
        )
    lines.append("MODELS (preset models by WER, then catalog models by comparable price; WER=word error rate, speed=xRT, price=USD/1000min unless stated)")
    lines.extend(_render_table(headers, rows))
    lines.append("  Scribe Medical speed: local short-chunk median; AA figures use different provider/duration conditions.")
    lines.append("")

    from . import use_case_routes
    aliases = {use_case: alias for alias, use_case in USE_CASE_ALIASES.items()}
    lines.append("USE CASES (--for selects the designated model as --model does; eligibility still applies)")
    for use_case, route in use_case_routes().items():
        name = f"{use_case} ({aliases[use_case]})" if use_case in aliases else use_case
        lines.append(f"  {name:<17} {route}")
    lines.append("")

    observed = [c for c in _listed_candidates() if c.use_case_note]
    if observed:
        lines.append("SUITS (dated leanings; the highest positive leaning designates each use case's model)")
        for candidate in observed:
            lines.append(f"  {candidate.model}")
            for line in _wrap(candidate.use_case_note, 74):
                lines.append(f"    {line}")
        lines.append("")

    lines.append("SPECIAL MODES")
    lines.append("  --timestamps segment        filters to routes with native segment timing")
    lines.append("  --timestamps word           filters to routes with native words or local alignment; "
                 "cloud routes need a verified local:qwen3-align")
    lines.append("  --diarize, --speakers       selects eligible speaker routes under the cost ceiling; labels are chunk-local")
    lines.append("  --speakers prefer|optional  orders speaker routes first within a kind, or exposes labels where supplied")
    lines.append("")

    lines.append("USAGE")
    lines.append("  Local first, balanced cloud routes   ai-transcribe URL")
    lines.append("  Force a provider within a preset  ai-transcribe --backend openai --preset best URL")
    lines.append("  Pick one exact model              ai-transcribe --model gpt-transcribe URL")
    lines.append("  Context-aware transcript          ai-transcribe --prompt '…' --keyword TERM URL")
    lines.append("  Fastest reachable in a preset     ai-transcribe --preset best --sort speed URL")
    lines.append("  Jargon and proper nouns           ai-transcribe --for technical URL")
    lines.append("  Transcription evidence            ai-transcribe --for evidence URL")
    lines.append("  Clinical terminology              ai-transcribe --for medical URL")
    lines.append("  Compare two models in one run     ai-transcribe --preset best --also openai:gpt-transcribe URL")
    return "\n".join(lines)
