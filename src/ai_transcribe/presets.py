from __future__ import annotations

import re
import textwrap
from collections.abc import Mapping
from dataclasses import dataclass, field


PRESET_SNAPSHOT_DATE = "2026-09-25"


@dataclass(frozen=True)
class ModelCapabilities:
    """Verified request features; false or zero means unsupported or unknown."""

    prompt: bool = False
    keywords: bool = False
    language_hints: int | None = 0
    formatting_prompt: bool = False
    timestamps: bool = False
    diarization: bool = False


# Use cases a model can be observed to favor. These are transcription-quality
# axes that no capability flag and no benchmark WER captures, because a single
# error rate averages away exactly the words that carry the meaning.
#
#   technical  proper nouns, product and model names, acronym casing, code terms
#   verbatim   hesitations and false starts kept rather than tidied away
#   readable   clean sentence segmentation and normalized disfluencies
#
# Chunk granularity is deliberately absent: it follows the route's MediaPolicy
# copy budget and --chunk-seconds, not the model, so attributing it to a model
# would be wrong.
USE_CASES = ("technical", "verbatim", "readable")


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
    # Observed use-case leanings, keyed by USE_CASES. Positive favors the model
    # for that use case, negative counts against it, absent means unobserved.
    # These are field observations with a dated source in `use_case_note`, not
    # benchmark results, so they only reorder candidates and never exclude one.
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
    speed="~33x",
    speed_factor=33.3,
    note="High-accuracy OpenAI direct transcription with context, keyword, and language hints.",
    capabilities=ModelCapabilities(prompt=True, keywords=True, language_hints=None, formatting_prompt=True),
    media_policy=OPENAI_MEDIA_POLICY,
    use_cases={"technical": 2, "readable": 1, "verbatim": -1},
    use_case_note=(
        "2026-08-07, one tech interview against MAI: kept product and person names "
        "(Sol, Tailscale, xAI, Theo, 'open weight') the other route lost, and "
        "normalized disfluencies. Mis-split one sentence boundary."
    ),
    usd_per_1000min=4.5,
)

OPENAI_GPT4O_MINI = ModelCandidate(
    backend="openai",
    model="gpt-4o-mini-transcribe-2025-12-15",
    label="OpenAI GPT-4o Mini Transcribe",
    price="~$3/1000 min benchmark estimate; $1.25/$5 per 1M input/output tokens",
    aa_wer="4.5%",
    speed="~48.5x",
    speed_factor=48.5,
    note="OpenAI direct fallback with the best cost/speed balance in the 4o family.",
    capabilities=ModelCapabilities(prompt=True, language_hints=1, formatting_prompt=True),
    media_policy=OPENAI_MEDIA_POLICY,
    usd_per_1000min=3.0,
)

OPENAI_GPT4O = ModelCandidate(
    backend="openai",
    model="gpt-4o-transcribe",
    label="OpenAI GPT-4o Transcribe",
    price="~$6/1000 min benchmark estimate; $2.50/$10 per 1M input/output tokens",
    aa_wer="4.0%",
    speed="~32.5x",
    speed_factor=32.5,
    note="Best OpenAI direct plain-transcription fallback.",
    capabilities=ModelCapabilities(prompt=True, language_hints=1, formatting_prompt=True),
    media_policy=OPENAI_MEDIA_POLICY,
    usd_per_1000min=6.0,
)

OPENAI_WHISPER_1 = ModelCandidate(
    backend="openai",
    model="whisper-1",
    label="OpenAI Whisper 1",
    price="$0.006/min",
    aa_wer="not preferred for quality",
    speed="medium",
    speed_factor=None,
    note="Used only for segment or word timestamp passes.",
    capabilities=ModelCapabilities(prompt=True, language_hints=1, timestamps=True),
    media_policy=OPENAI_MEDIA_POLICY,
    usd_per_1000min=6.0,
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
    price="$0.10/hour; ~$1.67/1000 min",
    aa_wer="2.04%",
    speed="~342x",
    speed_factor=342.0,
    note="Lowest AA-WER, fastest, and cheapest MAI route; ZDR-eligible (Azure).",
    capabilities=ModelCapabilities(language_hints=1),
    media_policy=OPENROUTER_MEDIA_POLICY,
    zdr=True,
    usd_per_1000min=1.67,
)

OPENROUTER_MAI = ModelCandidate(
    backend="openrouter",
    model="microsoft/mai-transcribe-1.5",
    label="Microsoft MAI-Transcribe 1.5",
    price="$0.36/hour; $6/1000 min",
    aa_wer="2.38%",
    speed="~264x",
    speed_factor=264.0,
    note="MAI fallback when MAI-Transcribe 2 is unreachable; ZDR-eligible (Azure).",
    capabilities=ModelCapabilities(language_hints=1),
    media_policy=OPENROUTER_MEDIA_POLICY,
    use_cases={"technical": -1, "verbatim": 2},
    use_case_note=(
        "2026-08-07, one tech interview against GPT Transcribe: kept hesitations and "
        "parsed a sentence boundary the other route mis-split, but homophoned product "
        "and person names ('Saul', 'open wait', 'tail scaled') and truncated a sentence."
    ),
    zdr=True,
    usd_per_1000min=6.0,
)

# Azure MAI hides container and size failures behind a generic HTTP 400, so
# these routes treat 400 as a media rejection. Observed on 1.5; MAI-Transcribe 2
# is served by the same Azure route.
AZURE_MAI_MODELS = frozenset({OPENROUTER_MAI_2.model, OPENROUTER_MAI.model})

OPENROUTER_VOXTRAL_SMALL = ModelCandidate(
    backend="openrouter",
    model="mistralai/voxtral-small-24b-2507-stt",
    label="Mistral Voxtral Small 24B STT",
    price="$0.003/min; $3/1000 min on OpenRouter, $4/1000 min in AA benchmark",
    aa_wer="2.77%",
    speed="~67x",
    speed_factor=66.7,
    note=(
        "Open-weight Voxtral Small served by DeepInfra; AA-WER and speed were measured "
        "on Mistral's own API. ZDR-eligible (DeepInfra)."
    ),
    capabilities=ModelCapabilities(language_hints=1),
    media_policy=OPENROUTER_MEDIA_POLICY,
    zdr=True,
    usd_per_1000min=3.0,
)

OPENROUTER_VOXTRAL = ModelCandidate(
    backend="openrouter",
    model="mistralai/voxtral-mini-transcribe",
    label="Mistral Voxtral Mini Transcribe",
    price="$0.003/min; $3/1000 min on OpenRouter, $2/1000 min in AA benchmark",
    aa_wer="3.5%",
    speed="~74x",
    speed_factor=74.0,
    note="Voxtral fallback; ZDR-eligible through Mistral's EU endpoint ($3.30/1000 min).",
    capabilities=ModelCapabilities(language_hints=1),
    media_policy=OPENROUTER_MEDIA_POLICY,
    zdr=True,
    usd_per_1000min=3.0,
)

OPENROUTER_PARAKEET = ModelCandidate(
    backend="openrouter",
    model="nvidia/parakeet-tdt-0.6b-v3",
    label="NVIDIA Parakeet TDT 0.6B v3",
    price="$0.0015/min; $1.50/1000 min",
    aa_wer="4.5%",
    speed="~964x",
    speed_factor=964.0,
    note="Fastest OpenRouter-accessible option in the benchmark set; ZDR-eligible (Together).",
    capabilities=ModelCapabilities(language_hints=1),
    media_policy=OPENROUTER_MEDIA_POLICY,
    zdr=True,
    usd_per_1000min=1.5,
)

OPENROUTER_WHISPER_TURBO = ModelCandidate(
    backend="openrouter",
    model="openai/whisper-large-v3-turbo",
    label="OpenAI Whisper Large V3 Turbo via OpenRouter",
    price="$0.04/hour; ~$0.67/1000 min",
    aa_wer="4.6%",
    speed="~133x benchmark; provider page says up to 216x",
    speed_factor=133.0,
    note="Cheapest broadly usable OpenRouter option in this snapshot; ZDR-eligible (Groq).",
    capabilities=ModelCapabilities(language_hints=1),
    media_policy=OPENROUTER_MEDIA_POLICY,
    zdr=True,
    usd_per_1000min=0.67,
)


def _catalog_candidate(
    model: str,
    label: str,
    usd_per_1000min: float,
    zdr: bool,
    note: str,
    media_policy: MediaPolicy = OPENROUTER_MEDIA_POLICY,
) -> ModelCandidate:
    """An OpenRouter route with no independent AA-WER figure: listed, never preset."""
    return ModelCandidate(
        backend="openrouter",
        model=model,
        label=label,
        price=f"${usd_per_1000min:g}/1000 min on OpenRouter",
        aa_wer="unranked",
        speed="unranked",
        speed_factor=None,
        note=note,
        capabilities=ModelCapabilities(language_hints=1),
        media_policy=media_policy,
        zdr=zdr,
        usd_per_1000min=usd_per_1000min,
    )


# Reachable through --model and --also, but outside every preset.
CATALOG_CANDIDATES: tuple[ModelCandidate, ...] = (
    _catalog_candidate(
        "x-ai/grok-stt-1.0", "xAI Grok STT 1.0", 1.67, False,
        "Absent from the AA-WER top 20 (above 3.9%); sole xAI endpoint is not ZDR-eligible.",
    ),
    _catalog_candidate(
        "deepgram/nova-3", "Deepgram Nova-3", 4.3, True,
        "Absent from the AA-WER top 20 (above 3.9%); ZDR-eligible (Deepgram).",
    ),
    _catalog_candidate(
        "meta/muse-voice-transcribe-1.0", "Meta Muse Voice Transcribe 1.0", 3.0, False,
        "Not benchmarked by AA; sole Meta endpoint is moderated and not ZDR-eligible. Accepts WAV only.",
        media_policy=OPENROUTER_WAV_MEDIA_POLICY,
    ),
    _catalog_candidate(
        "fish-audio/transcribe-1", "Fish Audio Transcribe 1", 6.0, True,
        "Not benchmarked by AA; ZDR-eligible (Fish Audio).",
    ),
    _catalog_candidate(
        "fish-audio/transcribe-1-pro", "Fish Audio Transcribe 1 Pro", 6.0, True,
        "Not benchmarked by AA; ZDR-eligible (Fish Audio). "
        "Inline speaker and vocal-event markers remain transcript text.",
    ),
    ModelCandidate(
        backend="openrouter",
        model="google/gemini-3.5-transcribe",
        label="Google Gemini 3.5 Transcribe",
        price="$2/$12 per 1M tokens",
        aa_wer="2.6%",
        speed="~89x",
        speed_factor=89.0,
        note=(
            "AA measured Google's route; OpenRouter's Google AI Studio endpoint "
            "is not ZDR-eligible. Token billing has no fixed audio-minute estimate."
        ),
        capabilities=ModelCapabilities(language_hints=1),
        media_policy=OPENROUTER_MEDIA_POLICY,
        zdr=False,
    ),
    _catalog_candidate(
        "mistralai/voxtral-mini-3b-2507", "Mistral Voxtral Mini 3B 2507", 1.0, True,
        "Open-weight Voxtral Mini; not benchmarked by AA; ZDR-eligible (DeepInfra).",
    ),
    _catalog_candidate(
        "qwen/qwen3-asr-1.7b", "Qwen3 ASR 1.7B", 0.45, True,
        "Open-weight; not benchmarked by AA; ZDR-eligible (DeepInfra).",
    ),
    _catalog_candidate(
        "qwen/qwen3-asr-0.6b", "Qwen3 ASR 0.6B", 0.2, True,
        "Open-weight; not benchmarked by AA; ZDR-eligible (DeepInfra).",
    ),
    _catalog_candidate(
        "nvidia/nemotron-3.5-asr-streaming-multilingual-0.6b", "NVIDIA Nemotron 3.5 ASR Streaming 0.6B", 0.2, True,
        "Open-weight streaming model; not benchmarked by AA; ZDR-eligible (DeepInfra).",
    ),
)


PRESETS: dict[str, Preset] = {
    "balanced": Preset(
        name="balanced",
        summary="Cost/quality balance for agent-readable transcripts.",
        candidates=(
            OPENROUTER_MAI_2,
            OPENROUTER_VOXTRAL_SMALL,
            OPENROUTER_VOXTRAL,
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
            OPENROUTER_MAI,
            OPENROUTER_VOXTRAL_SMALL,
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
    """Render observed use-case leanings, strongest first, counted-against ones as -tag."""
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
    if capabilities.timestamps:
        tags.append("timestamps")
    if capabilities.diarization:
        tags.append("diarize")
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
    lines.append("")

    observed = [c for c in _unique_preset_candidates() if c.use_case_note]
    if observed:
        lines.append("SUITS (dated field observations; --for reorders candidates, never excludes)")
        for candidate in observed:
            lines.append(f"  {candidate.model}")
            for line in _wrap(candidate.use_case_note, 74):
                lines.append(f"    {line}")
        lines.append("")

    lines.append("SPECIAL MODES")
    lines.append(f"  --timestamps segment|word   adds openai:{SPECIAL_CANDIDATES['timestamps'].model} timestamp pass")
    lines.append(f"  --diarize                   forces openai:{SPECIAL_CANDIDATES['diarized'].model} for speaker labels")
    lines.append("")

    lines.append("USAGE")
    lines.append("  Auto provider, balanced quality   ai-transcribe URL")
    lines.append("  Force a provider within a preset  ai-transcribe --backend openai --preset best URL")
    lines.append("  Pick one exact model              ai-transcribe --model gpt-transcribe URL")
    lines.append("  Context-aware transcript          ai-transcribe --prompt '…' --keyword TERM URL")
    lines.append("  Fastest reachable in a preset     ai-transcribe --preset best --sort speed URL")
    lines.append("  Favor jargon and proper nouns     ai-transcribe --preset best --for technical URL")
    lines.append("  Compare two models in one run     ai-transcribe --preset best --also openai:gpt-transcribe URL")
    return "\n".join(lines)
