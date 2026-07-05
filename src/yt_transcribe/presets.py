from __future__ import annotations

from dataclasses import dataclass


PRESET_SNAPSHOT_DATE = "2026-07-05"


@dataclass(frozen=True)
class ModelCandidate:
    backend: str
    model: str
    label: str
    price: str
    aa_wer: str
    speed: str
    note: str


@dataclass(frozen=True)
class Preset:
    name: str
    summary: str
    candidates: tuple[ModelCandidate, ...]


OPENAI_GPT4O_MINI = ModelCandidate(
    backend="openai",
    model="gpt-4o-mini-transcribe-2025-12-15",
    label="OpenAI GPT-4o Mini Transcribe",
    price="~$3/1000 min benchmark estimate; $1.25/$5 per 1M input/output tokens",
    aa_wer="4.5%",
    speed="~48.5x",
    note="OpenAI direct fallback with the best cost/speed balance in the 4o family.",
)

OPENAI_GPT4O = ModelCandidate(
    backend="openai",
    model="gpt-4o-transcribe",
    label="OpenAI GPT-4o Transcribe",
    price="~$6/1000 min benchmark estimate; $2.50/$10 per 1M input/output tokens",
    aa_wer="4.0%",
    speed="~32.5x",
    note="Best OpenAI direct plain-transcription fallback.",
)

OPENAI_WHISPER_1 = ModelCandidate(
    backend="openai",
    model="whisper-1",
    label="OpenAI Whisper 1",
    price="$0.006/min",
    aa_wer="not preferred for quality",
    speed="medium",
    note="Used only when exact segment timestamp formats are requested.",
)

OPENAI_GPT4O_DIARIZE = ModelCandidate(
    backend="openai",
    model="gpt-4o-transcribe-diarize",
    label="OpenAI GPT-4o Transcribe Diarize",
    price="$2.50/$10 per 1M input/output tokens",
    aa_wer="4o-family",
    speed="medium",
    note="Used only when speaker diarization is requested.",
)

OPENROUTER_MAI = ModelCandidate(
    backend="openrouter",
    model="microsoft/mai-transcribe-1.5",
    label="Microsoft MAI-Transcribe 1.5",
    price="$0.36/hour; $6/1000 min",
    aa_wer="2.4%",
    speed="~262x",
    note="Best quality/speed tradeoff currently exposed through OpenRouter.",
)

OPENROUTER_VOXTRAL = ModelCandidate(
    backend="openrouter",
    model="mistralai/voxtral-mini-transcribe",
    label="Mistral Voxtral Mini Transcribe",
    price="$0.003/min; $3/1000 min on OpenRouter, $2/1000 min in AA benchmark",
    aa_wer="3.5%",
    speed="~69x",
    note="Balanced low-cost OpenRouter model with better benchmark WER than GPT-4o.",
)

OPENROUTER_PARAKEET = ModelCandidate(
    backend="openrouter",
    model="nvidia/parakeet-tdt-0.6b-v3",
    label="NVIDIA Parakeet TDT 0.6B v3",
    price="$0.0015/min; $1.50/1000 min",
    aa_wer="4.1%",
    speed="~918x",
    note="Fastest OpenRouter-accessible option in the benchmark set.",
)

OPENROUTER_WHISPER_TURBO = ModelCandidate(
    backend="openrouter",
    model="openai/whisper-large-v3-turbo",
    label="OpenAI Whisper Large V3 Turbo via OpenRouter",
    price="$0.04/hour; ~$0.67/1000 min",
    aa_wer="4.6%",
    speed="~149x benchmark; provider page says up to 216x",
    note="Cheapest broadly usable OpenRouter option in this snapshot.",
)


PRESETS: dict[str, Preset] = {
    "balanced": Preset(
        name="balanced",
        summary="Default cost/quality balance for agent-readable transcripts.",
        candidates=(
            OPENROUTER_VOXTRAL,
            OPENAI_GPT4O_MINI,
            OPENROUTER_MAI,
            OPENAI_GPT4O,
        ),
    ),
    "best": Preset(
        name="best",
        summary="Best plain transcript quality available to configured providers.",
        candidates=(
            OPENROUTER_MAI,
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
            OPENAI_GPT4O_MINI,
        ),
    ),
    "fast": Preset(
        name="fast",
        summary="Fastest practical cloud transcription path.",
        candidates=(
            OPENROUTER_PARAKEET,
            OPENROUTER_MAI,
            OPENAI_GPT4O_MINI,
        ),
    ),
}


SPECIAL_CANDIDATES: dict[str, ModelCandidate] = {
    "exact": OPENAI_WHISPER_1,
    "diarized": OPENAI_GPT4O_DIARIZE,
}


def preset_names() -> tuple[str, ...]:
    return tuple(PRESETS)


def get_preset(name: str) -> Preset:
    return PRESETS[name]


def format_presets() -> str:
    lines = [f"Preset snapshot date: {PRESET_SNAPSHOT_DATE}", ""]
    for preset in PRESETS.values():
        lines.append(f"{preset.name}: {preset.summary}")
        for index, candidate in enumerate(preset.candidates, start=1):
            lines.append(
                f"  {index}. {candidate.backend}:{candidate.model} "
                f"({candidate.label}; {candidate.price}; AA-WER {candidate.aa_wer}; "
                f"speed {candidate.speed})"
            )
        lines.append("")
    lines.append("Special modes:")
    lines.append(
        f"  --timestamps exact -> openai:{SPECIAL_CANDIDATES['exact'].model} "
        "(provider segment timestamps)"
    )
    lines.append(
        f"  --diarize -> openai:{SPECIAL_CANDIDATES['diarized'].model} "
        "(speaker labels)"
    )
    return "\n".join(lines)

