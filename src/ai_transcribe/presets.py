from __future__ import annotations

from dataclasses import dataclass


PRESET_SNAPSHOT_DATE = "2026-07-10"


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


OPENAI_GPT4O_MINI = ModelCandidate(
    backend="openai",
    model="gpt-4o-mini-transcribe-2025-12-15",
    label="OpenAI GPT-4o Mini Transcribe",
    price="~$3/1000 min benchmark estimate; $1.25/$5 per 1M input/output tokens",
    aa_wer="4.5%",
    speed="~48.5x",
    speed_factor=48.5,
    note="OpenAI direct fallback with the best cost/speed balance in the 4o family.",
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
)

OPENROUTER_MAI = ModelCandidate(
    backend="openrouter",
    model="microsoft/mai-transcribe-1.5",
    label="Microsoft MAI-Transcribe 1.5",
    price="$0.36/hour; $6/1000 min",
    aa_wer="2.4%",
    speed="~264x",
    speed_factor=264.0,
    note="Best quality/speed tradeoff currently exposed through OpenRouter; ZDR-eligible (Azure).",
    zdr=True,
)

OPENROUTER_VOXTRAL = ModelCandidate(
    backend="openrouter",
    model="mistralai/voxtral-mini-transcribe",
    label="Mistral Voxtral Mini Transcribe",
    price="$0.003/min; $3/1000 min on OpenRouter, $2/1000 min in AA benchmark",
    aa_wer="3.5%",
    speed="~74x",
    speed_factor=74.0,
    note="Best cost/quality when reachable; sole Mistral endpoint is NOT ZDR-eligible, so ZDR workspaces fall through to the next candidate.",
    zdr=False,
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
    zdr=True,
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
    zdr=True,
)


PRESETS: dict[str, Preset] = {
    "balanced": Preset(
        name="balanced",
        summary="Cost/quality balance for agent-readable transcripts.",
        candidates=(
            OPENROUTER_VOXTRAL,
            OPENROUTER_MAI,
            OPENAI_GPT4O_MINI,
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
    "timestamps": OPENAI_WHISPER_1,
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
            zdr = ""
            if candidate.zdr is not None:
                zdr = "; ZDR" if candidate.zdr else "; non-ZDR"
            lines.append(
                f"  {index}. {candidate.backend}:{candidate.model} "
                f"({candidate.label}; {candidate.price}; AA-WER {candidate.aa_wer}; "
                f"speed {candidate.speed}{zdr})"
            )
        lines.append("")
    lines.append("Special modes:")
    lines.append(
        f"  --timestamps segment|word -> openai:{SPECIAL_CANDIDATES['timestamps'].model} "
        "(separate timestamp pass)"
    )
    lines.append(
        f"  --diarize -> openai:{SPECIAL_CANDIDATES['diarized'].model} "
        "(speaker labels)"
    )
    return "\n".join(lines)
