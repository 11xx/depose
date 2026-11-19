"""Documented OpenRouter transcription options and their tariff boundaries."""
from __future__ import annotations

from dataclasses import dataclass

MAI_DIARIZATION_MODELS = frozenset({"microsoft/mai-transcribe-2"})

# Model-page audio offers can include variants that require a different tariff.
OPTIONAL_AUDIO_TARIFFS = {"assemblyai": "Audio Seconds (Prompted)", "elevenlabs": "Keyterms Audio Seconds"}


@dataclass(frozen=True)
class DocumentedOptions:
    provider: str
    source: str
    prompt: str | None = None
    vocabulary: tuple[str, ...] = ()
    observed_on: str = "2026-11-19"
    status: str = "documented"

    def encode(self, *, prompt=None, keywords=()):
        wire = {}
        if prompt and self.prompt:
            wire[self.prompt] = prompt
        if keywords and self.vocabulary:
            branch = wire
            for key in self.vocabulary[:-1]:
                branch = branch.setdefault(key, {})
            branch[self.vocabulary[-1]] = list(keywords)
        return {self.provider: wire} if wire else {}


_ASSEMBLYAI = DocumentedOptions("assemblyai", "https://www.assemblyai.com/blog/aai-on-openrouter",
                               "prompt", ("keyterms_prompt",))
_AZURE = DocumentedOptions("azure", "https://openrouter.ai/microsoft/mai-transcribe-2/providers",
                          vocabulary=("phraseList", "phrases"))
_GROQ = DocumentedOptions("groq", "https://openrouter.ai/blog/tutorials/transcription-on-openrouter/",
                         prompt="prompt")

DOCUMENTED_HINTS = {
    "assemblyai/universal-3-5-pro": _ASSEMBLYAI,
    "assemblyai/universal-3-6-pro": _ASSEMBLYAI,
    "microsoft/mai-transcribe-2": _AZURE,
    "openai/whisper-large-v3": _GROQ,
}


def documented_hints(model, *, prompt=None, keywords=()):
    """Encode the documented supplier fragment for an offline qualification."""
    mapping = DOCUMENTED_HINTS.get(model)
    return mapping.encode(prompt=prompt, keywords=keywords) if mapping else {}


SCRIBE_OPTION_MODELS = frozenset({"elevenlabs/scribe-v2", "elevenlabs/scribe-v2-medical"})
SCRIBE_PROVIDER_OPTIONS = frozenset({"diarize", "num_speakers", "diarization_threshold",
                                    "tag_audio_events", "no_verbatim", "seed"})


def documented_scribe_options(model, **options):
    """The OpenRouter Scribe request fragment for an offline qualification."""
    if model not in SCRIBE_OPTION_MODELS or options.keys() - SCRIBE_PROVIDER_OPTIONS:
        raise ValueError("Unknown documented Scribe option or route")
    sizing = options.keys() & {"num_speakers", "diarization_threshold"}
    if sizing and (len(sizing) > 1 or options.get("diarize") is not True):
        raise ValueError("Choose one speaker sizing option with diarization enabled")
    return {"elevenlabs": options}
