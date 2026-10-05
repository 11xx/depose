"""Verified cloud endpoint and multipart field contracts."""
from __future__ import annotations

from typing import Any

from .stage_tools import invalid

OPENAI_ENDPOINT = "https://api.openai.com/v1/audio/transcriptions"
OPENROUTER_ENDPOINT = "https://openrouter.ai/api/v1/audio/transcriptions"


def _openai_form_data(
    *,
    model: str,
    response_kind: str,
    language: tuple[str, ...],
    prompt: str | None,
    keywords: tuple[str, ...],
) -> dict[str, Any]:
    data: dict[str, Any] = {
        "model": model,
        "temperature": "0",
    }

    if response_kind == "diarized":
        if prompt:
            raise invalid("request", "OpenAI diarized transcription does not accept prompt")
        data["response_format"] = "diarized_json"
        data["chunking_strategy"] = "auto"
    elif response_kind == "verbose_segment":
        data["response_format"] = "verbose_json"
        data["timestamp_granularities[]"] = ["segment"]
    elif response_kind == "verbose_word":
        data["response_format"] = "verbose_json"
        data["timestamp_granularities[]"] = ["segment", "word"]
    else:
        data["response_format"] = "json"

    if model == "gpt-transcribe":
        if language:
            data["languages[]"] = list(language)
        if keywords:
            data["keywords[]"] = list(keywords)
    else:
        if len(language) > 1:
            raise invalid("request", f"{model} accepts one --language hint")
        if language:
            data["language"] = language[0]
        if keywords:
            raise invalid("request", f"{model} does not accept --keyword")
    if prompt:
        data["prompt"] = prompt
    return data
