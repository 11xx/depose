from __future__ import annotations

import base64
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import httpx

from .catalog.presets import AZURE_MAI_MODELS


class TranscriptionError(RuntimeError):
    pass


class ModelUnavailableError(TranscriptionError):
    """The route rejected this model for this account (missing model, or no
    endpoint satisfies the account's provider/data-policy settings, such as
    OpenRouter workspace ZDR). Callers may fall back to another candidate."""


class UnsupportedMediaError(TranscriptionError):
    """The provider rejected an otherwise valid route's audio payload.

    HTTP 422 is the general media-rejection signal. Azure MAI also hides
    container/size failures behind a generic HTTP 400, so those models opt into
    the same bounded recovery path.
    """


@dataclass(frozen=True)
class ProviderSegment:
    start: float | None
    end: float | None
    text: str
    speaker: str | None = None


@dataclass(frozen=True)
class ProviderWord:
    start: float | None
    end: float | None
    text: str


@dataclass(frozen=True)
class ProviderResult:
    text: str
    segments: list[ProviderSegment]
    words: list[ProviderWord]
    usage: dict[str, Any] | None
    raw: dict[str, Any]

    def to_json(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "segments": [asdict(segment) for segment in self.segments],
            "words": [asdict(word) for word in self.words],
            "usage": self.usage,
            "raw": self.raw,
        }

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> "ProviderResult":
        return cls(
            text=str(data.get("text") or ""),
            segments=[
                ProviderSegment(
                    start=segment.get("start"),
                    end=segment.get("end"),
                    text=str(segment.get("text") or ""),
                    speaker=segment.get("speaker"),
                )
                for segment in data.get("segments", [])
            ],
            words=[
                ProviderWord(
                    start=word.get("start"),
                    end=word.get("end"),
                    text=str(word.get("text") or ""),
                )
                for word in data.get("words", [])
            ],
            usage=data.get("usage"),
            raw=data.get("raw") or {},
        )


class OpenAITranscriber:
    endpoint = "https://api.openai.com/v1/audio/transcriptions"

    def __init__(self, api_key: str) -> None:
        self.api_key = api_key

    def transcribe(
        self,
        audio_path: Path,
        model: str,
        response_kind: str,
        language: tuple[str, ...],
        prompt: str | None,
        keywords: tuple[str, ...],
    ) -> ProviderResult:
        data = _openai_form_data(
            model=model,
            response_kind=response_kind,
            language=language,
            prompt=prompt,
            keywords=keywords,
        )

        headers = {"Authorization": f"Bearer {self.api_key}"}
        with audio_path.open("rb") as audio_file:
            files = {"file": (audio_path.name, audio_file, _audio_mime_type(audio_path))}
            with httpx.Client(timeout=None) as client:
                response = client.post(
                    self.endpoint,
                    headers=headers,
                    data=data,
                    files=files,
                )
        _raise_for_status(response, "OpenAI transcription failed")
        raw = response.json()
        return _result_from_raw(raw)


class OpenRouterTranscriber:
    endpoint = "https://openrouter.ai/api/v1/audio/transcriptions"

    def __init__(self, api_key: str) -> None:
        self.api_key = api_key

    def transcribe(
        self,
        audio_path: Path,
        model: str,
        response_kind: str,
        language: tuple[str, ...],
        prompt: str | None,
        keywords: tuple[str, ...],
    ) -> ProviderResult:
        if response_kind != "json":
            raise TranscriptionError(
                "OpenRouter backend currently supports chunk-level transcript output only"
            )

        audio_bytes = audio_path.read_bytes()
        payload: dict[str, Any] = {
            "model": model,
            "input_audio": {
                "data": base64.b64encode(audio_bytes).decode("ascii"),
                "format": audio_path.suffix.lstrip(".") or "mp3",
            },
            "temperature": 0,
        }
        if len(language) > 1:
            raise TranscriptionError("OpenRouter routes accept one --language hint")
        if language:
            payload["language"] = language[0]
        if prompt or keywords:
            raise TranscriptionError("This OpenRouter route has no verified context-field contract")

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        with httpx.Client(timeout=None) as client:
            response = client.post(self.endpoint, headers=headers, json=payload)
        media_error_statuses = {400, 422} if model in AZURE_MAI_MODELS else {422}
        _raise_for_status(
            response,
            "OpenRouter transcription failed",
            media_error_statuses=media_error_statuses,
        )
        raw = response.json()
        return _result_from_raw(raw)


def client_for_backend(backend: str, api_key: str) -> OpenAITranscriber | OpenRouterTranscriber:
    if backend == "openai":
        return OpenAITranscriber(api_key)
    if backend == "openrouter":
        return OpenRouterTranscriber(api_key)
    raise TranscriptionError(f"Unsupported backend: {backend}")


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
            raise TranscriptionError("OpenAI diarized transcription does not accept prompt")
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
            raise TranscriptionError(f"{model} accepts one --language hint")
        if language:
            data["language"] = language[0]
        if keywords:
            raise TranscriptionError(f"{model} does not accept --keyword")
    if prompt:
        data["prompt"] = prompt
    return data


AUDIO_MIME_TYPES = {
    ".flac": "audio/flac",
    ".m4a": "audio/mp4",
    ".mp3": "audio/mpeg",
    ".ogg": "audio/ogg",
    ".opus": "audio/ogg",
    ".wav": "audio/wav",
    ".webm": "audio/webm",
}


def _audio_mime_type(audio_path: Path) -> str:
    return AUDIO_MIME_TYPES.get(audio_path.suffix.lower(), "application/octet-stream")


def _result_from_raw(raw: dict[str, Any]) -> ProviderResult:
    text = str(raw.get("text") or "").strip()
    segments = _segments_from_raw(raw)
    words = _words_from_raw(raw)
    usage = raw.get("usage")
    return ProviderResult(text=text, segments=segments, words=words, usage=usage, raw=raw)


def _segments_from_raw(raw: dict[str, Any]) -> list[ProviderSegment]:
    segments: list[ProviderSegment] = []
    for segment in raw.get("segments", []) or []:
        text = str(segment.get("text") or "").strip()
        if not text:
            continue
        segments.append(
            ProviderSegment(
                start=_float_or_none(segment.get("start")),
                end=_float_or_none(segment.get("end")),
                text=text,
                speaker=segment.get("speaker"),
            )
        )
    return segments


def _words_from_raw(raw: dict[str, Any]) -> list[ProviderWord]:
    words: list[ProviderWord] = []
    for word in raw.get("words", []) or []:
        text = str(word.get("word") or word.get("text") or "").strip()
        if not text:
            continue
        words.append(
            ProviderWord(
                start=_float_or_none(word.get("start")),
                end=_float_or_none(word.get("end")),
                text=text,
            )
        )
    return words


def _float_or_none(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _raise_for_status(
    response: httpx.Response,
    prefix: str,
    *,
    media_error_statuses: frozenset[int] | set[int] = frozenset({422}),
) -> None:
    try:
        response.raise_for_status()
    except httpx.HTTPStatusError as exc:
        body = response.text[:1200]
        try:
            parsed = response.json()
            body = json.dumps(parsed, ensure_ascii=False)[:1200]
        except ValueError:
            pass
        if response.status_code == 404:
            error_class: type[TranscriptionError] = ModelUnavailableError
        elif response.status_code in media_error_statuses:
            error_class = UnsupportedMediaError
        else:
            error_class = TranscriptionError
        raise error_class(f"{prefix}: HTTP {response.status_code}: {body}") from exc
