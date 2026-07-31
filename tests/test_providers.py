from __future__ import annotations

import httpx
import pytest

from ai_transcribe.providers import (
    ModelUnavailableError,
    ProviderResult,
    TranscriptionError,
    UnsupportedMediaError,
    _openai_form_data,
    _raise_for_status,
)


@pytest.mark.parametrize(
    ("status", "expected"),
    [
        (404, ModelUnavailableError),
        (422, UnsupportedMediaError),
        (429, TranscriptionError),
        (500, TranscriptionError),
    ],
)
def test_raise_for_status_maps_status_to_error_class(status, expected) -> None:
    request = httpx.Request("POST", "https://openrouter.ai/api/v1/audio/transcriptions")
    response = httpx.Response(
        status,
        request=request,
        json={"error": {"message": f"Provider returned {status}", "code": status}},
    )
    with pytest.raises(expected):
        _raise_for_status(response, "OpenRouter transcription failed")


def test_mai_can_opt_http_400_into_bounded_media_recovery() -> None:
    request = httpx.Request("POST", "https://openrouter.ai/api/v1/audio/transcriptions")
    response = httpx.Response(400, request=request, json={"error": {"message": "Provider returned 400"}})

    with pytest.raises(UnsupportedMediaError):
        _raise_for_status(
            response,
            "OpenRouter transcription failed",
            media_error_statuses={400, 422},
        )
    with pytest.raises(TranscriptionError) as caught:
        _raise_for_status(response, "OpenRouter transcription failed")
    assert type(caught.value) is TranscriptionError


def test_provider_result_round_trips_word_timestamps() -> None:
    result = ProviderResult.from_json(
        {
            "text": "hello world",
            "segments": [{"start": 0, "end": 1.2, "text": "hello world"}],
            "words": [
                {"start": 0, "end": 0.5, "text": "hello"},
                {"start": 0.6, "end": 1.2, "text": "world"},
            ],
            "usage": {"cost": 0.01},
            "raw": {"provider": "test"},
        }
    )

    assert result.words[0].text == "hello"
    assert result.words[1].end == 1.2
    assert result.to_json()["words"][0]["text"] == "hello"


def test_openai_form_data_uses_mapping_for_multipart_fields() -> None:
    data = _openai_form_data(
        model="gpt-4o-transcribe",
        response_kind="json",
        language=("en",),
        prompt="technical names",
        keywords=(),
    )

    assert data == {
        "model": "gpt-4o-transcribe",
        "temperature": "0",
        "response_format": "json",
        "language": "en",
        "prompt": "technical names",
    }


def test_gpt_transcribe_uses_its_languages_field() -> None:
    data = _openai_form_data(
        model="gpt-transcribe",
        response_kind="json",
        language=("en", "fr"),
        prompt=None,
        keywords=("AC-42",),
    )

    assert data["languages[]"] == ["en", "fr"]
    assert data["keywords[]"] == ["AC-42"]
    assert "language" not in data


def test_openai_form_data_keeps_duplicate_timestamp_granularities() -> None:
    data = _openai_form_data(
        model="whisper-1",
        response_kind="verbose_word",
        language=(),
        prompt=None,
        keywords=(),
    )

    assert data["response_format"] == "verbose_json"
    assert data["timestamp_granularities[]"] == ["segment", "word"]


def test_openai_diarized_form_data_rejects_prompt() -> None:
    with pytest.raises(TranscriptionError, match="does not accept prompt"):
        _openai_form_data(
            model="gpt-4o-transcribe-diarize",
            response_kind="diarized",
            language=(),
            prompt="names",
            keywords=(),
        )
