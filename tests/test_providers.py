from __future__ import annotations

import pytest

from ai_transcribe.providers import ProviderResult, TranscriptionError, _openai_form_data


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
        language="en",
        prompt="technical names",
    )

    assert data == {
        "model": "gpt-4o-transcribe",
        "temperature": "0",
        "response_format": "json",
        "language": "en",
        "prompt": "technical names",
    }


def test_openai_form_data_keeps_duplicate_timestamp_granularities() -> None:
    data = _openai_form_data(
        model="whisper-1",
        response_kind="verbose_word",
        language=None,
        prompt=None,
    )

    assert data["response_format"] == "verbose_json"
    assert data["timestamp_granularities[]"] == ["segment", "word"]


def test_openai_diarized_form_data_rejects_prompt() -> None:
    with pytest.raises(TranscriptionError, match="does not accept prompt"):
        _openai_form_data(
            model="gpt-4o-transcribe-diarize",
            response_kind="diarized",
            language=None,
            prompt="names",
        )
