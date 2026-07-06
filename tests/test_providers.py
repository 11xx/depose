from __future__ import annotations

from ai_transcribe.providers import ProviderResult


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
