from __future__ import annotations

import argparse

import pytest

from yt_transcribe.cli import _select_model
from yt_transcribe.providers import TranscriptionError


def _args(**overrides: object) -> argparse.Namespace:
    data = {
        "backend": "openai",
        "model": None,
        "quality": "fast",
        "timestamps": "chunk",
        "diarize": False,
    }
    data.update(overrides)
    return argparse.Namespace(**data)


def test_openai_exact_timestamps_selects_whisper() -> None:
    assert _select_model(_args(timestamps="exact")) == "whisper-1"


def test_openai_diarize_selects_diarize_model() -> None:
    assert _select_model(_args(diarize=True)) == "gpt-4o-transcribe-diarize"


def test_openrouter_rejects_exact_timestamps() -> None:
    with pytest.raises(TranscriptionError):
        _select_model(_args(backend="openrouter", timestamps="exact"))

