from __future__ import annotations

import argparse
import shutil

import pytest

from ai_transcribe.cli import (
    _media_work_dir,
    _response_kind,
    _run,
    _select_route,
    _select_timestamp_route,
    _timestamp_response_kind,
    _timestamp_track,
    _validate_transcription_args,
)
from ai_transcribe.providers import ProviderResult, ProviderWord, TranscriptionError


def _args(**overrides: object) -> argparse.Namespace:
    data = {
        "source": None,
        "backend": "auto",
        "model": None,
        "preset": "balanced",
        "timestamps": "chunk",
        "diarize": False,
        "authinfo": None,
        "info_json": None,
        "check_auth": False,
        "list_presets": False,
        "prompt": None,
        "language": None,
        "output_dir": None,
        "chunk_seconds": 1200,
        "cookies_from_browser": None,
        "force": False,
        "keep_temp_media": False,
    }
    data.update(overrides)
    return argparse.Namespace(**data)


def test_segment_timestamps_keep_accuracy_route_and_add_whisper_route(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AI_TRANSCRIBE_OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("AI_TRANSCRIBE_OPENROUTER_API_KEY", "sk-or")
    args = _args(timestamps="segment")

    accuracy_route = _select_route(args, _response_kind(args))
    timestamp_route = _select_timestamp_route(args)

    assert accuracy_route.backend == "openrouter"
    assert accuracy_route.model == "mistralai/voxtral-mini-transcribe"
    assert timestamp_route.backend == "openai"
    assert timestamp_route.model == "whisper-1"
    assert _timestamp_response_kind("segment") == "verbose_segment"


def test_diarize_selects_diarize_model(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AI_TRANSCRIBE_OPENAI_API_KEY", "sk-test")
    args = _args(diarize=True)

    route = _select_route(args, _response_kind(args))

    assert route.backend == "openai"
    assert route.model == "gpt-4o-transcribe-diarize"


def test_word_timestamp_response_kind() -> None:
    assert _timestamp_response_kind("word") == "verbose_word"


def test_diarize_rejects_extra_timestamp_passes() -> None:
    with pytest.raises(TranscriptionError):
        _validate_transcription_args(_args(diarize=True, timestamps="word"))


def test_best_prefers_openrouter_mai_when_available(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AI_TRANSCRIBE_OPENROUTER_API_KEY", "sk-or")
    monkeypatch.setenv("AI_TRANSCRIBE_OPENAI_API_KEY", "sk-openai")
    route = _select_route(_args(preset="best"), "json")

    assert route.backend == "openrouter"
    assert route.model == "microsoft/mai-transcribe-1.5"


def test_best_falls_back_to_openai(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    authinfo = tmp_path / ".authinfo"
    authinfo.write_text("", encoding="utf-8")
    authinfo.chmod(0o600)
    monkeypatch.delenv("AI_TRANSCRIBE_OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("AI_TRANSCRIBE_OPENROUTER_API_KEY_CMD", raising=False)
    monkeypatch.setattr("ai_transcribe.auth._lookup_secret_tool", lambda attrs: None)
    monkeypatch.setenv("AI_TRANSCRIBE_OPENAI_API_KEY", "sk-openai")
    route = _select_route(_args(preset="best", authinfo=authinfo), "json")

    assert route.backend == "openai"
    assert route.model == "gpt-4o-transcribe"


def test_fast_preset_selects_fast_model(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AI_TRANSCRIBE_OPENROUTER_API_KEY", "sk-or")
    route = _select_route(_args(preset="fast"), "json")

    assert route.preset == "fast"
    assert route.model == "nvidia/parakeet-tdt-0.6b-v3"


def test_default_preset_is_balanced(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AI_TRANSCRIBE_OPENROUTER_API_KEY", "sk-or")
    route = _select_route(_args(), "json")

    assert route.preset == "balanced"
    assert route.model == "mistralai/voxtral-mini-transcribe"


def test_explicit_slash_model_infers_openrouter(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AI_TRANSCRIBE_OPENROUTER_API_KEY", "sk-or")
    route = _select_route(_args(model="mistralai/voxtral-mini-transcribe"), "json")

    assert route.backend == "openrouter"
    assert route.model == "mistralai/voxtral-mini-transcribe"


def test_check_auth_does_not_require_url(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("AI_TRANSCRIBE_OPENAI_API_KEY", "sk-test")
    status = _run(
        _args(
            backend="openai",
            check_auth=True,
        )
    )

    assert status == 0
    assert capsys.readouterr().out.strip() == "openai: env:AI_TRANSCRIBE_OPENAI_API_KEY"


def test_media_work_dir_removes_temp_files_by_default() -> None:
    with _media_work_dir(keep_temp_media=False) as work_dir:
        marker = work_dir / "chunks" / "chunk_0000.mp3"
        marker.parent.mkdir()
        marker.write_bytes(b"chunk")
        saved = work_dir

    assert not saved.exists()


def test_media_work_dir_can_keep_temp_files() -> None:
    with _media_work_dir(keep_temp_media=True) as work_dir:
        marker = work_dir / "chunks" / "chunk_0000.mp3"
        marker.parent.mkdir()
        marker.write_bytes(b"chunk")
        saved = work_dir

    try:
        assert saved.exists()
        assert marker.exists()
    finally:
        shutil.rmtree(saved)


def test_timestamp_track_includes_word_timestamps() -> None:
    track = _timestamp_track(
        "timestamps-pass",
        "word",
        [
            ProviderResult(
                text="hello world",
                segments=[],
                words=[
                    ProviderWord(start=0, end=0.5, text="hello"),
                    ProviderWord(start=0.6, end=1.2, text="world"),
                ],
                usage=None,
                raw={},
            )
        ],
        chunk_seconds=1200,
        duration=10,
    )

    assert track["source_pass_id"] == "timestamps-pass"
    assert track["mode"] == "word"
    assert track["words"] == [
        {"start": 0.0, "end": 0.5, "text": "hello", "chunk_index": 0},
        {"start": 0.6, "end": 1.2, "text": "world", "chunk_index": 0},
    ]
