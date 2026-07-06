from __future__ import annotations

import argparse
import shutil

import pytest

from yt_transcribe.cli import _media_work_dir, _response_kind, _run, _select_route
from yt_transcribe.providers import TranscriptionError


def _args(**overrides: object) -> argparse.Namespace:
    data = {
        "source": None,
        "backend": "auto",
        "model": None,
        "preset": "best",
        "quality": None,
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


def test_exact_timestamps_selects_whisper(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("YT_TRANSCRIBE_OPENAI_API_KEY", "sk-test")
    args = _args(timestamps="exact")

    route = _select_route(args, _response_kind(args))

    assert route.backend == "openai"
    assert route.model == "whisper-1"


def test_diarize_selects_diarize_model(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("YT_TRANSCRIBE_OPENAI_API_KEY", "sk-test")
    args = _args(diarize=True)

    route = _select_route(args, _response_kind(args))

    assert route.backend == "openai"
    assert route.model == "gpt-4o-transcribe-diarize"


def test_openrouter_rejects_exact_timestamps(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("YT_TRANSCRIBE_OPENROUTER_API_KEY", "sk-or")
    with pytest.raises(TranscriptionError):
        _select_route(_args(backend="openrouter", timestamps="exact"), "verbose")


def test_best_prefers_openrouter_mai_when_available(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("YT_TRANSCRIBE_OPENROUTER_API_KEY", "sk-or")
    monkeypatch.setenv("YT_TRANSCRIBE_OPENAI_API_KEY", "sk-openai")
    route = _select_route(_args(), "json")

    assert route.backend == "openrouter"
    assert route.model == "microsoft/mai-transcribe-1.5"


def test_best_falls_back_to_openai(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    authinfo = tmp_path / ".authinfo"
    authinfo.write_text("", encoding="utf-8")
    authinfo.chmod(0o600)
    monkeypatch.delenv("YT_TRANSCRIBE_OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.setenv("YT_TRANSCRIBE_OPENAI_API_KEY", "sk-openai")
    route = _select_route(_args(preset="best", authinfo=authinfo), "json")

    assert route.backend == "openai"
    assert route.model == "gpt-4o-transcribe"


def test_quality_best_alias_selects_best_preset(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("YT_TRANSCRIBE_OPENROUTER_API_KEY", "sk-or")
    route = _select_route(_args(quality="best"), "json")

    assert route.preset == "best"
    assert route.model == "microsoft/mai-transcribe-1.5"


def test_quality_fast_alias_selects_fast_preset(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("YT_TRANSCRIBE_OPENROUTER_API_KEY", "sk-or")
    route = _select_route(_args(quality="fast"), "json")

    assert route.preset == "fast"
    assert route.model == "nvidia/parakeet-tdt-0.6b-v3"


def test_explicit_slash_model_infers_openrouter(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("YT_TRANSCRIBE_OPENROUTER_API_KEY", "sk-or")
    route = _select_route(_args(model="mistralai/voxtral-mini-transcribe"), "json")

    assert route.backend == "openrouter"
    assert route.model == "mistralai/voxtral-mini-transcribe"


def test_check_auth_does_not_require_url(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("YT_TRANSCRIBE_OPENAI_API_KEY", "sk-test")
    status = _run(
        _args(
            backend="openai",
            check_auth=True,
        )
    )

    assert status == 0
    assert capsys.readouterr().out.strip() == "openai: env:YT_TRANSCRIBE_OPENAI_API_KEY"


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
