from __future__ import annotations

from pathlib import Path

import pytest

from ai_transcribe.auth import AuthError, resolve_api_key


def test_authinfo_openai_lookup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    authinfo = tmp_path / ".authinfo"
    authinfo.write_text(
        "machine api.openai.com login apikey password sk-test\n",
        encoding="utf-8",
    )
    authinfo.chmod(0o600)
    monkeypatch.delenv("AI_TRANSCRIBE_OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("AI_TRANSCRIBE_OPENAI_API_KEY_CMD", raising=False)

    secret = resolve_api_key("openai", authinfo)

    assert secret.value == "sk-test"
    assert secret.source == f"authinfo:{authinfo}"


def test_env_takes_precedence_over_authinfo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    authinfo = tmp_path / ".authinfo"
    authinfo.write_text(
        "machine api.openai.com login apikey password sk-file\n",
        encoding="utf-8",
    )
    authinfo.chmod(0o600)
    monkeypatch.setenv("AI_TRANSCRIBE_OPENAI_API_KEY", "sk-env")

    secret = resolve_api_key("openai", authinfo)

    assert secret.value == "sk-env"
    assert secret.source == "env:AI_TRANSCRIBE_OPENAI_API_KEY"


def test_missing_key_error_names_provider(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    empty = tmp_path / ".authinfo"
    empty.write_text("", encoding="utf-8")
    empty.chmod(0o600)
    monkeypatch.delenv("AI_TRANSCRIBE_OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("AI_TRANSCRIBE_OPENROUTER_API_KEY_CMD", raising=False)

    with pytest.raises(AuthError, match="openrouter"):
        resolve_api_key("openrouter", empty)


def test_plain_authinfo_must_be_private(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    authinfo = tmp_path / ".authinfo"
    authinfo.write_text(
        "machine api.openai.com login apikey password sk-test\n",
        encoding="utf-8",
    )
    authinfo.chmod(0o644)
    monkeypatch.delenv("AI_TRANSCRIBE_OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("AI_TRANSCRIBE_OPENAI_API_KEY_CMD", raising=False)

    with pytest.raises(AuthError, match="permissions"):
        resolve_api_key("openai", authinfo)
