from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event

import pytest

from ai_transcribe.auth import Secret
from ai_transcribe.cli import (
    SelectedRoute,
    _write_derived_outputs,
    main as _run_cli,
    _extra_routes,
    _media_work_dir,
    _print_task_cost,
    _response_kind,
    _run,
    _run_accuracy_pass_with_fallback,
    _run_provider_pass,
    _run_config,
    _select_route,
    _select_routes,
    _select_timestamp_route,
    _timestamp_response_kind,
    _timestamp_track,
    _validate_transcription_args,
)
from ai_transcribe.presets import (
    OPENAI_GPT4O,
    OPENAI_GPT_TRANSCRIBE,
    OPENAI_WHISPER_1,
    OPENROUTER_MAI,
    OPENROUTER_MAI_2,
    OPENROUTER_VOXTRAL,
    OPENROUTER_WAV_MEDIA_POLICY,
)
from ai_transcribe.providers import (
    ModelUnavailableError,
    ProviderResult,
    ProviderWord,
    TranscriptionError,
    UnsupportedMediaError,
)


def _args(**overrides: object) -> argparse.Namespace:
    data = {
        "source": None,
        "backend": "auto",
        "model": None,
        "also": [],
        "preset": "balanced",
        "sort": "preset",
        "for_use_case": None,
        "timestamps": "chunk",
        "diarize": False,
        "authinfo": None,
        "info_json": None,
        "check_auth": False,
        "render_only": False,
        "list_presets": False,
        "prompt": None,
        "keyword": [],
        "language": None,
        "output_dir": None,
        "chunk_seconds": 1200,
        "cookies_from_browser": None,
        "force": False,
        "keep_temp_media": False,
    }
    data.update(overrides)
    return argparse.Namespace(**data)


def _recorded_bundle(args: argparse.Namespace, pass_id: str = "accuracy") -> dict[str, object]:
    """A bundle that already holds the accuracy pass `args` would select."""
    route = _select_route(args, _response_kind(args))
    return {
        "created_at": "2026-01-01T00:00:00+00:00",
        "source": {"metadata": {"id": "test", "title": "Test"}},
        "passes": [
            {
                "id": pass_id,
                "kind": "accuracy",
                "created_at": "2026-01-01T00:00:00+00:00",
                "backend": route.backend,
                "model": route.model,
                "response_kind": _response_kind(args),
                "chunks": [],
                "results": [],
                "usage": {"chunks": [], "total_cost": 0.0},
            }
        ],
        "tracks": {"canonical": {"source_pass_id": pass_id, "segments": []}},
    }


def test_route_without_a_per_minute_price_has_no_duration_only_cost_estimate(
    capsys: pytest.CaptureFixture[str],
) -> None:
    bundle = {"media": {"duration": 600}}
    passes = [{"model": "gpt-4o-transcribe-diarize", "usage": {"total_cost": None}}]

    _print_task_cost(bundle, passes)

    assert "Task cost: unavailable" in capsys.readouterr().err


def test_segment_timestamps_keep_accuracy_route_and_add_whisper_route(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AI_TRANSCRIBE_OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("AI_TRANSCRIBE_OPENROUTER_API_KEY", "sk-or")
    args = _args(timestamps="segment")

    accuracy_route = _select_route(args, _response_kind(args))
    timestamp_route = _select_timestamp_route(args)

    assert accuracy_route.backend == "openrouter"
    assert accuracy_route.model == "microsoft/mai-transcribe-2"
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
    assert route.model == "microsoft/mai-transcribe-2"


def test_best_uses_gpt_transcribe_with_only_openai(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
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
    assert route.model == "gpt-transcribe"


def test_contextual_requests_filter_to_gpt_transcribe(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AI_TRANSCRIBE_OPENROUTER_API_KEY", "sk-or")
    monkeypatch.setenv("AI_TRANSCRIBE_OPENAI_API_KEY", "sk-openai")

    prompt_route = _select_route(_args(prompt="A call about account AC-42"), "json")
    keyword_route = _select_route(_args(keyword=["AC-42"]), "json")
    multilingual_route = _select_route(_args(language=["en", "fr"]), "json")

    assert prompt_route.model == OPENAI_GPT_TRANSCRIBE.model
    assert keyword_route.model == OPENAI_GPT_TRANSCRIBE.model
    assert multilingual_route.model == OPENAI_GPT_TRANSCRIBE.model


def test_explicit_builtin_model_keeps_declared_capabilities(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AI_TRANSCRIBE_OPENAI_API_KEY", "sk-openai")

    route = _select_route(
        _args(model=OPENAI_GPT_TRANSCRIBE.model, keyword=["AC-42"], language=["en", "fr"]),
        "json",
    )

    assert route.model == OPENAI_GPT_TRANSCRIBE.model


def test_explicit_legacy_model_rejects_unsupported_context(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AI_TRANSCRIBE_OPENAI_API_KEY", "sk-openai")

    with pytest.raises(TranscriptionError, match="gpt-4o-transcribe does not support --keyword"):
        _select_route(_args(model=OPENAI_GPT4O.model, keyword=["AC-42"]), "json")
    with pytest.raises(TranscriptionError, match="gpt-4o-transcribe does not support --language"):
        _select_route(_args(model=OPENAI_GPT4O.model, language=["en", "fr"]), "json")


def test_explicit_non_builtin_model_allows_one_language_hint(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AI_TRANSCRIBE_OPENROUTER_API_KEY", "sk-openrouter")
    model = "openrouter/some-model"

    route = _select_route(_args(model=model, language=["pt"]), "json")

    assert route.model == model
    with pytest.raises(TranscriptionError, match="openrouter/some-model does not support --language"):
        _select_route(_args(model=model, language=["pt", "en"]), "json")
    with pytest.raises(TranscriptionError, match="openrouter/some-model does not support --prompt"):
        _select_route(_args(model=model, prompt="Context"), "json")
    with pytest.raises(TranscriptionError, match="openrouter/some-model does not support --keyword"):
        _select_route(_args(model=model, keyword=["AC-42"]), "json")


def test_fast_preset_selects_fast_model(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AI_TRANSCRIBE_OPENROUTER_API_KEY", "sk-or")
    route = _select_route(_args(preset="fast"), "json")

    assert route.preset == "fast"
    assert route.model == "nvidia/parakeet-tdt-0.6b-v3"


def test_default_preset_is_balanced(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AI_TRANSCRIBE_OPENROUTER_API_KEY", "sk-or")
    route = _select_route(_args(), "json")

    assert route.preset == "balanced"
    assert route.model == "microsoft/mai-transcribe-2"


def test_balanced_routes_keep_all_configured_candidates(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AI_TRANSCRIBE_OPENROUTER_API_KEY", "sk-or")
    monkeypatch.setenv("AI_TRANSCRIBE_OPENAI_API_KEY", "sk-openai")
    routes = _select_routes(_args(), "json")

    assert [route.model for route in routes] == [
        "microsoft/mai-transcribe-2",
        "mistralai/voxtral-small-24b-2507-stt",
        "mistralai/voxtral-mini-transcribe",
        "gpt-transcribe",
        "gpt-4o-mini-transcribe-2025-12-15",
        "gpt-4o-transcribe",
    ]


def test_sort_speed_reorders_preset_by_benchmark_speed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AI_TRANSCRIBE_OPENROUTER_API_KEY", "sk-or")
    monkeypatch.setenv("AI_TRANSCRIBE_OPENAI_API_KEY", "sk-openai")
    routes = _select_routes(_args(sort="speed"), "json")

    assert [route.model for route in routes] == [
        "microsoft/mai-transcribe-2",
        "mistralai/voxtral-mini-transcribe",
        "mistralai/voxtral-small-24b-2507-stt",
        "gpt-4o-mini-transcribe-2025-12-15",
        "gpt-transcribe",
        "gpt-4o-transcribe",
    ]
    assert routes[0].reason.startswith("sort=speed; ")


def test_run_config_preserves_legacy_language_field(monkeypatch: pytest.MonkeyPatch) -> None:
    config = _run_config(
        _args(language=["en", "fr"], keyword=["AC-42"]),
        _route_for(OPENAI_GPT_TRANSCRIBE),
        "json",
    )

    assert config["language"] == "en"
    assert config["languages"] == ["en", "fr"]
    assert config["keywords"] == ["AC-42"]


def test_parse_args_collects_repeated_context_hints(monkeypatch: pytest.MonkeyPatch) -> None:
    from ai_transcribe.cli import _parse_args

    args = _parse_args(["--check-auth", "--language", "en", "--language", "fr", "--keyword", "AC-42", "--keyword", "pi"])

    assert args.language == ["en", "fr"]
    assert args.keyword == ["AC-42", "pi"]


def test_sort_env_var_sets_default(monkeypatch: pytest.MonkeyPatch) -> None:
    from ai_transcribe.cli import _parse_args

    monkeypatch.setenv("AI_TRANSCRIBE_SORT", "speed")
    args = _parse_args(["--check-auth"])
    assert args.sort == "speed"

    monkeypatch.setenv("AI_TRANSCRIBE_SORT", "bogus")
    with pytest.raises(SystemExit):
        _parse_args(["--check-auth"])

    monkeypatch.delenv("AI_TRANSCRIBE_SORT")
    assert _parse_args(["--check-auth"]).sort == "preset"
    assert _parse_args(["--check-auth", "--sort", "speed"]).sort == "speed"


def _route_for(candidate) -> SelectedRoute:
    return SelectedRoute(
        backend=candidate.backend,
        model=candidate.model,
        preset="balanced",
        candidate=candidate,
        secret=Secret(value="sk-or", source="test"),
        reason=candidate.label,
    )


class _FakeProvider:
    def __init__(self, outcomes: dict[str, Exception | str]) -> None:
        self.outcomes = outcomes
        self.calls: list[str] = []

    def transcribe(self, chunk, *, model, response_kind, language, prompt, keywords) -> ProviderResult:
        self.calls.append(model)
        outcome = self.outcomes[model]
        if isinstance(outcome, Exception):
            raise outcome
        return ProviderResult(text=outcome, segments=[], words=[], usage=None, raw={})


def _fallback_run(monkeypatch: pytest.MonkeyPatch, tmp_path, provider: _FakeProvider, routes):
    monkeypatch.setattr("ai_transcribe.cli.client_for_backend", lambda backend, api_key: provider)
    monkeypatch.setattr("ai_transcribe.cli.adapt_chunk_to_policy", lambda chunk, policy: chunk)
    chunk = tmp_path / "chunk_0000.mp3"
    chunk.write_bytes(b"audio")
    return _run_accuracy_pass_with_fallback(
        routes,
        response_kind="json",
        chunks=[chunk],
        args=_args(),
        duration=10,
    )


def test_timestamp_pass_does_not_inherit_accuracy_context(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    class CapturingProvider:
        calls: list[tuple[tuple[str, ...], str | None, tuple[str, ...]]] = []

        def transcribe(self, chunk, *, model, response_kind, language, prompt, keywords) -> ProviderResult:
            self.calls.append((language, prompt, keywords))
            return ProviderResult(text="timed", segments=[], words=[], usage=None, raw={})

    provider = CapturingProvider()
    monkeypatch.setattr("ai_transcribe.cli.client_for_backend", lambda backend, api_key: provider)
    monkeypatch.setattr("ai_transcribe.cli.adapt_chunk_to_policy", lambda chunk, policy: chunk)
    chunk = tmp_path / "chunk_0000.m4a"
    chunk.write_bytes(b"audio")

    _run_provider_pass(
        route=_route_for(OPENAI_WHISPER_1),
        kind="timestamps",
        response_kind="verbose_segment",
        chunks=[chunk],
        args=_args(language=["en"], prompt="format this", keyword=["AC-42"]),
        duration=1,
        use_context=False,
    )

    assert provider.calls == [((), None, ())]


def test_fallback_moves_to_next_candidate_when_model_unavailable(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    provider = _FakeProvider(
        {
            OPENROUTER_VOXTRAL.model: ModelUnavailableError("HTTP 404: no endpoints for data policy"),
            OPENROUTER_MAI.model: "hello from mai",
        }
    )
    routes = (_route_for(OPENROUTER_VOXTRAL), _route_for(OPENROUTER_MAI))

    route, pass_data, results = _fallback_run(monkeypatch, tmp_path, provider, routes)

    assert route.model == OPENROUTER_MAI.model
    assert pass_data["model"] == OPENROUTER_MAI.model
    assert results[0].text == "hello from mai"
    assert provider.calls == [OPENROUTER_VOXTRAL.model, OPENROUTER_MAI.model]


def test_fallback_reraises_when_all_candidates_unavailable(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    provider = _FakeProvider(
        {
            OPENROUTER_VOXTRAL.model: ModelUnavailableError("HTTP 404"),
            OPENROUTER_MAI.model: ModelUnavailableError("HTTP 404"),
        }
    )
    routes = (_route_for(OPENROUTER_VOXTRAL), _route_for(OPENROUTER_MAI))

    with pytest.raises(ModelUnavailableError):
        _fallback_run(monkeypatch, tmp_path, provider, routes)


def test_fallback_does_not_swallow_other_transcription_errors(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    provider = _FakeProvider(
        {
            OPENROUTER_VOXTRAL.model: TranscriptionError("HTTP 429: rate limited"),
            OPENROUTER_MAI.model: "should not be reached",
        }
    )
    routes = (_route_for(OPENROUTER_VOXTRAL), _route_for(OPENROUTER_MAI))

    with pytest.raises(TranscriptionError):
        _fallback_run(monkeypatch, tmp_path, provider, routes)
    assert provider.calls == [OPENROUTER_VOXTRAL.model]


class _FormatFakeProvider:
    """Rejects any chunk that is not the re-encoded opus/ogg with HTTP 422."""

    def __init__(self, text: str) -> None:
        self.text = text
        self.seen: list[str] = []

    def transcribe(self, chunk, *, model, response_kind, language, prompt, keywords) -> ProviderResult:
        self.seen.append(chunk.name)
        if chunk.suffix != ".ogg":
            raise UnsupportedMediaError("OpenRouter transcription failed: HTTP 422: Provider returned 422")
        return ProviderResult(text=self.text, segments=[], words=[], usage=None, raw={})


def test_provider_422_reencodes_chunk_and_retries_same_model(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    from ai_transcribe.cli import _transcribe_chunk

    provider = _FormatFakeProvider("recovered")
    chunk = tmp_path / "chunk_0000.m4a"
    chunk.write_bytes(b"aac")

    def fake_transcode(path, policy):
        safe = path.with_suffix(f".reencoded.{policy.safe_extension}")
        safe.write_bytes(b"opus")
        return safe

    monkeypatch.setattr("ai_transcribe.cli.transcode_chunk_to_safe", fake_transcode)

    result = _transcribe_chunk(
        provider,
        chunk,
        route=_route_for(OPENROUTER_MAI),
        response_kind="json",
        language=(),
        prompt=None,
        keywords=(),
    )

    assert result.text == "recovered"
    assert provider.seen == ["chunk_0000.m4a", "chunk_0000.reencoded.ogg"]


def test_provider_422_on_already_reencoded_chunk_reraises(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    from ai_transcribe.cli import _transcribe_chunk

    # A provider that rejects everything, even the re-encoded chunk.
    class _AlwaysReject:
        def transcribe(self, chunk, *, model, response_kind, language, prompt, keywords):
            raise UnsupportedMediaError("HTTP 422: Provider returned 422")

    chunk = tmp_path / "chunk_0000.reencoded.ogg"
    chunk.write_bytes(b"opus")

    def fail_if_called(path, policy):  # pragma: no cover - must not run
        raise AssertionError("should not re-encode an already re-encoded chunk")

    monkeypatch.setattr("ai_transcribe.cli.transcode_chunk_to_safe", fail_if_called)

    with pytest.raises(UnsupportedMediaError):
        _transcribe_chunk(
            _AlwaysReject(),
            chunk,
            route=_route_for(OPENROUTER_MAI),
            response_kind="json",
            language=(),
            prompt=None,
            keywords=(),
        )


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


def test_media_work_dir_retains_default_cache_for_retry(tmp_path) -> None:
    retry_dir = tmp_path / ".retry-media"
    with _media_work_dir(retry_dir) as work_dir:
        marker = work_dir / "chunks" / "chunk_0000.mp3"
        marker.parent.mkdir()
        marker.write_bytes(b"chunk")

    assert marker.exists()


def test_media_work_dir_announces_retry_cache_reuse(tmp_path, capsys) -> None:
    retry_dir = tmp_path / ".retry-media"
    with _media_work_dir(retry_dir) as work_dir:
        (work_dir / "source.ogg").write_bytes(b"audio")
    with _media_work_dir(retry_dir):
        pass

    assert f"Reusing media from the previous run: {retry_dir}" in capsys.readouterr().err


def test_media_work_dir_retains_cache_after_failure(tmp_path, capsys) -> None:
    retry_dir = tmp_path / ".retry-media"
    with pytest.raises(TranscriptionError):
        with _media_work_dir(retry_dir) as work_dir:
            (work_dir / "source.ogg").write_bytes(b"audio")
            raise TranscriptionError("provider failed")

    assert (retry_dir / "source.ogg").exists()
    assert "rerun the same command to reuse, --force to discard" in capsys.readouterr().err


def test_media_work_dir_removes_empty_cache_after_early_failure(tmp_path) -> None:
    retry_dir = tmp_path / ".retry-media"
    with pytest.raises(TranscriptionError):
        with _media_work_dir(retry_dir):
            raise TranscriptionError("setup failed")

    assert not retry_dir.exists()


def test_completed_bundle_cleans_stale_retry_cache(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    from ai_transcribe.bundle import BUNDLE_FILENAME

    monkeypatch.setenv("AI_TRANSCRIBE_OPENROUTER_API_KEY", "sk-or")
    source = tmp_path / "source.ogg"
    source.write_bytes(b"audio")
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    (output_dir / BUNDLE_FILENAME).write_text("{}", encoding="utf-8")
    retry_file = output_dir / ".retry-media" / "source.ogg"
    retry_file.parent.mkdir()
    retry_file.write_bytes(b"cached audio")
    monkeypatch.setattr(
        "ai_transcribe.cli.resolve_local_source",
        lambda source, info_json: (Path(source), {"id": "test", "title": "Test"}),
    )
    monkeypatch.setattr("ai_transcribe.cli.output_directory", lambda base, metadata: output_dir)
    args = _args(source=str(source), output_dir=tmp_path)
    monkeypatch.setattr("ai_transcribe.cli.read_bundle", lambda path: _recorded_bundle(args))
    monkeypatch.setattr("ai_transcribe.cli._write_derived_outputs", lambda output, bundle: output / "transcript.md")

    status = _run(args)

    assert status == 0
    assert not retry_file.parent.exists()


def test_recorded_pass_is_reused_without_media_or_provider_calls(
    monkeypatch: pytest.MonkeyPatch, tmp_path, capsys
) -> None:
    from ai_transcribe.bundle import BUNDLE_FILENAME

    monkeypatch.setenv("AI_TRANSCRIBE_OPENROUTER_API_KEY", "sk-or")
    source = tmp_path / "source.ogg"
    source.write_bytes(b"audio")
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    (output_dir / BUNDLE_FILENAME).write_text("{}", encoding="utf-8")
    monkeypatch.setattr(
        "ai_transcribe.cli.resolve_local_source",
        lambda source, info_json: (Path(source), {"id": "test", "title": "Test"}),
    )
    monkeypatch.setattr("ai_transcribe.cli.output_directory", lambda base, metadata: output_dir)
    args = _args(source=str(source), output_dir=tmp_path)
    monkeypatch.setattr("ai_transcribe.cli.read_bundle", lambda path: _recorded_bundle(args))
    monkeypatch.setattr("ai_transcribe.cli._write_derived_outputs", lambda output, bundle: output / "transcript.md")

    def fail(*_args, **_kwargs):
        raise AssertionError("a recorded pass must not touch media or the provider")

    monkeypatch.setattr("ai_transcribe.cli.make_chunks", fail)
    monkeypatch.setattr("ai_transcribe.cli._run_accuracy_pass_with_fallback", fail)

    assert _run(args) == 0
    err = capsys.readouterr().err
    assert "Reusing recorded openrouter:" in err
    assert "Task cost: $0" in err


def test_new_model_transcribes_and_keeps_the_recorded_pass(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    from ai_transcribe.bundle import BUNDLE_FILENAME

    monkeypatch.setenv("AI_TRANSCRIBE_OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("AI_TRANSCRIBE_OPENROUTER_API_KEY", "sk-or")
    source = tmp_path / "source.ogg"
    source.write_bytes(b"audio")
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    (output_dir / BUNDLE_FILENAME).write_text("{}", encoding="utf-8")
    recorded = _recorded_bundle(_args(backend="openrouter"), pass_id="recorded-mai")
    monkeypatch.setattr(
        "ai_transcribe.cli.resolve_local_source",
        lambda source, info_json: (Path(source), {"id": "test", "title": "Test"}),
    )
    monkeypatch.setattr("ai_transcribe.cli.output_directory", lambda base, metadata: output_dir)
    monkeypatch.setattr("ai_transcribe.cli.read_bundle", lambda path: recorded)
    monkeypatch.setattr("ai_transcribe.cli.make_chunks", lambda *args, **kwargs: ([source], 1200))
    monkeypatch.setattr(
        "ai_transcribe.cli._run_accuracy_pass_with_fallback",
        lambda routes, **kwargs: (routes[0], {"id": "fresh-openai", "kind": "accuracy"}, []),
    )
    written: dict[str, object] = {}
    monkeypatch.setattr("ai_transcribe.cli.build_bundle", lambda **kwargs: written.update(kwargs) or {})
    monkeypatch.setattr("ai_transcribe.cli.write_bundle", lambda output, bundle: None)
    monkeypatch.setattr("ai_transcribe.cli._write_derived_outputs", lambda output, bundle: output / "transcript.md")

    assert _run(_args(source=str(source), output_dir=tmp_path, backend="openai")) == 0

    assert [entry["id"] for entry in written["passes"]] == ["recorded-mai", "fresh-openai"]
    assert written["canonical_pass_id"] == "fresh-openai"
    assert written["created_at"] == "2026-01-01T00:00:00+00:00"


def test_incomplete_bundle_resumes_retained_media(
    monkeypatch: pytest.MonkeyPatch, tmp_path, capsys
) -> None:
    from ai_transcribe.bundle import BUNDLE_FILENAME

    monkeypatch.setenv("AI_TRANSCRIBE_OPENROUTER_API_KEY", "sk-or")
    source = tmp_path / "source.ogg"
    source.write_bytes(b"audio")
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    bundle_path = output_dir / BUNDLE_FILENAME
    bundle_path.write_text("{", encoding="utf-8")
    retry_file = output_dir / ".retry-media" / "source.ogg"
    retry_file.parent.mkdir()
    retry_file.write_bytes(b"cached audio")
    accuracy_calls = 0
    monkeypatch.setattr(
        "ai_transcribe.cli.resolve_local_source",
        lambda source, info_json: (Path(source), {"id": "test", "title": "Test"}),
    )
    monkeypatch.setattr("ai_transcribe.cli.output_directory", lambda base, metadata: output_dir)
    monkeypatch.setattr("ai_transcribe.cli.make_chunks", lambda *args, **kwargs: ([source], 1200))

    def run_accuracy(routes, **kwargs):
        nonlocal accuracy_calls
        accuracy_calls += 1
        return routes[0], {"id": "accuracy"}, []

    monkeypatch.setattr("ai_transcribe.cli._run_accuracy_pass_with_fallback", run_accuracy)
    monkeypatch.setattr("ai_transcribe.cli.build_bundle", lambda **kwargs: {})
    monkeypatch.setattr("ai_transcribe.cli.write_bundle", lambda output, bundle: None)
    monkeypatch.setattr("ai_transcribe.cli._write_derived_outputs", lambda output, bundle: output / "transcript.md")

    status = _run(_args(source=str(source), output_dir=tmp_path))

    assert status == 0
    assert accuracy_calls == 1
    assert f"Ignoring incomplete bundle and resuming cached media: {bundle_path}" in capsys.readouterr().err


def test_success_keeps_retry_media_when_requested(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    monkeypatch.setenv("AI_TRANSCRIBE_OPENROUTER_API_KEY", "sk-or")
    source = tmp_path / "source.ogg"
    source.write_bytes(b"audio")
    output_dir = tmp_path / "output"
    retry_file = output_dir / ".retry-media" / "source.ogg"
    retry_file.parent.mkdir(parents=True)
    retry_file.write_bytes(b"cached audio")
    monkeypatch.setattr(
        "ai_transcribe.cli.resolve_local_source",
        lambda source, info_json: (Path(source), {"id": "test", "title": "Test"}),
    )
    monkeypatch.setattr("ai_transcribe.cli.output_directory", lambda base, metadata: output_dir)
    monkeypatch.setattr("ai_transcribe.cli.make_chunks", lambda *args, **kwargs: ([source], 1200))
    monkeypatch.setattr(
        "ai_transcribe.cli._run_accuracy_pass_with_fallback",
        lambda routes, **kwargs: (routes[0], {"id": "accuracy"}, []),
    )
    monkeypatch.setattr("ai_transcribe.cli.build_bundle", lambda **kwargs: {})
    monkeypatch.setattr("ai_transcribe.cli.write_bundle", lambda output, bundle: None)
    monkeypatch.setattr("ai_transcribe.cli._write_derived_outputs", lambda output, bundle: output / "transcript.md")

    status = _run(_args(source=str(source), output_dir=tmp_path, keep_temp_media=True))

    assert status == 0
    assert retry_file.exists()


def test_identical_runs_serialize_and_reuse_completed_bundle(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    from ai_transcribe.bundle import BUNDLE_FILENAME

    monkeypatch.setenv("AI_TRANSCRIBE_OPENROUTER_API_KEY", "sk-or")
    source = tmp_path / "source.ogg"
    source.write_bytes(b"audio")
    output_dir = tmp_path / "output"
    accuracy_started = Event()
    allow_accuracy = Event()
    accuracy_calls = 0
    monkeypatch.setattr(
        "ai_transcribe.cli.resolve_local_source",
        lambda source, info_json: (Path(source), {"id": "test", "title": "Test"}),
    )
    monkeypatch.setattr("ai_transcribe.cli.output_directory", lambda base, metadata: output_dir)
    monkeypatch.setattr("ai_transcribe.cli.make_chunks", lambda *args, **kwargs: ([source], 1200))

    def run_accuracy(routes, **kwargs):
        nonlocal accuracy_calls
        accuracy_calls += 1
        accuracy_started.set()
        assert allow_accuracy.wait(timeout=5)
        return routes[0], {"id": "accuracy"}, []

    monkeypatch.setattr("ai_transcribe.cli._run_accuracy_pass_with_fallback", run_accuracy)
    monkeypatch.setattr("ai_transcribe.cli.build_bundle", lambda **kwargs: {})
    monkeypatch.setattr(
        "ai_transcribe.cli.write_bundle",
        lambda output, bundle: (output / BUNDLE_FILENAME).write_text("{}", encoding="utf-8"),
    )
    args = _args(source=str(source), output_dir=tmp_path)
    monkeypatch.setattr("ai_transcribe.cli.read_bundle", lambda path: _recorded_bundle(args))
    monkeypatch.setattr("ai_transcribe.cli._write_derived_outputs", lambda output, bundle: output / "transcript.md")

    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(_run, args)
        assert accuracy_started.wait(timeout=5)
        second = pool.submit(_run, args)
        allow_accuracy.set()
        assert first.result(timeout=5) == 0
        assert second.result(timeout=5) == 0

    assert accuracy_calls == 1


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
        [(0.0, 10.0)],
    )

    assert track["source_pass_id"] == "timestamps-pass"
    assert track["mode"] == "word"
    assert track["words"] == [
        {"start": 0.0, "end": 0.5, "text": "hello", "chunk_index": 0},
        {"start": 0.6, "end": 1.2, "text": "world", "chunk_index": 0},
    ]


def test_also_resolves_backend_prefixed_and_bare_model_specs(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AI_TRANSCRIBE_OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("AI_TRANSCRIBE_OPENROUTER_API_KEY", "sk-or")

    routes = _extra_routes(
        _args(also=["openai:gpt-transcribe", "microsoft/mai-transcribe-1.5", "some/unlisted-model"]),
        "json",
    )

    assert [(route.backend, route.model) for route in routes] == [
        ("openai", "gpt-transcribe"),
        ("openrouter", "microsoft/mai-transcribe-1.5"),
        ("openrouter", "some/unlisted-model"),
    ]


def test_also_rejects_a_model_that_cannot_honor_an_active_hint(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AI_TRANSCRIBE_OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("AI_TRANSCRIBE_OPENROUTER_API_KEY", "sk-or")

    # Silently transcribing without the requested context is the failure this
    # guards; the roster declares only verified request capabilities.
    with pytest.raises(TranscriptionError, match="does not support --keyword"):
        _extra_routes(_args(also=["microsoft/mai-transcribe-1.5"], keyword=["AC-42"]), "json")
    with pytest.raises(TranscriptionError, match="does not support --prompt"):
        _extra_routes(_args(also=["microsoft/mai-transcribe-1.5"], prompt="Context"), "json")
    with pytest.raises(TranscriptionError, match="does not support --language"):
        _extra_routes(_args(also=["openai:gpt-4o-transcribe"], language=["en", "fr"]), "json")


def test_also_rejects_a_model_that_cannot_diarize(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AI_TRANSCRIBE_OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("AI_TRANSCRIBE_OPENROUTER_API_KEY", "sk-or")

    with pytest.raises(TranscriptionError, match="does not support --diarize"):
        _extra_routes(_args(also=["openai:gpt-transcribe"], diarize=True), "diarized")

    routes = _extra_routes(_args(also=["openai:gpt-4o-transcribe-diarize"], diarize=True), "diarized")

    assert routes[0].model == "gpt-4o-transcribe-diarize"


def test_also_rejects_a_backend_prefix_that_contradicts_the_roster(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AI_TRANSCRIBE_OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("AI_TRANSCRIBE_OPENROUTER_API_KEY", "sk-or")

    with pytest.raises(TranscriptionError, match="is an openai model"):
        _extra_routes(_args(also=["openrouter:gpt-transcribe"]), "json")


def _two_model_bundle() -> dict[str, object]:
    def accuracy(pass_id: str, backend: str, model: str, text: str) -> dict[str, object]:
        return {
            "id": pass_id,
            "kind": "accuracy",
            "backend": backend,
            "model": model,
            "response_kind": "json",
            "chunks": [{"index": 0, "start": 0.0, "end": 60.0}],
            "results": [{"text": text, "segments": [], "words": [], "usage": None, "raw": {}}],
            "usage": {"chunks": [], "total_cost": 0.0},
        }

    canonical = accuracy("p-gpt", "openai", "gpt-transcribe", "we used Claude here")
    other = accuracy("p-mai", "openrouter", "microsoft/mai-transcribe-1.5", "we used cloud here")
    return {
        "schema": "ai-transcribe.bundle",
        "schema_version": 1,
        "source": {"metadata": {"id": "test", "title": "Test"}},
        "passes": [other, canonical],
        "tracks": {
            "canonical": {
                "source_pass_id": "p-gpt",
                "segments": [
                    {
                        "start": 0.0,
                        "end": 60.0,
                        "text": "we used Claude here",
                        "chunk_index": 0,
                        "speaker": None,
                        "source": "chunk",
                    }
                ],
            }
        },
    }


def test_derived_outputs_pair_each_model_with_its_own_segments(tmp_path) -> None:
    final = _write_derived_outputs(tmp_path, _two_model_bundle())

    assert final.name == "transcript.md"
    written = sorted(path.name for path in tmp_path.iterdir())
    assert written == [
        "meta.json",
        "segments-gpt-transcribe.jsonl",
        "segments-mai-transcribe-1.5.jsonl",
        "segments.jsonl",
        "transcript-gpt-transcribe.md",
        "transcript-mai-transcribe-1.5.md",
        "transcript.diff.md",
        "transcript.md",
        "usage.json",
    ]
    assert (tmp_path / "segments.jsonl").read_bytes() == (
        tmp_path / "segments-gpt-transcribe.jsonl"
    ).read_bytes()
    assert (tmp_path / "transcript.md").read_bytes() == (
        tmp_path / "transcript-gpt-transcribe.md"
    ).read_bytes()


def test_divergence_view_reports_where_the_models_disagree(tmp_path) -> None:
    _write_derived_outputs(tmp_path, _two_model_bundle())

    text = (tmp_path / "transcript.diff.md").read_text(encoding="utf-8")

    assert "- Reference model: gpt-transcribe" in text
    assert "`Claude`" in text
    assert "`cloud`" in text


def test_a_single_model_bundle_removes_a_stale_divergence_view(tmp_path) -> None:
    bundle = _two_model_bundle()
    _write_derived_outputs(tmp_path, bundle)
    assert (tmp_path / "transcript.diff.md").exists()

    bundle["passes"] = [entry for entry in bundle["passes"] if entry["id"] == "p-gpt"]
    _write_derived_outputs(tmp_path, bundle)

    assert not (tmp_path / "transcript.diff.md").exists()


def test_render_only_rebuilds_from_a_bundle_without_credentials(
    monkeypatch: pytest.MonkeyPatch, tmp_path, capsys
) -> None:
    from ai_transcribe.bundle import BUNDLE_FILENAME, write_bundle

    for variable in ("AI_TRANSCRIBE_OPENAI_API_KEY", "AI_TRANSCRIBE_OPENROUTER_API_KEY"):
        monkeypatch.delenv(variable, raising=False)
    write_bundle(tmp_path, _two_model_bundle())

    def fail(*_args, **_kwargs):
        raise AssertionError("--render-only must not resolve credentials or fetch media")

    monkeypatch.setattr("ai_transcribe.cli._select_routes", fail)
    monkeypatch.setattr("ai_transcribe.cli.fetch_metadata", fail)

    assert _run(_args(source=str(tmp_path), render_only=True)) == 0
    assert (tmp_path / "transcript.diff.md").exists()
    assert capsys.readouterr().out.strip().endswith("transcript.md")

    assert _run(_args(source=str(tmp_path / BUNDLE_FILENAME), render_only=True)) == 0


def test_render_only_reports_a_missing_bundle(tmp_path) -> None:
    assert _run_cli(["--render-only", str(tmp_path)]) == 1


def test_also_does_not_re_run_a_model_already_being_transcribed(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    monkeypatch.setenv("AI_TRANSCRIBE_OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("AI_TRANSCRIBE_OPENROUTER_API_KEY", "sk-or")
    source = tmp_path / "source.ogg"
    source.write_bytes(b"audio")
    output_dir = tmp_path / "output"
    transcribed: list[str] = []
    monkeypatch.setattr(
        "ai_transcribe.cli.resolve_local_source",
        lambda source, info_json: (Path(source), {"id": "test", "title": "Test"}),
    )
    monkeypatch.setattr("ai_transcribe.cli.output_directory", lambda base, metadata: output_dir)
    monkeypatch.setattr("ai_transcribe.cli.make_chunks", lambda *args, **kwargs: ([source], 1200))

    def run_accuracy(routes, **kwargs):
        transcribed.append(routes[0].model)
        return routes[0], {"id": "primary", "kind": "accuracy"}, []

    def run_pass(*, route, kind, **kwargs):
        transcribed.append(route.model)
        return {"id": f"extra-{route.model}", "kind": kind}, []

    monkeypatch.setattr("ai_transcribe.cli._run_accuracy_pass_with_fallback", run_accuracy)
    monkeypatch.setattr("ai_transcribe.cli._run_provider_pass", run_pass)
    monkeypatch.setattr("ai_transcribe.cli.build_bundle", lambda **kwargs: {})
    monkeypatch.setattr("ai_transcribe.cli.write_bundle", lambda output, bundle: None)
    monkeypatch.setattr("ai_transcribe.cli._write_derived_outputs", lambda output, bundle: output / "transcript.md")

    status = _run(
        _args(
            source=str(source),
            output_dir=tmp_path,
            backend="openai",
            preset="best",
            # The primary route and both --also specs name the same model.
            also=["openai:gpt-transcribe", "gpt-transcribe"],
        )
    )

    assert status == 0
    assert transcribed == ["gpt-transcribe"], "the same model must be transcribed once, not billed per mention"


def test_also_wav_route_caps_the_canonical_chunk_length(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    monkeypatch.setenv("AI_TRANSCRIBE_OPENROUTER_API_KEY", "sk-or")
    source = tmp_path / "source.ogg"
    source.write_bytes(b"audio")
    requested: list[int] = []
    monkeypatch.setattr(
        "ai_transcribe.cli.resolve_local_source",
        lambda source, info_json: (Path(source), {"id": "test", "title": "Test"}),
    )
    monkeypatch.setattr("ai_transcribe.cli.output_directory", lambda base, metadata: tmp_path / "output")

    def make_chunks(audio_path, chunks_dir, *, chunk_seconds, policy):
        requested.append(chunk_seconds)
        return [source], chunk_seconds

    monkeypatch.setattr("ai_transcribe.cli.make_chunks", make_chunks)
    monkeypatch.setattr(
        "ai_transcribe.cli._run_accuracy_pass_with_fallback",
        lambda routes, **kwargs: (routes[0], {"id": "primary", "kind": "accuracy"}, []),
    )
    monkeypatch.setattr(
        "ai_transcribe.cli._run_provider_pass",
        lambda *, route, kind, **kwargs: ({"id": f"extra-{route.model}", "kind": kind}, []),
    )
    monkeypatch.setattr("ai_transcribe.cli.build_bundle", lambda **kwargs: {})
    monkeypatch.setattr("ai_transcribe.cli.write_bundle", lambda output, bundle: None)
    monkeypatch.setattr("ai_transcribe.cli._write_derived_outputs", lambda output, bundle: output / "transcript.md")

    status = _run(
        _args(
            source=str(source),
            output_dir=tmp_path,
            backend="openrouter",
            preset="best",
            also=["meta/muse-voice-transcribe-1.0"],
        )
    )

    assert status == 0
    assert requested == [OPENROUTER_WAV_MEDIA_POLICY.max_safe_chunk_seconds]


def test_a_canonical_id_naming_no_accuracy_pass_still_renders(tmp_path) -> None:
    bundle = _two_model_bundle()
    bundle["tracks"]["canonical"]["source_pass_id"] = "p-absent"

    final = _write_derived_outputs(tmp_path, bundle)

    assert final.name == "transcript.md"
    assert final.exists()
    assert not (tmp_path / "transcript.diff.md").exists()


def test_for_technical_promotes_the_model_that_keeps_proper_nouns(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("AI_TRANSCRIBE_OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("AI_TRANSCRIBE_OPENROUTER_API_KEY", "sk-or")

    default = _select_routes(_args(preset="best"), "json")
    technical = _select_routes(_args(preset="best", for_use_case="technical"), "json")
    verbatim = _select_routes(_args(preset="best", for_use_case="verbatim"), "json")

    assert default[0].model == OPENROUTER_MAI_2.model
    assert technical[0].model == OPENAI_GPT_TRANSCRIBE.model
    assert verbatim[0].model == OPENROUTER_MAI.model
    assert "for=technical" in technical[0].reason


def test_for_reorders_without_excluding_any_candidate(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AI_TRANSCRIBE_OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("AI_TRANSCRIBE_OPENROUTER_API_KEY", "sk-or")

    default = _select_routes(_args(preset="best"), "json")
    technical = _select_routes(_args(preset="best", for_use_case="technical"), "json")

    # Weights are dated field observations over a small roster, so an unobserved
    # model must stay reachable as a fallback rather than being filtered out.
    assert sorted(route.model for route in technical) == sorted(route.model for route in default)


def test_for_leaves_an_explicit_model_alone(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AI_TRANSCRIBE_OPENROUTER_API_KEY", "sk-or")

    routes = _select_routes(
        _args(model=OPENROUTER_MAI.model, for_use_case="technical"), "json"
    )

    assert [route.model for route in routes] == [OPENROUTER_MAI.model]
