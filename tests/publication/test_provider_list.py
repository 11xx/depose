from __future__ import annotations

import base64
import builtins
from dataclasses import replace
from pathlib import Path

import pytest

from ai_transcribe.domain import ErrorCode, ProviderEnvelope, json_bytes
from ai_transcribe.provider import ProviderBounds, ProviderQuery, provider_list
from support.provider_list import install_assets
from support.provider_list import rows


def test_listing_never_constructs_http_clients_or_imports_engine(policy, tmp_path, monkeypatch):
    install_assets(policy, tmp_path)
    calls = []

    def forbidden(*args, **kwargs):
        calls.append(args)
        raise AssertionError("dispatch forbidden")

    original_import = builtins.__import__

    def imports(name, *args, **kwargs):
        if name in ("faster_whisper", "ctranslate2", "torch"):
            forbidden(name)
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", imports)
    monkeypatch.setattr("httpx.Client", forbidden)
    monkeypatch.setattr("httpx.AsyncClient", forbidden)
    monkeypatch.setattr("urllib.request.urlopen", forbidden)
    monkeypatch.setattr("socket.create_connection", forbidden)
    monkeypatch.setattr("subprocess.run", forbidden)
    monkeypatch.setattr("subprocess.check_output", forbidden)
    before = sorted(str(path) for path in tmp_path.rglob("*"))
    listed = rows(policy)
    assert listed["local:faster-whisper:cuda:large-v3"]["eligible"]
    assert before == sorted(str(path) for path in tmp_path.rglob("*"))
    assert not calls


def test_corrupt_model_and_runtime_are_unavailable(policy, tmp_path):
    model = install_assets(policy, tmp_path)
    (Path(model["path"]) / "tokenizer.json").write_bytes(b"corrupt")
    local = rows(policy)["local:faster-whisper:cuda:large-v3"]
    assert local["reasons"] == ["model-not-verified"]
    runtime = next(policy.paths.runtimes.glob("faster-whisper/*/env/bin/python"))
    runtime.write_bytes(b"corrupt")
    assert rows(policy)[local["id"]]["reasons"] == ["engine-not-installed", "model-not-verified"]


def test_unnamed_manifest_is_listed_by_digest(policy, tmp_path):
    model = install_assets(policy, tmp_path, name=None)
    row = rows(policy)[f"local:faster-whisper:cuda:{model['manifest_digest']}"]
    assert row["eligible"] and row["model_digest"] == model["manifest_digest"]
    assert row["model_repo"] == "example/whisper-model" and row["model_revision"] == "a" * 40
    assert row["languages"] is None


def test_worker_drift_refuses_listing_and_launch(policy, tmp_path, monkeypatch):
    from ai_transcribe.local.assets import LocalError
    from ai_transcribe.local.launch import launch_worker

    model = install_assets(policy, tmp_path)
    monkeypatch.setattr("ai_transcribe.local.runtime._worker_digest", lambda: "b" * 64)
    monkeypatch.setattr("subprocess.Popen", lambda *a, **kw: pytest.fail("stale worker started"))
    assert rows(policy)["local:faster-whisper:cuda:large-v3"]["reasons"] == ["engine-not-installed"]
    with pytest.raises(LocalError, match="packaged worker"):
        launch_worker(tmp_path / "request.json", tmp_path / "output.jsonl", profile="cuda",
                      model_digest=model["manifest_digest"], compute_type="float16", paths=policy.paths)


def test_invalid_packaged_lock_returns_typed_listing_and_plan(policy, tmp_path, monkeypatch):
    import shutil
    from ai_transcribe.local.runtime import LOCKS, runtime_status
    from ai_transcribe.resolution import PlanRequest, resolve_plan
    from ai_transcribe.domain import Processing

    locks = tmp_path / "locks"
    shutil.copytree(LOCKS, locks)
    (locks / "faster-whisper-cpu.txt").write_text("invalid requirements")
    monkeypatch.setattr("ai_transcribe.provider.runtime_status", lambda paths: runtime_status(paths, locks=locks))
    for result in (provider_list(ProviderQuery(600), policy), resolve_plan(PlanRequest(ProviderQuery(600)), policy)):
        assert result.status.processing is Processing.UNAVAILABLE
        assert result.problems[0].code is ErrorCode.ENGINE_NOT_INSTALLED
        assert result.problems[0].field == "runtime.lock"
        assert result.problems[0].recovery[0].operation == "manual"
        assert ProviderEnvelope.from_bytes(result.to_bytes()) == result


@pytest.mark.parametrize("name", ["large-v3", None])
def test_undeclared_local_language_stays_eligible_with_note(policy, tmp_path, name):
    model = install_assets(policy, tmp_path, name=name)
    selector = name or model["manifest_digest"]
    route = rows(policy, ProviderQuery(600, languages=("es",)))[f"local:faster-whisper:cuda:{selector}"]
    assert route["eligible"] and not route["reasons"]
    assert {"dimension": "language", "passed": True, "reason": "undeclared-language"} in route["checks"]
    assert not rows(policy, ProviderQuery(600, languages=("es", "pt")))[route["id"]]["eligible"]


def test_paging_round_trip_and_scope_binding(policy):
    query = ProviderQuery(600)
    first = provider_list(query, policy, bounds=ProviderBounds(3))
    assert first.schema == "ai-transcribe-provider/1"
    assert ProviderEnvelope.from_bytes(first.to_bytes()) == first
    assert first.counts["returned"] == 3 and first.counts["omitted"] == first.counts["total"] - 3
    cursor = first.data["next_cursor"]
    second = provider_list(query, policy, bounds=ProviderBounds(3, cursor))
    assert second.data["offset"] == 3 and second.data["omitted_before"] == 3
    assert {row["id"] for row in first.data["routes"]}.isdisjoint(row["id"] for row in second.data["routes"])
    changed = provider_list(ProviderQuery(601), policy, bounds=ProviderBounds(3, cursor))
    assert changed.problems[0].code is ErrorCode.SCOPE_ADVANCED
    assert changed.problems[0].recovery[0].operation == "provider list"
    changed = provider_list(query, replace(policy, credentials={}), bounds=ProviderBounds(3, cursor))
    assert changed.problems[0].code is ErrorCode.SCOPE_ADVANCED


def test_asset_changes_advance_scope_without_changing_catalog(policy, tmp_path):
    first = provider_list(ProviderQuery(600), policy, bounds=ProviderBounds(2))
    install_assets(policy, tmp_path)
    second = provider_list(ProviderQuery(600), policy, bounds=ProviderBounds(2, first.data["next_cursor"]))
    assert second.problems[0].code is ErrorCode.SCOPE_ADVANCED
    assert rows(policy)["local:faster-whisper:cuda:large-v3"]["price_evidence"]["catalog_sha256"] == first.data["catalog_sha256"]


@pytest.mark.parametrize("cursor", ["garbage", "x" * 513, base64.urlsafe_b64encode(json_bytes({"offset": -1})).decode()])
def test_invalid_cursor_is_typed(policy, cursor):
    response = provider_list(ProviderQuery(600), policy, bounds=ProviderBounds(1, cursor))
    assert response.problems[0].code is ErrorCode.INVALID_REQUEST


@pytest.mark.parametrize("limit", [0, -1, 101, True])
def test_bounds_refuse_unbounded_or_invalid_limits(limit):
    with pytest.raises(ValueError):
        ProviderBounds(limit)


@pytest.mark.parametrize("duration", [-1, float("inf"), float("nan")])
def test_invalid_duration_is_refused(duration):
    with pytest.raises(ValueError):
        ProviderQuery(duration)


