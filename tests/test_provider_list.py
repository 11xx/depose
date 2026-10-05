from __future__ import annotations

import base64
import builtins
from dataclasses import replace
from pathlib import Path

import pytest

from ai_transcribe.domain import ErrorCode, ProviderEnvelope, json_bytes
from ai_transcribe.local.assets import MODEL_MANIFEST, LocalPaths, write_json
from ai_transcribe.local.models import build_manifest, import_model
from ai_transcribe.local.runtime import install_runtime
from ai_transcribe.provider import ProviderBounds, ProviderPolicy, ProviderQuery, provider_list


@pytest.fixture
def policy(tmp_path):
    paths = LocalPaths(data=tmp_path / "data", cache=tmp_path / "cache", config=tmp_path / "config")
    return ProviderPolicy(price_max_age_days=30, as_of="2026-10-05", paths=paths,
                          credentials={"openai": True, "openrouter": True})


def fake_installer(root, lock, requirements):
    executable = root / "env/bin/python"
    executable.parent.mkdir(parents=True)
    executable.write_bytes(b"example executable")
    executable.chmod(0o700)
    return {"python_version": lock["python"]["version"], "versions": lock["distributions"],
            "python_path": "env/bin/python", "site_packages": "env/lib/python3.12/site-packages"}


def install_assets(policy, directory, *, profile="cuda", name="large-v3"):
    install_runtime(profile, paths=policy.paths, installer=fake_installer)
    root = directory / "supplied-model"
    root.mkdir()
    for filename, content in {
        "model.bin": b"example weights", "config.json": b'{"model_type":"Whisper"}',
        "tokenizer.json": b'{"model":{"type":"BPE"}}',
        "preprocessor_config.json": b'{"sampling_rate":16000}', "vocabulary.json": b'["example"]',
    }.items():
        (root / filename).write_bytes(content)
    write_json(root / MODEL_MANIFEST, build_manifest(root, repo="example/whisper-model", revision="a" * 40))
    return import_model(root, paths=policy.paths, name=name)


def rows(policy, query=None):
    envelope = provider_list(query or ProviderQuery(600), policy, bounds=ProviderBounds(100))
    return {row["id"]: row for row in envelope.data["routes"]}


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


def test_missing_assets_report_separate_reasons_and_zero_cost(policy):
    local = rows(policy)["local:faster-whisper:cuda:large-v3"]
    assert local["reasons"] == ["engine-not-installed", "model-not-verified"]
    assert local["cost"]["estimated_usd"] == 0
    assert local["qualification"] == "unqualified"
    assert local["segment_timing"] == local["word_timing"] == "native"
    assert {"en", "pt", "zh"} <= set(local["languages"])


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


def test_cloud_credentials_policy_and_input_checks_stay_independent(policy):
    denied = replace(policy, credentials={}, offline=True, allow_cloud=False)
    cloud = rows(denied, ProviderQuery(600, input_kind="image"))["openai:gpt-transcribe"]
    assert set(cloud["reasons"]) == {"offline-mode", "credential-absent", "input-unsupported", "data-policy-denied"}
    assert next(check for check in cloud["checks"] if check["dimension"] == "price")["passed"]
    zdr = rows(replace(policy, require_zdr=True))
    assert zdr["openrouter:microsoft/mai-transcribe-2"]["eligible"]
    assert "data-policy-denied" in zdr["openai:gpt-transcribe"]["reasons"]


@pytest.mark.parametrize("name", ["large-v3", None])
def test_undeclared_local_language_stays_eligible_with_note(policy, tmp_path, name):
    model = install_assets(policy, tmp_path, name=name)
    selector = name or model["manifest_digest"]
    route = rows(policy, ProviderQuery(600, languages=("es",)))[f"local:faster-whisper:cuda:{selector}"]
    assert route["eligible"] and not route["reasons"]
    assert {"dimension": "language", "passed": True, "reason": "undeclared-language"} in route["checks"]
    assert not rows(policy, ProviderQuery(600, languages=("es", "pt")))[route["id"]]["eligible"]


def test_cost_duration_ceiling_and_exact_boundary(policy):
    cloud = rows(policy)["openai:gpt-transcribe"]
    assert cloud["cost"]["estimated_usd"] == 0.045
    assert cloud["cost"]["ceiling_usd"] == 0.20
    assert cloud["price_evidence"]["observed_on"] == "2026-10-05"
    assert "cost-ceiling-exceeded" in rows(policy, ProviderQuery(3600))[cloud["id"]]["reasons"]
    boundary = rows(replace(policy, max_cost_usd=0.045))[cloud["id"]]
    assert boundary["eligible"]


def test_unknown_stale_and_future_prices_fail_closed(policy):
    assert rows(policy)["openai:gpt-4o-transcribe-diarize"]["reasons"] == ["cost-unverifiable"]
    for as_of in ("2026-12-01", "2026-09-01"):
        stale = rows(replace(policy, as_of=as_of))["openai:gpt-transcribe"]
        assert stale["reasons"] == ["cost-unverifiable"]
        assert stale["cost"]["estimated_usd"] is None
    assert rows(replace(policy, as_of="2026-12-01"))["local:faster-whisper:cuda:large-v3"]["cost"]["estimated_usd"] == 0


def test_credential_presence_does_not_execute_configured_commands(policy, monkeypatch, tmp_path):
    for name in ("AI_TRANSCRIBE_OPENAI_API_KEY", "OPENAI_API_KEY", "AI_TRANSCRIBE_OPENROUTER_API_KEY", "OPENROUTER_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("AI_TRANSCRIBE_OPENAI_API_KEY_CMD", "example-credential-command")
    monkeypatch.setattr("subprocess.run", lambda *args, **kwargs: pytest.fail("command executed"))
    policy = replace(policy, credentials=None, authinfo_path=tmp_path / "missing-authinfo")
    assert "credential-unchecked" in rows(policy)["openai:gpt-transcribe"]["reasons"]
    monkeypatch.setenv("OPENAI_API_KEY", "example-key")
    assert rows(policy)["openai:gpt-transcribe"]["eligible"]
    authinfo = tmp_path / "authinfo"
    authinfo.write_text("machine openrouter.ai password example-key\n")
    authinfo.chmod(0o600)
    assert rows(replace(policy, authinfo_path=authinfo))["openrouter:microsoft/mai-transcribe-2"]["eligible"]
    authinfo.chmod(0o644)
    assert "credential-unchecked" in rows(replace(policy, authinfo_path=authinfo))["openrouter:microsoft/mai-transcribe-2"]["reasons"]


def test_native_timing_does_not_claim_openrouter_word_support(policy):
    listed = rows(policy, ProviderQuery(600, timing="word"))
    assert listed["openai:whisper-1"]["eligible"]
    assert listed["openai:whisper-1"]["word_timing"] == "native"
    assert "input-unsupported" in listed["openrouter:openai/whisper-1"]["reasons"]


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


def test_catalog_date_cannot_refresh_a_stale_individual_price(policy, monkeypatch):
    from ai_transcribe import catalog
    original = catalog.cloud_candidates
    monkeypatch.setattr(catalog, 'cloud_candidates', lambda: tuple(
        replace(row, price_observed_on='2020-01-01') if row.backend == 'openrouter' else row
        for row in original()))
    mai = rows(policy)['openrouter:microsoft/mai-transcribe-2']
    assert mai['price_evidence']['observed_on'] == '2020-01-01'
    assert mai['price_evidence']['freshness'] == 'stale'
    assert mai['price_evidence']['sources'] == list(catalog.presets.OPENROUTER_MAI_2.price_sources)
    assert 'cost-unverifiable' in mai['reasons']
