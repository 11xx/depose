from __future__ import annotations
from dataclasses import replace
import pytest
from ai_transcribe.provider import ProviderQuery
from support import catalog as synthetic
from support.provider_list import rows
from ai_transcribe.domain import ErrorCode
from ai_transcribe.provider import ProviderBounds, provider_list
from support.provider_list import install_assets


def test_missing_assets_report_separate_reasons_and_zero_cost(policy):
    local = rows(policy)["local:faster-whisper:cuda:large-v3"]
    assert local["reasons"] == ["engine-not-installed", "model-not-verified"]
    assert local["cost"]["estimated_usd"] == 0
    assert local["qualification"] == "unqualified"
    assert local["segment_timing"] == local["word_timing"] == "native"
    assert {"en", "pt", "zh"} <= set(local["languages"])


def test_cloud_credentials_policy_and_input_checks_stay_independent(policy):
    denied = replace(policy, credentials={}, offline=True, allow_cloud=False)
    cloud = rows(denied, ProviderQuery(600, input_kind="image"))["openai:gpt-transcribe"]
    assert set(cloud["reasons"]) == {"offline-mode", "credential-absent", "input-unsupported", "data-policy-denied"}
    assert next(check for check in cloud["checks"] if check["dimension"] == "price")["passed"]
    zdr = rows(replace(policy, require_zdr=True))
    assert zdr["openrouter:microsoft/mai-transcribe-2"]["eligible"]
    assert "data-policy-denied" in zdr["openai:gpt-transcribe"]["reasons"]


def test_cost_duration_ceiling_and_exact_boundary(policy):
    cloud = rows(policy)["openai:gpt-transcribe"]
    assert cloud["cost"]["estimated_usd"] == 0.045
    assert cloud["cost"]["ceiling_usd"] == 0.20
    assert cloud["price_evidence"]["observed_on"] == "2026-10-05"
    assert "cost-ceiling-exceeded" in rows(policy, ProviderQuery(3600))[cloud["id"]]["reasons"]
    boundary = rows(replace(policy, max_cost_usd=0.045))[cloud["id"]]
    assert boundary["eligible"]


def test_unknown_stale_and_future_prices_fail_closed(policy):
    assert rows(policy)["openai:example-speakers"]["reasons"] == ["cost-unverifiable"]
    for as_of in ("2026-12-01", "2026-09-01"):
        stale = rows(replace(policy, as_of=as_of))["openai:gpt-transcribe"]
        assert stale["reasons"] == ["cost-unverifiable"]
        assert stale["cost"]["estimated_usd"] is None
    assert rows(replace(policy, as_of="2026-12-01"))["local:faster-whisper:cuda:large-v3"]["cost"]["estimated_usd"] == 0


def test_credential_presence_does_not_execute_configured_commands(policy, monkeypatch, tmp_path):
    from ai_transcribe import keys
    assert keys.main(["use", "openai", "command", "sh", "example-credential-command"]) == 0
    monkeypatch.setattr("subprocess.run", lambda *args, **kwargs: pytest.fail("command executed"))
    monkeypatch.setattr("subprocess.Popen", lambda *args, **kwargs: pytest.fail("command executed"))
    policy = replace(policy, credentials=None)
    assert rows(policy)["openai:gpt-transcribe"]["eligible"]
    assert "credential-absent" in rows(policy)["openrouter:microsoft/mai-transcribe-2"]["reasons"]
    monkeypatch.setenv("AI_TRANSCRIBE_OPENROUTER_API_KEY", "example-key")
    assert rows(policy)["openrouter:microsoft/mai-transcribe-2"]["eligible"]


def test_native_timing_does_not_claim_openrouter_word_support(policy):
    listed = rows(policy, ProviderQuery(600, timing="word"))
    assert listed["openai:example-timed"]["eligible"]
    assert listed["openai:example-timed"]["word_timing"] == "native"
    assert "input-unsupported" in listed["openrouter:example/retiring"]["reasons"]


def test_catalog_date_cannot_refresh_a_stale_individual_price(policy, monkeypatch):
    from ai_transcribe import catalog
    original = catalog.cloud_candidates
    monkeypatch.setattr(catalog, 'cloud_candidates', lambda: tuple(
        replace(row, price_observed_on='2020-01-01') if row.backend == 'openrouter' else row
        for row in original()))
    mai = rows(policy)['openrouter:microsoft/mai-transcribe-2']
    assert mai['price_evidence']['observed_on'] == '2020-01-01'
    assert mai['price_evidence']['freshness'] == 'stale'
    assert mai['price_evidence']['sources'] == list(synthetic.OPENROUTER_MAI_2.price_sources)
    assert 'cost-unverifiable' in mai['reasons']


def test_asset_changes_advance_scope_without_changing_catalog(policy, tmp_path):
    first = provider_list(ProviderQuery(600), policy, bounds=ProviderBounds(2))
    install_assets(policy, tmp_path)
    second = provider_list(ProviderQuery(600), policy, bounds=ProviderBounds(2, first.data["next_cursor"]))
    assert second.problems[0].code is ErrorCode.SCOPE_ADVANCED
    assert rows(policy)["local:faster-whisper:cuda:large-v3"]["price_evidence"]["catalog_sha256"] == first.data["catalog_sha256"]


@pytest.mark.landing_cases("-1", "nan")
@pytest.mark.parametrize("duration", [-1, float("inf"), float("nan")])
def test_invalid_duration_is_refused(duration):
    with pytest.raises(ValueError):
        ProviderQuery(duration)
