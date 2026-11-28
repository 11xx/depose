from __future__ import annotations
from dataclasses import replace
import pytest
from support import catalog as synthetic
from support.provider_list import rows
from depose.domain import ErrorCode
from depose.provider import ProviderBounds, provider_list
from support.provider_list import install_assets


def test_missing_assets_report_separate_reasons_and_zero_cost(policy):
    local = rows(policy)["local:faster-whisper:cuda:large-v3"]
    assert local["reasons"] == ["engine-not-installed", "model-not-verified"]
    assert local["cost"]["estimated_usd"] == 0
    assert local["qualification"] == "unqualified"
    assert local["segment_timing"] == local["word_timing"] == "native"
    assert {"en", "pt", "zh"} <= set(local["languages"])


def test_cloud_credentials_policy_and_input_checks_stay_independent(policy):
    denied = replace(policy.with_values({"routing.offline": True, "routing.cloud": False}), credentials={})
    cloud = rows(denied)["openai:gpt-transcribe"]
    assert set(cloud["reasons"]) == {"offline-mode", "credential-absent", "data-policy-denied"}
    assert next(check for check in cloud["checks"] if check["dimension"] == "price")["passed"]
    zdr = rows(policy.with_values({"routing.zdr": True}))
    assert zdr["openrouter:microsoft/mai-transcribe-2"]["eligible"]
    assert "data-policy-denied" in zdr["openai:gpt-transcribe"]["reasons"]


def test_cost_duration_ceiling_and_exact_boundary(policy):
    cloud = rows(policy)["openai:gpt-transcribe"]
    assert cloud["cost"]["estimated_usd"] == 0.045
    assert cloud["cost"]["ceiling_usd"] is None
    assert cloud["price_evidence"]["observed_on"] == "2026-10-05"
    assert rows(policy, duration=3600)[cloud["id"]]["eligible"]
    capped = policy.with_values({"cloud.max_cost_usd": 0.20})
    assert rows(capped)[cloud["id"]]["cost"]["ceiling_usd"] == 0.20
    assert "cost-ceiling-exceeded" in rows(capped, duration=3600)[cloud["id"]]["reasons"]
    boundary = rows(policy.with_values({"cloud.max_cost_usd": 0.045}))[cloud["id"]]
    assert boundary["eligible"]


def test_unknown_stale_and_future_prices_fail_closed(policy):
    assert rows(policy)["openai:example-speakers"]["reasons"] == ["cost-unverifiable"]
    for as_of in ("2026-12-01", "2026-09-01"):
        stale = rows(replace(policy, as_of=as_of))["openai:gpt-transcribe"]
        assert stale["reasons"] == ["cost-unverifiable"]
        assert stale["cost"]["estimated_usd"] is None
    assert rows(replace(policy, as_of="2026-12-01"))["local:faster-whisper:cuda:large-v3"]["cost"]["estimated_usd"] == 0


def test_credential_presence_does_not_execute_configured_commands(policy, monkeypatch, tmp_path):
    from depose import keys
    assert keys.main(["use", "openai", "command", "sh", "example-credential-command"]) == 0
    monkeypatch.setattr("subprocess.run", lambda *args, **kwargs: pytest.fail("command executed"))
    monkeypatch.setattr("subprocess.Popen", lambda *args, **kwargs: pytest.fail("command executed"))
    policy = replace(policy, credentials=None)
    assert rows(policy)["openai:gpt-transcribe"]["eligible"]
    assert "credential-absent" in rows(policy)["openrouter:microsoft/mai-transcribe-2"]["reasons"]
    monkeypatch.setenv("AI_TRANSCRIBE_OPENROUTER_API_KEY", "example-key")
    assert rows(policy)["openrouter:microsoft/mai-transcribe-2"]["eligible"]


def test_native_timing_does_not_claim_openrouter_word_support(policy):
    listed = rows(policy.with_values({"features.timestamps": "word"}), duration=600)
    assert listed["openai:example-timed"]["eligible"]
    assert listed["openai:example-timed"]["word_timing"] == "native"
    assert "input-unsupported" in listed["openrouter:example/retiring"]["reasons"]


def test_catalog_date_cannot_refresh_a_stale_individual_price(policy, monkeypatch):
    from depose import catalog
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
    first = provider_list(policy, 600, bounds=ProviderBounds(2))
    install_assets(policy, tmp_path)
    second = provider_list(policy, 600, bounds=ProviderBounds(2, first.data["next_cursor"]))
    assert second.problems[0].code is ErrorCode.SCOPE_ADVANCED
    assert rows(policy)["local:faster-whisper:cuda:large-v3"]["price_evidence"]["catalog_sha256"] == first.data["catalog_sha256"]


@pytest.mark.landing_cases("-1", "nan")
@pytest.mark.parametrize("duration", [-1, float("inf"), float("nan")])
def test_invalid_duration_is_refused(policy, duration):
    with pytest.raises(ValueError):
        provider_list(policy, duration)
