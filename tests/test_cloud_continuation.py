import json
from dataclasses import replace
from pathlib import Path
import pytest
from ai_transcribe.cloud import HTTPResponse
from ai_transcribe.domain import Processing
from ai_transcribe.evidence import verify_bundle
from ai_transcribe.provider import provide
from support.cloud_retry import two_clouds
from support.media_stages import FakeTools
from support.provider_surface import records
from support.cloud_continuation import request_options


pytestmark = pytest.mark.usefixtures("mocked_wait")


def test_continuation_checks_remaining_cost_and_keeps_failed_reservations(context, monkeypatch, mocked_wait):
    request, policy, store = context
    models = two_clouds(monkeypatch)
    from ai_transcribe import catalog
    rows = tuple(next(row for row in catalog.cloud_candidates() if row.model == model) for model in reversed(models))
    monkeypatch.setattr(catalog, "PRESETS", {**catalog.PRESETS,
        "balanced": replace(catalog.PRESETS["balanced"], candidates=rows)})
    calls = []
    def transport(payload):
        model = json.loads(payload.body)["model"]
        calls.append(model)
        if len(calls) == 1:
            return HTTPResponse(200, b'{"text":"First","cost":0.0042}')
        return HTTPResponse(429, b'{"error":{}}', headers={"retry-after": "1"})
    request = replace(request_options(request), max_cost_usd=.01)
    result = provide(request, store=store, policy=policy, runner=FakeTools(duration=180), http_transport=transport)
    assert result.status.processing is Processing.FAILED
    assert calls == [models[1], models[1]]
    outcome = next(r.data for r in records(Path(request.bundle_dir)) if r.kind == "provider-outcome")
    assert outcome["reserved_unconfirmed_cost_usd"] > 0
    assert result.counts["utterances"] == 1
    assert verify_bundle(Path(request.bundle_dir)) == ()


def test_fallback_option_is_validated_and_cli_configurable(capsys):
    from ai_transcribe import cli
    from ai_transcribe.cloud_retry import policy
    assert cli.main(["settings", "--no-cloud-rate-limit-chunk-fallback", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["data"]["cloud_retry"]["rate_limit_chunk_fallback"] is False
    with pytest.raises(ValueError):
        policy({"rate_limit_chunk_fallback": "false"})


def test_unaffordable_continuation_candidate_is_skipped_before_dispatch(context, monkeypatch, mocked_wait):
    from ai_transcribe import catalog
    request, policy, store = context
    first, second = "example/steady", "microsoft/mai-transcribe-2"
    third = "example/cheapest"
    rows = tuple(next(c for c in catalog.cloud_candidates() if c.model == model) for model in (first, second, third))
    monkeypatch.setattr(catalog, "PRESETS", {**catalog.PRESETS, "balanced": replace(catalog.PRESETS["balanced"], candidates=rows)})
    calls = []
    def transport(payload):
        model = json.loads(payload.body)["model"]
        calls.append(model)
        assert model != second
        if len(calls) == 1:
            return HTTPResponse(200, b'{"text":"First","cost":0.0042}')
        return HTTPResponse(429, b'{"error":{}}', headers={"retry-after": "1"}) if model == first else HTTPResponse(200, b'{"text":"Remaining"}')
    request = replace(request_options(request), max_cost_usd=.01)
    result = provide(request, store=store, policy=policy, runner=FakeTools(duration=180), http_transport=transport)
    assert result.status.processing is Processing.SUCCEEDED, result.to_dict()
    assert calls == [first, first, third, third]
    assert verify_bundle(Path(request.bundle_dir)) == ()
