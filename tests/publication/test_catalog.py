from dataclasses import replace

from depose import catalog
from depose.catalog import presets
from depose.domain import Sha256, json_bytes


import pytest
from depose.setups import resolve

# What must hold of the shipped catalog beyond the landing path's invariants.
pytestmark = pytest.mark.production_catalog


def test_a_route_known_only_from_its_model_page_resolves_without_qualifying_what_the_page_advertises():
    """Explicit selection reaches a route admitted from a model page; nothing the page advertises is available on it."""
    from depose.provider import ProviderPolicy
    from depose.resolution import RoutePlan, resolve_plan

    unprobed = [row for row in catalog.cloud_candidates() if row.advertised and not row.structured_timing]
    assert unprobed
    for candidate in unprobed:
        route = f'{candidate.backend}:{candidate.model}'
        request = resolve(call={"routing.prefer": "cloud", "routing.fallback": False})
        policy = ProviderPolicy(request, as_of=candidate.price_observed_on, credentials={candidate.backend: True})
        result = resolve_plan(policy, 60, route=route)
        assert result.data and not result.problems, f'explicit model selection cannot resolve {route}'
        assert RoutePlan.from_dict(result.data).routes[0].route.id == route
        assert all(candidate not in preset.candidates for preset in presets.PRESETS.values())
        assert not candidate.use_cases, f'{route} must not be designated for a use case unprobed'
        assert candidate.structured_timing is None
        advertised = {name for name, feature in candidate.features.items() if feature.status == 'documented'}
        assert advertised == set(candidate.advertised.features)
        for name in advertised:
            feature = candidate.features[name]
            assert not feature.to_dict()['available']
            assert feature.documented.observed_on == candidate.advertised.observed_on


def test_snapshot_is_stable_across_mapping_and_set_order(monkeypatch):
    before = catalog.catalog_digest()
    assert before == Sha256.of(json_bytes(catalog.catalog_snapshot()))
    monkeypatch.setattr(catalog, "PRESETS", dict(reversed(list(catalog.PRESETS.items()))))
    assert catalog.catalog_digest() == before
    rows = catalog.cloud_candidates()
    assert len(rows) == len({(row.backend, row.model) for row in rows})


def test_snapshot_changes_for_route_metadata_and_preset_order(monkeypatch):
    before = catalog.catalog_digest()
    monkeypatch.setattr(catalog, "LOCAL_CANDIDATES", (
        replace(catalog.LOCAL_CANDIDATES[0], usd_per_minute=0.01),
        catalog.LOCAL_CANDIDATES[1],
    ))
    assert catalog.catalog_digest() != before
    before = catalog.catalog_digest()
    balanced = catalog.PRESETS["balanced"]
    monkeypatch.setattr(catalog, "PRESETS", {**catalog.PRESETS,
                       "balanced": replace(balanced, candidates=balanced.candidates[::-1])})
    assert catalog.catalog_digest() != before


def test_published_routes_separate_live_file_and_supplier_evidence(capsys):
    import json
    from depose import cli

    assert cli.main(["model", "list", "--published", "--json"]) == 0
    rows = json.loads(capsys.readouterr().out)
    assert len(rows) == len({r["id"] for r in rows}) == 38
    live = [row for row in rows if row["transport"] == "realtime"]
    assert [row["rank"] for row in live] == [1, 2]
    assert live[0]["id"] == "openrouter:elevenlabs/scribe-v3-live"
    for row in live:
        assert row["price"] == {"unit": "session hour", "usd": "0.22"}
        assert row["independent"]["provider"] == "ElevenLabs"
        assert row["routed_latency_ms"] is None and row["routed_wer_percent"] is None
        assert not row["parameters"]["audio_output"] and not row["parameters"]["keyterms"]
        assert catalog.read_view().candidate(*row["id"].split(":", 1)) is None
        assert cli.main(["model", "show", row["id"], "--json"]) == 0
        assert json.loads(capsys.readouterr().out) == row
    files = {row["id"]: row for row in rows if row["transport"] == "file"}
    assert files["openrouter:microsoft/mai-transcribe-2.5"]["rank"] == 1
    assert files["openrouter:cohere/transcribe-2"]["rank"] is None
    assert files["openrouter:openai/whisper-1"]["independent"]["id"] == "whisper-1"
    assert files["openrouter:qwen/qwen-audio-3.1-asr-flash"]["price"]["unit"] == "million tokens"
    assert presets.DICTATION_ROUTES == ("openrouter:microsoft/mai-transcribe-2", "openrouter:elevenlabs/scribe-v2")
