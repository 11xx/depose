from dataclasses import replace
import pytest
from ai_transcribe import catalog
from ai_transcribe.provider import ProviderQuery
from ai_transcribe.resolution import PlanRequest, RoutePlan, resolve_plan
from support.provider_list import install_assets
from support import catalog as synthetic
from support.resolution import plan


def test_undeclared_hint_preserves_local_preference_and_explicit_route(policy, tmp_path):
    install_assets(policy, tmp_path)
    query = ProviderQuery(600, languages=("es",))
    for route in (None, "local:faster-whisper:cuda:large-v3"):
        response, resolved = plan(policy, query=query, route=route)
        assert not response.problems
        assert resolved.routes[0].route.backend == "local"
        assert resolved.routes[0].activation == "initial"
        assert any(check.reason == "undeclared-language" and check.passed
                   for check in resolved.routes[0].route.checks)
        assert RoutePlan.from_bytes(resolved.to_bytes()) == resolved
        if route:
            assert len(resolved.routes) == 1


@pytest.mark.parametrize("preset", synthetic.PRESETS)
def test_diarization_selects_priced_openrouter_routes_for_every_preset(policy, preset):
    response = resolve_plan(PlanRequest(ProviderQuery(600, diarization=True),
                            preset=preset, backend="openrouter"), policy)
    resolved = RoutePlan.from_dict(response.data)
    assert not response.problems
    assert [p.route.id for p in resolved.routes] == ["openrouter:microsoft/mai-transcribe-2"]
    assert resolved.routes[0].activation == "initial"


def test_diarization_preserves_preset_order_and_appends_other_catalog_routes(policy, monkeypatch):
    from support.catalog import OPENAI_SPEAKERS, OPENROUTER_MAI_2
    priced = replace(OPENAI_SPEAKERS, usd_per_1000min=2.0)
    monkeypatch.setattr(catalog, "SPECIAL_CANDIDATES", {**catalog.SPECIAL_CANDIDATES, "diarized": priced})
    preset = catalog.PRESETS["balanced"]
    policy = policy.with_overrides(prefer="cloud")
    for rows in ((priced, OPENROUTER_MAI_2), (OPENROUTER_MAI_2, priced), (OPENROUTER_MAI_2,)):
        monkeypatch.setattr(catalog, "PRESETS", {**catalog.PRESETS,
                           "balanced": replace(preset, candidates=rows)})
        _, resolved = plan(policy, query=ProviderQuery(60, diarization=True))
        expected = [f"{r.backend}:{r.model}" for r in rows]
        if len(rows) == 1:
            expected.append(f"{priced.backend}:{priced.model}")
        assert [p.route.id for p in resolved.routes] == expected


def test_use_case_plans_its_designated_model_ahead_of_an_eligible_local_route(policy, tmp_path):
    # Rejects `--for` as a ranking hint that keeps an eligible local route or preset fallbacks first.
    install_assets(policy, tmp_path)
    for use_case in ('tech', 'technical'):
        response = resolve_plan(PlanRequest(ProviderQuery(60), use_case=use_case), policy)
        resolved = RoutePlan.from_dict(response.data)
        assert not response.problems
        assert [entry.route.id for entry in resolved.routes] == ['openrouter:microsoft/mai-transcribe-2']
        assert resolved.routes[0].activation == 'initial'
        assert (resolved.request.route, resolved.request.use_case, resolved.request.preset) == (
            'openrouter:microsoft/mai-transcribe-2', 'technical', None)
        assert all(entry.reason == 'not-requested' for entry in resolved.skipped)


def test_use_case_designations_follow_the_unique_top_positive_leaning(policy):
    # Rejects GPT Transcribe as the `--for technical` model, and MAI-Transcribe 1.5 or a route with
    # no verbatim leaning as the `--for verbatim` model.
    assert catalog.use_case_routes() == {
        'technical': 'openrouter:microsoft/mai-transcribe-2', 'verbatim': 'openrouter:microsoft/mai-transcribe-2',
        'readable': 'openai:gpt-transcribe', 'evidence': 'openrouter:elevenlabs/scribe-v2',
        'medical': 'openrouter:elevenlabs/scribe-v2-medical'}
    for preset in catalog.PRESETS:
        result = resolve_plan(PlanRequest(ProviderQuery(60), preset=preset, use_case='verbatim'), policy)
        assert [entry.route.id for entry in RoutePlan.from_dict(result.data).routes] == [
            'openrouter:microsoft/mai-transcribe-2'], preset
