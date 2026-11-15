from dataclasses import replace
import pytest
from ai_transcribe import catalog
from ai_transcribe.domain import ErrorCode
from ai_transcribe.provider import ProviderQuery
from ai_transcribe.resolution import PlanRequest, RoutePlan, first_refusal, resolve_plan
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


@pytest.mark.parametrize("restrictions", [
    {"max_cost_usd": .000001}, {"credentials": {}}, {"offline": True},
    {"prefer": "local", "fallback": False}])
def test_diarization_does_not_bypass_policy_restrictions(policy, restrictions):
    _, resolved = plan(replace(policy, **restrictions), query=ProviderQuery(600, diarization=True))
    assert not resolved.routes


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


@pytest.mark.parametrize('restriction,reason,code', [
    ({'offline': True}, 'offline-mode', ErrorCode.ROUTE_EXHAUSTED),
    ({'credentials': {'openai': True}}, 'credential-absent', ErrorCode.CREDENTIAL_UNAVAILABLE),
    ({'max_cost_usd': .001}, 'cost-ceiling-exceeded', ErrorCode.COST_CEILING_EXCEEDED),
])
def test_ineligible_designated_model_refuses_with_its_reason_and_no_substitute(policy, tmp_path, restriction,
                                                                               reason, code):
    # Rejects a designated model replaced by a local, cheaper or credentialed route.
    install_assets(policy, tmp_path)
    response = resolve_plan(PlanRequest(ProviderQuery(600), use_case='technical'), replace(policy, **restriction))
    resolved = RoutePlan.from_dict(response.data)
    assert not resolved.routes
    skipped = {entry.route.id: entry for entry in resolved.skipped}
    designated = skipped.pop('openrouter:microsoft/mai-transcribe-2')
    assert designated.reason == 'ineligible' and reason in designated.eligibility_reasons
    assert {entry.reason for entry in skipped.values()} == {'not-requested'}
    route, problem = first_refusal(resolved)
    assert route == 'openrouter:microsoft/mai-transcribe-2' and problem.code is code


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
