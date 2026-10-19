from dataclasses import replace

import pytest

from ai_transcribe import catalog
from ai_transcribe.domain import ErrorCode, ProviderEnvelope, Sha256, json_bytes
from ai_transcribe.provider import ProviderBounds, ProviderQuery, provider_list
from ai_transcribe.resolution import PlanRequest, RoutePlan, cloud_fallback_allowed, resolve_plan
from test_provider_list import install_assets, policy


def plan(policy, *, query=None, preset=None, route=None):
    response = resolve_plan(PlanRequest(query or ProviderQuery(600), preset=preset, route=route), policy)
    return response, RoutePlan.from_dict(response.data)


def test_local_first_then_eligible_preset_order(policy, tmp_path):
    model = install_assets(policy, tmp_path)
    response, resolved = plan(policy)
    assert response.schema == "ai-transcribe-provider/1"
    assert ProviderEnvelope.from_bytes(response.to_bytes()) == response
    assert resolved.request.preset == "balanced"
    assert [entry.route.id for entry in resolved.routes] == [
        "local:faster-whisper:cuda:large-v3",
        "openrouter:microsoft/mai-transcribe-2",
        "openrouter:mistralai/voxtral-mini-transcribe",
        "openai:gpt-transcribe",
        "openai:gpt-4o-mini-transcribe-2025-12-15",
        "openai:gpt-4o-transcribe",
    ]
    assert resolved.routes[0].activation == "initial"
    assert resolved.routes[0].route.model_digest == model["manifest_digest"]
    assert resolved.routes[1].activation == "local-unavailable"
    assert all(entry.activation == "cloud-route-unavailable" for entry in resolved.routes[2:])
    assert all(entry.rationale for entry in resolved.routes)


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


def test_unavailable_local_and_expensive_cloud_candidates_are_skipped(policy):
    response, resolved = plan(policy, query=ProviderQuery(3600), preset="best")
    assert [entry.route.id for entry in resolved.routes] == [
        "openrouter:microsoft/mai-transcribe-2", "openrouter:mistralai/voxtral-mini-transcribe",
        "openai:gpt-4o-mini-transcribe-2025-12-15",
    ]
    assert resolved.routes[0].activation == "local-unavailable"
    skipped = {entry.route.id: entry for entry in resolved.skipped}
    assert skipped["local:faster-whisper:cuda:large-v3"].eligibility_reasons == (
        "engine-not-installed", "model-not-verified",
    )
    assert skipped["openai:gpt-transcribe"].reason == "ineligible"
    assert skipped["openai:gpt-transcribe"].eligibility_reasons == ("cost-ceiling-exceeded",)
    assert skipped["openrouter:fish-audio/transcribe-1-pro"].reason == "outside-preset"
    listed = provider_list(ProviderQuery(3600), policy, bounds=ProviderBounds(100))
    assert response.counts["selected"] + response.counts["skipped"] == listed.counts["total"]


def test_explicit_selection_does_not_expand_to_local_or_other_cloud_routes(policy, tmp_path):
    install_assets(policy, tmp_path)
    _, resolved = plan(policy, route="openai:gpt-transcribe")
    assert [entry.route.id for entry in resolved.routes] == ["openai:gpt-transcribe"]
    assert resolved.routes[0].activation == "initial"
    assert all(entry.reason == "not-requested" for entry in resolved.skipped)
    _, local = plan(policy, route="local:faster-whisper:cuda:large-v3")
    assert len(local.routes) == 1 and local.routes[0].route.backend == "local"


def test_explicit_unavailable_or_unverifiable_route_has_no_substitution(policy):
    response, resolved = plan(policy, route="openai:gpt-4o-transcribe-diarize")
    assert not resolved.routes
    assert response.problems[0].code is ErrorCode.ROUTE_EXHAUSTED
    skipped = next(entry for entry in resolved.skipped if entry.route.id == resolved.request.route)
    assert skipped.reason == "ineligible" and skipped.eligibility_reasons == ("cost-unverifiable",)
    response, resolved = plan(policy, route="local:faster-whisper:cuda:large-v3")
    assert not resolved.routes and response.problems[0].recovery[0].operation == "provider list"


@pytest.mark.parametrize("preset", catalog.PRESETS)
def test_diarization_selects_priced_openrouter_routes_for_every_preset(policy, preset):
    response = resolve_plan(PlanRequest(ProviderQuery(600, diarization=True),
                            preset=preset, backend="openrouter"), policy)
    resolved = RoutePlan.from_dict(response.data)
    assert not response.problems
    assert [p.route.id for p in resolved.routes] == ["openrouter:microsoft/mai-transcribe-2"]
    assert resolved.routes[0].activation == "initial"


def test_diarization_preserves_preset_order_and_appends_other_catalog_routes(policy, monkeypatch):
    from ai_transcribe.catalog.presets import OPENAI_GPT4O_DIARIZE, OPENROUTER_MAI_2
    priced = replace(OPENAI_GPT4O_DIARIZE, usd_per_1000min=2.0)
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


def test_diarization_keeps_explicit_model_and_backend_exclusive(policy):
    _, explicit = plan(policy, query=ProviderQuery(600, diarization=True),
                       route="openrouter:microsoft/mai-transcribe-2")
    assert [p.route.id for p in explicit.routes] == ["openrouter:microsoft/mai-transcribe-2"]
    result = resolve_plan(PlanRequest(ProviderQuery(600, diarization=True), backend="openai"), policy)
    resolved = RoutePlan.from_dict(result.data)
    assert not resolved.routes
    assert next(r for r in resolved.skipped if r.route.id == "openai:gpt-4o-transcribe-diarize").reason == "ineligible"


def test_offline_policy_keeps_eligible_local_only(policy, tmp_path):
    install_assets(policy, tmp_path)
    _, resolved = plan(replace(policy, offline=True))
    assert [entry.route.id for entry in resolved.routes] == ["local:faster-whisper:cuda:large-v3"]
    assert all("offline-mode" in entry.eligibility_reasons for entry in resolved.skipped if entry.route.backend != "local")


def test_stale_prices_and_missing_credentials_cannot_be_cloud_fallbacks(policy):
    for denied in (replace(policy, as_of="2026-12-01"), replace(policy, credentials={})):
        response, resolved = plan(denied)
        assert not resolved.routes and response.problems[0].code is ErrorCode.ROUTE_EXHAUSTED
        assert response.problems[0].remaining_capabilities


@pytest.mark.parametrize("reason", ["engine-not-installed", "model-not-verified", "preflight-unavailable", "worker-start-failed", "local-resources-unavailable"])
def test_local_unavailability_is_a_cloud_fallback_trigger(reason):
    assert cloud_fallback_allowed(reason)


@pytest.mark.parametrize("reason", ["successful-empty", "poor-result", "low-confidence", "failed", "partial", "cancelled", "cost-ceiling-exceeded"])
def test_result_quality_or_execution_outcome_is_never_a_cloud_fallback_trigger(reason):
    assert not cloud_fallback_allowed(reason)


def test_plan_retains_stable_snapshot_and_selection_evidence(policy):
    _, first = plan(policy)
    _, replay = plan(policy)
    assert first.to_bytes() == replay.to_bytes()
    assert first.catalog_sha256 == catalog.catalog_digest()
    assert first.catalog_sha256 == Sha256.of(json_bytes(catalog.catalog_snapshot()))
    _, longer = plan(policy, query=ProviderQuery(601))
    assert longer.catalog_sha256 == first.catalog_sha256
    assert longer.scope_sha256 != first.scope_sha256
    assert first.policy["max_cost_usd"] == 0.20
    assert first.cloud_fallback_triggers == (
        "engine-not-installed", "model-not-verified", "preflight-unavailable", "worker-start-failed",
        "local-resources-unavailable",
        "regions-unavailable",
    )


def test_plan_snapshot_changes_with_catalog_and_order(policy, monkeypatch):
    _, before = plan(policy)
    monkeypatch.setattr(catalog, "LOCAL_CANDIDATES", catalog.LOCAL_CANDIDATES[::-1])
    _, after = plan(policy)
    assert before.catalog_sha256 != after.catalog_sha256
    balanced = catalog.PRESETS["balanced"]
    monkeypatch.setattr(catalog, "PRESETS", {**catalog.PRESETS,
                       "balanced": replace(balanced, candidates=balanced.candidates[::-1])})
    _, reordered = plan(policy)
    assert reordered.catalog_sha256 != after.catalog_sha256
    assert [entry.route.id for entry in reordered.routes] == [entry.route.id for entry in after.routes][::-1]


def test_plan_has_no_http_or_worker_dispatch(policy, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("external operation attempted")

    monkeypatch.setattr("httpx.Client", forbidden)
    monkeypatch.setattr("httpx.AsyncClient", forbidden)
    monkeypatch.setattr("urllib.request.urlopen", forbidden)
    monkeypatch.setattr("subprocess.run", forbidden)
    response, resolved = plan(policy)
    assert response.data and resolved.routes


@pytest.mark.parametrize('use_case,model', [
    ('evidence', 'elevenlabs/scribe-v2'),
    ('medical', 'elevenlabs/scribe-v2-medical'),
])
def test_specialist_use_cases_prefer_scribe_without_bypassing_selection_policy(policy, tmp_path, use_case, model):
    policy = replace(policy, as_of='2026-10-10')
    for preset in catalog.PRESETS:
        result = resolve_plan(PlanRequest(ProviderQuery(60), preset=preset,
                              backend='openrouter', use_case=use_case), policy)
        resolved = RoutePlan.from_dict(result.data)
        ids = [entry.route.id for entry in resolved.routes]
        assert ids[0] == 'openrouter:' + model
        assert len(ids) == len(set(ids)) and all(entry.route.backend == 'openrouter' for entry in resolved.routes)
    install_assets(policy, tmp_path)
    result = resolve_plan(PlanRequest(ProviderQuery(60), use_case=use_case), policy)
    routes = RoutePlan.from_dict(result.data).routes
    assert routes[0].route.backend == 'local'
    assert next(r.route.id for r in routes if r.route.backend == 'openrouter') == 'openrouter:' + model
    result = resolve_plan(PlanRequest(ProviderQuery(60), backend='openrouter', use_case=use_case),
                          replace(policy, max_cost_usd=.002))
    assert RoutePlan.from_dict(result.data).routes[0].route.id == 'openrouter:microsoft/mai-transcribe-2'
    result = resolve_plan(PlanRequest(ProviderQuery(60), backend='openai', use_case=use_case), policy)
    routes = RoutePlan.from_dict(result.data).routes
    assert routes[0].route.id == 'openai:gpt-transcribe'
    assert all(r.route.backend == 'openai' for r in routes)
    result = resolve_plan(PlanRequest(ProviderQuery(60), route='openai:gpt-transcribe', use_case=use_case), policy)
    assert [r.route.id for r in RoutePlan.from_dict(result.data).routes] == ['openai:gpt-transcribe']


def test_best_never_plans_mai_transcribe_1_5_even_when_mai_2_is_ineligible(policy, monkeypatch):
    # Rejects a `best` preset that falls back from MAI-Transcribe 2 to 1.5.
    from ai_transcribe import resolution
    from ai_transcribe.provider import EligibilityCheck

    observe = resolution._observe

    def mai_2_ineligible(*args, **kwargs):
        observations, digest, scope = observe(*args, **kwargs)
        return [replace(route, checks=(*route.checks, EligibilityCheck('input', False, 'input-unsupported')))
                if route.id == 'openrouter:microsoft/mai-transcribe-2' else route
                for route in observations], digest, scope

    monkeypatch.setattr(resolution, '_observe', mai_2_ineligible)
    for backend in ('auto', 'openrouter'):
        result = resolve_plan(PlanRequest(ProviderQuery(600), preset='best', backend=backend), policy)
        resolved = RoutePlan.from_dict(result.data)
        ids = [entry.route.id for entry in resolved.routes]
        assert ids and 'openrouter:microsoft/mai-transcribe-2' not in ids
        assert 'openrouter:microsoft/mai-transcribe-1.5' not in ids
        skipped = {entry.route.id: entry.reason for entry in resolved.skipped}
        assert skipped['openrouter:microsoft/mai-transcribe-1.5'] == 'outside-preset'


def test_explicit_model_plans_mai_transcribe_1_5(policy):
    # Rejects dropping MAI-Transcribe 1.5 from the catalog along with its preset role.
    from ai_transcribe.surface import route_selector

    engine, model, _ = route_selector('openrouter:microsoft/mai-transcribe-1.5')
    response, resolved = plan(policy, route=f'{engine}:{model}')
    assert not response.problems
    assert [entry.route.id for entry in resolved.routes] == ['openrouter:microsoft/mai-transcribe-1.5']


def test_verbatim_use_case_ranks_mai_transcribe_2_first(policy):
    # Rejects MAI-Transcribe 1.5, or a route with no verbatim leaning, leading `--for verbatim`.
    for preset in catalog.PRESETS:
        result = resolve_plan(PlanRequest(ProviderQuery(60), preset=preset, backend='openrouter',
                                          use_case='verbatim'), policy)
        assert RoutePlan.from_dict(result.data).routes[0].route.id == 'openrouter:microsoft/mai-transcribe-2', preset
    leanings = {f'{row.backend}:{row.model}': row.use_cases.get('verbatim', 0) for row in catalog.cloud_candidates()}
    top = max(leanings.values())
    assert top > 0
    assert [route for route, leaning in leanings.items() if leaning == top] == ['openrouter:microsoft/mai-transcribe-2']


def test_tech_alias_retains_the_canonical_request_and_plan(policy):
    from ai_transcribe.surface import ProvideRequest

    canonical = PlanRequest(ProviderQuery(60), use_case='technical')
    alias = PlanRequest(ProviderQuery(60), use_case='tech')
    assert alias == canonical and alias.to_dict()['use_case'] == 'technical'
    assert resolve_plan(alias, policy).to_bytes() == resolve_plan(canonical, policy).to_bytes()
    assert ProvideRequest('example.wav', 'example-bundle', use_case='tech').use_case == 'technical'


def test_unknown_selections_and_conflicting_request_are_refused(policy):
    for request in (PlanRequest(ProviderQuery(600), preset="absent"),
                    PlanRequest(ProviderQuery(600), route="openai:absent")):
        response = resolve_plan(request, policy)
        assert response.problems[0].code is ErrorCode.INVALID_REQUEST
        assert response.problems[0].recovery[0].operation == "plan resolve"
    with pytest.raises(ValueError):
        PlanRequest(ProviderQuery(600), preset="balanced", route="openai:gpt-transcribe")


def test_whisper_shutdown_warning_preserves_timed_route_eligibility(policy):
    response, resolved = plan(policy, route='openai:whisper-1', query=ProviderQuery(1, timing='word'))
    assert not response.problems and len(resolved.routes) == 1
    chosen = resolved.routes[0]
    assert chosen.route.eligible and chosen.route.word_timing == 'native'
    assert chosen.route.shutdown['announced_on'] == '2026-08-26'
    assert chosen.route.shutdown['shutdown_on'] == '2027-02-26'
    assert chosen.route.shutdown['observed_on'] == '2026-10-05'
    assert chosen.route.warnings == ('OpenAI API shutdown announced for 2027-02-26',)
    assert chosen.route.warnings[0] in chosen.rationale
    assert RoutePlan.from_bytes(resolved.to_bytes()) == resolved
    listed = provider_list(ProviderQuery(1), policy, bounds=ProviderBounds(100))
    whisper = next(row for row in listed.data['routes'] if row['id'] == 'openai:whisper-1')
    assert whisper['shutdown'] == chosen.route.shutdown
    assert whisper['warnings'] == list(chosen.route.warnings)
