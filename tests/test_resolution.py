from dataclasses import replace

import pytest

from ai_transcribe import catalog
from ai_transcribe.domain import ErrorCode, ProviderEnvelope, Sha256, json_bytes
from ai_transcribe.provider import ProviderBounds, ProviderQuery, provider_list
from ai_transcribe.resolution import PlanRequest, RoutePlan, cloud_fallback_allowed, first_refusal, resolve_plan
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


def test_required_speakers_with_local_preference_and_no_fallback_offers_both_recoveries(policy, tmp_path):
    # Rejects a route-exhausted refusal that leaves the caller no fallback or cloud submission.
    install_assets(policy, tmp_path)
    response = resolve_plan(PlanRequest(ProviderQuery(600, diarization=True), prefer="local", fallback=False), policy)
    assert not RoutePlan.from_dict(response.data).routes
    [problem] = response.problems
    assert problem.code is ErrorCode.ROUTE_EXHAUSTED
    changes = [recovery.arguments["request_changes"] for recovery in problem.recovery if recovery.operation == "submit"]
    assert [(change["fallback"], change.get("prefer")) for change in changes] == [(True, None), (False, "cloud")]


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


@pytest.mark.parametrize('preset', ['cheap', 'fast'])
def test_evidence_use_case_plans_scribe_outside_a_preset_that_lacks_it(policy, preset):
    # Rejects `--for evidence` that only joins or reorders the preset pool.
    assert 'elevenlabs/scribe-v2' not in {row.model for row in catalog.PRESETS[preset].candidates}
    response = resolve_plan(PlanRequest(ProviderQuery(60), preset=preset, use_case='evidence'),
                            replace(policy, as_of='2026-10-10'))
    resolved = RoutePlan.from_dict(response.data)
    assert [entry.route.id for entry in resolved.routes] == ['openrouter:elevenlabs/scribe-v2']
    assert resolved.request.preset is None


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


def test_use_case_refuses_another_explicit_route_or_backend(policy):
    # Rejects a `--for` request that silently plans a model other than its designated one.
    for request in (PlanRequest(ProviderQuery(60), route='openai:gpt-transcribe', use_case='technical'),
                    PlanRequest(ProviderQuery(60), backend='openai', use_case='technical')):
        response = resolve_plan(request, policy)
        assert [problem.code for problem in response.problems] == [ErrorCode.INVALID_REQUEST] and not response.data
    response = resolve_plan(PlanRequest(ProviderQuery(60), route='openrouter:microsoft/mai-transcribe-2',
                                        use_case='technical'), policy)
    assert [entry.route.id for entry in RoutePlan.from_dict(response.data).routes] == [
        'openrouter:microsoft/mai-transcribe-2']


@pytest.mark.parametrize('use_case,model,leanings', [
    ('technical', 'openai/gpt-transcribe', {'technical': 2}),
    ('medical', 'elevenlabs/scribe-v2-medical', {}),
])
def test_catalog_without_one_top_positive_leaning_fails_use_case_validation(policy, monkeypatch, use_case, model,
                                                                             leanings):
    # Rejects a catalog where `--for` would choose between tied models or designate an unfavored one.
    from ai_transcribe.surface import ProvideRequest

    monkeypatch.setattr(catalog, 'CATALOG_CANDIDATES', tuple(
        replace(row, use_cases=leanings) if row.model == model else row for row in catalog.CATALOG_CANDIDATES))
    response = resolve_plan(PlanRequest(ProviderQuery(60), use_case=use_case), policy)
    assert [problem.code for problem in response.problems] == [ErrorCode.INVALID_REQUEST] and not response.data
    with pytest.raises(ValueError, match=use_case):
        catalog.use_case_routes()
    with pytest.raises(ValueError, match=use_case):
        ProvideRequest('example.wav', 'example-bundle', use_case=use_case)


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
