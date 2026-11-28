from dataclasses import replace

import pytest

from depose import catalog
from depose.domain import ErrorCode, ProviderEnvelope, ProviderFailure, Sha256, json_bytes
from depose.provider import ProviderBounds, provider_list
from depose.resolution import RoutePlan, cloud_fallback_allowed, resolve_plan
from support.provider_list import install_assets
from support import catalog as synthetic
from support.resolution import plan
from depose.resolution import first_refusal
from depose.surface import admit


def test_local_first_then_eligible_preset_order(policy, tmp_path):
    model = install_assets(policy, tmp_path)
    response, resolved = plan(policy)
    assert response.schema == "ai-transcribe-provider/1"
    assert ProviderEnvelope.from_bytes(response.to_bytes()) == response
    assert resolved.preset == "balanced"
    assert [entry.route.id for entry in resolved.routes] == [
        "local:faster-whisper:cuda:large-v3",
        "openrouter:microsoft/mai-transcribe-2",
        "openrouter:example/steady",
        "openai:gpt-transcribe",
        "openai:example-mini",
        "openai:example-plain",
    ]
    assert resolved.routes[0].activation == "initial"
    assert resolved.routes[0].route.model_digest == model["manifest_digest"]
    assert resolved.routes[1].activation == "local-unavailable"
    assert all(entry.activation == "cloud-route-unavailable" for entry in resolved.routes[2:])
    assert all(entry.rationale for entry in resolved.routes)


def test_unavailable_local_and_expensive_cloud_candidates_are_skipped(policy):
    _, uncapped = plan(policy.with_values({"routing.preset": "best"}), duration=3600)
    assert "openai:gpt-transcribe" in [entry.route.id for entry in uncapped.routes]
    capped = policy.with_values({"routing.preset": "best", "cloud.max_cost_usd": 0.20})
    response, resolved = plan(capped, duration=3600)
    assert [entry.route.id for entry in resolved.routes] == [
        "openrouter:microsoft/mai-transcribe-2", "openrouter:example/steady",
        "openai:example-mini",
    ]
    assert resolved.routes[0].activation == "local-unavailable"
    skipped = {entry.route.id: entry for entry in resolved.skipped}
    assert skipped["local:faster-whisper:cuda:large-v3"].eligibility_reasons == (
        "engine-not-installed", "model-not-verified",
    )
    assert skipped["openai:gpt-transcribe"].reason == "ineligible"
    assert skipped["openai:gpt-transcribe"].eligibility_reasons == ("cost-ceiling-exceeded",)
    assert skipped["openrouter:example/outside"].reason == "outside-preset"
    listed = provider_list(capped, 3600, bounds=ProviderBounds(100))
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
    response, resolved = plan(policy, route="openai:example-speakers")
    assert not resolved.routes
    assert response.problems[0].code is ErrorCode.ROUTE_EXHAUSTED
    skipped = next(entry for entry in resolved.skipped if entry.route.id == resolved.route)
    assert skipped.reason == "ineligible" and skipped.eligibility_reasons == ("cost-unverifiable",)
    response, resolved = plan(policy, route="local:faster-whisper:cuda:large-v3")
    assert not resolved.routes and response.problems[0].recovery[0].operation == "model list"


def test_required_speakers_with_local_preference_and_no_fallback_offers_both_recoveries(policy, tmp_path):
    # Rejects a route-exhausted refusal that leaves the caller no fallback or cloud submission.
    install_assets(policy, tmp_path)
    response = resolve_plan(policy.with_values({"features.speakers": "require", "routing.prefer": "local", "routing.fallback": False}), 600)
    assert not RoutePlan.from_dict(response.data).routes
    [problem] = response.problems
    assert problem.code is ErrorCode.ROUTE_EXHAUSTED
    changes = [recovery.arguments["request_changes"] for recovery in problem.recovery if recovery.operation == "submit"]
    assert [(change["routing.fallback"], change.get("routing.prefer")) for change in changes] == [(True, None), (False, "cloud")]


def test_diarization_keeps_explicit_model_and_backend_exclusive(policy):
    _, explicit = plan(policy.with_values({"features.speakers": "require"}), duration=600, route="openrouter:microsoft/mai-transcribe-2")
    assert [p.route.id for p in explicit.routes] == ["openrouter:microsoft/mai-transcribe-2"]
    result = resolve_plan(policy.with_values({"features.speakers": "require", "routing.backend": "openai"}), 600)
    resolved = RoutePlan.from_dict(result.data)
    assert not resolved.routes
    assert next(r for r in resolved.skipped if r.route.id == "openai:example-speakers").reason == "ineligible"


def test_offline_policy_keeps_eligible_local_only(policy, tmp_path):
    install_assets(policy, tmp_path)
    _, resolved = plan(policy.with_values({"routing.offline": True}))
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
    _, longer = plan(policy, duration=601)
    assert longer.catalog_sha256 == first.catalog_sha256
    assert longer.scope_sha256 != first.scope_sha256
    assert first.policy["max_cost_usd"] is None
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


@pytest.mark.parametrize('preset', ['cheap', 'fast'])
def test_evidence_use_case_plans_scribe_outside_a_preset_that_lacks_it(policy, preset):
    # Rejects `--for evidence` that only joins or reorders the preset pool.
    assert 'elevenlabs/scribe-v2' not in {row.model for row in catalog.PRESETS[preset].candidates}
    response = resolve_plan(replace(policy, as_of='2026-10-10').with_values({"routing.preset": preset, "routing.for": 'evidence'}), 60)
    resolved = RoutePlan.from_dict(response.data)
    assert [entry.route.id for entry in resolved.routes] == ['openrouter:elevenlabs/scribe-v2']
    assert resolved.preset is None


def test_use_case_refuses_another_explicit_route_or_backend(policy):
    # Rejects a `--for` request that silently plans a model other than its designated one.
    technical = policy.with_values({"routing.for": 'technical'})
    for response in (resolve_plan(technical, 60, route='openai:gpt-transcribe'),
                     resolve_plan(technical.with_values({"routing.backend": 'openai'}), 60)):
        assert [problem.code for problem in response.problems] == [ErrorCode.INVALID_REQUEST] and not response.data
    response = resolve_plan(technical, 60, route='openrouter:microsoft/mai-transcribe-2')
    assert [entry.route.id for entry in RoutePlan.from_dict(response.data).routes] == [
        'openrouter:microsoft/mai-transcribe-2']


@pytest.mark.parametrize('use_case,model,leanings', [
    ('technical', 'example/relay', {'technical': 2}),
    ('medical', 'elevenlabs/scribe-v2-medical', {}),
])
def test_catalog_without_one_top_positive_leaning_fails_use_case_validation(policy, monkeypatch, use_case, model,
                                                                             leanings):
    # Rejects a catalog where `--for` would choose between tied models or designate an unfavored one.

    monkeypatch.setattr(catalog, 'CATALOG_CANDIDATES', tuple(
        replace(row, use_cases=leanings) if row.model == model else row for row in catalog.CATALOG_CANDIDATES))
    response = resolve_plan(policy.with_values({"routing.for": use_case}), 60)
    assert [problem.code for problem in response.problems] == [ErrorCode.INVALID_REQUEST] and not response.data
    with pytest.raises(ValueError, match=use_case):
        catalog.use_case_routes()
    with pytest.raises(ProviderFailure, match=use_case):
        admit(policy.request.with_values({"source.location": 'example.wav', "routing.for": use_case}))


def test_best_never_plans_mdepose_1_5_even_when_mai_2_is_ineligible(policy, monkeypatch):
    # Rejects a `best` preset that falls back from MAI-Transcribe 2 to 1.5.
    from depose import resolution
    from depose.provider import EligibilityCheck

    observe = resolution._observe

    def mai_2_ineligible(*args, **kwargs):
        observations, digest, scope = observe(*args, **kwargs)
        return [replace(route, checks=(*route.checks, EligibilityCheck('input', False, 'input-unsupported')))
                if route.id == 'openrouter:microsoft/mai-transcribe-2' else route
                for route in observations], digest, scope

    monkeypatch.setattr(resolution, '_observe', mai_2_ineligible)
    for backend in ('auto', 'openrouter'):
        result = resolve_plan(policy.with_values({"routing.preset": 'best', "routing.backend": backend}), 600)
        resolved = RoutePlan.from_dict(result.data)
        ids = [entry.route.id for entry in resolved.routes]
        assert ids and 'openrouter:microsoft/mai-transcribe-2' not in ids
        assert 'openrouter:example/predecessor' not in ids
        skipped = {entry.route.id: entry.reason for entry in resolved.skipped}
        assert skipped['openrouter:example/predecessor'] == 'outside-preset'


def test_explicit_model_plans_mdepose_1_5(policy):
    # Rejects dropping MAI-Transcribe 1.5 from the catalog along with its preset role.
    from depose.surface import route_selector

    engine, model, _ = route_selector('openrouter:example/predecessor')
    response, resolved = plan(policy, route=f'{engine}:{model}')
    assert not response.problems
    assert [entry.route.id for entry in resolved.routes] == ['openrouter:example/predecessor']


def test_tech_alias_plans_as_the_canonical_use_case_and_a_job_keeps_the_canonical_name(policy):
    alias, canonical = (policy.with_values({"routing.for": name}) for name in ('tech', 'technical'))
    assert resolve_plan(alias, 60).data["routes"] == resolve_plan(canonical, 60).data["routes"]
    assert admit(alias.request.with_values({"source.location": 'example.wav'}))["routing.for"] == 'technical'


def test_unknown_selections_are_refused(policy):
    for response in (resolve_plan(policy.with_values({"routing.preset": "absent"}), 600),
                     resolve_plan(policy, 600, route="openai:absent")):
        assert response.problems[0].code is ErrorCode.INVALID_REQUEST
        assert response.problems[0].recovery[0].operation == "plan resolve"


def test_whisper_shutdown_warning_preserves_timed_route_eligibility(policy):
    response, resolved = plan(policy.with_values({"features.timestamps": 'word'}), duration=1, route='openai:example-timed')
    assert not response.problems and len(resolved.routes) == 1
    chosen = resolved.routes[0]
    assert chosen.route.eligible and chosen.route.word_timing == 'native'
    retirement = synthetic.RETIREMENT
    assert chosen.route.shutdown['announced_on'] == retirement.announced_on
    assert chosen.route.shutdown['shutdown_on'] == retirement.shutdown_on
    assert chosen.route.shutdown['observed_on'] == retirement.observed_on
    assert chosen.route.warnings == (f'{retirement.service} shutdown announced for {retirement.shutdown_on}',)
    assert chosen.route.warnings[0] in chosen.rationale
    assert RoutePlan.from_bytes(resolved.to_bytes()) == resolved
    listed = provider_list(policy, 1, bounds=ProviderBounds(100))
    whisper = next(row for row in listed.data['routes'] if row['id'] == 'openai:example-timed')
    assert whisper['shutdown'] == chosen.route.shutdown
    assert whisper['warnings'] == list(chosen.route.warnings)


@pytest.mark.parametrize("restrictions", [
    {"cloud.max_cost_usd": .000001}, {"credentials": {}}, {"routing.offline": True},
    {"routing.prefer": "local", "routing.fallback": False}])
def test_diarization_does_not_bypass_policy_restrictions(policy, restrictions):
    restricted = replace(policy, **restrictions) if "credentials" in restrictions else policy.with_values(restrictions)
    _, resolved = plan(restricted.with_values({"features.speakers": "require"}), duration=600)
    assert not resolved.routes


@pytest.mark.parametrize('restriction,reason,code', [
    ({'routing.offline': True}, 'offline-mode', ErrorCode.ROUTE_EXHAUSTED),
    ({'credentials': {'openai': True}}, 'credential-absent', ErrorCode.CREDENTIAL_UNAVAILABLE),
    ({'cloud.max_cost_usd': .001}, 'cost-ceiling-exceeded', ErrorCode.COST_CEILING_EXCEEDED),
])
def test_ineligible_designated_model_refuses_with_its_reason_and_no_substitute(policy, tmp_path, restriction,
                                                                               reason, code):
    # Rejects a designated model replaced by a local, cheaper or credentialed route.
    install_assets(policy, tmp_path)
    restricted = replace(policy, **restriction) if "credentials" in restriction else policy.with_values(restriction)
    response = resolve_plan(restricted.with_values({"routing.for": 'technical'}), 600)
    resolved = RoutePlan.from_dict(response.data)
    assert not resolved.routes
    skipped = {entry.route.id: entry for entry in resolved.skipped}
    designated = skipped.pop('openrouter:microsoft/mai-transcribe-2')
    assert designated.reason == 'ineligible' and reason in designated.eligibility_reasons
    assert {entry.reason for entry in skipped.values()} == {'not-requested'}
    route, problem = first_refusal(resolved)
    assert route == 'openrouter:microsoft/mai-transcribe-2' and problem.code is code


def test_plan_orders_known_speeds_with_unknown_last_and_preserves_explicit_activation(policy, monkeypatch):
    balanced = catalog.PRESETS["balanced"]
    catalog_rows = (replace(synthetic.OPENROUTER_STEADY, speed_factor=None),
                    synthetic.OPENROUTER_CHEAPEST, synthetic.OPENROUTER_MAI_2)
    monkeypatch.setattr(catalog, "PRESETS", {**catalog.PRESETS, "balanced": replace(balanced, candidates=catalog_rows)})
    configured = policy.with_values({"routing.backend": "openrouter", "routing.sort": "speed"})
    try:
        response = resolve_plan(configured, 60)
    except (AttributeError, KeyError, TypeError, ValueError) as error:
        pytest.fail(f"Qualified routes lost their typed ranking: {error}")
    assert not response.problems
    resolved = RoutePlan.from_dict(response.data)
    assert [choice.route.id for choice in resolved.routes] == [
        "openrouter:microsoft/mai-transcribe-2", "openrouter:example/cheapest", "openrouter:example/steady",
    ]
    assert [choice.activation for choice in resolved.routes] == [
        "initial", "cloud-route-unavailable", "cloud-route-unavailable",
    ]
    assert all(choice.route.backend == "openrouter" for choice in resolved.routes)

    designated = resolve_plan(policy.with_values({"routing.for": "tech"}), 60)
    assert not designated.problems
    [selected] = RoutePlan.from_dict(designated.data).routes
    assert selected.route.id == "openrouter:microsoft/mai-transcribe-2"
    assert selected.activation == "initial" and selected.rationale.startswith("Designated technical model;")

    refused = resolve_plan(policy, 60, route="local:faster-whisper:cuda:large-v3")
    assert not RoutePlan.from_dict(refused.data).routes
    [problem] = refused.problems
    assert problem.code is ErrorCode.ROUTE_EXHAUSTED
    assert problem.remaining_capabilities == ("model list", "local runtime status", "local model verify")

    automatic = policy.with_values({"routing.sort": "speed", "routing.prefer": "cloud", "routing.fallback": False})
    try:
        response = resolve_plan(automatic, 60)
    except (AttributeError, KeyError, TypeError, ValueError) as error:
        pytest.fail(f"Qualified routes lost their typed ranking: {error}")
    assert [choice.route.id for choice in RoutePlan.from_dict(response.data).routes] == [
        "openrouter:microsoft/mai-transcribe-2", "openrouter:example/cheapest", "openrouter:example/steady",
    ]

    original = catalog.LOCAL_CANDIDATES
    monkeypatch.setattr(catalog, "LOCAL_CANDIDATES", tuple(replace(row, auto_select=False) if row.model == "turbo" else row
                                                         for row in original))
    route_plan = RoutePlan.from_dict(resolve_plan(policy, 60).data)
    skipped = {choice.route.id: choice.reason for choice in route_plan.skipped}
    assert skipped["local:faster-whisper:cpu:turbo"] == "outside-preset"
    assert skipped["local:faster-whisper:cpu:large-v3"] == "ineligible"

    composed = RoutePlan.from_dict(resolve_plan(policy, 60, route="local:cohere-transcribe").data)
    assert composed.route == "local:cohere-transcribe:cuda:cohere-transcribe"
    assert not composed.routes


def test_local_route_selector_preserves_model_digest_engine_and_runtime_profile(tmp_path, monkeypatch):
    from depose import surface
    from depose.domain import CostEstimate, ErrorCode, ProviderFailure, Sha256
    from depose.local.assets import LocalError, LocalPaths
    from depose.provider import EligibilityCheck, ProviderPolicy, RouteObservation
    from depose.setups import resolve

    explicit = LocalPaths(data=tmp_path / "data", cache=tmp_path / "cache", config=tmp_path / "config")
    default = LocalPaths(data=tmp_path / "def-data", cache=tmp_path / "def-cache", config=tmp_path / "def-config")
    policy = ProviderPolicy(resolve(), as_of="2026-10-05", paths=explicit, credentials={})
    requested = str(Sha256.of(b"requested model"))
    different = str(Sha256.of(b"another model"))

    def route(model, digest, *, engine="faster-whisper", profile="cpu", eligible=True):
        return RouteObservation(f"local:{engine}:{profile}:{model}", "local", engine, model, profile, digest,
                                None, None, None, "native", "native", None, "unqualified", {},
                                CostEstimate(1, 0, 0), (EligibilityCheck("runtime", eligible),))

    right = route("large-v3", requested)
    unready = route("large-v3", requested, profile="cuda", eligible=False)
    wrong = route("turbo", different)
    observed = (wrong, unready, right)
    calls = []

    def observe(current, duration):
        assert duration == 1
        return observed, Sha256.of(b"catalog"), Sha256.of(b"scope")

    def digest(model, paths):
        calls.append((model, paths))
        if model == "missing":
            raise LocalError("model-not-verified", "No verified model with this name", "Verify model")
        return requested if model == "alias" else different

    def select(engine, model, *, profile=None, supplied=policy):
        return surface._route(supplied, 1, None, engine, model, profile)

    def reject(engine, model, *, profile=None, code=ErrorCode.INVALID_REQUEST, field=None):
        with pytest.raises((ProviderFailure, IndexError, UnboundLocalError)) as failure:
            select(engine, model, profile=profile)
        assert type(failure.value) is ProviderFailure
        assert failure.value.problem.code is code and failure.value.problem.field == field
        return failure.value.problem

    monkeypatch.setattr(surface, "_observe", observe)
    monkeypatch.setattr(surface, "resolve_model", digest)
    monkeypatch.setattr(surface, "LocalPaths", lambda: default)
    assert select("faster-whisper", "large-v3") == right.id and not calls
    assert select("faster-whisper", "large-v3", profile="cuda") == unready.id
    assert select("faster-whisper", "alias") == right.id
    assert select("faster-whisper", "alias", supplied=replace(policy, paths=None)) == right.id
    assert calls == [("alias", explicit), ("alias", default)]
    assert reject("cohere-transcribe", "large-v3", field="model").message == "Local model is absent from provider observations"
    assert reject("cohere-transcribe", "alias", field="model").message == "Local model is absent from provider observations"
    assert reject("faster-whisper", "missing", code=ErrorCode.MODEL_NOT_VERIFIED).message == "No verified model with this name"

    observed = (wrong, right)
    assert reject("faster-whisper", "large-v3", profile="cuda", field="profile").message == "Local route has no matching runtime profile"


def test_local_facts_require_exact_candidate_and_actionable_first_refusal():
    from depose.domain import CostEstimate
    from depose.provider import EligibilityCheck, RouteObservation
    from depose.resolution import SkippedRoute, _candidate, first_refusal, route_refusal

    model = catalog.LOCAL_CANDIDATES[0]
    base = RouteObservation("local:sample", "local", model.engine, model.model, "cpu", "digest",
                            None, None, None, "native", "native", ("en", "pt"), "unqualified",
                            {}, CostEstimate(1, 0, 0), ())
    view = catalog.read_view()
    assert _candidate(base, view) is model
    assert _candidate(replace(base, engine="other-engine"), view) is None
    assert _candidate(replace(base, model="other-model"), view) is None
    absent = replace(base, checks=(EligibilityCheck("language", False, "language-required"),))
    problem = route_refusal(absent)
    assert problem.code is ErrorCode.LANGUAGE_REQUIRED
    assert problem.recovery[0].arguments.get("languages") == ["en", "pt"]
    try:
        unspecified = route_refusal(replace(absent, languages=None))
    except TypeError as error:
        pytest.fail(f"Unspecified supported languages lost their typed refusal: {error}")
    assert unspecified.code is ErrorCode.LANGUAGE_REQUIRED
    assert unspecified.recovery[0].arguments.get("languages") == []
    for reason, wording in (("cost-ceiling-exceeded", "Cloud estimate exceeds"),
                            ("cost-unverifiable", "has no per-minute price"),
                            ("model-not-verified", "Requested local assets are unavailable")):
        route = replace(base, id="openrouter:example", price_evidence={"freshness": "unknown"},
                        checks=(EligibilityCheck("synthetic", False, reason),))
        problem = route_refusal(route)
        assert problem.code.value == reason and wording in problem.message

    digest = Sha256.of(b"fixture")
    skipped = []
    for part in ("input-unsupported", "feature-unsupported", "engine-not-installed"):
        route = replace(base, id=f"local:{part}", checks=(EligibilityCheck("assets", False, part),))
        skipped.append(SkippedRoute(route, "ineligible", (part,)))
    plan = RoutePlan(1, None, "cheap", {"prefer": "local"}, digest, digest, (), tuple(skipped))
    previous, problem = first_refusal(plan)
    assert previous == "local:engine-not-installed" and problem.code is ErrorCode.ENGINE_NOT_INSTALLED


def test_provider_scope_checks_observation_date_and_boolean_credential_presence():
    from depose.provider import ProviderPolicy
    from depose.request import Request

    request = Request.over({})
    policy = ProviderPolicy(request, as_of="2026-10-05", credentials={"openai": False, "openrouter": True})
    assert policy.scope()["as_of"] == "2026-10-05"
    assert policy.credentials == {"openai": False, "openrouter": True}
    with pytest.raises(ValueError):
        ProviderPolicy(request, as_of="2026-40-05")
    for value in (1, None, "true"):
        with pytest.raises(ValueError, match="observations must be booleans"):
            ProviderPolicy(request, credentials={"openai": value})


def test_cloud_candidates_keep_backend_identity_and_unbounded_hints(tmp_path):
    from depose import provider
    from depose.provider import Audio, ProviderPolicy
    from depose.setups import resolve

    view = catalog.read_view()
    unlimited = next(row for row in view.rows if row.backend == "openai" and row.capabilities.language_hints is None)
    unlimited = replace(unlimited, auto_requires_language_hint=True,
                        language_hint_observation={"observed_on": "2026-10-05", "languages_tested": ["en", "pt"],
                                                   "provider": "example"})
    sibling = replace(unlimited, backend="openrouter")
    shared_model = catalog.CatalogView((sibling, unlimited))
    assert shared_model.candidate(unlimited.backend, unlimited.model) is unlimited
    assert shared_model.candidate(sibling.backend, sibling.model) is sibling
    assert shared_model.candidate("different", unlimited.model) is None

    request = resolve(call={"source.location": str(tmp_path / "synthetic.wav"), "hints.languages": ("en", "pt")})
    policy = ProviderPolicy(request, as_of="2026-10-05", credentials={unlimited.backend: True})
    one = catalog.CatalogView((unlimited,))
    try:
        [route] = provider._cloud_routes(Audio(60), policy, one)
    except TypeError as error:
        pytest.fail(f"An unlimited language-hint route did not remain eligible for its input: {error}")
    assert "input-unsupported" not in route.reasons
    assert route.selection_constraints["hint_accepted"] is True
    assert route.unsupported_features is None

    supported = replace(policy.with_values({"features.word_confidence": "require", "hints.languages": ("en",)}),
                        as_of="2026-10-11", credentials={"openrouter": True})
    [route] = provider._cloud_routes(Audio(60), supported, catalog.CatalogView((synthetic.OPENROUTER_SCRIBE_V2,)))
    assert "feature-unsupported" not in route.reasons
    assert route.unsupported_features is None
