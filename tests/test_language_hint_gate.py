from dataclasses import replace

import pytest

from ai_transcribe import catalog, everyday
from ai_transcribe.domain import EvidenceRecord, IdKind, OpaqueId, Producer, Processing, Status
from ai_transcribe.provider import ProviderBounds, ProviderQuery, provider_list
from ai_transcribe.resolution import PlanRequest, RoutePlan, resolve_plan
from test_provider_list import policy


@pytest.mark.parametrize("candidate", [catalog.presets.OPENROUTER_VOXTRAL_SMALL,
                                      catalog.presets.OPENROUTER_VOXTRAL_MINI_3B])
def test_automatic_hint_gate_and_explicit_warning(policy, monkeypatch, candidate):
    monkeypatch.setitem(catalog.PRESETS, "hint-test", catalog.presets.Preset("hint-test", "test", (candidate,)))
    identifier = f"{candidate.backend}:{candidate.model}"
    for languages, accepted in (((), False), (("",), False), (("fr",), True), (("fr", "en"), False)):
        query = ProviderQuery(60, languages=languages)
        automatic = RoutePlan.from_dict(resolve_plan(PlanRequest(query, preset="hint-test"), policy).data)
        matches = [row for row in automatic.routes if row.route.id == identifier]
        assert bool(matches) is accepted
        if not accepted:
            skipped = next(row for row in automatic.skipped if row.route.id == identifier)
            assert "language-hint-required" in skipped.eligibility_reasons
        explicit = RoutePlan.from_dict(resolve_plan(PlanRequest(query, route=identifier), policy).data)
        if len(languages) < 2:
            assert len(explicit.routes) == 1
            assert bool(explicit.routes[0].route.warnings) is not accepted
        else:
            assert not explicit.routes
        listed = provider_list(query, policy, bounds=ProviderBounds(100))
        row = next(row for row in listed.data["routes"] if row["id"] == identifier)
        assert row["selection_constraints"]["hint_accepted"] is accepted
        assert row["selection_constraints"]["observation"]["languages_tested"] == ["fr"]


def test_explicit_constraint_cannot_bypass_policy(policy):
    request = PlanRequest(ProviderQuery(60), route="openrouter:mistralai/voxtral-mini-3b-2507")
    for blocked in (replace(policy, offline=True), replace(policy, credentials={}), replace(policy, max_cost_usd=0)):
        assert not RoutePlan.from_dict(resolve_plan(request, blocked).data).routes


def test_explicit_warnings_are_retained_and_printed(policy, capsys):
    plan = resolve_plan(PlanRequest(ProviderQuery(60), route="openrouter:mistralai/voxtral-mini-3b-2507"), policy)
    records = [EvidenceRecord(OpaqueId.mint(IdKind.RECORD), "route-plan", Producer("test", "1"), {},
                              Status(Processing.SUCCEEDED), (), plan.data)]
    report = everyday._route_report(records)
    assert report["route_warnings"][0]["warning"].startswith("language-hint-required")
    everyday._cost(records, reused=False)
    assert "language-hint-required" in capsys.readouterr().err


def test_hint_acceptance_is_independent_of_other_capability_failures(policy):
    result = provider_list(ProviderQuery(60, languages=("fr",), timing="segment"), policy, bounds=ProviderBounds(100))
    row = next(row for row in result.data["routes"] if row["id"] == "openrouter:mistralai/voxtral-mini-3b-2507")
    assert row["selection_constraints"]["hint_accepted"]
    assert any(check["reason"] == "input-unsupported" for check in row["checks"])


def test_provider_cli_warns_explicit_also_before_dispatch(capsys):
    from ai_transcribe.provider_cli import warn_explicit_language_hints
    from ai_transcribe.surface import ProvideRequest
    request = ProvideRequest("example.wav", "example-bundle", also=("openrouter:mistralai/voxtral-mini-3b-2507",))
    warn_explicit_language_hints(request)
    assert "language-hint-required" in capsys.readouterr().err
    warn_explicit_language_hints(replace(request, languages=("fr",)))
    assert capsys.readouterr().err == ""
