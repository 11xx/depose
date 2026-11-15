from dataclasses import replace
from ai_transcribe.resolution import RoutePlan, resolve_plan
import pytest
from ai_transcribe import catalog, everyday
from ai_transcribe.domain import EvidenceRecord, IdKind, OpaqueId, Producer, Processing, Status
from ai_transcribe.provider import ProviderBounds, provider_list
from support import catalog as synthetic


def test_explicit_constraint_cannot_bypass_policy(policy):
    for blocked in (policy.with_values({"routing.offline": True}), replace(policy, credentials={}), policy.with_values({"cloud.max_cost_usd": 0})):
        assert not RoutePlan.from_dict(resolve_plan(blocked, 60, route="openrouter:example/needs-hint").data).routes


@pytest.mark.landing_cases("candidate1")
@pytest.mark.parametrize("candidate", [synthetic.OPENROUTER_NEEDS_HINT_SMALL,
                                      synthetic.OPENROUTER_NEEDS_HINT])
def test_automatic_hint_gate_and_explicit_warning(policy, monkeypatch, candidate):
    monkeypatch.setitem(catalog.PRESETS, "hint-test", catalog.presets.Preset("hint-test", "test", (candidate,)))
    identifier = f"{candidate.backend}:{candidate.model}"
    for languages, accepted in (((), False), (("fr",), True), (("fr", "en"), False)):
        hinted = policy.with_values({"hints.languages": languages})
        automatic = RoutePlan.from_dict(resolve_plan(hinted.with_values({"routing.preset": "hint-test"}), 60).data)
        matches = [row for row in automatic.routes if row.route.id == identifier]
        assert bool(matches) is accepted
        if not accepted:
            skipped = next(row for row in automatic.skipped if row.route.id == identifier)
            assert "language-hint-required" in skipped.eligibility_reasons
        explicit = RoutePlan.from_dict(resolve_plan(hinted, 60, route=identifier).data)
        if len(languages) < 2:
            assert len(explicit.routes) == 1
            assert bool(explicit.routes[0].route.warnings) is not accepted
        else:
            assert not explicit.routes
        listed = provider_list(hinted, 60, bounds=ProviderBounds(100))
        row = next(row for row in listed.data["routes"] if row["id"] == identifier)
        assert row["selection_constraints"]["hint_accepted"] is accepted
        assert row["selection_constraints"]["observation"]["languages_tested"] == ["fr"]


def test_explicit_warnings_are_retained_and_printed(policy, capsys):
    plan = resolve_plan(policy, 60, route="openrouter:example/needs-hint")
    records = [EvidenceRecord(OpaqueId.mint(IdKind.RECORD), "route-plan", Producer("test", "1"), {},
                              Status(Processing.SUCCEEDED), (), plan.data)]
    report = everyday._route_report(records)
    assert report["route_warnings"][0]["warning"].startswith("language-hint-required")
    everyday._cost(records, reused=False)
    assert "language-hint-required" in capsys.readouterr().err


def test_hint_acceptance_is_independent_of_other_capability_failures(policy):
    result = provider_list(policy.with_values({"hints.languages": ("fr",), "features.timestamps": "segment"}), 60, bounds=ProviderBounds(100))
    row = next(row for row in result.data["routes"] if row["id"] == "openrouter:example/needs-hint")
    assert row["selection_constraints"]["hint_accepted"]
    assert any(check["reason"] == "input-unsupported" for check in row["checks"])
