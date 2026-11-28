"""A price lapses with its observation, and a promotion is charged through its last day and never ranked by."""
from dataclasses import replace

import pytest

from depose import catalog
from depose.catalog import presets
from depose.catalog.rows import Promotion
from depose.domain import ErrorCode
from depose.engines import CloudBudget
from depose.resolution import first_refusal
from support import catalog as synthetic
from support.provider_list import rows
from support.resolution import plan

LAST_DAY = "2026-10-20"
PROMOTED = replace(synthetic.OPENROUTER_STEADY, usd_per_1000min=6.0,
                   promotion=Promotion(1.5, LAST_DAY, ("https://example.invalid/launch",), synthetic.OBSERVED_ON))
ROUTE = f"{PROMOTED.backend}:{PROMOTED.model}"


def test_a_price_past_its_age_limit_refuses_as_unverifiable_and_names_the_row_and_its_observation(policy):
    cloud_only = policy.with_values({"routing.prefer": "cloud", "routing.fallback": False, "routing.preset": "cheap"})
    _, resolved = plan(replace(cloud_only, as_of="2026-11-04"))
    assert resolved.routes, "a price is usable on the last day of its age limit"
    response, resolved = plan(replace(cloud_only, as_of="2026-11-05"))
    assert not resolved.routes and response.problems[0].code is ErrorCode.COST_UNVERIFIABLE
    (route, _), problem = first_refusal(resolved), response.problems[0]
    assert route in problem.message and f"observed on {synthetic.OBSERVED_ON}" in problem.message


def test_a_promotion_is_charged_against_the_ceiling_through_its_last_day_and_the_standard_rate_after(policy, monkeypatch):
    others = catalog.cloud_candidates()
    monkeypatch.setattr(catalog, "cloud_candidates", lambda: tuple(
        PROMOTED if row.model == PROMOTED.model else row for row in others))
    capped = policy.with_values({"cloud.max_cost_usd": 0.20})
    last = rows(replace(capped, as_of=LAST_DAY), duration=3600)[ROUTE]
    assert last["eligible"] and last["cost"]["estimated_usd"] == 0.09
    assert last["price_evidence"]["promotion"] == {"usd_per_minute": 0.0015, "last_day": LAST_DAY,
                                                   "sources": list(PROMOTED.promotion.sources), "applied": True}
    assert last["price_evidence"]["sources"] == list(PROMOTED.promotion.sources)
    after = rows(replace(capped, as_of="2026-10-21"), duration=3600)[ROUTE]
    assert after["reasons"] == ["cost-ceiling-exceeded"] and after["cost"]["estimated_usd"] == 0.36
    assert not after["price_evidence"]["promotion"]["applied"]
    assert after["price_evidence"]["sources"] == list(PROMOTED.price_sources)
    assert after["price_evidence"]["standard_usd_per_minute"] == after["price_evidence"]["usd_per_minute"] == 0.006


def test_routes_are_listed_by_standard_price_with_a_promotion_in_force_shown_beside_it(monkeypatch):
    cheaper, dearer = synthetic.OPENROUTER_WAVE_OPEN, synthetic.OPENROUTER_WAVE_ONLY
    assert PROMOTED.promotion.usd_per_1000min < cheaper.usd_per_1000min < PROMOTED.usd_per_1000min < dearer.usd_per_1000min
    monkeypatch.setattr(presets, "CATALOG_CANDIDATES", (dearer, PROMOTED, cheaper))
    monkeypatch.setattr(presets, "PRESETS", {"fast": synthetic.PRESETS["fast"]})
    assert presets._listed_candidates()[-3:] == [cheaper, PROMOTED, dearer]
    line = next(line for line in presets.format_presets().splitlines() if line.split()[:1] == [PROMOTED.model])
    assert f"$6.00 ($1.50 to {LAST_DAY})" in line


@pytest.mark.parametrize("standard_on,promotion_on,fresh", [
    ("2026-03-31", "2026-03-01", False),
    ("2026-03-01", "2026-03-31", True),
])
def test_an_active_promotion_uses_its_own_observation(policy, monkeypatch, standard_on, promotion_on, fresh):
    row = replace(PROMOTED, price_observed_on=standard_on,
                  promotion=replace(PROMOTED.promotion, last_day="2026-04-30", observed_on=promotion_on))
    monkeypatch.setattr(catalog, "cloud_candidates", lambda: (row,))
    quoted = rows(replace(policy, as_of="2026-04-01"), duration=3600)[ROUTE]
    assert quoted["eligible"] is fresh
    assert quoted["reasons"] == ([] if fresh else ["cost-unverifiable"])
    assert quoted["price_evidence"]["observed_on"] == promotion_on


def test_a_positive_request_cannot_disappear_against_a_fully_committed_ceiling():
    budget = CloudBudget()
    budget.commit(0.1)
    assert budget.exceeds(1e-40, 0.1)


def test_a_lower_reported_charge_preserves_conservative_admission():
    budget = CloudBudget()
    budget.commit(.003)
    budget.observe(.003, .001)
    assert budget.exceeds(.003, .005)
