from __future__ import annotations

from ai_transcribe.catalog.presets import (
    CATALOG_CANDIDATES,
    PRESETS,
    TABLE_NOTES,
    _listed_candidates,
    _model_preset_roles,
    _unique_preset_candidates,
    _wer_value,
    builtin_candidate,
    format_presets,
)
import pytest

# How the shipped catalog is listed, whatever its rows are.
pytestmark = pytest.mark.production_catalog


def test_wer_value_parses_leading_percentage() -> None:
    assert _wer_value("2.4%") == 2.4
    assert _wer_value("~4.5%") == 4.5
    assert _wer_value("not preferred for quality") == float("inf")


def test_model_preset_roles_records_rank_per_preset() -> None:
    roles = _model_preset_roles()
    for preset in PRESETS.values():
        for rank, candidate in enumerate(preset.candidates, start=1):
            assert f"{preset.name}·{rank}" in roles[candidate.model]
    assert not any(candidate.model in roles for candidate in CATALOG_CANDIDATES)


def test_unique_candidates_sorted_best_wer_first_without_duplicates() -> None:
    candidates = _unique_preset_candidates()
    models = [c.model for c in candidates]
    assert len(models) == len(set(models))  # each model listed once
    wers = [_wer_value(c.aa_wer) for c in candidates]
    assert wers == sorted(wers)


def test_format_presets_shows_scannable_table_and_force_provider_usage() -> None:
    text = format_presets()
    assert "MODELS" in text and "PRESETS" in text and "FEATURES" in text and "USAGE" in text
    assert TABLE_NOTES and all(note in text for note in TABLE_NOTES)
    # The models table exposes a comparable price and every preset model.
    for candidate in _unique_preset_candidates():
        assert candidate.model in text and f"${candidate.usd_per_1000min:.2f}" in text
    # The two-flag "force a provider at a tier" affordance is surfaced.
    assert "--backend openai --preset best" in text


def test_catalog_models_are_listed_and_resolvable_but_never_preset() -> None:
    preset_models = {c.model for c in _unique_preset_candidates()}
    text = format_presets()
    for candidate in CATALOG_CANDIDATES:
        assert candidate.model not in preset_models
        assert builtin_candidate(candidate.model) is candidate
        assert candidate.model in text
    # Catalog rows follow every preset row, cheapest first.
    listed = [c.model for c in _listed_candidates()]
    assert listed[: len(preset_models)] == [c.model for c in _unique_preset_candidates()]
    catalog_prices = [c.usd_per_1000min for c in _listed_candidates()[len(preset_models):]]
    assert catalog_prices == sorted(catalog_prices)


def test_assemblyai_wav_uploads_fit_below_the_observed_accepted_boundary():
    row = builtin_candidate("assemblyai/universal-3-6-pro")
    assert row is not None and row.media_policy.safe_extension == "wav"
    assert row.media_policy.max_chunk_bytes < 3_744_078
