from __future__ import annotations

from ai_transcribe.catalog.presets import (
    CATALOG_CANDIDATES,
    OPENROUTER_WAV_MEDIA_POLICY,
    PRESETS,
    SPECIAL_CANDIDATES,
    _listed_candidates,
    _model_preset_roles,
    _unique_preset_candidates,
    _wer_value,
    builtin_candidate,
    format_presets,
)
import pytest

# Assertions about named rows of the shipped catalog.
pytestmark = pytest.mark.production_catalog


def test_wer_value_parses_leading_percentage() -> None:
    assert _wer_value("2.4%") == 2.4
    assert _wer_value("~4.5%") == 4.5
    assert _wer_value("not preferred for quality") == float("inf")


def test_model_preset_roles_records_rank_per_preset() -> None:
    roles = _model_preset_roles()
    assert "best·1" in roles["microsoft/mai-transcribe-2"]
    assert "best·2" in roles["elevenlabs/scribe-v2"]
    assert "balanced·3" in roles["elevenlabs/scribe-v2"]
    assert "microsoft/mai-transcribe-1.5" not in roles
    assert "best·3" in roles["gpt-transcribe"]
    assert "balanced·4" in roles["gpt-transcribe"]
    assert "balanced·2" in roles["mistralai/voxtral-mini-transcribe"]


def test_unique_candidates_sorted_best_wer_first_without_duplicates() -> None:
    candidates = _unique_preset_candidates()
    models = [c.model for c in candidates]
    assert len(models) == len(set(models))  # each model listed once
    assert models[0] == "microsoft/mai-transcribe-2"  # lowest WER
    assert models.index("gpt-transcribe") < models.index("mistralai/voxtral-mini-transcribe")
    wers = [_wer_value(c.aa_wer) for c in candidates]
    assert wers == sorted(wers)


def test_format_presets_shows_scannable_table_and_force_provider_usage() -> None:
    text = format_presets()
    assert "MODELS" in text and "PRESETS" in text and "FEATURES" in text and "USAGE" in text
    # The models table exposes a comparable price and every preset model.
    assert "$6.00" in text and "$0.20" in text
    assert "Scribe Medical speed: local short-chunk median" in text
    for candidate in _unique_preset_candidates():
        assert candidate.model in text
    # The two-flag "force a provider at a tier" affordance is surfaced.
    assert "--backend openai --preset best" in text


def test_every_builtin_model_declares_capabilities_and_media_policy() -> None:
    candidates = [candidate for preset in PRESETS.values() for candidate in preset.candidates]
    candidates.extend(SPECIAL_CANDIDATES.values())

    for candidate in candidates:
        assert candidate.capabilities is not None
        assert candidate.media_policy.max_chunk_bytes > 0
        assert candidate.media_policy.safe_codec in candidate.media_policy.copy_codecs


def test_every_preset_model_has_a_comparable_price() -> None:
    for candidate in _unique_preset_candidates():
        assert candidate.usd_per_1000min is not None, candidate.model


def test_catalog_models_are_listed_and_resolvable_but_never_preset() -> None:
    preset_models = {c.model for c in _unique_preset_candidates()}
    text = format_presets()
    for candidate in CATALOG_CANDIDATES:
        assert candidate.model not in preset_models
        assert builtin_candidate(candidate.model) is candidate
        assert candidate.model in text
    fish_pro = builtin_candidate("fish-audio/transcribe-1-pro")
    assert fish_pro is not None and fish_pro.usd_per_1000min == 6.0
    assert fish_pro.zdr is True
    # Routes that accept only WAV through OpenRouter chunk as WAV, within their upload caps.
    muse = builtin_candidate("meta/muse-voice-transcribe-1.0")
    assemblyai = builtin_candidate("assemblyai/universal-3-5-pro")
    assert muse is not None and muse.media_policy is OPENROUTER_WAV_MEDIA_POLICY
    assert assemblyai is not None and assemblyai.media_policy.safe_extension == "wav"
    assert assemblyai.media_policy.max_chunk_bytes < 3_744_078  # largest WAV it accepted
    # Catalog rows follow every preset row, cheapest first.
    listed = [c.model for c in _listed_candidates()]
    assert listed[: len(preset_models)] == [c.model for c in _unique_preset_candidates()]
    catalog_prices = [c.usd_per_1000min for c in _listed_candidates()[len(preset_models):]]
    assert catalog_prices == sorted(catalog_prices)


def test_openrouter_routes_of_openai_models_stay_distinct_from_openai_direct() -> None:
    direct = builtin_candidate("gpt-transcribe")
    routed = builtin_candidate("openai/gpt-transcribe")
    assert direct is not None and direct.backend == "openai" and direct.capabilities.keywords
    assert routed is not None and routed.backend == "openrouter" and not routed.capabilities.keywords
