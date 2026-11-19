from __future__ import annotations

import base64
from dataclasses import replace
from datetime import date
import json

import pytest

from ai_transcribe.catalog import openrouter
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
from ai_transcribe.cloud import HTTPResponse
from ai_transcribe.domain import Processing
from ai_transcribe.provider import provide
from support.cloud import TransportTools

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


@pytest.mark.parametrize("model,curated", [
    ("assemblyai/universal-3-5-pro", False),
    ("assemblyai/universal-3-6-pro", True),
])
def test_actual_assemblyai_requests_split_wav_below_the_measured_limit(context, monkeypatch, model, curated):
    assert (builtin_candidate(model) is not None) == curated
    request, policy, store = context
    policy = replace(policy, as_of=date.today().isoformat())
    request = request.with_values({"routing.model": f"openrouter:{model}", "audio.chunk_seconds": 150,
                                   "regions.mode": "off"})
    metadata_models = []

    def quote(exact_model):
        metadata_models.append(exact_model)
        return openrouter.PublicPrice(f"{policy.as_of}T12:00:00+00:00", "second", {"assemblyai": "0.0000833333"})

    monkeypatch.setattr(openrouter, "quote", quote)
    uploads = []

    def send(request):
        payload = json.loads(request.body)
        assert payload["model"] == model
        audio = payload["input_audio"]
        assert audio["format"] == "wav"
        wav = base64.b64decode(audio["data"], validate=True)
        assert wav[:4] == b"RIFF" and wav[8:12] == b"WAVE"
        uploads.append(len(wav))
        return HTTPResponse(200, b'{"text":"Example"}')

    result = provide(request, policy=policy, store=store, runner=TransportTools(duration=150), http_transport=send)
    assert result.status.processing is Processing.SUCCEEDED
    assert metadata_models == ([] if curated else [model])
    assert len(uploads) > 1 and max(uploads) < 3_744_078
