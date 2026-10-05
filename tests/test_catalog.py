from dataclasses import replace

from ai_transcribe import catalog
from ai_transcribe.catalog import presets
from ai_transcribe.domain import Sha256, json_bytes
from ai_transcribe.presets import ModelCandidate, _listed_candidates, format_presets


def test_compatibility_imports_share_library_objects():
    assert ModelCandidate is presets.ModelCandidate
    assert format_presets is presets.format_presets
    assert _listed_candidates is presets._listed_candidates


def test_local_rows_are_free_unqualified_and_outside_cloud_presets():
    assert [row.model for row in catalog.LOCAL_CANDIDATES] == ["large-v3", "turbo"]
    for row in catalog.LOCAL_CANDIDATES:
        assert row.backend == "local" and row.engine == "faster-whisper"
        assert row.usd_per_minute == 0 and row.qualification == "unqualified"
        assert row.segment_timing == row.word_timing == "native"
    assert all(candidate.backend != "local" for preset in presets.PRESETS.values()
               for candidate in preset.candidates)


def test_snapshot_is_stable_across_mapping_and_set_order(monkeypatch):
    before = catalog.catalog_digest()
    assert before == Sha256.of(json_bytes(catalog.catalog_snapshot()))
    monkeypatch.setattr(catalog, "PRESETS", dict(reversed(list(catalog.PRESETS.items()))))
    assert catalog.catalog_digest() == before
    rows = catalog.cloud_candidates()
    assert len(rows) == len({(row.backend, row.model) for row in rows})


def test_snapshot_changes_for_route_metadata_and_preset_order(monkeypatch):
    before = catalog.catalog_digest()
    monkeypatch.setattr(catalog, "LOCAL_CANDIDATES", (
        replace(catalog.LOCAL_CANDIDATES[0], usd_per_minute=0.01),
        catalog.LOCAL_CANDIDATES[1],
    ))
    assert catalog.catalog_digest() != before
    before = catalog.catalog_digest()
    balanced = catalog.PRESETS["balanced"]
    monkeypatch.setattr(catalog, "PRESETS", {**catalog.PRESETS,
                       "balanced": replace(balanced, candidates=balanced.candidates[::-1])})
    assert catalog.catalog_digest() != before
