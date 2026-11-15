from dataclasses import replace
from ai_transcribe import catalog


def one_cloud(monkeypatch, rate=.0075):
    row = next(row for row in catalog.cloud_candidates() if row.backend == "openai" and row.model == "gpt-transcribe")
    row = replace(row, usd_per_1000min=None if rate is None else rate * 1000)
    monkeypatch.setattr(catalog, "cloud_candidates", lambda: (row,))
    monkeypatch.setattr(catalog, "PRESETS", {**catalog.PRESETS,
        "balanced": replace(catalog.PRESETS["balanced"], candidates=(row,))})
