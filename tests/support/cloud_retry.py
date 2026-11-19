from depose.cloud_retry import default_options
from dataclasses import replace

import pytest



@pytest.fixture
def mocked_wait(monkeypatch):
    waits = []
    clock = [0.0]
    monkeypatch.setattr("depose.cloud.time.monotonic", lambda: clock[0])
    def sleep(seconds):
        waits.append(seconds)
        clock[0] += seconds
    monkeypatch.setattr("depose.cloud.time.sleep", sleep)
    return waits


def cloud(request, values=None):
    return request.with_values({"routing.model": "openrouter:microsoft/mai-transcribe-2", **(values or {})})


def two_clouds(monkeypatch):
    from depose import catalog
    models = ("microsoft/mai-transcribe-2", "example/steady")
    rows = tuple(next(row for row in catalog.cloud_candidates() if row.model == model) for model in models)
    monkeypatch.setattr(catalog, "PRESETS", {**catalog.PRESETS,
        "balanced": replace(catalog.PRESETS["balanced"], candidates=rows)})
    return models


# The options of a request that sets none of them.
DEFAULTS = default_options()
