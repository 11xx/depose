import math
import os

import pytest

pytest.register_assert_rewrite("support")

from support.isolation import COMMAND_TIMEOUT


# Support modules whose fixtures every test module may request by name.
pytest_plugins = (
    "support.catalog",
    "support.cloud_generation",
    "support.cloud_retry",
    "support.convert",
    "support.everyday",
    "support.frame_parity",
    "support.hf_snapshot",
    "support.isolation",
    "support.landing",
    "support.local_assets",
    "support.provider_list",
    "support.provider_surface",
    "support.regions",
    "support.skips",
    "support.transformer_worker",
)


@pytest.fixture(scope="session")
def command_timeout():
    """Seconds a test waits for each child command it starts; always finite, so a hung child fails the test."""
    value = os.environ.get(COMMAND_TIMEOUT, "120")
    try:
        seconds = float(value)
    except ValueError:
        seconds = math.nan
    if not 0 < seconds < math.inf:
        raise pytest.UsageError(f"{COMMAND_TIMEOUT} must be a positive finite number of seconds, not {value!r}")
    return seconds


@pytest.fixture(autouse=True)
def isolated_gpu_admission(monkeypatch):
    monkeypatch.setattr("ai_transcribe.local.admission.measure_gpu", lambda: {
        "device_selector": "0", "device_index": None, "device_uuid": None,
        "free_mb": None, "total_mb": None, "reason": "test GPU probe unavailable"})


@pytest.fixture(autouse=True)
def isolated_cloud_pacing(monkeypatch):
    from ai_transcribe.cloud_pacing import RoutePacer
    monkeypatch.setattr("ai_transcribe.cloud.PACER", RoutePacer())
