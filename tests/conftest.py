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
    "support.hf_snapshot",
    "support.isolation",
    "support.local_assets",
    "support.provider_list",
    "support.provider_surface",
    "support.regions",
    "support.transformer_worker",
)


def pytest_addoption(parser):
    parser.addoption("--skips-fail", action="store_true",
                     help="Report a skipped test as failed: the run owes every test it names.")


@pytest.hookimpl(wrapper=True)
def pytest_runtest_makereport(item, call):
    report = yield
    if report.skipped and item.config.getoption("--skips-fail") and not hasattr(report, "wasxfail"):
        reason = report.longrepr[2] if isinstance(report.longrepr, tuple) else str(report.longrepr)
        report.outcome = "failed"
        report.longrepr = f"skipped in a run where skips fail: {reason}"
    return report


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
def isolated_key_stores(tmp_path, monkeypatch):
    """No test reaches a real key store or registry: no store tool is found, no session bus answers, no key is carried over."""
    from ai_transcribe import keys
    monkeypatch.setattr(keys, "_tool", lambda name: None)
    monkeypatch.setattr(keys, "data_directory", lambda: tmp_path / "keys-data")
    monkeypatch.setenv("DBUS_SESSION_BUS_ADDRESS", "unix:path=/nonexistent/ai-transcribe-test-bus")
    for backend in keys.BACKENDS.values():
        monkeypatch.delenv(backend.variable, raising=False)
    keys.forget_environment()
    yield
    keys.forget_environment()


@pytest.fixture(autouse=True)
def isolated_gpu_admission(monkeypatch):
    monkeypatch.setattr("ai_transcribe.local.admission.measure_gpu", lambda: {
        "device_selector": "0", "device_index": None, "device_uuid": None,
        "free_mb": None, "total_mb": None, "reason": "test GPU probe unavailable"})


@pytest.fixture(autouse=True)
def isolated_cloud_pacing(monkeypatch):
    from ai_transcribe.cloud_pacing import RoutePacer
    monkeypatch.setattr("ai_transcribe.cloud.PACER", RoutePacer())
