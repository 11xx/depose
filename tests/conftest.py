import pytest


@pytest.fixture(autouse=True)
def isolated_settings(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "settings-config"))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "settings-state"))


@pytest.fixture(autouse=True)
def isolated_gpu_admission(monkeypatch):
    monkeypatch.setattr("ai_transcribe.local.admission.measure_gpu", lambda: {
        "device_selector": "0", "device_index": None, "device_uuid": None,
        "free_mb": None, "total_mb": None, "reason": "test GPU probe unavailable"})


@pytest.fixture(autouse=True)
def isolated_cloud_pacing(monkeypatch):
    from ai_transcribe.cloud_pacing import RoutePacer
    monkeypatch.setattr("ai_transcribe.cloud.PACER", RoutePacer())
