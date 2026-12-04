"""Native dictation takes retain their routing constraints through switching and retry."""

import os
import subprocess
from types import SimpleNamespace

import pytest

from depose.intake_client import IntakeError
from depose.intake_controller import Controller
from depose.intake_engine import NativeEngine
from depose.intake_route import Routes
from depose.intake_store import History
from depose.intake_worker import RecordingEngine
from support.provider_surface import subprocess_assets


LOCAL = '[setups.local_dictation.routing]\nbackend="local"\nmodel="local:faster-whisper:cuda:large-v3"\n'


class Capture:
    def __init__(self, path, **callbacks):
        self.path = path

    def start(self):
        self.path.write_bytes(b"fixture")
        self.path.chmod(0o600)

    def finish(self):
        return self.path


class Indicator:
    def update(self, *args, **kwargs):
        pass

    def close(self):
        pass


def drain(service):
    service.processing.submit(lambda: None).result(timeout=5)


def test_switch_during_capture_keeps_local_policy(tmp_path, monkeypatch):
    config = tmp_path / "config.toml"
    config.write_text("[dictation]\nkeep_history=true\n" + LOCAL)
    monkeypatch.setenv("DEPOSE_CONFIG", str(config))
    routes = Routes(tmp_path / "state", config=config)
    routes.set("local_dictation")
    history = History(tmp_path / "takes")
    engine = NativeEngine()
    calls = []

    def run(request, policy, **kwargs):
        assert policy.offline and not policy.allow_cloud and not policy.fallback
        assert request["routing.model"] == "local:faster-whisper:cuda:large-v3"
        calls.append(request.setup)
        return SimpleNamespace(text="speech", status="succeeded", partial=False, timings={})

    monkeypatch.setattr(engine._engine, "run", run)
    service = Controller(history, Capture, lambda p: p, engine, Indicator(), lambda: None,
                         lambda *_: None, lambda: False, routes=routes)
    try:
        local = service.start()["id"]
        assert routes.reset()["setup"] == "dictation"
        service.stop()
        drain(service)
        assert history.read(local).text() == "speech"
        assert calls == ["local_dictation"]
        assert history.read(local).routing.route_kind == "local"

        routes.set("local_dictation")
        edited = service.start()["id"]
        config.write_text('[setups.local_dictation.routing]\nbackend="openrouter"\n')
        service.stop()
        drain(service)
        assert history.read(edited).issue == "settings"
        assert history.read(edited).audio.exists()
        assert calls == ["local_dictation"]

        config.write_text("")
        missing = service.start()["id"]
        service.stop()
        drain(service)
        assert history.read(missing).issue == "settings"
        assert history.read(missing).audio.exists()
        assert calls == ["local_dictation"]
    finally:
        service.close()


def test_retry_requires_network_acknowledgement_for_unknown_older_take(tmp_path):
    config = tmp_path / "config.toml"
    config.write_text(LOCAL)
    routes = Routes(tmp_path / "state", config=config)
    history = History(tmp_path / "takes")
    take = history.new(False)
    with pytest.raises(IntakeError, match="--accept-network-upload"):
        routes.retry(take)
    assert routes.retry(take, accept_network=True).network_eligible
    prior = take.update(issue="metadata-unavailable", exposed=True)
    with pytest.raises(IntakeError, match="--accept-network-upload"):
        routes.retry(prior)
    local = routes.retry(take, setup="local_dictation")
    with pytest.raises(IntakeError, match="original local or network route class"):
        routes.retry(take.update(routing=local), setup="dictation", accept_network=True)


def test_override_mode_and_removed_setup_fail_closed(tmp_path):
    config = tmp_path / "config.toml"
    config.write_text(LOCAL)
    routes = Routes(tmp_path / "state", config=config)
    routes.set("local_dictation")
    override = tmp_path / "state" / "dictation-route.json"
    assert override.stat().st_mode & 0o777 == 0o600
    override.chmod(0o644)
    assert routes.show()["drift"]
    with pytest.raises(IntakeError, match="override"):
        routes.current()
    override.chmod(0o600)
    config.write_text("")
    assert routes.show()["setup"] == "local_dictation"
    assert routes.show()["network_eligible"] is None
    assert routes.reset()["setup"] == "dictation"


def test_default_model_preloads_and_stays_resident_until_unload(tmp_path, monkeypatch):
    env, _, _ = subprocess_assets(tmp_path, False)
    for name in ("XDG_DATA_HOME", "XDG_CACHE_HOME", "XDG_CONFIG_HOME", "XDG_STATE_HOME"):
        monkeypatch.setenv(name, env[name])
    config = tmp_path / "config.toml"
    config.write_text("[dictation]\nkeep_history=true\n" + LOCAL.replace(":cuda:", ":cpu:"))
    routes = Routes(tmp_path / "state", config=config)
    routes.set("local_dictation")
    audio = subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=frequency=440",
                            "-t", "1", "-c:a", "libopus", "-f", "ogg", "pipe:1"],
                           capture_output=True, check=True, timeout=10).stdout

    class Recorded(Capture):
        def start(self):
            self.path.write_bytes(audio)
            self.path.chmod(0o600)

    history = History(tmp_path / "takes")
    engine = RecordingEngine({}, config=config)
    service = Controller(history, Recorded, lambda path: path, engine, Indicator(), lambda: None,
                         lambda *_: None, lambda: True, routes=routes)
    try:
        first = service.start()["id"]
        drain(service)
        loaded = service.model_status()
        assert loaded["state"] == "resident" and loaded["lease_until"] is None
        assert loaded["idle_remaining_ms"] is None
        assert service.status()["state"] == "recording"
        pid = loaded["pid"]
        service.stop()
        drain(service)
        assert history.read(first).text() == "Example"
        assert engine.idle and engine.timer is None
        assert service.model_status()["pid"] == pid

        assert service.unload_model()["state"] == "pending_unload"
        drain(service)
        assert service.model_status() == {"state": "unloaded"}
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)

        last = service.start()["id"]
        drain(service)
        assert service.model_status()["pid"] != pid
        with config.open("a") as stream:
            stream.write("[setups.local_dictation.service]\nwarm_seconds = 0\n")
        service.stop()
        drain(service)
        assert history.read(last).text() == "Example"
        assert service.model_status() == {"state": "unloaded"}
    finally:
        service.close()
