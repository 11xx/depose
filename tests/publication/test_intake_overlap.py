"""Sealing may overlap preparation. Cloud dispatch always follows durable custody."""
import json
import os
import threading
from types import SimpleNamespace

import pytest

from depose import cli, intake_client
from depose.intake_audio import CaptureError
from depose.intake_controller import Controller
from depose.intake_latency import summarize
from depose.intake_route import Routes
from depose.intake_store import History
from depose.local.runtime import isolated_environment


pytestmark = pytest.mark.production_catalog


@pytest.mark.parametrize("failure", [None, "sync", "checkpoint"])
def test_prepare_overlaps_storage_but_delivery_and_upload_wait(tmp_path, failure):
    started, barrier, release = (threading.Event() for _ in range(3))
    history = History(tmp_path / "takes")
    (tmp_path / "empty.toml").write_text("[dictation]\nkeep_history=true\n")
    routes = Routes(tmp_path / "state", config=tmp_path / "empty.toml")
    sent, pasted, times = [], [], []

    class Capture:
        def __init__(self, path, **callbacks):
            self.path = path

        def start(self):
            self.path.write_bytes(b"encoded")
            self.path.chmod(0o600)

        def finish(self):
            barrier.set()
            assert release.wait(20)
            if failure == "sync":
                raise CaptureError("sync failed", code="capture-storage-failed")
            return self.path

        def wait_encoded(self):
            return self.path, None

    class Engine:
        guards_upload = True

        def transcribe(self, path, mark, *, routing):
            assert path.read_bytes() == b"encoded" and routing.network_eligible
            started.set()
            mark()
            sent.append(history.read(path.parent.name).exposed)
            return "Example"

        def close(self):
            pass

    if failure == "checkpoint":
        def fail(*_):
            raise OSError("failed")
        history.checkpoint = fail
    indicator = SimpleNamespace(update=lambda *_a, **_kw: None, close=lambda: None)
    service = Controller(history, Capture, lambda path: path, Engine(), indicator, lambda: None,
                         lambda text, target: pasted.append(text), lambda: True, routes=routes,
                         timing=lambda _, outcome, data: times.append(data))
    try:
        identifier = service.start()["id"]
        service.stop()
        assert barrier.wait(5) and started.wait(5)
        assert not sent and not pasted and not history.read(identifier).exposed
        release.set()
        service.processing.submit(lambda: None).result(timeout=10)
        take = history.read(identifier)
        if failure:
            assert not sent and not pasted and not take.exposed
            assert take.issue == ("capture-checkpoint-failed" if failure == "checkpoint" else "capture-storage-failed")
        else:
            assert sent == [True] and pasted == ["Example"]
            assert times[0]["release_to_engine_ms"] <= times[0]["release_to_sealed_ms"]
            assert times[0]["release_to_admitted_ms"] >= times[0]["release_to_sealed_ms"]
            assert times[0]["text_to_saved_ms"] >= 0
    finally:
        release.set()
        service.close()


def test_fast_edge_does_not_persist_or_follow_cloud_routes(tmp_path, monkeypatch):
    commands = []
    monkeypatch.setattr(intake_client, "exchange", lambda msg: commands.append(msg))
    assert cli.main(["dictation", "start", "--fast"]) == 0
    assert commands[0]["action"] == "start-fast" and commands[0]["edge_tick"] > 0
    (tmp_path / "empty.toml").write_text("[dictation]\nkeep_history=true\n")
    routes = Routes(tmp_path / "state", config=tmp_path / "empty.toml")
    before = routes.show()
    assert before["network_eligible"]
    fast, _ = routes.fast()
    assert not fast.network_eligible and fast.pinned_route.endswith(":parakeet-v3")
    assert routes.show() == before


def test_local_runtime_forces_telemetry_off(monkeypatch):
    monkeypatch.setenv("ORT_DISABLE_TELEMETRY", "0")
    assert isolated_environment()["ORT_DISABLE_TELEMETRY"] == "1"
    assert os.environ["ORT_DISABLE_TELEMETRY"] == "0"


def test_latency_only_reports_numeric_stage_aggregates():
    lines = [json.dumps({"dictation_take": "private", "text": "private", "release_to_paste_ms": t,
                         "cloud_attempts": [{"elapsed_ms": 10}, {"elapsed_ms": 15}],
                         "saved_to_paste_ms": False}) for t in (30, 50, 70)]
    summary = summarize([*lines, "bad", "{}", "[]", '{"dictation_take":1,"release_to_paste_ms":NaN}'])
    assert summary["pastes"] == 3
    assert "private" not in json.dumps(summary)
    assert summary["stages_ms"]["release_to_paste_ms"] == {"count": 3, "median": 50, "p95": 70, "max": 70}
    assert summary["stages_ms"]["network_ms"]["median"] == 25
    assert "saved_to_paste_ms" not in summary["stages_ms"]
