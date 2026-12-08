"""Fast unit tests for dictation IPC, capture helper protocol, startup ordering, and cloud worker lease."""
from __future__ import annotations

import array
import json
import os
import socket
import threading
import time
from types import SimpleNamespace

import pytest

from depose import cli, intake_audio, intake_client, intake_desktop, intake_worker
from depose.intake_controller import Controller
from depose.intake_rules import Shortcut
from depose.intake_store import History


def test_hyprland_ipc_focus_and_dispatch_round_trip(tmp_path, monkeypatch):
    sig = "unit-hypr"
    sock_dir = tmp_path / "hypr" / sig
    sock_dir.mkdir(parents=True)
    sock_path = sock_dir / ".socket.sock"
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    monkeypatch.setenv("HYPRLAND_INSTANCE_SIGNATURE", sig)

    requests: list[bytes] = []
    replies = [
        json.dumps({
            "address": "0xdeadbeef",
            "pid": 4242,
            "initialClass": "zen",
            "class": "zen-browser",
            "xwayland": False,
        }).encode(),
        json.dumps({
            "address": "0xdeadbeef",
            "pid": 4242,
            "initialClass": "zen",
            "class": "zen-browser",
            "xwayland": False,
        }).encode(),
        b"ok",
        json.dumps({
            "address": "0xdeadbeef",
            "pid": 4242,
            "initialClass": "zen",
            "class": "zen-browser",
            "xwayland": False,
        }).encode(),
        b"error: denied",
    ]

    def serve(listener: socket.socket):
        with listener:
            for reply in replies:
                conn, _ = listener.accept()
                with conn:
                    requests.append(conn.recv(4096))
                    conn.sendall(reply)

    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server.bind(str(sock_path))
    server.listen(8)
    thread = threading.Thread(target=serve, args=(server,), daemon=True)
    thread.start()
    try:
        target = intake_desktop.focused_target()
        assert target == intake_desktop.Target("0xdeadbeef", 4242, "zen", "zen-browser", False)
        intake_desktop._dispatch(target, Shortcut("CTRL", "v"))
        with pytest.raises(intake_desktop.PasteError) as refused:
            intake_desktop._dispatch(target, Shortcut("CTRL", "v"))
        assert refused.value.code == "paste-dispatch-refused"
    finally:
        thread.join(timeout=2)

    assert requests[0] == b"j/activewindow"
    assert requests[2] == b'/dispatch hl.dsp.send_shortcut({mods="CTRL",key="v",window="address:0xdeadbeef"})'


def test_hyprland_ipc_falls_back_to_hyprctl_when_socket_missing(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    monkeypatch.setenv("HYPRLAND_INSTANCE_SIGNATURE", "missing")
    # _hyprland_ipc returns None on missing socket without raising.
    assert intake_desktop._hyprland_ipc(b"j/activewindow") is None


def test_source_command_uses_low_latency_parec_flags():
    cmd = intake_audio._source_command("front_mic")
    assert "--device=front_mic" in cmd
    assert "--latency-msec=10" in cmd
    assert "--process-time-msec=5" in cmd


def test_audio_client_protocol_handles_check_start_stop_and_fallback():
    client = intake_audio.AudioClient()
    left, right = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
    fake_proc = SimpleNamespace(poll=lambda: None, terminate=lambda: None, wait=lambda timeout=None: 0, kill=lambda: None)
    client._channel = left
    client._process = fake_proc
    seen: list[bytes] = []

    def peer():
        with right:
            right.settimeout(2)
            # 1) check present
            assert right.recv(256) == b"check\nmic_mono"
            right.sendall(b"1")
            # 2) check absent
            assert right.recv(256) == b"check\nmissing"
            right.sendall(b"0")
            # 3) check error -> None fallback
            assert right.recv(256) == b"check\nbroken"
            right.sendall(b"E")
            # 4) start with SCM_RIGHTS pipe fd, write PCM, then handle stop
            fds = array.array("i")
            msg, ancdata, _, _ = right.recvmsg(256, socket.CMSG_SPACE(fds.itemsize))
            seen.append(msg)
            for level, kind, data in ancdata:
                if level == socket.SOL_SOCKET and kind == socket.SCM_RIGHTS:
                    fds.frombytes(data[: len(data) - (len(data) % fds.itemsize)])
            write_fd = fds[0]
            right.sendall(b"OK")
            os.write(write_fd, b"\x01\x02\x03\x04")
            assert right.recv(256) == b"stop"
            os.write(write_fd, b"\x05\x06")
            os.close(write_fd)
            right.sendall(b"0")

    thread = threading.Thread(target=peer, daemon=True)
    thread.start()
    try:
        assert client.source_available("mic_mono") is True
        assert client.source_available("missing") is False
        assert client.source_available("broken") is None
        stream = client.open_stream("mic_mono")
        assert stream is not None
        assert stream.poll() is None
        assert stream.stdout.read(4) == b"\x01\x02\x03\x04"
        stream.terminate()
        assert stream.stdout.read() == b"\x05\x06"
        assert stream.wait(timeout=1) == 0
        assert stream.poll() == 0
        stream.stdout.close()
    finally:
        client.close()
        thread.join(timeout=2)
    assert seen == [b"start\nmic_mono"]


def test_controller_shows_recording_before_route_resolution(tmp_path):
    events: list[str] = []

    class FakeCapture:
        def __init__(self, path, on_level=None, on_error=None, *, device=None):
            self.path = path

        def start(self):
            events.append("capture.start")
            self.path.write_bytes(b"audio")
            self.path.chmod(0o600)

        def finish(self):
            return self.path

    class FakeIndicator:
        def update(self, state, **kwargs):
            events.append(f"indicator.{state}")

        def close(self):
            pass

    class FakeRoutes:
        def current(self):
            events.append("routes.current")
            return None, True

        def auto_preload(self, routing):
            return False

        def show(self):
            return {}

    class FakeEngine:
        def model_status(self):
            return {"state": "unloaded"}

        def close(self):
            pass

    controller = Controller(
        History(tmp_path / "takes"),
        FakeCapture,
        lambda p: p,
        FakeEngine(),
        FakeIndicator(),
        lambda: None,
        lambda *_: None,
        lambda: True,
        routes=FakeRoutes(),
    )
    try:
        controller.start()
        controller.stop()
    finally:
        controller.close()

    assert events.index("capture.start") < events.index("indicator.recording") < events.index("routes.current")


def test_cloud_relay_worker_uses_extended_idle_lease():
    class FakeProc:
        def poll(self):
            return None

        def wait(self, timeout=None):
            return 0

    class FakeStream:
        def write(self, data):
            pass

        def flush(self):
            pass

        def close(self):
            pass

    def fake_spawn(credentials):
        return SimpleNamespace(process=FakeProc(), stream=FakeStream())

    engine = intake_worker.RecordingEngine({}, spawn=fake_spawn)
    try:
        engine.warm()
        assert engine.model_status() == {"state": "unloaded"}
        before = time.monotonic()
        engine.release()
        assert engine.model_status() == {"state": "unloaded"}
        assert engine.relay_until >= before + engine.RELAY_IDLE_SECONDS - 1
        assert engine.timer is not None
        assert engine.timer.interval >= engine.RELAY_IDLE_SECONDS - 5
        # Explicit local finite deadline overrides relay_until cleanly.
        engine.timer.cancel()
        engine.timer = None
        engine.warm_until = time.monotonic() + 10
        engine.release()
        assert engine.relay_until == 0.0
        assert 2 <= engine.timer.interval <= 12
    finally:
        engine.close()


def test_cli_dictation_paste_uses_fast_edge(monkeypatch):
    seen: list[str] = []
    monkeypatch.setattr(intake_client, "edge", lambda action: (seen.append(action), 0)[1])
    assert cli.main(["dictation", "paste"]) == 0
    assert seen == ["paste"]


def test_dictation_help_advertises_native_edge_helper(capsys):
    assert cli.main(["dictation", "--help"]) == 0
    out = capsys.readouterr().out
    assert "depose-dictation-edge" in out
    assert "--config PATH" in out


def test_capture_meter_coalesces_10ms_fragments_into_40ms_windows(tmp_path):
    emitted: list[float] = []
    capture = intake_audio.Capture(tmp_path / "take.opus", on_level=emitted.append)

    def chunk(amplitude: int, samples: int = 480) -> bytes:
        return (amplitude.to_bytes(2, "little", signed=True)) * samples

    # First fragment emits immediately so recording bars respond without waiting 40 ms.
    capture._measure_level(chunk(8192))
    assert capture._level_changed.is_set()
    assert capture._level == pytest.approx(8192 / 32768)
    capture._level_changed.clear()

    # Next three 10 ms chunks accumulate peaks without shifting the 5-bar history yet.
    for amp in (4096, 24576, 1024):
        capture._measure_level(chunk(amp))
        assert not capture._level_changed.is_set()

    # Fourth 10 ms chunk completes the 40 ms (1920-sample) window with the window max peak.
    capture._measure_level(chunk(2048))
    assert capture._level_changed.is_set()
    assert capture._level == pytest.approx(24576 / 32768)
    assert capture._peak == 24576

