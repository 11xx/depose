import json
import os
import socket
import sys

import pytest

from depose.intake_desktop import Indicator


def test_warm_starts_one_hidden_helper_and_delivers_status_packets(tmp_path, monkeypatch):
    import depose.intake_desktop as desktop

    launcher = tmp_path / "depose"
    helper = launcher.with_name("depose-intake-pill")
    helper.touch(mode=0o700)
    monkeypatch.setattr(sys, "argv", [str(launcher)])

    launches = []

    class Child:
        def __init__(self, args, *, pass_fds, **kwargs):
            self.args = args
            self.channel = socket.socket(fileno=os.dup(pass_fds[0]))
            self.channel.setblocking(False)
            self.closed = False
            launches.append(self)

        def poll(self):
            return 0 if self.closed else None

        def terminate(self):
            self.closed = True
            self.channel.close()

        def wait(self, *, timeout):
            assert self.closed

    monkeypatch.setattr(desktop.subprocess, "Popen", Child)
    indicator = Indicator()
    try:
        indicator.warm()
        indicator.warm()
        [child] = launches
        assert str(child.args[0]) == str(helper)
        assert child.args[2] == str(os.getpid())
        assert json.loads(child.channel.recv(4096)) == indicator.theme
        with pytest.raises(BlockingIOError):
            child.channel.recv(4096)

        indicator.update("starting")
        indicator.update("recording", level=0.37)
        indicator.update("processing")
        indicator.update("delivered", text="drop this α β γ δ ε ζ η θ")
        assert [json.loads(child.channel.recv(4096)) for _ in range(4)] == [
            {"state": "starting", "level": None, "text": ""},
            {"state": "recording", "level": 0.37, "text": ""},
            {"state": "processing", "level": None, "text": ""},
            {"state": "delivered", "level": None, "text": "α β γ δ ε ζ η θ"},
        ]
        assert launches == [child]
    finally:
        indicator.close()
    assert child.closed


def test_missing_native_helper_leaves_indicator_optional(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", [str(tmp_path / "depose")])
    monkeypatch.setenv("PATH", str(tmp_path))
    indicator = Indicator()
    indicator.warm()
    indicator.update("starting")
    indicator.close()
    assert indicator.process is None
