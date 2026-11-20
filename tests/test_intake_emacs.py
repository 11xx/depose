import os
import socket
import stat
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from depose import intake_emacs
from depose.intake_desktop import PasteError


@pytest.fixture
def local_server(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    (tmp_path / "emacs").mkdir(mode=0o700)

    @contextmanager
    def listen(name):
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as server:
            server.bind(str(tmp_path / "emacs" / name))
            server.listen()
            server.settimeout(1)
            yield server

    return listen


def test_emacs_refuses_ambiguous_sockets_before_evaluation(local_server):
    target = SimpleNamespace(address="0x1", pid=os.getpid(), app="emacs", xwayland=False)
    with local_server("one") as first, local_server("two") as second:
        with pytest.raises(PasteError) as refused:
            intake_emacs.insert_text("synthetic", target, focused_target=lambda: target)
        assert refused.value.code == "paste-emacs-unavailable"
        for listener in (first, second):
            peer, _ = listener.accept()
            with peer:
                assert peer.recv(1) == b""


def test_emacs_wrong_pid_receives_no_evaluation(local_server):
    target = SimpleNamespace(address="0x1", pid=os.getpid() + 1, app="emacs", xwayland=False)
    with local_server("one") as listener:
        with pytest.raises(PasteError) as refused:
            intake_emacs.insert_text("synthetic", target, server="one", focused_target=lambda: target)
        assert refused.value.code == "paste-emacs-unavailable"
        peer, _ = listener.accept()
        with peer:
            assert peer.recv(1) == b""


def test_emacs_rechecks_compositor_target_before_sending(local_server, tmp_path):
    target = SimpleNamespace(address="0x1", pid=os.getpid(), app="emacs", xwayland=False)
    changed = SimpleNamespace(**{**vars(target), "address": "0x2"})
    targets = iter([target, changed])

    def focus():
        current = next(targets)
        if current == changed:
            source, = tmp_path.glob("depose-emacs-*")
            assert stat.S_IMODE(source.stat().st_mode) == 0o600
            assert source.read_bytes() == b"synthetic"
        return current

    with local_server("one") as listener:
        with pytest.raises(PasteError) as refused:
            intake_emacs.insert_text("synthetic", target, focused_target=focus)
        assert refused.value.code == "paste-focus-changed"
        peer, _ = listener.accept()
        with peer:
            assert peer.recv(1) == b""
    assert not list(tmp_path.glob("depose-emacs-*"))


def test_emacs_lost_ack_is_unconfirmed_and_staged_input_is_removed(local_server, tmp_path, monkeypatch):
    target = SimpleNamespace(address="0x1", pid=os.getpid(), app="emacs", xwayland=False)
    monkeypatch.setattr(intake_emacs, "_TIMEOUT", 0.05)
    with local_server("one") as listener:
        with pytest.raises(PasteError) as refused:
            intake_emacs.insert_text("synthetic", target, focused_target=lambda: target)
        assert refused.value.code == "paste-unconfirmed"
        peer, _ = listener.accept()
        with peer:
            request = peer.recv(8192)
            assert request.startswith(b"-eval ")
            assert request.count(b"\n") == 1
            assert b"synthetic" not in request
            assert peer.recv(8192) == b""
        listener.settimeout(0.01)
        with pytest.raises(TimeoutError):
            listener.accept()
    assert not list(tmp_path.glob("depose-emacs-*"))
