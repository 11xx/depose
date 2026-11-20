"""Clipboard custody using a private Wayland connection with no desktop."""
import socket
import struct
import subprocess

from depose.intake_clipboard import _owner_binary
from support.wayland_wire import WaylandWire, string


def test_earlier_paste_cannot_become_the_original_selection(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    binary = _owner_binary()
    server, display = socket.socketpair()
    parent, child = socket.socketpair(type=socket.SOCK_SEQPACKET)
    with server, display, parent, child:
        process = subprocess.Popen(
            [binary, str(child.fileno()), "4096", "application/x-depose-paste-" + "b" * 32],
            stdin=subprocess.DEVNULL, pass_fds=(display.fileno(), child.fileno()),
            env={"WAYLAND_SOCKET": str(display.fileno()), "HOME": str(tmp_path)},
        )
        display.close()
        child.close()
        try:
            wire = WaylandWire(server)
            registry, = wire.payload(1, 1, 1)
            callback, = wire.payload(1, 0, 1)
            for name, interface in enumerate(("wl_seat", "zwlr_data_control_manager_v1"), 1):
                wire.event(registry, 0, name, suffix=string(interface) + struct.pack("=I", 1))
            wire.event(callback, 0, 0)
            wire.event(1, 1, callback)
            seat = struct.unpack_from("=I", wire.request(registry, 0), -4)[0]
            manager = struct.unpack_from("=I", wire.request(registry, 0), -4)[0]
            device, chosen = wire.payload(manager, 1, 2)
            assert chosen == seat
            callback, = wire.payload(1, 0, 1)
            offer = 0xFF000000
            wire.event(device, 0, offer)
            wire.event(offer, 0, suffix=string("text/plain"))
            wire.event(offer, 0, suffix=string("application/x-depose-paste-" + "a" * 32))
            wire.event(device, 1, offer)
            wire.event(callback, 0, 0)
            # Refuse before requesting the original bytes or changing ownership.
            assert process.wait(timeout=2) == 1
            try:
                pending = server.recv(1)
            except ConnectionResetError:
                pending = b""
            assert not pending and parent.recv(1) == b""
        finally:
            process.kill()
            process.wait()
