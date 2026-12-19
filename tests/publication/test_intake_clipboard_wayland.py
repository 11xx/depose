"""Clipboard custody using a private Wayland connection with no desktop."""
import array
import os
import socket
import struct
import subprocess

from depose.intake_clipboard import _owner_binary, file_bodies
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


def _until(wire, obj, opcode):
    """Skip unrelated requests such as offer destruction until the expected one arrives."""
    while True:
        sender, header = struct.unpack("=II", wire.read(8))
        body = wire.read((header >> 16) - 8)
        if (sender, header & 0xFFFF) == (obj, opcode):
            return body


def _text(body):
    size, = struct.unpack_from("=I", body)
    return body[4:4 + size - 1].decode()


def _sync(wire):
    callback, = struct.unpack("=I", _until(wire, 1, 0))
    wire.event(callback, 0, 0)
    wire.event(1, 1, callback)


def _serve(tmp_path, monkeypatch, extra, body, requests):
    """Run the owner against a fake compositor with no prior selection and read each requested type."""
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    binary = _owner_binary()
    marker = "application/x-depose-paste-" + "c" * 32
    server, display = socket.socketpair()
    parent, child = socket.socketpair(type=socket.SOCK_SEQPACKET)
    with server, display, parent, child:
        parent.settimeout(2)
        process = subprocess.Popen(
            [binary, str(child.fileno()), "4096", marker, *extra],
            stdin=subprocess.PIPE, pass_fds=(display.fileno(), child.fileno()),
            env={"WAYLAND_SOCKET": str(display.fileno()), "HOME": str(tmp_path)},
        )
        display.close()
        child.close()
        try:
            with process.stdin:
                process.stdin.write(body)
            wire = WaylandWire(server)
            registry, = wire.payload(1, 1, 1)
            callback, = wire.payload(1, 0, 1)
            for name, interface in enumerate(("wl_seat", "zwlr_data_control_manager_v1"), 1):
                wire.event(registry, 0, name, suffix=string(interface) + struct.pack("=I", 1))
            wire.event(callback, 0, 0)
            wire.event(1, 1, callback)
            wire.request(registry, 0)
            manager = struct.unpack_from("=I", wire.request(registry, 0), -4)[0]
            device, _ = wire.payload(manager, 1, 2)
            callback, = wire.payload(1, 0, 1)
            wire.event(device, 1, 0)
            wire.event(callback, 0, 0)
            wire.event(1, 1, callback)
            _sync(wire)

            source, = struct.unpack("=I", _until(wire, manager, 0))
            offered = []
            while True:
                sender, header = struct.unpack("=II", wire.read(8))
                payload = wire.read((header >> 16) - 8)
                if (sender, header & 0xFFFF) == (source, 0):
                    offered.append(_text(payload))
                elif (sender, header & 0xFFFF) == (device, 0):
                    assert struct.unpack("=I", payload) == (source,)
                    break
            offer = 0xFF000000
            wire.event(device, 0, offer)
            for mime in offered:
                wire.event(offer, 0, suffix=string(mime))
            wire.event(device, 1, offer)
            _sync(wire)
            assert parent.recv(1) == b"+"

            served = {}
            for mime in requests:
                read, write = os.pipe()
                try:
                    message = string(mime)
                    server.sendmsg([struct.pack("=II", source, (len(message) + 8) << 16) + message],
                                   [(socket.SOL_SOCKET, socket.SCM_RIGHTS, array.array("i", [write]))])
                finally:
                    os.close(write)
                with os.fdopen(read, "rb") as stream:
                    served[mime] = stream.read()

            parent.sendall(b"R")
            _sync(wire)
            assert struct.unpack("=I", _until(wire, device, 0)) == (0,)
            _sync(wire)
            assert process.wait(timeout=2) == 0
            # The owner closes its end with the release byte unread, which the kernel reports as a reset.
            try:
                assert parent.recv(1) in (b"R", b"")
            except ConnectionResetError:
                pass
            return marker, offered, served
        finally:
            process.kill()
            process.wait()


def test_file_offer_serves_uri_list_gnome_files_and_path_text(tmp_path, monkeypatch):
    path = tmp_path / "voice notes" / "2026-12-18T22-38-20-0123456789ab.ogg"
    uri, gnome, text = file_bodies(path)
    requests = ("text/uri-list", "x-special/gnome-copied-files", "text/plain",
                "text/plain;charset=utf-8", "x-kde-passwordManagerHint")
    marker, offered, served = _serve(tmp_path, monkeypatch, [f"file:{len(uri)}:{len(gnome)}"],
                                     uri + gnome + text, requests)
    assert offered == [marker, "text/uri-list", "x-special/gnome-copied-files", "text/plain",
                       "text/plain;charset=utf-8"]
    quoted = str(path).replace(" ", "%20").encode()
    assert served == {
        "text/uri-list": b"file://" + quoted + b"\r\n",
        "x-special/gnome-copied-files": b"copy\nfile://" + quoted,
        "text/plain": str(path).encode(), "text/plain;charset=utf-8": str(path).encode(),
        "x-kde-passwordManagerHint": b"",
    }


def test_text_offer_keeps_its_representations_and_secret_hint(tmp_path, monkeypatch):
    requests = ("text/plain", "text/plain;charset=utf-8", "x-kde-passwordManagerHint", "text/uri-list")
    marker, offered, served = _serve(tmp_path, monkeypatch, [], "dictated wörds".encode(), requests)
    assert offered == [marker, "text/plain", "text/plain;charset=utf-8", "x-kde-passwordManagerHint"]
    assert served == {"text/plain": "dictated wörds".encode(), "text/plain;charset=utf-8": "dictated wörds".encode(),
                      "x-kde-passwordManagerHint": b"secret", "text/uri-list": b""}


def test_file_offer_refuses_lengths_that_do_not_split_the_body(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    binary = _owner_binary()
    for spec in ("file:5:5", "file:0:3", "file:3", "file:3:x", "text:1:1"):
        result = subprocess.run([binary, "-1", "4096", "application/x-depose-paste-" + "d" * 32, spec],
                                input=b"abcdefghij", env={"HOME": str(tmp_path), "WAYLAND_DISPLAY": "none"},
                                timeout=5)
        assert result.returncode == 1, spec
