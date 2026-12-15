"""Native dictionary rendering and input on a private display with synthetic views."""
import json
import os
import shutil
import socket
import struct
import subprocess
import sys
import time
from pathlib import Path

import pytest

from depose import intake_pill


@pytest.fixture(scope="module")
def helper(tmp_path_factory):
    packages = ("umber-shell-host", "gishur", "umber", "json-c", "sdl3", "fontconfig", "wayland-client")
    if not all(shutil.which(tool) for tool in ("cc", "pkg-config")):
        pytest.skip("native compiler and pkg-config required")
    try:
        intake_pill.pkg_config("--exists", *packages)
    except subprocess.CalledProcessError:
        pytest.skip("native dictionary development libraries required")
    binary = tmp_path_factory.mktemp("dictionary") / "depose-dictionary-helper"
    intake_pill.build_dictionary_helper(binary, strict=True)
    return binary


def view(epoch=1, **options):
    return dict(
        op="show", epoch=epoch, focus="term", ack=0, title="Dictation dictionary",
        body=[
            [dict(kind="source", id="source", text="Two words", height=80)],
            [dict(kind="label", id="hint", text="✓ □ ▾ →", style="quiet")],
            [dict(kind="input", id="term", text="", placeholder="Word or phrase", height=40),
             dict(kind="button", id="more", text="+", width=40, disabled=True)],
            [dict(kind="area", id="passage", text="", height=106)],
        ],
        footer=[dict(kind="button", id="cancel", text="Cancel"),
                dict(kind="button", id="save", text="Save", style="primary", width=164)],
        **options,
    )


def test_render_without_display(helper, tmp_path, command_timeout):
    path = tmp_path / "frame.png"

    def render(packet):
        subprocess.run([helper, "--render", path], input=json.dumps(packet).encode(),
                       check=True, timeout=command_timeout, env={
                           "HOME": str(tmp_path), "XDG_CACHE_HOME": str(tmp_path),
                           "LANG": "C.UTF-8", "SDL_VIDEO_DRIVER": "unavailable",
                       })
        data = path.read_bytes()
        assert data.startswith(b"\x89PNG\r\n\x1a\n")
        assert struct.unpack(">II", data[16:24]) == (600, 640)
        return data

    packet = view()
    dark = render(packet)
    packet["body"][0][0]["text"] = "Três palavras 日本語"
    assert dark != render(packet)
    assert dark != render(view(light=True))


def test_reject_oversized_frame(helper, command_timeout):
    parent, child = socket.socketpair()
    with subprocess.Popen([helper, str(child.fileno())], pass_fds=(child.fileno(),),
                          env={**os.environ, "SDL_VIDEO_DRIVER": "dummy"},
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE) as process, parent, child:
        child.close()
        parent.settimeout(5)
        with parent.makefile("rb") as stream:
            assert json.loads(stream.readline()) == {"action": "ready"}
            parent.sendall(b"private" + b"a" * (4 * 1024 * 1024 - 7))
            assert process.wait(timeout=command_timeout) != 0
            assert b"private" not in process.stdout.read() + process.stderr.read()


def test_private_window(helper, command_timeout):
    for name in ("bwrap", "Xvfb", "xauth", "xvfb-run", "xdotool"):
        if not shutil.which(name):
            pytest.skip(f"{name} required for the private native window")
    # A new network namespace alone still shares filesystem X sockets.
    subprocess.run([
        "bwrap", "--die-with-parent", "--unshare-net", "--unshare-pid", "--ro-bind", "/", "/",
        "--dev", "/dev", "--proc", "/proc", "--tmpfs", "/tmp", "--dir", "/tmp/.X11-unix",
        "--ro-bind", helper, "/tmp/helper", "--dir", "/tmp/home",
        "--", "xvfb-run", "-a", "-s", "-extension GLX -nolisten tcp -screen 0 1024x768x24",
        sys.executable, Path(__file__).resolve(), "/tmp/helper",
    ], env={"PATH": os.environ["PATH"], "LANG": "C.UTF-8", "SDL_VIDEO_DRIVER": "x11",
            "HOME": "/tmp/home", "XDG_RUNTIME_DIR": "/tmp/home", "XDG_CACHE_HOME": "/tmp/home",
            "DBUS_SESSION_BUS_ADDRESS": "unix:path=/tmp/absent"},
        check=True, timeout=command_timeout)


def exercise(binary):
    def x(*args, check=True):
        return subprocess.run(["xdotool", *args], capture_output=True, text=True,
                              check=check, timeout=5).stdout.strip()

    def visible():
        return x("search", "--onlyvisible", "--name", "^Dictation dictionary$", check=False)

    def send(packet):
        parent.sendall(json.dumps(packet).encode() + b"\n")

    def read():
        return json.loads(stream.readline())

    parent, child = socket.socketpair()
    parent.settimeout(5)
    with subprocess.Popen([binary, str(child.fileno())], pass_fds=(child.fileno(),),
                          stderr=subprocess.PIPE) as process, parent, parent.makefile("rb") as stream:
        child.close()
        assert read() == {"action": "ready"}
        assert not visible()
        send(view())
        assert read() == {"action": "shown", "epoch": 1}
        window = visible()
        assert window
        x("windowfocus", "--sync", window)
        x("key", "a", "b")
        assert read() == dict(epoch=1, seq=1, id="term", action="input", value="a")
        assert read() == dict(epoch=1, seq=2, id="term", action="input", value="ab")

        packet = view()
        packet.update(op="update", ack=1)
        packet["body"][2][0]["text"] = "a"
        del packet["focus"]
        send(packet)
        send(dict(packet, op="show"))
        assert read() == {"action": "shown", "epoch": 1}
        x("key", "c", "Return")
        assert read() == dict(epoch=1, seq=3, id="term", action="input", value="abc")
        assert read() == dict(epoch=1, seq=4, id="term", action="enter")

        x("key", "ctrl+a", "ctrl+c", "Tab", "ctrl+v", "Return", "ctrl+z")
        assert read() == dict(epoch=1, seq=5, id="passage", action="input", value="abc", paste=True)
        assert read() == dict(epoch=1, seq=6, id="passage", action="input", value="abc\n")
        assert read() == dict(epoch=1, seq=7, id="passage", action="input", value="abc")
        x("key", "shift+Tab", "shift+Tab", "ctrl+a", "Return")
        assert read() == dict(epoch=1, seq=8, id="source", action="select", value="Two words")
        x("mousemove", "--window", window, "500", "607", "click", "1")
        assert read() == dict(epoch=1, seq=9, id="save", action="click")
        x("key", "Escape")
        assert read() == dict(epoch=1, seq=10, id="cancel", action="click")
        send({"op": "hide"})
        deadline = time.monotonic() + 3
        while visible() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert not visible()
        send(view(2))
        assert read() == {"action": "shown", "epoch": 2}
        x("windowfocus", "--sync", visible())
        x("key", "x")
        assert read() == dict(epoch=2, seq=11, id="term", action="input", value="x")
        long_form = view(3)
        long_form["body"] = [
            [dict(kind="input", id=f"field{i}", text="", height=40)] for i in range(20)
        ]
        long_form["focus"] = "field19"
        send(long_form)
        assert read() == {"action": "shown", "epoch": 3}
        x("mousemove", "--window", window, "80", "545", "click", "1", "key", "y")
        assert read() == dict(epoch=3, seq=12, id="field19", action="input", value="y")
        x("key", "Tab", "Tab", "space")
        assert read() == dict(epoch=3, seq=13, id="save", action="click")
        x("key", "Tab", "z")
        assert read() == dict(epoch=3, seq=14, id="field0", action="input", value="z")
        parent.shutdown(socket.SHUT_WR)
        assert process.wait(timeout=5) == 0
        assert b"Two words" not in process.stderr.read()


    parent, child = socket.socketpair()
    parent.settimeout(5)
    with subprocess.Popen([binary, str(child.fileno()), "--recovery"], pass_fds=(child.fileno(),),
                          stderr=subprocess.PIPE) as process, parent, parent.makefile("rb") as stream:
        child.close()
        assert read() == {"action": "ready"}
        send(dict(op="show", title="Dictation history", arrow_navigation=True, epoch=4, focus="row:0",
                  body=[[dict(kind="button", id=f"row:{i}", text="Review")] for i in range(3)],
                  footer=[dict(kind="button", id="cancel", text="Close")]))
        assert read() == {"action": "shown", "epoch": 4}
        window = x("search", "--onlyvisible", "--name", "^Dictation history$")
        x("windowfocus", "--sync", window)
        x("key", "Down", "Return", "Up", "Return", "Escape")
        for seq, key in enumerate(("row:1", "row:0", "cancel"), 1):
            assert read() == dict(action="click", id=key, seq=seq, epoch=4)
        parent.shutdown(socket.SHUT_WR)
        assert process.wait(timeout=5) == 0


if __name__ == "__main__":
    exercise(sys.argv[1])
