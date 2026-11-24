"""Exercise the native indicator against software Vulkan and a private compositor."""

import json
import os
import select
import shlex
import shutil
import socket
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from depose import intake_pill


HERE = Path(__file__).parent
SOURCE = Path(intake_pill.__file__).with_name("indicator")


def compile_c(output, *inputs, flags=()):
    subprocess.run([
        *shlex.split(os.environ.get("CC", "cc")), "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror",
        *inputs, "-o", output, *flags,
    ], check=True)


@pytest.fixture(scope="module")
def toolchain():
    if not all(shutil.which(tool) for tool in ("cc", "pkg-config", "wayland-scanner")):
        pytest.skip("native indicator compiler and protocol scanner required")
    packages = ("wayland-client", "wayland-server", "wayland-protocols", "json-c", "umber")
    if subprocess.run(["pkg-config", "--exists", *packages]).returncode:
        pytest.skip("native indicator development libraries required")


@pytest.fixture(scope="module")
def binaries(tmp_path_factory, toolchain):
    work = tmp_path_factory.mktemp("indicator")
    helper, compositor, offscreen = (work / name for name in ("pill", "compositor", "offscreen"))
    intake_pill.build(helper)
    generated = []
    for name, path in intake_pill.protocol_bindings(SOURCE).items():
        code = work / f"{name}.c"
        subprocess.run(["wayland-scanner", "private-code", path, code], check=True)
        subprocess.run(["wayland-scanner", "server-header", path, work / f"{name}.h"], check=True)
        generated.append(code)
    compile_c(compositor, "-I", work, HERE / "indicator_compositor.c", *generated,
              flags=shlex.split(intake_pill.pkg_config("--cflags", "--libs", "wayland-server")))
    compile_c(offscreen, "-I", SOURCE, HERE / "indicator_offscreen.c", SOURCE / "draw.c",
              flags=shlex.split(intake_pill.pkg_config("--static", "--cflags", "--libs", "umber")))
    return helper, compositor, offscreen


@pytest.fixture(scope="module")
def vulkan():
    icd = next(Path("/usr/share/vulkan/icd.d").glob("lvp_icd*.json"), None)
    layers = Path("/usr/share/vulkan/explicit_layer.d")
    if not icd or not any(layers.glob("*khronos_validation*.json")):
        pytest.skip("llvmpipe Vulkan ICD and Khronos validation layer required")
    font = next((path for path in (
        Path("/usr/share/fonts/TTF/DejaVuSans.ttf"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
        Path("/usr/share/fonts/noto/NotoSans-Regular.ttf"),
    ) if path.is_file()), None)
    if not font:
        pytest.skip("system DejaVu Sans or Noto Sans required")
    env = {key: os.environ[key] for key in ("PATH", "ASAN_OPTIONS", "UBSAN_OPTIONS", "LD_PRELOAD")
           if key in os.environ}
    env["VK_DRIVER_FILES"] = str(icd)
    return str(font), env


def test_animation_convergence(binaries):
    subprocess.run([binaries[2]], check=True, timeout=10)


def test_offscreen_all_phases_and_scales(binaries, vulkan):
    font, env = vulkan
    subprocess.run([binaries[2], font], env=env, check=True, timeout=20)


class Session:
    def __init__(self, server, helper, socket):
        self.server = server
        self.helper = helper
        self.socket = socket

    def event(self, timeout=5):
        assert select.select([self.server.stdout], [], [], timeout)[0], "compositor event timed out"
        line = self.server.stdout.readline()
        assert line, f"compositor exited with {self.server.poll()}"
        return line.decode().strip()

    def quiet(self, duration=.085):
        assert not select.select([self.server.stdout], [], [], duration)[0]

    def control(self, command):
        self.server.stdin.write(command.encode())

    def send(self, phase, level=None, text=""):
        self.socket.send(json.dumps({"state": phase, "level": level, "text": text}).encode())

    def present(self):
        event = self.event()
        name, *values = event.split()
        assert name == "present", event
        return tuple(map(int, values))

    def settle(self, frame):
        deadline = time.monotonic() + 3
        while frame[3]:
            assert time.monotonic() < deadline
            time.sleep(.012)
            self.control("f")
            frame = self.present()
        return frame

    def renderer_gone(self):
        pid = self.helper.pid
        children = Path(f"/proc/{pid}/task/{pid}/children")
        deadline = time.monotonic() + 5
        while children.read_text().strip():
            assert time.monotonic() < deadline, "renderer still running after hide"
            time.sleep(.005)

    def rss(self):
        status = Path(f"/proc/{self.helper.pid}/status").read_text()
        return int(next(line for line in status.splitlines() if line.startswith("VmRSS:")).split()[1])


@contextmanager
def compositor_session(binaries, vulkan, tmp_path, mode):
    helper, compositor, _ = binaries
    font, env = vulkan
    with TemporaryDirectory(prefix="depose-wayland-") as runtime:
        env.update(XDG_RUNTIME_DIR=runtime, WAYLAND_DISPLAY="test",
                   XDG_CACHE_HOME=str(tmp_path / "cache"), DEPOSE_INDICATOR_FONT=font)
        env.pop("WAYLAND_SOCKET", None)
        sender, receiver = socket.socketpair(socket.AF_UNIX, socket.SOCK_DGRAM)
        with sender, receiver, (tmp_path / "renderer.log").open("w+") as log:
            with subprocess.Popen([compositor, mode], env=env, stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, bufsize=0) as server:
                # Force the layer into the externally launched renderer as well.
                env["VK_INSTANCE_LAYERS"] = "VK_LAYER_KHRONOS_validation"
                env["VK_LAYER_VALIDATE_SYNC"] = "1"
                with subprocess.Popen([helper, str(receiver.fileno()), str(os.getpid())],
                                      pass_fds=(receiver.fileno(),), env=env, stdout=log, stderr=log) as pill:
                    receiver.close()
                    try:
                        session = Session(server, pill, sender)
                        assert session.event() == "ready"
                        yield session
                    finally:
                        if pill.poll() is None:
                            pill.terminate()
                            pill.wait(timeout=5)
                server.stdin.close()
                assert server.wait(timeout=5) == 0
            log.seek(0)
            contents = log.read()
            assert "Validation Error" not in contents
            assert "runtime error:" not in contents and "Sanitizer" not in contents


def test_wayland_pacing_resize_auto_hide_and_idle_rss(binaries, vulkan, tmp_path):
    with compositor_session(binaries, vulkan, tmp_path, "fractional") as client:
        client.socket.send(b"unparseable")
        client.send("unknown")
        client.send("idle")
        client.quiet()
        client.send("starting")
        assert client.event() == "show"
        frame = client.present()
        assert frame[:4] == (440, 104, 1, 1)
        client.quiet()

        client.send("recording", .8)
        client.control("s")
        client.quiet()
        client.control("f")
        frame = client.present()
        assert frame[:4] == (660, 156, 1, 1)
        client.send("processing")
        client.quiet()
        client.control("f")
        assert client.present()[:4] == (660, 156, 1, 1)

        delivered_at = time.monotonic()
        client.send("delivered", text="texto café Ω")
        client.control("f")
        frame = client.settle(client.present())
        assert frame[:4] == (660, 156, 1, 0)
        assert frame[4] > 200 and frame[5] > 200
        client.quiet()

        first_hide_frame = client.present()
        assert first_hide_frame[:4] == (660, 156, 1, 1)
        assert time.monotonic() - delivered_at >= 3.45
        assert client.event() == "hide"
        client.renderer_gone()
        rss = client.rss()
        print(f"post-hide resident VmRSS {rss} KiB")
        assert 0 < rss <= 5120


def test_wayland_integer_scale_closes_and_reopens(binaries, vulkan, tmp_path):
    with compositor_session(binaries, vulkan, tmp_path, "integer") as client:
        client.send("failed", text="Microphone unavailable")
        assert client.event() == "show"
        assert client.present()[:4] == (880, 208, 2, 1)
        client.control("i")
        client.control("f")
        assert client.settle(client.present())[:4] == (440, 104, 1, 0)

        client.send("failed", text="Try again")
        assert client.present()[:4] == (440, 104, 1, 0)
        client.socket.send(b'{"state":"failed","level":null,"text":"\xed\xa0\x80"}')
        assert client.present()[5] == 0
        client.control("c")
        assert client.event() == "hide"

        client.send("starting")
        assert client.event() == "show"
        assert client.present()[:4] == (880, 208, 2, 1)
        client.send("idle")
        assert client.event() == "hide"
        client.renderer_gone()


def test_wayland_churn(binaries, vulkan, tmp_path):
    with compositor_session(binaries, vulkan, tmp_path, "fractional") as client:
        descriptor_dir = Path(f"/proc/{client.helper.pid}/fd")
        runs = 100
        for _ in range(runs):
            client.send("starting")
            assert client.event() == "show"
            assert client.present()[:4] == (440, 104, 1, 1)
            client.send("idle")
            assert client.event() == "hide"
        client.renderer_gone()
        assert len(list(descriptor_dir.iterdir())) == 5
        print(f"{runs} Wayland show/present/hide cycles")


def test_headless_renderer_exits_cleanly(binaries, vulkan, tmp_path):
    font, env = vulkan
    env.update(XDG_RUNTIME_DIR=str(tmp_path), WAYLAND_DISPLAY="missing", DEPOSE_INDICATOR_FONT=font)
    env.pop("WAYLAND_SOCKET", None)
    sender, receiver = socket.socketpair(socket.AF_UNIX, socket.SOCK_DGRAM)
    with sender, receiver:
        with subprocess.Popen([binaries[0], str(receiver.fileno()), str(os.getpid())],
                              pass_fds=(receiver.fileno(),), env=env) as pill:
            sender.send(b'{"state":"starting","level":null,"text":""}')
            assert pill.wait(timeout=5) == 0


def test_unavailable_window_target_exits_without_retrying_packets(binaries, vulkan, tmp_path):
    with compositor_session(binaries, vulkan, tmp_path, "oversized") as client:
        client.send("starting")
        assert client.event() == "show"
        assert client.event() == "hide"
        assert client.helper.wait(timeout=2) == 0
