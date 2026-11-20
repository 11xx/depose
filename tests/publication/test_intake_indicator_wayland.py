"""Exercise the native client against synthetic Wayland packets and shared pixels."""

import array
import json
import mmap
import os
import shutil
import socket
import struct
import subprocess

import pytest

from depose.intake_pill import build


WIDTH, HEIGHT = 420, 80
GLOBALS = ("wl_compositor", "wl_shm", "zwlr_layer_shell_v1")


def string(text):
    data = text.encode() + b"\0"
    return struct.pack("=I", len(data)) + data + b"\0" * (-len(data) % 4)


class Wire:
    def __init__(self, channel):
        self.channel = channel
        channel.settimeout(2)
        self.fds = []

    def read(self, size):
        result = bytearray()
        while len(result) < size:
            data, control, _, _ = self.channel.recvmsg(size - len(result), socket.CMSG_SPACE(4))
            assert data, "Wayland client disconnected"
            result.extend(data)
            for level, kind, value in control:
                assert (level, kind) == (socket.SOL_SOCKET, socket.SCM_RIGHTS)
                self.fds.extend(array.array("i", value))
        return bytes(result)

    def event(self, obj, opcode, *words, suffix=b""):
        data = struct.pack(f"={len(words)}I", *words) + suffix
        self.channel.sendall(struct.pack("=II", obj, (len(data) + 8) << 16 | opcode) + data)

    def request(self, obj=None, opcode=None):
        sender, header = struct.unpack("=II", self.read(8))
        actual = (sender, header & 0xFFFF)
        assert obj is None or actual == (obj, opcode)
        return self.read((header >> 16) - 8)

    def payload(self, obj, opcode, count):
        return struct.unpack(f"={count}I", self.request(obj, opcode))

    def initialize(self):
        registry, = self.payload(1, 1, 1)
        sync, = self.payload(1, 0, 1)
        for name, interface in enumerate(GLOBALS, 1):
            self.event(registry, 0, name, suffix=string(interface) + struct.pack("=I", 1))
        self.event(sync, 0, 0)
        self.event(1, 1, sync)
        objects = []
        for name, interface in enumerate(GLOBALS, 1):
            body = self.request(registry, 0)
            prefix = struct.pack("=I", name) + string(interface)
            assert body[:-8] == prefix
            version, obj = struct.unpack("=II", body[-8:])
            assert version == 1
            objects.append(obj)
        self.compositor, shm, self.shell = objects
        pool, size = self.payload(shm, 0, 2)
        self.buffers = {}
        for _ in range(3):
            buffer, offset, width, height, stride, pixel_format = self.payload(pool, 0, 6)
            assert (width, height, stride, pixel_format) == (WIDTH, HEIGHT, WIDTH * 4, 0)
            self.buffers[buffer] = offset
        self.request(pool, 1)
        fd, = self.fds
        self.fds.clear()
        try:
            return mmap.mmap(fd, size, access=mmap.ACCESS_READ)
        finally:
            os.close(fd)

    def expect_quiet(self, duration=0.12):
        self.channel.settimeout(duration)
        try:
            with pytest.raises(TimeoutError):
                self.channel.recv(1, socket.MSG_PEEK)
        finally:
            self.channel.settimeout(2)

    def prepare_surface(self, serial):
        self.surface, = self.payload(self.compositor, 0, 1)
        body = self.request(self.shell, 0)
        self.layer, surface, output, layer = struct.unpack("=4I", body[:16])
        assert (surface, output, layer) == (self.surface, 0, 3)
        assert body[16:] == string("depose-dictation")
        assert self.payload(self.layer, 0, 2) == (WIDTH, HEIGHT)
        assert self.payload(self.layer, 1, 1) == (2,)  # bottom
        assert self.payload(self.layer, 3, 4) == (0, 0, 130, 0)
        assert self.payload(self.layer, 4, 1) == (0,)  # no keyboard
        region, = self.payload(self.compositor, 1, 1)
        assert self.payload(self.surface, 5, 1) == (region,)  # empty input region
        assert not self.request(region, 0)
        assert not self.request(self.surface, 6)  # initial bufferless commit
        self.expect_quiet()
        self.event(self.layer, 0, serial, WIDTH, HEIGHT)
        assert self.payload(self.layer, 6, 1) == (serial,)

    def frame(self, pixels):
        buffer, x, y = self.payload(self.surface, 1, 3)
        assert x == y == 0
        assert self.payload(self.surface, 2, 4) == (0, 0, WIDTH, HEIGHT)
        assert not self.request(self.surface, 6)
        start = self.buffers[buffer]
        image = pixels[start:start + WIDTH * HEIGHT * 4]
        self.event(buffer, 0)
        return image

    def hidden(self):
        assert not self.request(self.layer, 7)
        assert not self.request(self.surface, 0)
        self.expect_quiet()


@pytest.fixture(scope="module")
def native_helper(tmp_path_factory):
    packages = ("wayland-client", "wayland-protocols", "pangocairo", "json-c")
    if not all(shutil.which(tool) for tool in ("cc", "pkg-config", "wayland-scanner")):
        pytest.skip("native indicator compiler and protocol scanner required")
    if subprocess.run(["pkg-config", "--exists", *packages]).returncode:
        pytest.skip("native indicator development libraries required")
    helper = tmp_path_factory.mktemp("indicator") / "depose-intake-pill"
    build(helper)
    return helper


def test_native_indicator_maps_only_when_active_and_reuses_warm_client(native_helper, tmp_path):
    wire, display = socket.socketpair()
    sender, reader = socket.socketpair(type=socket.SOCK_DGRAM)
    with wire, display, sender, reader:
        process = subprocess.Popen(
            [native_helper, str(reader.fileno()), str(os.getpid())],
            pass_fds=(display.fileno(), reader.fileno()),
            env={"WAYLAND_SOCKET": str(display.fileno()), "WAYLAND_DISPLAY": "unused",
                 "HOME": str(tmp_path), "XDG_CONFIG_HOME": str(tmp_path / "config"),
                 "XDG_CACHE_HOME": str(tmp_path / "cache")},
        )
        display.close()
        reader.close()

        def send(state, level=None, text=""):
            sender.send(json.dumps({"state": state, "level": level, "text": text}).encode())

        try:
            fixture = Wire(wire)
            with fixture.initialize() as pixels:
                sender.send(b"unparseable")
                send("unknown")
                fixture.expect_quiet()

                send("starting")
                fixture.prepare_surface(41)
                starting = fixture.frame(pixels)
                assert starting[3] == 0
                fixture.expect_quiet()

                send("recording", .2)
                recording = fixture.frame(pixels)
                send("recording", 1)
                assert fixture.frame(pixels) != recording != starting

                send("processing")
                first, second = fixture.frame(pixels), fixture.frame(pixels)
                assert first != second

                send("delivered", text="texto café Ω")
                delivered = fixture.frame(pixels)
                assert any(delivered[:WIDTH * 32 * 4])
                wire.settimeout(5)
                fixture.hidden()

                send("starting")
                fixture.prepare_surface(42)
                assert fixture.frame(pixels) == starting
                send("failed", text="Microphone unavailable")
                assert fixture.frame(pixels) != delivered
                send("idle")
                fixture.hidden()
        finally:
            wire.close()
            for fd in fixture.fds:
                os.close(fd)
            assert process.wait(timeout=3) == 0
