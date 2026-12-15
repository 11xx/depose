"""Exercise the native indicator against software Vulkan and a private compositor."""

import ctypes
import json
import os
import select
import shlex
import shutil
import signal
import socket
import struct
import subprocess
import sys
import time
from contextlib import contextmanager, suppress
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from depose import intake_pill
from depose.indicator_theme import resolve_theme, theme_packet
from depose.indicator_watch import PortalWatcher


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
    packages = (
        "wayland-client",
        "wayland-cursor",
        "wayland-server",
        "wayland-protocols",
        "json-c",
        "umber",
        "gishur",
    )
    try:
        intake_pill.pkg_config("--exists", *packages)
    except subprocess.CalledProcessError:
        pytest.skip("native indicator development libraries required")
    return os.pathsep.join(filter(None, (
        os.environ.get("PKG_CONFIG_PATH"),
        str(Path.home() / ".local/lib/pkgconfig"),
    )))


def protocol_sources(work, side):
    generated = []
    for name, path in intake_pill.protocol_bindings(SOURCE).items():
        code = work / f"{name}.c"
        subprocess.run(["wayland-scanner", "private-code", path, code], check=True)
        subprocess.run(["wayland-scanner", f"{side}-header", path, work / f"{name}.h"], check=True)
        generated.append(code)
    return generated


@pytest.fixture(scope="module")
def binaries(tmp_path_factory, toolchain):
    work = tmp_path_factory.mktemp("indicator")
    helper, compositor, offscreen = (work / name for name in ("pill", "compositor", "offscreen"))
    intake_pill.build(helper)
    generated = protocol_sources(work, "server")
    compile_c(compositor, "-I", work, HERE / "indicator_compositor.c", *generated,
              flags=shlex.split(intake_pill.pkg_config("--cflags", "--libs", "wayland-server")))
    compile_c(offscreen, "-I", SOURCE, HERE / "indicator_offscreen.c", SOURCE / "draw.c", SOURCE / "theme.c", SOURCE / "picker.c",
              flags=shlex.split(intake_pill.pkg_config("--static", "--cflags", "--libs", "umber", "json-c")))
    return helper, compositor, offscreen


@pytest.fixture(scope="module")
def skipping_helper(tmp_path_factory, toolchain):
    work = tmp_path_factory.mktemp("skip-indicator")
    generated = protocol_sources(work, "client")
    helper = work / "pill"
    compile_c(helper, "-I", work, SOURCE / "main.c", SOURCE / "client.c", SOURCE / "draw.c", SOURCE / "theme.c",
              HERE / "indicator_skip_present.c", *generated, flags=[
                  "-Wl,--wrap=umber_draw",
                  *shlex.split(intake_pill.pkg_config("--cflags", "--libs", "wayland-client", "json-c")),
                  *shlex.split(intake_pill.pkg_config("--static", "--cflags", "--libs", "umber")),
              ])
    return helper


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


@pytest.fixture(scope="module")
def customizer(tmp_path_factory, toolchain):
    binary = tmp_path_factory.mktemp("customizer") / "customizer"
    intake_pill.build_customizer(binary)
    return binary


@pytest.fixture(scope="module")
def mic_picker(tmp_path_factory, toolchain):
    binary = tmp_path_factory.mktemp("mic-picker") / "mic-picker"
    intake_pill.build_mic_picker(binary)
    return binary


def test_gishur_layout_box_parity(tmp_path, toolchain, vulkan, monkeypatch):
    monkeypatch.setenv("PKG_CONFIG_PATH", toolchain)
    font, env = vulkan
    pairs = intake_pill._customizer_presets()
    literals = ",\n".join(
        "    {" + ", ".join(json.dumps(json.dumps(theme)) for theme in pair) + "}"
        for pair in pairs
    )
    (tmp_path / "studio_presets.h").write_text(
        "static const char *const studio_presets[][2] = {\n" + literals + "\n};\n",
        encoding="ascii",
    )
    flags = [
        "-ffp-contract=off",
        *shlex.split(intake_pill.pkg_config("--static", "--cflags", "--libs", "umber", "gishur", "json-c")),
    ]
    cust_bin = tmp_path / "customize-parity"
    compile_c(
        cust_bin, "-I", tmp_path, "-I", SOURCE,
        HERE / "indicator_customize_parity.c", SOURCE / "draw.c", SOURCE / "theme.c", SOURCE / "picker.c",
        flags=flags,
    )
    cust_run = subprocess.run([cust_bin, font], env=env, capture_output=True, text=True, check=True, timeout=20)
    assert "customize_parity ok max_delta=0.0000" in cust_run.stdout

    mic_bin = tmp_path / "mic-picker-parity"
    compile_c(mic_bin, "-I", SOURCE, HERE / "indicator_mic_picker_parity.c", flags=flags)
    mic_run = subprocess.run([mic_bin, font], env=env, capture_output=True, text=True, check=True, timeout=20)
    assert "mic_picker_parity ok max_delta=0.0000" in mic_run.stdout


def test_pointer_precision_conformance(tmp_path, toolchain, monkeypatch):
    monkeypatch.setenv("PKG_CONFIG_PATH", toolchain)
    pairs = intake_pill._customizer_presets()
    literals = ",\n".join(
        "    {" + ", ".join(json.dumps(json.dumps(theme)) for theme in pair) + "}"
        for pair in pairs
    )
    (tmp_path / "studio_presets.h").write_text(
        "static const char *const studio_presets[][2] = {\n" + literals + "\n};\n",
        encoding="ascii",
    )
    flags = [
        "-ffp-contract=off",
        *shlex.split(intake_pill.pkg_config("--static", "--cflags", "--libs", "umber", "gishur", "json-c")),
    ]
    cust_bin = tmp_path / "customize-pointer-precision"
    compile_c(
        cust_bin, "-I", tmp_path, "-I", SOURCE,
        HERE / "indicator_customize_pointer_precision.c", SOURCE / "draw.c", SOURCE / "theme.c", SOURCE / "picker.c",
        flags=flags,
    )
    cust_run = subprocess.run([cust_bin], capture_output=True, text=True, check=True, timeout=20)
    assert "customize_pointer_precision ok" in cust_run.stdout

    mic_bin = tmp_path / "mic-picker-pointer-precision"
    compile_c(mic_bin, "-I", SOURCE, HERE / "indicator_mic_picker_pointer_precision.c", flags=flags)
    mic_run = subprocess.run([mic_bin], capture_output=True, text=True, check=True, timeout=20)
    assert "mic_picker_pointer_precision ok" in mic_run.stdout


@pytest.mark.parametrize("scheme", ["dark", "light"])
@pytest.mark.parametrize("opened", [False, True], ids=["closed", "open"])
@pytest.mark.parametrize(("width", "height", "scale"), [(540, 374, 1.0), (1080, 748, 2.0)])
def test_mic_picker_offscreen_with_sync_validation(
    mic_picker, vulkan, tmp_path, scheme, opened, width, height, scale,
):
    font, env = vulkan
    output = tmp_path / f"mic-picker-{scheme}-{opened}-{width}x{height}.ppm"
    options = json.dumps({
        "configured": "alsa_input.usb-unicode-mic-1",
        "default_source": "alsa_input.pci-0000_00_1f.3.analog-stereo",
        "config_path": "/home/user/.config/depose/café-日本語-über-long-settings-directory/config.toml",
        "sources": [
            {
                "name": "alsa_input.usb-unicode-mic-1",
                "description": "Shure MV7+ Microphone — Café Ω 日本語 Résumé Über-Long-Device-Name-0123456789",
                "is_default": False,
            },
            {
                "name": "alsa_input.pci-0000_00_1f.3.analog-stereo",
                "description": "Built-in Audio Analog Stereo (Internal Array)",
                "is_default": True,
            },
            {"name": "alsa_input.usb-2", "description": "Focusrite Scarlett 2i2 — Condenser", "is_default": False},
            {"name": "alsa_input.usb-3", "description": "Røde NT-USB Mini — Desk Boom Arm", "is_default": False},
            {"name": "alsa_input.usb-4", "description": "Blue Yeti X Professional USB Microphone", "is_default": False},
            {"name": "alsa_input.usb-5", "description": "Sennheiser Profile USB Microphone", "is_default": False},
        ],
    })
    cmd = [
        mic_picker, "--offscreen-ppm", output, "--scheme", scheme,
        "--size", f"{width}x{height}", "--scale", str(scale), "--options", options,
    ]
    if opened:
        cmd.append("--open")
    result = subprocess.run(
        cmd, env=dict(env, DEPOSE_INDICATOR_FONT=font), capture_output=True, text=True, check=True, timeout=20,
    )
    assert "Vulkan errors=0 warnings=0 texts_past_box=0" in result.stderr
    assert "Validation Error" not in result.stderr and "Sanitizer" not in result.stderr
    header = f"P6\n{width} {height}\n255\n".encode()
    contents = output.read_bytes()
    assert contents.startswith(header)
    pixels = contents[len(header):]
    assert len(pixels) == width * height * 3
    assert len(set(pixels)) > 60


def test_user_build_omits_werror_and_pill_omits_gishur(tmp_path, toolchain, monkeypatch):
    monkeypatch.setenv("PKG_CONFIG_PATH", toolchain)
    # Inject -Wpedantic (which triggers warnings on dlsym casts) without -Werror aborting user builds.
    monkeypatch.setenv("CC", "cc -Wpedantic")
    monkeypatch.delenv("DEPOSE_STRICT_C", raising=False)
    pill = tmp_path / "depose-intake-pill"
    cust = tmp_path / "depose-indicator-customize"
    picker = tmp_path / "depose-mic-picker"
    intake_pill.build(pill)
    intake_pill.build_customizer(cust)
    intake_pill.build_mic_picker(picker)

    pill_syms = subprocess.check_output(["nm", pill], text=True)
    cust_syms = subprocess.check_output(["nm", cust], text=True)
    picker_syms = subprocess.check_output(["nm", picker], text=True)
    assert "gishur_" not in pill_syms
    assert "gishur_" in cust_syms and "umber_" in cust_syms
    assert "gishur_" in picker_syms and "umber_" in picker_syms

    # Strict CI mode compiles generated protocol files without -Werror and owned files with strict -Werror.
    monkeypatch.setenv("CC", "cc")
    intake_pill.build(tmp_path / "depose-intake-pill-strict", strict=True)
    intake_pill.build_customizer(tmp_path / "depose-indicator-customize-strict", strict=True)
    intake_pill.build_mic_picker(tmp_path / "depose-mic-picker-strict", strict=True)


def test_ensure_helper_cache_digest_tracks_explicit_files_and_static_libs(tmp_path, toolchain, monkeypatch):
    assert "customize.c" not in intake_pill._MIC_PICKER_FILES
    assert "customize.h" in intake_pill._MIC_PICKER_FILES

    # Stage a fake local pkgconfig directory overriding gishur and umber archives/headers.
    pc_dir = tmp_path / "pkgconfig"
    lib_dir = tmp_path / "lib"
    inc_dir = tmp_path / "include"
    pc_dir.mkdir()
    lib_dir.mkdir()
    inc_dir.mkdir()
    (lib_dir / "libumber.a").write_bytes(b"umber-archive-v1")
    (inc_dir / "umber.h").write_text("/* umber v1 */\n")
    (lib_dir / "libgishur.a").write_bytes(b"gishur-archive-v1")
    (inc_dir / "gishur.h").write_text("/* gishur v1 */\n")
    (pc_dir / "umber.pc").write_text(
        f"libdir={lib_dir}\nincludedir={inc_dir}\nName: umber\nDescription: mock\n"
        "Version: 0.1.0\nLibs: -L${libdir} -lumber\nCflags: -I${includedir}\n",
    )
    (pc_dir / "gishur.pc").write_text(
        f"libdir={lib_dir}\nincludedir={inc_dir}\nName: gishur\nDescription: mock\n"
        "Version: 0.1.0\nLibs: -L${libdir} -lgishur\nCflags: -I${includedir}\n",
    )
    monkeypatch.setenv("PKG_CONFIG_PATH", str(pc_dir))

    base_cust = intake_pill._helper_digest(intake_pill._CUSTOMIZER_FILES, use_gishur=True)
    base_picker = intake_pill._helper_digest(intake_pill._MIC_PICKER_FILES, use_gishur=True)
    base_no_gishur = intake_pill._helper_digest(intake_pill._MIC_PICKER_FILES, use_gishur=False)

    (lib_dir / "libgishur.a").write_bytes(b"gishur-archive-v2")
    assert intake_pill._helper_digest(intake_pill._CUSTOMIZER_FILES, use_gishur=True) != base_cust
    after_gishur_lib = intake_pill._helper_digest(intake_pill._MIC_PICKER_FILES, use_gishur=True)
    assert after_gishur_lib != base_picker
    assert intake_pill._helper_digest(intake_pill._MIC_PICKER_FILES, use_gishur=False) == base_no_gishur

    (inc_dir / "gishur.h").write_text("/* gishur v2 */\n")
    after_gishur_hdr = intake_pill._helper_digest(intake_pill._MIC_PICKER_FILES, use_gishur=True)
    assert after_gishur_hdr != after_gishur_lib

    (lib_dir / "libumber.a").write_bytes(b"umber-archive-v2")
    after_umber_lib = intake_pill._helper_digest(intake_pill._MIC_PICKER_FILES, use_gishur=True)
    assert after_umber_lib != after_gishur_hdr

    (inc_dir / "umber.h").write_text("/* umber v2 */\n")
    assert intake_pill._helper_digest(intake_pill._MIC_PICKER_FILES, use_gishur=True) != after_umber_lib


@pytest.mark.parametrize(("scheme", "phase"), [("dark", "recording"), ("light", "delivered")])
def test_customizer_offscreen_with_sync_validation(customizer, vulkan, tmp_path, scheme, phase):
    font, env = vulkan
    output = tmp_path / f"customizer-{scheme}.ppm"
    result = subprocess.run([customizer, "--offscreen-ppm", output, "--scheme", scheme, "--phase", phase],
                            env=dict(env, DEPOSE_INDICATOR_FONT=font), capture_output=True, text=True,
                            check=True, timeout=20)
    assert "Vulkan errors=0 warnings=0 texts_past_box=0" in result.stderr
    assert "Validation Error" not in result.stderr and "Sanitizer" not in result.stderr
    header = b"P6\n760 600\n255\n"
    contents = output.read_bytes()
    assert contents.startswith(header)
    pixels = contents[len(header):]
    assert len(pixels) == 760 * 600 * 3
    assert len(set(pixels)) > 100


@pytest.mark.parametrize("scheme", ["dark", "light"])
@pytest.mark.parametrize(("width", "height"), [(760, 600), (640, 505)])
def test_customizer_offscreen_live_caption_two_and_three_lines(customizer, vulkan, tmp_path, scheme, width, height):
    font, env = vulkan
    renders = {}
    for lines in (2, 3):
        output = tmp_path / f"customizer-live-{scheme}-{lines}.ppm"
        options = json.dumps({
            "config": {
                "live_transcript": True,
                "live_transcript_lines": lines,
                scheme: {"caption_surface": "#00ff00", "caption_alpha": 1.0},
            }
        })
        result = subprocess.run(
            [customizer, "--offscreen-ppm", output, "--scheme", scheme, "--phase", "recording",
             "--size", f"{width}x{height}", "--options", options],
            env=dict(env, DEPOSE_INDICATOR_FONT=font), capture_output=True, text=True, check=True, timeout=20,
        )
        assert "Vulkan errors=0 warnings=0 texts_past_box=0" in result.stderr
        assert "Validation Error" not in result.stderr and "Sanitizer" not in result.stderr
        header = f"P6\n{width} {height}\n255\n".encode()
        contents = output.read_bytes()
        assert contents.startswith(header)
        pixels = contents[len(header):]
        ui_scale = min(width / 760, height / 600)
        stage_top = round(82 * ui_scale)
        backdrop_left = round(600 * ui_scale)
        min_y, max_y, min_x, max_x = height, -1, width, -1
        for y in range(stage_top, round(235 * ui_scale)):
            row = y * width * 3
            for x in range(0, width):
                off = row + x * 3
                r, g, b = pixels[off:off + 3]
                if g > 180 and r < 80 and b < 80:
                    min_y = min(min_y, y)
                    max_y = max(max_y, y)
                    min_x = min(min_x, x)
                    max_x = max(max_x, x)
        assert max_y > min_y > stage_top
        assert max_x < backdrop_left - 4
        assert abs(max_x - min_x + 1 - 416) <= 2
        renders[lines] = (min_y, max_y)
    # 3-line caption expands UP above 2-line caption while keeping identical bottom edge.
    assert renders[3][0] < renders[2][0] - 10
    assert abs(renders[3][1] - renders[2][1]) <= 1


@pytest.mark.parametrize(("width", "height", "scale", "expected_w", "expected_h"), [
    (760, 600, 1.0, 132, 44),
    (1520, 1200, 1.0, 132, 44),
    (640, 505, 1.0, 132, 44),
    (1520, 1200, 2.0, 264, 88),
])
def test_customizer_pill_preview_tracks_display_scale_not_window_resize(
    customizer, vulkan, tmp_path, width, height, scale, expected_w, expected_h,
):
    font, env = vulkan
    output = tmp_path / f"customizer-{width}x{height}-{scale}.ppm"
    options = json.dumps({"config": {"dark": {"surface": "#00ff00", "surface_alpha": 1.0, "sheen_alpha": 0.0}}})
    result = subprocess.run(
        [
            customizer, "--offscreen-ppm", output, "--scheme", "dark", "--phase", "delivered",
            "--size", f"{width}x{height}", "--scale", str(scale), "--options", options,
        ],
        env=dict(env, DEPOSE_INDICATOR_FONT=font), capture_output=True, text=True, check=True, timeout=20,
    )
    assert "Vulkan errors=0 warnings=0 texts_past_box=0" in result.stderr
    header = f"P6\n{width} {height}\n255\n".encode()
    contents = output.read_bytes()
    assert contents.startswith(header)
    pixels = contents[len(header):]
    ui_scale = min(width / 760, height / 600)
    offset_x = (width - 760 * ui_scale) / 2
    offset_y = (height - 600 * ui_scale) / 2
    x0 = max(0, int(24 * ui_scale + offset_x))
    x1 = min(width, int((24 + 712) * ui_scale + offset_x) + 1)
    y0 = max(0, int(82 * ui_scale + offset_y))
    y1 = min(height, int((82 + 153) * ui_scale + offset_y) + 1)
    min_x, max_x, min_y, max_y = width, -1, height, -1
    for y in range(y0, y1):
        row = y * width * 3
        for x in range(x0, x1):
            offset = row + x * 3
            r, g, b = pixels[offset], pixels[offset + 1], pixels[offset + 2]
            if g > 180 and r < 80 and b < 80:
                min_x, max_x = min(min_x, x), max(max_x, x)
                min_y, max_y = min(min_y, y), max(max_y, y)
    assert max_x >= min_x and max_y >= min_y
    assert abs((max_x - min_x + 1) - expected_w) <= 2
    assert abs((max_y - min_y + 1) - expected_h) <= 2


@pytest.fixture(scope="module")
def portal_binary(tmp_path_factory):
    if not shutil.which("dbus-daemon") or subprocess.run(["pkg-config", "--exists", "libsystemd"]).returncode:
        pytest.skip("Private D-Bus and systemd development files required")
    binary = tmp_path_factory.mktemp("portal") / "portal"
    compile_c(binary, HERE / "indicator_portal.c",
              flags=shlex.split(intake_pill.pkg_config("--cflags", "--libs", "libsystemd")))
    return binary


@pytest.mark.parametrize(("mode", "initial"), [("modern", "light"), ("legacy", "dark")])
def test_portal_read_fallback_signal_mapping_and_filtering(portal_binary, monkeypatch, mode, initial):
    with subprocess.Popen(["dbus-daemon", "--session", "--nofork", "--print-address=1"],
                          stdout=subprocess.PIPE, text=True) as bus:
        try:
            assert select.select([bus.stdout], [], [], 3)[0]
            monkeypatch.setenv("DBUS_SESSION_BUS_ADDRESS", bus.stdout.readline().strip())
            with subprocess.Popen([portal_binary, mode], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  text=True, bufsize=1) as server:
                try:
                    assert select.select([server.stdout], [], [], 3)[0]
                    assert server.stdout.readline().strip() == "ready"
                    portal = PortalWatcher()
                    try:
                        assert portal.scheme == initial and portal.fileno() >= 0
                        portal.process()
                        for command, expected in (("x", initial), ("9", initial), ("1", "dark"), ("2", "light"),
                                                  ("0", None)):
                            previous = portal.scheme
                            server.stdin.write(command)
                            server.stdin.flush()
                            assert select.select([server.stdout], [], [], 3)[0]
                            assert server.stdout.readline().strip() == "sent"
                            if command != "x":
                                assert select.select([portal], [], [], 3)[0]
                            assert portal.process() == (previous != expected)
                            assert portal.scheme == expected
                    finally:
                        portal.close()
                finally:
                    server.stdin.close()
                    assert server.wait(timeout=5) == 0
        finally:
            bus.terminate()
            bus.wait(timeout=5)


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

    def children(self):
        pid = self.helper.pid
        children = Path(f"/proc/{pid}/task/{pid}/children")
        return list(map(int, children.read_text().split()))

    @contextmanager
    def pause_renderer(self):
        pid, = self.children()
        os.kill(pid, signal.SIGSTOP)
        try:
            deadline = time.monotonic() + 1
            status = Path(f"/proc/{pid}/status")
            while not any(line.startswith("State:\tT") for line in status.read_text().splitlines()):
                assert time.monotonic() < deadline, "renderer did not stop"
                time.sleep(.001)
            yield
        finally:
            os.kill(pid, signal.SIGCONT)

    def renderer_gone(self):
        deadline = time.monotonic() + 5
        while self.children():
            assert time.monotonic() < deadline, "renderer still running after hide"
            time.sleep(.005)

    def rss(self):
        status = Path(f"/proc/{self.helper.pid}/status").read_text()
        return int(next(line for line in status.splitlines() if line.startswith("VmRSS:")).split()[1])


def renderer_environment(vulkan, tmp_path, runtime):
    font, env = vulkan
    return dict(env, XDG_RUNTIME_DIR=runtime, WAYLAND_DISPLAY="test",
                XDG_CACHE_HOME=str(tmp_path / "cache"), DEPOSE_INDICATOR_FONT=font,
                VK_INSTANCE_LAYERS="VK_LAYER_KHRONOS_validation", VK_LAYER_VALIDATE_SYNC="1")


@contextmanager
def helper_process(helper, env, tmp_path):
    sender, receiver = socket.socketpair(socket.AF_UNIX, socket.SOCK_DGRAM)
    with sender, receiver, (tmp_path / "renderer.log").open("w+") as log:
        if "TEST_FONT_REPORT" in env:
            env.update(TEST_CONTROL_FD=str(receiver.fileno()),
                       TEST_CONTROL_SOCKET=os.readlink(f"/proc/self/fd/{receiver.fileno()}"))
        with subprocess.Popen([helper, str(receiver.fileno()), str(os.getpid())],
                              pass_fds=(receiver.fileno(),), env=env, stdout=log, stderr=log) as pill:
            receiver.close()
            try:
                yield pill, sender
            finally:
                if pill.poll() is None:
                    pill.terminate()
                    pill.wait(timeout=5)
        log.seek(0)
        contents = log.read()
        assert "Validation Error" not in contents and "Validation Warning" not in contents, contents
        assert "runtime error:" not in contents and "Sanitizer" not in contents, contents


@contextmanager
def compositor_session(binaries, vulkan, tmp_path, mode, env_updates=None):
    helper, compositor, _ = binaries
    with TemporaryDirectory(prefix="depose-wayland-") as runtime:
        env = renderer_environment(vulkan, tmp_path, runtime)
        env.update(env_updates or {})
        with subprocess.Popen([compositor, mode], env=env, stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE, bufsize=0) as server:
            try:
                with helper_process(helper, env, tmp_path) as (pill, sender):
                    session = Session(server, pill, sender)
                    assert session.event() == "ready"
                    yield session
            finally:
                server.stdin.close()
                assert server.wait(timeout=5) == 0


@pytest.mark.parametrize(("mode", "expected"), [
    ("studio-fractional", "studio 950 750 1 1"),
    ("studio-integer", "studio 1520 1200 2 1"),
])
def test_customizer_wayland_scale_pointer_preview_and_keyboard(customizer, binaries, vulkan, tmp_path, mode,
                                                              expected):
    with TemporaryDirectory(prefix="depose-wayland-") as runtime:
        env = renderer_environment(vulkan, tmp_path, runtime)
        with subprocess.Popen([binaries[1], mode], env=env, stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE, bufsize=0) as server:
            try:
                with subprocess.Popen([customizer], env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                      bufsize=0) as window:
                    try:
                        session = Session(server, window, None)
                        assert session.event() == "ready"
                        assert session.event() == "show"
                        assert session.event() == expected
                        session.quiet()
                        if mode == "studio-integer":
                            session.control("X")
                            stdout, stderr = window.communicate(timeout=5)
                            assert not stdout
                        else:
                            session.control("s")
                            session.control("f")
                            assert session.event() == "studio 1140 900 1 1"
                            for command in "LPDJMT":
                                session.control(command)
                                session.control("f")
                                assert session.event() == "studio 1140 900 1 1"
                            assert select.select([window.stdout], [], [], 3)[0]
                            preview = json.loads(window.stdout.readline())
                            assert preview["action"] == "preview" and preview["phase"] == "recording"
                            assert len(preview["text"].split()) > 16
                            theme = preview["theme"]
                            assert theme["live_transcript"] is True
                            assert theme["live_transcript_lines"] == 3
                            assert theme["scheme"] == "light"
                            assert theme["surface"] != resolve_theme({"preset": "frost"}, "light")["surface"]
                            session.control("S")
                            stdout, stderr = window.communicate(timeout=5)
                            save = json.loads(stdout)
                            assert save == {"action": "save", "config": {
                                "preset": "frost", "live_transcript": True, "live_transcript_lines": 3,
                                "light": {"surface": theme["surface"]}}}
                        assert window.returncode == 0
                        assert not any(marker in stderr for marker in (
                            b"Validation Error", b"Validation Warning", b"runtime error:", b"Sanitizer")), stderr
                    finally:
                        if window.poll() is None:
                            window.kill()
                            window.wait(timeout=5)
            finally:
                server.stdin.close()
                assert server.wait(timeout=5) == 0


def test_customizer_cursor_shapes_scroll_and_fallback(customizer, binaries, vulkan, tmp_path):
    # Fractional mode advertises wp_cursor_shape_manager_v1; verify every semantic shape + scroll wheel.
    with TemporaryDirectory(prefix="depose-wayland-") as runtime:
        env = renderer_environment(vulkan, tmp_path, runtime)
        with subprocess.Popen([binaries[1], "studio-fractional"], env=env, stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE, bufsize=0) as server:
            try:
                with subprocess.Popen([customizer], env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                      bufsize=0) as window:
                    try:
                        session = Session(server, window, None)
                        assert session.event() == "ready"
                        assert session.event() == "show"
                        assert session.event() == "studio 950 750 1 1"
                        session.quiet()

                        def query_cursor():
                            session.control("q")
                            line = session.event()
                            assert line.startswith("cursor "), line
                            _, shape, count = line.split()
                            return int(shape), int(count)

                        # Enter empty space -> default (1)
                        session.control("0")
                        time.sleep(.05)
                        assert query_cursor() == (1, 0)

                        # Move onto Light Palette button -> pointer (4)
                        session.control("1")
                        session.control("f")
                        assert session.event() == "studio 950 750 1 1"
                        assert query_cursor() == (4, 0)

                        # Move onto SV picker -> crosshair (8)
                        session.control("2")
                        session.control("f")
                        assert session.event() == "studio 950 750 1 1"
                        assert query_cursor() == (8, 0)

                        # Move onto Shadow blur slider -> grab (16)
                        session.control("3")
                        session.control("f")
                        assert session.event() == "studio 950 750 1 1"
                        assert query_cursor() == (16, 0)

                        # Press on slider -> grabbing (17)
                        session.control("4")
                        session.control("f")
                        assert session.event() == "studio 950 750 1 1"
                        assert query_cursor() == (17, 0)

                        # Release slider -> grab (16), then scroll wheel to nudge shadow_blur
                        session.control("5")
                        session.control("f")
                        assert session.event() == "studio 950 750 1 1"
                        assert query_cursor() == (16, 0)

                        session.control("6")
                        session.control("f")
                        assert session.event() == "studio 950 750 1 1"

                        # Leave and press Tab..Enter via Save flow or ESC -> save via Preview check
                        session.control("7")
                        session.control("f")
                        assert session.event() == "studio 950 750 1 1"
                        session.control("T")
                        session.control("f")
                        assert session.event() == "studio 950 750 1 1"
                        assert select.select([window.stdout], [], [], 3)[0]
                        preview = json.loads(window.stdout.readline())
                        assert preview["action"] == "preview"
                        # Clicking at x=200 on slider [139, 401] sets blur ~= 4.2, wheel up adds +0.5 -> ~4.7
                        assert preview["theme"]["shadow_blur"] >= 4.5

                        session.control("X")
                        _, stderr = window.communicate(timeout=5)
                        assert window.returncode == 0
                        assert not any(marker in stderr for marker in (
                            b"Validation Error", b"Validation Warning", b"runtime error:", b"Sanitizer")), stderr
                    finally:
                        if window.poll() is None:
                            window.kill()
                            window.wait(timeout=5)
            finally:
                server.stdin.close()
                assert server.wait(timeout=5) == 0

    # Integer mode omits wp_cursor_shape_manager_v1; verify wl_pointer.set_cursor fallback works cleanly.
    with TemporaryDirectory(prefix="depose-wayland-") as runtime:
        env = renderer_environment(vulkan, tmp_path, runtime)
        with subprocess.Popen([binaries[1], "studio-integer"], env=env, stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE, bufsize=0) as server:
            try:
                with subprocess.Popen([customizer], env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                      bufsize=0) as window:
                    try:
                        session = Session(server, window, None)
                        assert session.event() == "ready"
                        assert session.event() == "show"
                        assert session.event() == "studio 1520 1200 2 1"
                        session.quiet()
                        session.control("0")
                        session.control("1")
                        session.control("f")
                        assert session.event() == "studio 1520 1200 2 1"
                        session.control("q")
                        line = session.event()
                        assert line.startswith("cursor "), line
                        _, shape, count = line.split()
                        assert int(shape) == 0 and int(count) >= 1
                        session.control("X")
                        _, stderr = window.communicate(timeout=5)
                        assert window.returncode == 0
                        assert not any(marker in stderr for marker in (
                            b"Validation Error", b"Validation Warning", b"runtime error:", b"Sanitizer")), stderr
                    finally:
                        if window.poll() is None:
                            window.kill()
                            window.wait(timeout=5)
            finally:
                server.stdin.close()
                assert server.wait(timeout=5) == 0


def test_wayland_pacing_resize_auto_hide_and_warm_reuse(binaries, vulkan, tmp_path):
    with compositor_session(binaries, vulkan, tmp_path, "fractional") as client:
        client.socket.send(b"unparseable")
        client.send("unknown")
        client.send("idle")
        client.quiet()
        client.send("starting")
        assert client.event() == "show"
        frame = client.present()
        assert frame[:4] == (456, 188, 1, 1)
        renderer = client.children()
        assert len(renderer) == 1
        client.quiet()

        client.send("recording", .8)
        client.control("s")
        client.quiet()
        client.control("f")
        frame = client.present()
        assert frame[:4] == (684, 282, 1, 1)
        client.send("processing")
        client.quiet()
        client.control("f")
        assert client.present()[:4] == (684, 282, 1, 1)

        delivered_at = time.monotonic()
        client.send("delivered", text="texto café Ω")
        client.control("f")
        frame = client.settle(client.present())
        assert frame[:4] == (684, 282, 1, 0)
        assert frame[4] > 200 and frame[5] > 200
        client.quiet()

        first_hide_frame = client.present()
        assert first_hide_frame[:4] == (684, 282, 1, 1)
        assert time.monotonic() - delivered_at >= 3.45
        assert client.event() == "hide"
        # Default warm mode keeps the same renderer resident for instant re-show.
        assert client.children() == renderer
        started = time.monotonic()
        client.send("starting")
        assert client.event() == "show"
        assert client.present()[:4] == (456, 188, 1, 1)
        warm_ms = (time.monotonic() - started) * 1000
        print(f"warm re-show time to first present: {warm_ms:.1f} ms")
        assert client.children() == renderer
        client.send("idle")
        assert client.event() == "hide"


def test_wayland_release_on_hide_reclaims_idle_rss(binaries, vulkan, tmp_path):
    env = {"DEPOSE_INDICATOR_RELEASE_ON_HIDE": "1"}
    with compositor_session(binaries, vulkan, tmp_path, "fractional", env) as client:
        client.send("starting")
        assert client.event() == "show"
        assert client.present()[:4] == (456, 188, 1, 1)
        client.send("idle")
        assert client.event() == "hide"
        client.renderer_gone()
        rss = client.rss()
        print(f"release-on-hide idle VmRSS {rss} KiB")
        assert rss > 0
        # Instrumentation adds its runtime's memory to the resident process.
        if not any(flag.startswith("-fsanitize=") for flag in shlex.split(os.environ.get("CC", ""))):
            assert rss <= 5120


def test_wayland_theme_while_idle_visible_and_after_renderer_exit(binaries, vulkan, tmp_path):
    def theme(client, scheme, margin):
        packet = theme_packet(resolve_theme({"appearance": scheme, "bottom_margin": margin,
                                             "shadow_blur": 18, "shadow_opacity": .85,
                                             "reduced_motion": True}, None))
        client.socket.send(json.dumps(packet).encode())

    with compositor_session(binaries, vulkan, tmp_path, "theme") as client:
        theme(client, "dark", 44)
        client.quiet(.15)
        client.send("recording")
        assert client.event() == "show"
        dark = client.present()
        assert dark[3] == 0 and dark[-2] == 44 and dark[-1] < 65
        renderer = client.children()
        assert len(renderer) == 1

        theme(client, "light", 196)
        light = client.present()
        assert light[3] == 0 and light[-2] == 196 and light[-1] > 190
        assert client.children() == renderer
        client.send("idle")
        assert client.event() == "hide"
        assert client.children() == renderer

        client.send("recording")
        assert client.event() == "show"
        assert client.present()[-2:] == light[-2:]
        assert client.children() == renderer
        client.send("idle")
        assert client.event() == "hide"

    with compositor_session(binaries, vulkan, tmp_path, "theme",
                            {"DEPOSE_INDICATOR_RELEASE_ON_HIDE": "1"}) as client:
        theme(client, "dark", 44)
        client.quiet(.15)
        assert client.children() == []
        rss = client.rss()
        print(f"theme-only release-on-hide idle VmRSS {rss} KiB")
        if not any(flag.startswith("-fsanitize=") for flag in shlex.split(os.environ.get("CC", ""))):
            assert 0 < rss <= 5120
        client.send("recording")
        assert client.event() == "show"
        dark = client.present()
        assert dark[3] == 0 and dark[-2] == 44 and dark[-1] < 65
        theme(client, "light", 196)
        light = client.present()
        assert light[3] == 0 and light[-2] == 196 and light[-1] > 190
        client.send("idle")
        assert client.event() == "hide"
        client.renderer_gone()
        client.send("recording")
        assert client.event() == "show"
        assert client.present()[-2:] == light[-2:]
        client.send("idle")
        assert client.event() == "hide"
        client.renderer_gone()


def test_wayland_integer_scale_closes_and_reopens(binaries, vulkan, tmp_path):
    with compositor_session(binaries, vulkan, tmp_path, "integer") as client:
        client.send("failed", text="Microphone unavailable")
        assert client.event() == "show"
        assert client.present()[:4] == (912, 376, 2, 1)
        renderer = client.children()
        assert len(renderer) == 1
        client.control("i")
        client.control("f")
        assert client.settle(client.present())[:4] == (456, 188, 1, 0)

        client.send("failed", text="Try again")
        assert client.settle(client.present())[:4] == (456, 188, 1, 0)
        client.socket.send(b'{"state":"failed","level":null,"text":"\xed\xa0\x80"}')
        assert client.settle(client.present())[5] == 0
        client.control("c")
        assert client.event() == "closed"
        assert client.event() == "hide"

        client.send("starting")
        assert client.event() == "show"
        assert client.present()[:4] == (912, 376, 2, 1)
        assert client.children() == renderer
        client.send("idle")
        assert client.event() == "hide"
        assert client.children() == renderer


def test_wayland_output_enter_leave_and_hot_unplug_on_v4(binaries, vulkan, tmp_path):
    with compositor_session(binaries, vulkan, tmp_path, "outputs") as client:
        client.send("starting")
        assert client.event() == "show"
        assert client.present()[:4] == (912, 376, 2, 1)
        renderer = client.children()
        for command, scale in (("e", 3), ("l", 2), ("e", 3), ("u", 2), ("o", 1)):
            client.control(command)
            client.control("f")
            assert client.present()[:4] == (456 * scale, 188 * scale, scale, 1)
        client.send("idle")
        assert client.event() == "hide"
        assert client.children() == renderer


def test_wayland_closed_leaves_simultaneous_delivery_for_next_renderer(binaries, vulkan, tmp_path):
    with compositor_session(binaries, vulkan, tmp_path, "fractional") as client:
        client.send("starting")
        assert client.event() == "show"
        assert client.present()[:4] == (456, 188, 1, 1)
        with client.pause_renderer():
            client.control("c")
            assert client.event() == "closed"
            client.send("delivered", text="Saved transcript")
        assert client.event() == "hide"
        assert client.event() == "show"
        assert client.settle(client.present())[5] > 200


def test_wayland_idle_cancels_stalled_registry_sync(binaries, vulkan, tmp_path):
    with TemporaryDirectory(prefix="depose-wayland-") as runtime, socket.socket(socket.AF_UNIX) as server:
        server.bind(str(Path(runtime) / "test"))
        server.listen()
        server.settimeout(3)
        env = renderer_environment(vulkan, tmp_path, runtime)
        with helper_process(binaries[0], env, tmp_path) as (pill, sender):
            client = Session(None, pill, sender)
            client.send("starting")
            connection, _ = server.accept()
            with connection, connection.makefile("rb") as wire:
                connection.settimeout(2)
                # Read get_registry and sync while withholding every reply.
                for opcode in (1, 0):
                    object_id, header, _ = struct.unpack("=III", wire.read(12))
                    assert (object_id, header) == (1, 12 << 16 | opcode)
                client.send("idle")
                assert connection.recv(1) == b""
            client.renderer_gone()
            assert pill.poll() is None


def test_wayland_skipped_present_retries_without_callback(binaries, skipping_helper, vulkan, tmp_path):
    with compositor_session((skipping_helper, *binaries[1:]), vulkan, tmp_path, "skip") as client:
        client.send("starting")
        assert client.event() == "show"
        assert client.event(timeout=2) == "retried"
        assert client.present()[:4] == (456, 188, 1, 0)
        assert client.present()[:4] == (456, 188, 1, 1)
        renderer = client.children()
        assert len(renderer) == 1
        client.control("f")
        assert client.present()[:4] == (456, 188, 1, 1)
        client.send("idle")
        assert client.event() == "hide"
        assert client.children() == renderer


def fake_fontconfig(tmp_path, rows):
    matches = tmp_path / "font-matches"
    matches.write_text(rows)
    report = tmp_path / "font-report"
    command = tmp_path / "fc-match"
    command.write_text(
        '#!/bin/sh\n'
        'if [ "$(readlink "/proc/$$/fd/$TEST_CONTROL_FD")" = "$TEST_CONTROL_SOCKET" ]; then\n'
        '    echo leaked\n'
        'else\n'
        '    echo sealed\n'
        'fi > "$TEST_FONT_REPORT"\n'
        'cat "$TEST_FONT_MATCHES"\n'
    )
    command.chmod(0o700)
    return {"PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}",
            "TEST_FONT_MATCHES": str(matches), "TEST_FONT_REPORT": str(report)}, report


def test_control_socket_is_closed_on_fontconfig_exec(binaries, vulkan, tmp_path):
    env, report = fake_fontconfig(tmp_path, f"{vulkan[0]}\t0\n")
    env["DEPOSE_INDICATOR_FONT"] = ""
    with compositor_session(binaries, vulkan, tmp_path, "integer", env) as client:
        client.send("starting")
        assert client.event() == "show"
        assert client.present()[:4] == (912, 376, 2, 1)
        assert report.read_text() == "sealed\n"


@contextmanager
def child_subreaper():
    # Adopt orphans so the test can distinguish a reaped match from a zombie.
    prctl = ctypes.CDLL(None, use_errno=True).prctl
    get_subreaper, set_subreaper = 37, 36
    previous = ctypes.c_int()
    assert prctl(get_subreaper, ctypes.byref(previous), 0, 0, 0) == 0
    assert prctl(set_subreaper, 1, 0, 0, 0) == 0
    try:
        yield
    finally:
        assert prctl(set_subreaper, previous.value, 0, 0, 0) == 0


@pytest.mark.parametrize("close_stdout", [False, True], ids=["partial-line", "stdout-closed"])
def test_owner_death_reaps_stalled_fontconfig(binaries, vulkan, tmp_path, close_stdout):
    match_ready = tmp_path / "match-ready"
    match_script = """
import os, signal, sys
from fcntl import F_GETPIPE_SZ, fcntl
from pathlib import Path
signal.signal(signal.SIGTERM, signal.SIG_IGN)
if sys.argv[2] == 'True':
    os.close(1)
else:
    os.write(1, b'x' * (fcntl(1, F_GETPIPE_SZ) + 1))
ready = Path(sys.argv[1])
pending = ready.with_suffix('.pending')
pending.write_text(str(os.getpid()))
pending.rename(ready)
while True:
    signal.pause()
"""
    match = tmp_path / "fc-match"
    match.write_text("#!/bin/sh\nexec " + shlex.join((sys.executable, "-c", match_script,
                                                    str(match_ready), str(close_stdout))) + "\n")
    match.chmod(0o700)
    owner_script = """
import os, socket, subprocess, sys
sender, channel = socket.socketpair(socket.AF_UNIX, socket.SOCK_DGRAM)
with sender, channel:
    fd = channel.fileno()
    pill = subprocess.Popen([sys.argv[1], str(fd), str(os.getpid())],
                            pass_fds=(fd,), stdout=subprocess.DEVNULL)
    print(pill.pid, flush=True)
    sys.stdin.read(1)
"""
    font, env = vulkan
    assert os.access(font, os.R_OK)
    env = dict(env, PATH=f"{tmp_path}{os.pathsep}{env['PATH']}", DEPOSE_INDICATOR_FONT=font)
    log_path = tmp_path / "supervisor.log"
    with child_subreaper(), log_path.open("w") as log, subprocess.Popen(
        [sys.executable, "-c", owner_script, binaries[0]], env=env, start_new_session=True,
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log,
    ) as owner:
        try:
            assert select.select([owner.stdout], [], [], 5)[0], "owner did not start the supervisor"
            pid_line = owner.stdout.readline()
            assert pid_line, log_path.read_text()
            pill_pid = int(pid_line)
            deadline = time.monotonic() + 5
            while not match_ready.exists():
                assert time.monotonic() < deadline, "fc-match did not reach its stall"
                time.sleep(.005)
            match_pid = int(match_ready.read_text())
            owner.stdin.close()
            assert owner.wait(timeout=2) == 0
            deadline = time.monotonic() + 2
            while (result := os.waitpid(pill_pid, os.WNOHANG)) == (0, 0):
                assert time.monotonic() < deadline, "supervisor hung in font discovery"
                time.sleep(.005)
            assert result == (pill_pid, 0)
            assert not Path(f"/proc/{match_pid}").exists(), "supervisor left fc-match behind"
        finally:
            with suppress(ProcessLookupError):
                os.killpg(owner.pid, signal.SIGKILL)
            owner.wait(timeout=5)
            with suppress(ChildProcessError):
                while True:
                    os.waitpid(-owner.pid, 0)
    assert log_path.read_text() == ""


def test_wayland_caption_uses_deduplicated_cjk_fallback(binaries, vulkan, tmp_path):
    primary = next((p for p in (Path("/usr/share/fonts/TTF/DejaVuSans.ttf"),
                               Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")) if p.is_file()), None)
    fallback = next((p for p in (Path("/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc"),
                                Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"))
                     if p.is_file()), None)
    if not primary or not fallback:
        pytest.skip("DejaVu Sans and Noto Sans CJK required for the fallback witness")
    env, _ = fake_fontconfig(tmp_path, f"{primary}\t0\n" * 16 + f"{fallback}\t1\n")
    env["DEPOSE_INDICATOR_FONT"] = str(primary)
    with compositor_session(binaries, vulkan, tmp_path, "fractional", env) as client:
        client.send("starting")
        assert client.event() == "show"
        assert client.present()[:4] == (456, 188, 1, 1)
        client.send("delivered", text="漢")
        client.control("f")
        first = client.settle(client.present())
        client.send("delivered", text="字")
        second = client.settle(client.present())
        assert first[5] > 200 and second[5] > 200
        assert first[6] != second[6], "both CJK captions rendered the same missing glyph"


def test_wayland_live_rolling_captions_two_and_three_lines_across_scales(binaries, vulkan, tmp_path):
    sample = (
        "Live captions wrap cleanly above the meter as you speak so the newest words stay easy to read "
        "while earlier lines gently roll out of view across two or three compact lines."
    )
    with compositor_session(binaries, vulkan, tmp_path, "fractional") as client:
        two_line = theme_packet(resolve_theme({
            "live_transcript": True, "live_transcript_lines": 2, "reduced_motion": True,
        }, "dark"))
        three_line = theme_packet(resolve_theme({
            "live_transcript": True, "live_transcript_lines": 3, "reduced_motion": True,
        }, "dark"))
        client.socket.send(json.dumps(two_line).encode())
        client.send("recording", .4, text=sample)
        assert client.event() == "show"
        frame_2 = client.present()
        assert frame_2[:4] == (456, 188, 1, 0)
        assert frame_2[4] > 200 and frame_2[5] > 200

        client.socket.send(json.dumps(three_line).encode())
        frame_3 = client.present()
        assert frame_3[:4] == (456, 188, 1, 0)
        assert frame_3[4] > 200 and frame_3[5] > 200
        assert frame_3[6] != frame_2[6], "3-line caption must render distinctly from 2-line caption"

        # Fractional scale change preserves exact anchored rendering without border clipping.
        client.control("s")
        frame_scaled = client.present()
        assert frame_scaled[:4] == (684, 282, 1, 0)
        assert frame_scaled[4] > 200 and frame_scaled[5] > 200

        client.send("idle")
        assert client.event() == "hide"


def test_wayland_churn(binaries, vulkan, tmp_path):
    with compositor_session(binaries, vulkan, tmp_path, "fractional") as client:
        descriptor_dir = Path(f"/proc/{client.helper.pid}/fd")
        runs = 100
        renderer = None
        baseline_renderer_fds = None
        for i in range(runs):
            client.send("starting")
            assert client.event() == "show"
            assert client.present()[:4] == (456, 188, 1, 1)
            if renderer is None:
                renderer = client.children()
                assert len(renderer) == 1
            client.send("idle")
            assert client.event() == "hide"
            if i == 5:
                baseline_renderer_fds = len(list(Path(f"/proc/{renderer[0]}/fd").iterdir()))
        assert client.children() == renderer
        assert len(list(descriptor_dir.iterdir())) == 6
        final_renderer_fds = len(list(Path(f"/proc/{renderer[0]}/fd").iterdir()))
        assert final_renderer_fds <= baseline_renderer_fds + 1
        print(f"{runs} warm Wayland show/present/hide cycles (renderer fds: {baseline_renderer_fds} -> {final_renderer_fds})")


def test_headless_renderer_exits_cleanly(binaries, vulkan, tmp_path):
    font, env = vulkan
    env = dict(env, XDG_RUNTIME_DIR=str(tmp_path), WAYLAND_DISPLAY="missing", DEPOSE_INDICATOR_FONT=font)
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
