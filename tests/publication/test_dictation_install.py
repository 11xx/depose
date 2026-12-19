"""Make installs a usable desktop session only for the explicit dictation target."""

import json
import os
from pathlib import Path
import shutil
import subprocess


def test_make_installs_desktop_only_on_request(tmp_path):
    root = Path(__file__).resolve().parents[2]
    bin_dir = tmp_path / 'selected % bin'
    package = tmp_path / "package/depose"
    data = tmp_path / "data"
    log = tmp_path / "calls"
    bin_dir.mkdir()
    package.mkdir(parents=True)
    (package / "__init__.py").touch()
    shutil.copyfile(root / "src/depose/xdg.py", package / "xdg.py")
    shutil.copytree(root / "src/depose/systemd", package / "systemd")
    (package / "intake_pill.py").write_text(
        "def build(dest): dest.write_text('pill')\n"
        "def build_customizer(dest): dest.write_text('customizer')\n"
        "def build_edge(dest): dest.write_text('edge')\n"
        "def build_dictionary_helper(dest): dest.write_text('dictionary')\n"
        "def build_pdeath_exec(dest): dest.write_text('pdeath')\n"
        "def build_audio_helper(dest): dest.write_text('audio')\n"
    )
    (package / "intake_clipboard.py").write_text("def _owner_binary(): pass\n")
    env = {**os.environ, "PATH": str(bin_dir) + os.pathsep + os.environ["PATH"],
           "XDG_DATA_HOME": str(data), "BIN": str(bin_dir), "UNITS": str(package / "systemd"), "LOG": str(log)}
    for key in ("WAYLAND_DISPLAY", "HYPRLAND_INSTANCE_SIGNATURE"):
        env.pop(key, None)

    def executable(name, body):
        path = bin_dir / name
        path.write_text("#!/bin/sh\nset -eu\n" + body + "\n")
        path.chmod(0o755)

    for name in ("parec", "hyprctl", "yt-dlp", "ffmpeg", "ffprobe"):
        executable(name, "exit 0")
    executable("uv", 'if [ "$*" = "tool dir --bin" ]; then echo "$BIN"; else echo "$*" >> "$LOG"; fi')
    executable("depose", 'if [ "$*" = "dictation units" ]; then echo "$UNITS"; else echo "$STATUS"; fi')
    executable("systemctl", 'echo "$*" >> "$LOG"; if [ "$2" = "is-active" ]; then exit "${ACTIVE:-1}"; fi')

    def make(target):
        return subprocess.run(["make", target, "INSTALLER=uv"], cwd=root, env=env,
                              capture_output=True, text=True, check=True)

    make("install")
    assert log.read_text().splitlines() == ["tool install -e ."]
    assert not (data / "systemd").exists()
    installed = make("install-dictation")
    assert (bin_dir / "depose-indicator-customize").read_text() == "customizer"
    assert (bin_dir / "depose-dictionary-helper").read_text() == "dictionary"
    assert "paste | recover | dictionary | collect" in installed.stdout
    for name in ("depose-intake-pill", "depose-dictation-edge", "depose-pdeath-exec", "depose-intake-audio"):
        assert (bin_dir / name).is_file()
    assert f"{bin_dir / 'depose-dictation-edge'} start | stop | cancel | start-audio | audio | paste" in installed.stdout
    units = data / "systemd/user"
    assert (units / "depose-intake.socket").is_file()
    expected_launcher = str(bin_dir / "depose").replace("%", "%%")
    assert f'ExecStart="{expected_launcher}" dictation daemon' in (units / "depose-intake.service").read_text()
    assert "--user enable depose-intake.socket depose-intake.service" in log.read_text().splitlines()
    assert "--user start depose-intake.socket" in log.read_text().splitlines()
    assert "--user restart depose-intake.service" not in log.read_text().splitlines()

    env.update(WAYLAND_DISPLAY="wayland-test", HYPRLAND_INSTANCE_SIGNATURE="test", ACTIVE="0",
               STATUS=json.dumps({"recording": None, "pending": [], "state": "idle"}))
    make("install-dictation")
    calls = log.read_text().splitlines()
    assert calls.index("--user import-environment WAYLAND_DISPLAY HYPRLAND_INSTANCE_SIGNATURE") < calls.index("--user restart depose-intake.service")
    log.write_text("")
    env["STATUS"] = json.dumps({"recording": "take", "pending": [], "state": "recording"})
    assert "busy" in make("install-dictation").stdout
    assert "--user restart depose-intake.service" not in log.read_text().splitlines()
