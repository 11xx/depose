"""Install the native desktop helpers and user units for the selected CLI installer."""

import json
import os
import shutil
import subprocess
import sys
import sysconfig
import tempfile
from pathlib import Path


def run(*args):
    subprocess.run(args, check=True)


def output(*args):
    return subprocess.check_output(args, text=True).strip()


def launcher_path(installer):
    if installer == "uv":
        directory = output("uv", "tool", "dir", "--bin")
    elif installer == "pipx":
        directory = output("pipx", "environment", "--value", "PIPX_BIN_DIR")
    else:
        directory = sysconfig.get_path("scripts", scheme=sysconfig.get_preferred_scheme("user"))
    launcher = Path(directory).absolute() / "depose"
    if not os.access(launcher, os.X_OK):
        raise ValueError(f"Cannot find the installed command at {launcher}")
    return launcher


def install_unit(destination, content):
    header = "# Installed by Depose. Put user overrides in a systemd drop-in.\n"
    if destination.is_symlink():
        raise ValueError(f"Refusing to overwrite a linked user unit: {destination}")
    if destination.exists():
        current = destination.read_text()
        if current == header + content:
            return
        if current != content and not current.startswith(header):
            raise ValueError(f"Existing customized unit at {destination}. Put user overrides in the user configuration directory before installing.")
    with tempfile.TemporaryDirectory(dir=destination.parent) as scratch:
        staged = Path(scratch) / destination.name
        staged.write_text(header + content)
        staged.replace(destination)


def install(installer):
    launcher = launcher_path(installer)
    for tool in ("systemctl", "parec", "hyprctl"):
        if not shutil.which(tool):
            raise ValueError(f"Desktop dictation requires {tool}")
    ctl = ("systemctl", "--user")
    units = Path(output(launcher, "dictation", "units"))
    sys.path.insert(0, str(units.parent.parent))
    from depose import intake_pill, xdg
    from depose.intake_clipboard import _owner_binary

    intake_pill.build(launcher.with_name("depose-intake-pill"))
    for attr, helper_name in (
        ("build_customizer", "depose-indicator-customize"),
        ("build_dictionary_helper", "depose-dictionary-helper"),
        ("build_edge", "depose-dictation-edge"),
        ("build_pdeath_exec", "depose-pdeath-exec"),
        ("build_audio_helper", "depose-intake-audio"),
    ):
        if builder := getattr(intake_pill, attr, None):
            builder(launcher.with_name(helper_name))
    _owner_binary()
    directory = xdg.base("DATA") / "systemd/user"
    directory.mkdir(parents=True, exist_ok=True)
    service, socket = "depose-intake.service", "depose-intake.socket"
    for name in (service, socket):
        content = (units / name).read_text()
        if name == service and launcher != Path.home() / ".local/bin/depose":
            # Systemd expands specifiers and argument variables even inside double quotes.
            if any(ord(c) < 32 for c in str(launcher)):
                raise ValueError("Control characters in the launcher path are unsupported")
            executable = str(launcher).replace("\\", "\\\\").replace('"', '\\"').replace("%", "%%").replace("$", "$$")
            content = content.replace("ExecStart=%h/.local/bin/depose ", f'ExecStart="{executable}" ')
        install_unit(directory / name, content)
    run(*ctl, "daemon-reload")
    run(*ctl, "enable", socket, service)
    run(*ctl, "start", socket)
    edge = launcher.with_name("depose-dictation-edge")
    if not all(os.environ.get(key) for key in ("WAYLAND_DISPLAY", "HYPRLAND_INSTANCE_SIGNATURE")):
        print("Desktop dictation enabled. The recorder warms at graphical login.")
        print(f"Bind the native controls with {edge} start | stop | cancel | start-audio | audio | paste | recover | dictionary | collect")
        return
    run(*ctl, "import-environment", "WAYLAND_DISPLAY", "HYPRLAND_INSTANCE_SIGNATURE")
    if subprocess.run((*ctl, "is-active", "--quiet", service)).returncode == 0:
        status = json.loads(output(launcher, "dictation", "status"))
        if status["recording"] or status["pending"] or status["state"] != "idle":
            print("Desktop dictation is busy. To load updated helpers, rerun make install-dictation when idle.")
            return
    run(*ctl, "restart", service)
    run(launcher, "dictation", "status")
    print(f"Bind the native controls with {edge} start | stop | cancel | start-audio | audio | paste | recover | dictionary | collect")


if __name__ == "__main__":
    try:
        install(sys.argv[1])
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        raise SystemExit(f"Desktop dictation installation failed: {exc}") from exc
