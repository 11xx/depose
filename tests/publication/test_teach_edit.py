"""Exercise the native text controls with a private SDL dummy clipboard and real font metrics."""
import os
import shlex
import shutil
import subprocess
from pathlib import Path

import pytest

from depose import intake_pill


def test_teach_edit(tmp_path, command_timeout):
    packages = ("umber-shell-host", "gishur", "umber", "json-c", "sdl3", "fontconfig")
    if not all(shutil.which(tool) for tool in ("cc", "pkg-config", "fc-match")):
        pytest.skip("native editor compiler, pkg-config and fontconfig required")
    try:
        flags = intake_pill.pkg_config("--static", "--cflags", "--libs", *packages)
    except subprocess.CalledProcessError:
        pytest.skip("native editor development libraries required")
    source = Path(intake_pill.__file__).with_name("indicator")
    exe = tmp_path / "teach-edit"
    subprocess.run([
        *shlex.split(os.environ.get("CC", "cc")), "-std=c11", "-ffp-contract=off", "-O2",
        "-Wall", "-Wextra", "-Werror", "-I", source, source / "teach_edit.c",
        Path(__file__).with_suffix(".c"), "-o", exe, *shlex.split(flags), "-lm",
    ], check=True, timeout=command_timeout)
    font = subprocess.check_output(["fc-match", "-f", "%{file}", "sans-serif"], text=True,
                                   timeout=command_timeout)
    subprocess.run([exe, font], env={**os.environ, "SDL_VIDEO_DRIVER": "dummy"},
                   check=True, timeout=command_timeout)
