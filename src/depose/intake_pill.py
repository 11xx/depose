"""Build the optional native desktop indicator from its packaged sources."""

import os
import shlex
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory


def pkg_config(*args):
    return subprocess.check_output(["pkg-config", *args], text=True).strip()


def build(output):
    source = Path(__file__).with_name("indicator")
    layer = source / "wlr-layer-shell-unstable-v1.xml"
    protocols = Path(pkg_config("--variable=pkgdatadir", "wayland-protocols"))
    xdg = protocols / "stable/xdg-shell/xdg-shell.xml"
    flags = shlex.split(pkg_config("--cflags", "--libs", "wayland-client", "pangocairo", "json-c"))
    output = Path(output).absolute()
    with TemporaryDirectory(prefix=".depose-pill-", dir=output.parent) as temporary:
        work = Path(temporary)
        subprocess.run(["wayland-scanner", "client-header", layer, work / "layer-shell.h"], check=True)
        for protocol, name in ((layer, "layer-shell.c"), (xdg, "xdg-shell.c")):
            subprocess.run(["wayland-scanner", "private-code", protocol, work / name], check=True)
        binary = work / output.name
        subprocess.run([
            *shlex.split(os.environ.get("CC", "cc")), "-std=c11", "-O2", "-Wall", "-Wextra",
            "-I", work, source / "client.c", source / "draw.c", work / "layer-shell.c",
            work / "xdg-shell.c", "-o", binary, *flags, "-lm",
        ], check=True)
        binary.replace(output)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: python -m depose.intake_pill /path/to/depose-intake-pill")
    build(sys.argv[1])
