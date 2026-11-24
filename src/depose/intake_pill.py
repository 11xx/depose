"""Build the optional native desktop indicator from its packaged sources."""

import os
import shlex
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory


def pkg_config(*args):
    return subprocess.check_output(["pkg-config", *args], text=True).strip()


def protocol_bindings(source):
    protocols = Path(pkg_config("--variable=pkgdatadir", "wayland-protocols"))
    return {
        "layer-shell": source / "wlr-layer-shell-unstable-v1.xml",
        "xdg-shell": protocols / "stable/xdg-shell/xdg-shell.xml",
        "viewporter": protocols / "stable/viewporter/viewporter.xml",
        "fractional-scale": protocols / "staging/fractional-scale/fractional-scale-v1.xml",
    }


def build(output):
    source = Path(__file__).with_name("indicator")
    bindings = protocol_bindings(source)
    flags = shlex.split(pkg_config("--cflags", "--libs", "wayland-client", "json-c"))
    flags.extend(shlex.split(pkg_config("--static", "--cflags", "--libs", "umber")))
    output = Path(output).absolute()
    with TemporaryDirectory(prefix=".depose-pill-", dir=output.parent) as temporary:
        work = Path(temporary)
        generated = []
        for name, protocol in bindings.items():
            code = work / f"{name}.c"
            subprocess.run(["wayland-scanner", "client-header", protocol, work / f"{name}.h"], check=True)
            subprocess.run(["wayland-scanner", "private-code", protocol, code], check=True)
            generated.append(code)
        binary = work / output.name
        subprocess.run([
            *shlex.split(os.environ.get("CC", "cc")), "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror",
            "-I", work, source / "main.c", source / "client.c", source / "draw.c", source / "theme.c", *generated,
            "-o", binary, *flags,
        ], check=True)
        binary.replace(output)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: python -m depose.intake_pill /path/to/depose-intake-pill")
    build(sys.argv[1])
