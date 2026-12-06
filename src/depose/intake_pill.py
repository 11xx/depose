"""Build the optional native desktop indicator from its packaged sources."""

import hashlib
import json
import os
import shlex
import shutil
import stat
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory


def pkg_config(*args):
    local = str(Path.home() / ".local/lib/pkgconfig")
    search = os.pathsep.join(filter(None, (os.environ.get("PKG_CONFIG_PATH"), local)))
    return subprocess.check_output(["pkg-config", *args], text=True,
                                   env={**os.environ, "PKG_CONFIG_PATH": search}).strip()


def protocol_bindings(source):
    protocols = Path(pkg_config("--variable=pkgdatadir", "wayland-protocols"))
    return {
        "layer-shell": source / "wlr-layer-shell-unstable-v1.xml",
        "xdg-shell": protocols / "stable/xdg-shell/xdg-shell.xml",
        "viewporter": protocols / "stable/viewporter/viewporter.xml",
        "fractional-scale": protocols / "staging/fractional-scale/fractional-scale-v1.xml",
        "cursor-shape": protocols / "staging/cursor-shape/cursor-shape-v1.xml",
        "tablet": protocols / "stable/tablet/tablet-v2.xml",
    }


_SOURCE = Path(__file__).with_name("indicator")
_CUSTOMIZER = ("customize", "customize_wayland", "picker")
_MIC_PICKER = ("mic_picker", "customize_wayland")


def build(output):
    _build(output, ("main", "client", "draw", "theme"), layer_shell=True, presets=False)


def build_customizer(output):
    _build(output, (*_CUSTOMIZER, "draw", "theme"), layer_shell=False, presets=True)


def build_mic_picker(output):
    _build(output, _MIC_PICKER, layer_shell=False, presets=False)


def _build(output, sources, *, layer_shell, presets):
    bindings = protocol_bindings(_SOURCE)
    if layer_shell:
        del bindings["cursor-shape"]
        del bindings["tablet"]
        packages = ("wayland-client", "json-c")
    else:
        del bindings["layer-shell"]
        packages = ("wayland-client", "wayland-cursor", "json-c")
    flags = shlex.split(pkg_config("--cflags", "--libs", *packages))
    flags.extend(shlex.split(pkg_config("--static", "--cflags", "--libs", "umber")))
    output = Path(output).absolute()
    files = [_SOURCE / f"{name}.c" for name in sources]
    with TemporaryDirectory(prefix=".depose-indicator-", dir=output.parent) as temporary:
        work = Path(temporary)
        if presets:
            pairs = _customizer_presets()
            literals = ",\n".join("    {" + ", ".join(json.dumps(json.dumps(theme)) for theme in pair) + "}"
                                   for pair in pairs)
            (work / "studio_presets.h").write_text(
                "static const char *const studio_presets[][2] = {\n" + literals + "\n};\n",
                encoding="ascii")
        generated = []
        for name, protocol in bindings.items():
            code = work / f"{name}.c"
            subprocess.run(["wayland-scanner", "client-header", protocol, work / f"{name}.h"], check=True)
            subprocess.run(["wayland-scanner", "private-code", protocol, code], check=True)
            generated.append(code)
        binary = work / output.name
        subprocess.run([
            *shlex.split(os.environ.get("CC", "cc")), "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror",
            "-I", work, *files, *generated,
            "-o", binary, *flags,
        ], check=True)
        binary.replace(output)


def _customizer_presets():
    from .indicator_theme import PRESETS, SCHEMES, resolve_theme

    return [[resolve_theme({"preset": preset, "appearance": scheme}, None) for scheme in SCHEMES]
            for preset in PRESETS]


def _ensure_helper(name, stems, builder, *, extra=b""):
    if binary := shutil.which(Path(sys.argv[0]).absolute().with_name(name)) or shutil.which(name):
        return Path(binary)
    digest = hashlib.sha256(Path(__file__).read_bytes())
    if extra:
        digest.update(extra)
    for file in sorted(_SOURCE.iterdir()):
        if file.suffix in (".c", ".h") and file.stem in stems:
            digest.update(file.name.encode() + b"\0" + file.read_bytes())
    cache = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "depose" / "indicator"
    cache.mkdir(mode=0o700, parents=True, exist_ok=True)
    info = cache.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise RuntimeError("Indicator helper cache is not private")
    output = cache / f"{name}-{digest.hexdigest()}"
    if not output.is_file():
        builder(output)
    return output


def ensure_customizer():
    return _ensure_helper(
        "depose-indicator-customize",
        (*_CUSTOMIZER, "draw", "theme"),
        build_customizer,
        extra=json.dumps(_customizer_presets(), sort_keys=True).encode(),
    )


def ensure_mic_picker():
    return _ensure_helper(
        "depose-mic-picker",
        (*_MIC_PICKER, "customize"),
        build_mic_picker,
    )


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: python -m depose.intake_pill /path/to/depose-intake-pill")
    build(sys.argv[1])
