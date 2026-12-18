"""Build the optional native desktop indicator from its packaged sources."""

import fcntl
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
_CUSTOMIZER_FILES = (
    "customize.c",
    "customize.h",
    "customize_wayland.c",
    "picker.c",
    "picker.h",
    "draw.c",
    "draw.h",
    "theme.c",
    "theme.h",
)
_MIC_PICKER_FILES = (
    "mic_picker.c",
    "customize_wayland.c",
    "customize.h",
)
_BASE_C_FLAGS = ("-std=c11", "-O2", "-Wall", "-Wextra")
_STRICT_C_FLAGS = (
    "-Wshadow",
    "-Wstrict-prototypes",
    "-Wmissing-prototypes",
    "-Wvla",
    "-Wundef",
    "-Wformat=2",
    "-Wimplicit-fallthrough",
    "-Werror",
)


def _strict_enabled(strict):
    if strict is None:
        return os.environ.get("DEPOSE_STRICT_C") == "1"
    return bool(strict)


def build(output, strict=None):
    shared = ("json-c",)
    static = ("umber-shell-host", "umber")
    cflags = [
        *shlex.split(pkg_config("--cflags", *shared)),
        *shlex.split(pkg_config("--static", "--cflags", *static)),
    ]
    libs = [
        *shlex.split(pkg_config("--libs", *shared)),
        *shlex.split(pkg_config("--static", "--libs", *static)),
    ]
    cc = shlex.split(os.environ.get("CC", "cc"))
    strict_flags = _STRICT_C_FLAGS if _strict_enabled(strict) else ()
    output = Path(output).absolute()
    files = [_SOURCE / f"{name}.c" for name in ("main", "client", "draw", "theme")]
    with TemporaryDirectory(prefix=".depose-indicator-", dir=output.parent) as temporary:
        binary = Path(temporary) / output.name
        subprocess.run(
            [*cc, *_BASE_C_FLAGS, *strict_flags, *cflags, *files, "-o", binary, "-Wl,--as-needed", *libs, "-lm"],
            check=True,
        )
        binary.replace(output)


def build_customizer(output, strict=None):
    _build(output, (*_CUSTOMIZER, "draw", "theme"), layer_shell=False, presets=True,
           use_gishur=True, strict=strict)


def build_mic_picker(output, strict=None):
    _build(output, _MIC_PICKER, layer_shell=False, presets=False, use_gishur=True, strict=strict)


def build_dictionary_helper(output, strict=None):
    """Prepare the editor at installation so opening it never starts a build."""
    shared = ("json-c", "sdl3", "fontconfig", "wayland-client")
    static = ("umber-shell-host", "gishur", "umber")
    flags = [
        *shlex.split(pkg_config("--cflags", *shared)),
        *shlex.split(pkg_config("--static", "--cflags", *static)),
    ]
    libs = [
        *shlex.split(pkg_config("--libs", *shared)),
        *shlex.split(pkg_config("--static", "--libs", *static)),
    ]
    cc = shlex.split(os.environ.get("CC", "cc"))
    strict_flags = _STRICT_C_FLAGS if _strict_enabled(strict) else ()
    output = Path(output).absolute()
    with TemporaryDirectory(prefix=".depose-dictionary-", dir=output.parent) as temporary:
        binary = Path(temporary) / output.name
        subprocess.run([*cc, *_BASE_C_FLAGS, "-ffp-contract=off", *strict_flags, *flags,
                        _SOURCE / "teach.c", _SOURCE / "teach_host.c", _SOURCE / "teach_edit.c",
                        "-o", binary, "-Wl,--as-needed", *libs, "-lm"], check=True)
        binary.replace(output)


def build_edge(output, strict=None):
    _build_simple(output, "edge.c", strict=strict)


def build_pdeath_exec(output, strict=None):
    _build_simple(output, "pdeath_exec.c", strict=strict)


def build_audio_helper(output, strict=None):
    _build_simple(output, "audio.c", packages=("libpulse",), strict=strict)


def _build_simple(output, filename, *, packages=(), strict=None):
    cflags = shlex.split(pkg_config("--cflags", *packages)) if packages else []
    libs = shlex.split(pkg_config("--libs", *packages)) if packages else []
    cc = shlex.split(os.environ.get("CC", "cc"))
    strict_flags = _STRICT_C_FLAGS if _strict_enabled(strict) else ()
    output = Path(output).absolute()
    source = _SOURCE / filename
    with TemporaryDirectory(prefix=".depose-helper-", dir=output.parent) as temporary:
        binary = Path(temporary) / output.name
        subprocess.run([
            *cc, *_BASE_C_FLAGS, *strict_flags, *cflags,
            str(source), "-o", str(binary), *libs,
        ], check=True)
        binary.replace(output)


def _build(output, sources, *, layer_shell, presets, use_gishur=False, strict=None):
    bindings = protocol_bindings(_SOURCE)
    if layer_shell:
        del bindings["cursor-shape"]
        del bindings["tablet"]
        packages = ("wayland-client", "json-c")
    else:
        del bindings["layer-shell"]
        packages = ("wayland-client", "wayland-cursor", "json-c")
    static_packages = ("umber", "gishur") if use_gishur else ("umber",)
    cflags = [
        *shlex.split(pkg_config("--cflags", *packages)),
        *shlex.split(pkg_config("--static", "--cflags", *static_packages)),
    ]
    libs = [
        *shlex.split(pkg_config("--libs", *packages)),
        *shlex.split(pkg_config("--static", "--libs", *static_packages)),
    ]
    cc = shlex.split(os.environ.get("CC", "cc"))
    fp_flags = ("-ffp-contract=off",) if use_gishur else ()
    strict_mode = _strict_enabled(strict)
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
        if strict_mode:
            objects = []
            for code in generated:
                obj = work / f"gen-{code.stem}.o"
                subprocess.run([*cc, *_BASE_C_FLAGS, "-I", work, *cflags, "-c", code, "-o", obj], check=True)
                objects.append(obj)
            for source_file in files:
                obj = work / f"src-{source_file.stem}.o"
                subprocess.run([
                    *cc, *_BASE_C_FLAGS, *fp_flags, *_STRICT_C_FLAGS,
                    "-I", work, *cflags, "-c", source_file, "-o", obj,
                ], check=True)
                objects.append(obj)
            subprocess.run([*cc, *objects, "-o", binary, *libs], check=True)
        else:
            subprocess.run([
                *cc, *_BASE_C_FLAGS, *fp_flags,
                "-I", work, *cflags, *files, *generated,
                "-o", binary, *libs,
            ], check=True)
        binary.replace(output)


def _customizer_presets():
    from .indicator_theme import PRESETS, SCHEMES, resolve_theme

    return [[resolve_theme({"preset": preset, "appearance": scheme}, None) for scheme in SCHEMES]
            for preset in PRESETS]


def _digest_static_package(digest, package):
    digest.update(b"pkg\0" + package.encode() + b"\0")
    digest.update(pkg_config("--modversion", package).encode() + b"\0")
    digest.update(pkg_config("--static", "--cflags", "--libs", package).encode() + b"\0")
    libdir_value = pkg_config("--variable=libdir", package)
    if libdir_value:
        libdir = Path(libdir_value)
        lib_names = {
            flag[2:] for flag in shlex.split(pkg_config("--libs-only-l", package))
            if flag.startswith("-l")
        }
        lib_names.add(package)
        for lib_name in sorted(lib_names):
            archive = libdir / f"lib{lib_name}.a"
            if archive.is_file():
                digest.update(b"lib\0" + archive.name.encode() + b"\0" + archive.read_bytes())
    includedir_value = pkg_config("--variable=includedir", package)
    if includedir_value:
        includedir = Path(includedir_value)
        if includedir.is_dir():
            for header in sorted(includedir.glob(f"{package}*.h")):
                if header.is_file():
                    digest.update(b"hdr\0" + header.name.encode() + b"\0" + header.read_bytes())


def _helper_digest(files, *, extra=b"", use_gishur=False):
    digest = hashlib.sha256(Path(__file__).read_bytes())
    if extra:
        digest.update(extra)
    for filename in sorted(files):
        path = _SOURCE / filename
        digest.update(filename.encode() + b"\0" + path.read_bytes())
    static_packages = ("umber", "gishur") if use_gishur else ("umber",)
    for package in static_packages:
        _digest_static_package(digest, package)
    return digest.hexdigest()


def _ensure_helper(name, files, builder, *, extra=b"", use_gishur=False):
    if binary := shutil.which(Path(sys.argv[0]).absolute().with_name(name)) or shutil.which(name):
        return Path(binary)
    cache = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "depose" / "indicator"
    cache.mkdir(mode=0o700, parents=True, exist_ok=True)
    info = cache.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise RuntimeError("Indicator helper cache is not private")
    output = cache / f"{name}-{_helper_digest(files, extra=extra, use_gishur=use_gishur)}"
    if not output.is_file():
        builder(output)
    return output


def ensure_customizer():
    return _ensure_helper(
        "depose-indicator-customize",
        _CUSTOMIZER_FILES,
        build_customizer,
        extra=json.dumps(_customizer_presets(), sort_keys=True).encode(),
        use_gishur=True,
    )


def _ensure_simple_helper(name, filename, builder, *, packages=()):
    if binary := shutil.which(Path(sys.argv[0]).absolute().with_name(name)) or shutil.which(name):
        return Path(binary)
    try:
        cache = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "depose" / "indicator"
        cache.mkdir(mode=0o700, parents=True, exist_ok=True)
        info = cache.lstat()
        if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
            return None
        digest = hashlib.sha256(Path(__file__).read_bytes())
        source = _SOURCE / filename
        digest.update(filename.encode() + b"\0" + source.read_bytes())
        for package in packages:
            digest.update(pkg_config("--modversion", package).encode() + b"\0")
        output = cache / f"{name}-{digest.hexdigest()}"
        if output.is_file():
            return output
        with (cache / f".{name}.lock").open("ab") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not output.is_file():
                builder(output)
        return output
    except (OSError, subprocess.SubprocessError):
        return None


def ensure_pdeath_exec():
    return _ensure_simple_helper("depose-pdeath-exec", "pdeath_exec.c", build_pdeath_exec)


def ensure_audio_helper():
    return _ensure_simple_helper("depose-intake-audio", "audio.c", build_audio_helper, packages=("libpulse",))


def ensure_mic_picker():
    return _ensure_helper(
        "depose-mic-picker",
        _MIC_PICKER_FILES,
        build_mic_picker,
        use_gishur=True,
    )


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: python -m depose.intake_pill /path/to/depose-intake-pill")
    build(sys.argv[1])
