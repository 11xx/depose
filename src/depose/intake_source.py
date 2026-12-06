"""Pulse/PipeWire microphone source discovery, validation, and config editing."""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
import tomllib
from pathlib import Path

from . import settings
from .intake_client import IntakeError

_MAX_SOURCE_LEN = 256
_TABLE_RE = re.compile(r"^[ \t]*\[([^\]]+)\][ \t]*(?:#.*)?$")
_SOURCE_KEY_RE = re.compile(r"^[ \t]*source[ \t]*=")


def validate_source(value) -> str:
    """Validate an explicit Pulse/PipeWire source name."""
    if not isinstance(value, str) or not value or value != value.strip():
        raise ValueError("dictation.source must be a non-empty source name without leading or trailing whitespace")
    if len(value) > _MAX_SOURCE_LEN:
        raise ValueError(f"dictation.source must be at most {_MAX_SOURCE_LEN} characters")
    if value.startswith("-"):
        raise ValueError("dictation.source must not start with '-'")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in value):
        raise ValueError("dictation.source must not contain control characters")
    return value


def _run_pactl(*args: str) -> str:
    if not shutil.which("pactl"):
        raise IntakeError("Listing audio sources requires pactl")
    try:
        completed = subprocess.run(
            ["pactl", *args],
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=3,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise IntakeError("Could not query audio sources from PipeWire/PulseAudio") from exc
    return completed.stdout


def list_sources(*, include_monitors: bool = False) -> tuple[list[dict], str | None]:
    """Return available audio input sources and the current default source name."""
    info = json.loads(_run_pactl("--format=json", "info"))
    default_name = info.get("default_source_name")
    if not isinstance(default_name, str) or not default_name:
        default_name = None

    raw_sources = json.loads(_run_pactl("--format=json", "list", "sources"))
    sources = []
    for entry in raw_sources:
        name = entry.get("name")
        if not isinstance(name, str) or not name:
            continue
        is_monitor = bool(entry.get("monitor_source")) or name.endswith(".monitor")
        if is_monitor and not include_monitors:
            continue
        description = entry.get("description")
        if not isinstance(description, str) or not description.strip():
            description = name
        state = entry.get("state")
        sources.append({
            "name": name,
            "description": description.strip(),
            "state": state if isinstance(state, str) else "UNKNOWN",
            "is_default": name == default_name,
        })
    sources.sort(key=lambda item: (not item["is_default"], item["description"].casefold(), item["name"]))
    return sources, default_name


def source_available(name: str) -> bool:
    """Return True when the named source is present in the running audio server."""
    if not shutil.which("pactl"):
        return True
    try:
        completed = subprocess.run(
            ["pactl", "list", "sources", "short"],
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=2,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    for line in completed.stdout.splitlines():
        fields = line.split("\t")
        if len(fields) >= 2 and fields[1] == name:
            return True
    return False


def _rewrite_dictation_source(text: str, source: str | None) -> str:
    """Update or remove `[dictation].source` while preserving unrelated lines and comments."""
    lines = text.splitlines(keepends=True)
    newline = "\r\n" if "\r\n" in text else "\n"
    in_dictation = False
    dictation_header = None
    dictation_end = None
    source_index = None

    for idx, line in enumerate(lines):
        if match := _TABLE_RE.match(line):
            header = match.group(1).strip()
            if in_dictation:
                dictation_end = idx
                break
            if header == "dictation":
                in_dictation = True
                dictation_header = idx
            continue
        if in_dictation and _SOURCE_KEY_RE.match(line):
            source_index = idx

    if in_dictation and dictation_end is None:
        dictation_end = len(lines)

    if source is None:
        if source_index is not None:
            del lines[source_index]
        return "".join(lines)

    assignment = f"source = {json.dumps(source)}{newline}"
    if source_index is not None:
        lines[source_index] = assignment
        return "".join(lines)

    if dictation_header is not None and dictation_end is not None:
        insert_at = dictation_end
        while insert_at > dictation_header + 1 and not lines[insert_at - 1].strip():
            insert_at -= 1
        if insert_at > 0 and not lines[insert_at - 1].endswith(("\n", "\r")):
            lines[insert_at - 1] += newline
        lines.insert(insert_at, assignment)
        return "".join(lines)

    prefix = text
    if prefix and not prefix.endswith(("\n", "\r")):
        prefix += newline
    if prefix.strip():
        prefix += newline
    return f"{prefix}[dictation]{newline}{assignment}"


def save_source(source: str | None, path: Path | None = None) -> Path:
    """Persist or clear `[dictation].source` atomically while preserving comments."""
    if source is not None:
        source = validate_source(source)
    target, _ = settings.config_path(path)
    target = target.absolute()

    mode = None
    try:
        mode = target.stat().st_mode & 0o777
        existing = target.read_text(encoding="utf-8")
    except FileNotFoundError:
        if source is None:
            return target
        existing = ""
    else:
        settings.read(target)

    updated = _rewrite_dictation_source(existing, source)
    parsed = tomllib.loads(updated)
    expected = parsed.get("dictation", {}).get("source")
    if expected != source:
        raise IntakeError("Could not safely update dictation.source in config.toml")

    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=target.parent,
            prefix=".config-",
            delete=False,
        ) as stream:
            temporary = Path(stream.name)
            stream.write(updated)
            stream.flush()
            os.fsync(stream.fileno())
        if mode is not None:
            os.chmod(temporary, mode)
        settings.read(temporary)
        os.replace(temporary, target)
        temporary = None
        parent_fd = os.open(target.parent, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
        try:
            os.fsync(parent_fd)
        finally:
            os.close(parent_fd)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return target
