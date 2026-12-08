"""Subprocess and byte-observation seams shared by media library stages."""
from __future__ import annotations

import hashlib
import json
import os
import stat
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from .domain import (ErrorCode, EvidenceRecord, Problem, Producer, ProviderFailure,
                     Reference, Sha256, Wire, json_bytes)
from .evidence import EvidenceWriter


class Runner(Protocol):
    def __call__(self, argv: list[str]) -> subprocess.CompletedProcess[bytes]: ...


def subprocess_runner(argv: list[str]) -> subprocess.CompletedProcess[bytes]:
    from .pipeline.scratch import child_environment, current
    if current() is not None and argv[0] == "yt-dlp":
        argv = [argv[0], "--no-cache-dir", *argv[1:]]
    return subprocess.run(argv, check=True, capture_output=True,
                          env=child_environment(private_home="--cookies-from-browser" not in argv))


def invalid(field: str, message: str) -> ProviderFailure:
    return ProviderFailure(Problem.make(ErrorCode.INVALID_REQUEST, message, field=field,
                                       arguments={"field": field, "operation": "submit"}))


def execute_tool(runner: Runner, argv: list[str]) -> subprocess.CompletedProcess[bytes]:
    result = runner(argv)
    if result.returncode:
        raise subprocess.CalledProcessError(result.returncode, argv, stderr=result.stderr)
    if not isinstance(result.stdout, bytes) or not isinstance(result.stderr, bytes):
        raise ValueError("runner must capture bytes")
    return result


def run(runner: Runner, argv: list[str]) -> subprocess.CompletedProcess[bytes]:
    try:
        return execute_tool(runner, argv)
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        if argv and argv[0] == "yt-dlp" and argv[1:] != ["--version"]:
            from .yt_dlp import format_tool_failure
            detail = format_tool_failure(runner, exc)
        else:
            detail = _reason(exc)
        raise invalid("tools", f"{argv[0]} could not complete the media operation{detail}") from exc


def _reason(exc: Exception) -> str:
    stderr = getattr(exc, "stderr", None)
    if not isinstance(stderr, bytes):
        return ""
    lines = [line.strip() for line in stderr.decode("utf-8", errors="replace").splitlines() if line.strip()]
    errors = [line for line in lines if line.startswith("ERROR:")]
    return f": {(errors or lines)[-1]}" if lines else ""


def identity(runner: Runner, tool: str) -> Producer:
    result = run(runner, [tool, "--version" if tool == "yt-dlp" else "-version"])
    version = result.stdout.decode("utf-8", errors="replace").strip()
    if not version:
        raise invalid("tools", f"{tool} did not report its identity")
    return Producer(tool, version)


def json_object(body: bytes, field: str) -> dict[str, Any]:
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError("duplicate key")
            result[key] = value
        return result
    def constant(value):
        raise ValueError("non-finite number")
    try:
        value = json.loads(body, object_pairs_hook=pairs, parse_constant=constant)
        if not isinstance(value, dict):
            raise ValueError("expected object")
        json_bytes(value)
        return value
    except (ValueError, UnicodeError, RecursionError) as exc:
        raise invalid(field, "Media metadata must be a JSON object with unique keys and finite numbers") from exc


@dataclass(frozen=True)
class ByteObservation(Wire):
    sha256: Sha256
    bytes: int


def observe(path: Path) -> ByteObservation:
    try:
        descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(descriptor, "rb") as source:
            before = os.fstat(source.fileno())
            if not stat.S_ISREG(before.st_mode):
                raise ValueError("expected regular media file")
            digest, length = hashlib.sha256(), 0
            for block in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(block)
                length += len(block)
            after = os.fstat(source.fileno())
        def stamp(value):
            return (value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns, value.st_ctime_ns)
        if stamp(before) != stamp(after) or length != after.st_size or stamp(path.stat()) != stamp(after):
            raise ValueError("media changed during observation")
        return ByteObservation(Sha256.parse(digest.hexdigest()), length)
    except (OSError, ValueError) as exc:
        raise invalid("source", "Media must be an unchanged regular file") from exc


def published(reference: Reference | None, field: str) -> Reference:
    if reference is None:
        raise ProviderFailure(Problem.make(ErrorCode.STORAGE_FAILURE, "Stage evidence could not be published",
                                           field=field, arguments={"path": field}))
    return reference


def record(writer: EvidenceWriter, value: EvidenceRecord) -> Reference:
    return published(writer.add_record(value), f"records/{value.id}.json")


def import_file(writer: EvidenceWriter, path: Path, observation: ByteObservation,
                *, extension: str, role: str) -> Reference:
    reference = published(writer.add_file(path, extension=extension, role=role), role)
    artifact = next(item for item in writer.manifest.files if item.path == reference.path)
    if artifact.sha256 != observation.sha256 or artifact.bytes != observation.bytes:
        raise invalid("source", "Media changed between observation and publication")
    return reference
