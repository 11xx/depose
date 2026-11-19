"""Pinned external executables with stat-bound SHA-256 verification."""
from __future__ import annotations

import os
import re
import stat
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

from .assets import (LocalError, LocalPaths, contained, digest, exclusive_lock, file_digest,
                     read_json, stat_fact, verify_inventory, write_json)
from .runtime import isolated_environment

SCHEMA = "ai-transcribe-executable-runtime/1"


def _name(name):
    if not isinstance(name, str) or not re.fullmatch(r"[a-z][a-z0-9-]*", name):
        raise ValueError("executable provider requires a lowercase name")
    return name


def _facts(path):
    value = path.lstat()
    if not stat.S_ISREG(value.st_mode) or not os.access(path, os.X_OK):
        raise ValueError("provider must be a regular executable file")
    from ..xdg import migration_path

    if path.resolve() != migration_path(path):
        raise ValueError("executable path must retain its registered target")
    return {"entries": [stat_fact(str(path), value)]}


@dataclass(frozen=True)
class PinnedExecutable:
    name: str
    identity: dict
    verification: dict
    paths: LocalPaths

    def run(self, arguments, *, timeout=60):
        current = verify_executable(self.name, paths=self.paths)
        if current.identity != self.identity:
            raise LocalError("executable-changed", "Provider registration differs from the planned identity",
                             "Re-register the executable and submit a fresh request.")
        try:
            result = subprocess.run([self.identity["path"], *arguments], check=True,
                                    capture_output=True, env=isolated_environment(), timeout=timeout)
        finally:
            after = verify_executable(self.name, paths=self.paths)
            if after.identity != self.identity:
                raise LocalError("executable-changed", "Provider registration changed during execution",
                                 "Re-register the executable and submit a fresh request.")
        return result


def register_executable(name: str, path: Path, *, paths: LocalPaths | None = None) -> PinnedExecutable:
    paths = paths or LocalPaths()
    try:
        _name(name)
        if not path.is_absolute():
            raise ValueError("registration requires an absolute executable path")
        path = path.resolve(strict=True)
        before = _facts(path)
        sha256 = file_digest(path)
        version = subprocess.run([str(path), "--version"], check=True, capture_output=True,
                                 env=isolated_environment(), timeout=10).stdout.decode("utf-8").strip()
        if not version or len(version) > 4096:
            raise ValueError("provider must report a bounded nonempty --version")
        if _facts(path) != before or file_digest(path) != sha256:
            raise ValueError("executable changed during registration")
        identity = {"schema": SCHEMA, "kind": "pinned-executable", "name": name,
                    "path": str(path), "sha256": sha256, "version": version}
        identity["identity_digest"] = digest(identity)
        with exclusive_lock(paths.executables / ".register.lock"):
            destination = contained(paths.executables, f"{name}.json")
            with tempfile.NamedTemporaryFile(dir=paths.executables, delete=False) as stream:
                temporary = Path(stream.name)
            try:
                write_json(temporary, identity)
                os.replace(temporary, destination)
            finally:
                temporary.unlink(missing_ok=True)
        return verify_executable(name, paths=paths, force=True)
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        raise LocalError("executable-invalid", "Executable could not be pinned or report --version",
                         "Re-register a regular executable by absolute path.") from exc


def verify_executable(name: str, *, paths: LocalPaths | None = None, force=False) -> PinnedExecutable:
    paths = paths or LocalPaths()
    recovery = "Re-register the executable with depose local runtime register and submit a fresh request."
    try:
        _name(name)
        identity = read_json(contained(paths.executables, f"{name}.json"))
    except FileNotFoundError as exc:
        raise LocalError("regions-unavailable", "Region executable is not registered", recovery) from exc
    except (OSError, ValueError) as exc:
        raise LocalError("executable-invalid", "Executable registration is invalid", recovery) from exc
    try:
        body = {key: value for key, value in identity.items() if key != "identity_digest"}
        if (identity["schema"] != SCHEMA or identity["kind"] != "pinned-executable"
                or identity["name"] != name or digest(body) != identity["identity_digest"]
                or not isinstance(identity["version"], str) or not identity["version"]):
            raise ValueError("invalid executable identity")
        path = Path(identity["path"])
        if not path.is_absolute():
            raise ValueError("executable path must be absolute")
        inventory = [{"path": str(path), "sha256": identity["sha256"]}]

        def rehash():
            if file_digest(path) != identity["sha256"]:
                raise ValueError("executable SHA-256 differs from registration")

        verification = verify_inventory(body, inventory, lambda: _facts(path), rehash,
            verification_dir=paths.verifications, use_cache=not force)
        return PinnedExecutable(name, identity, verification, paths)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise LocalError("executable-changed", "Executable bytes or identity differ from registration", recovery) from exc


def executable_status(paths: LocalPaths, *, force=False):
    rows = []
    for path in sorted(paths.executables.glob("*.json")):
        try:
            executable = verify_executable(path.stem, paths=paths, force=force)
            rows.append({"verified": True, "record": executable.identity, "verification": executable.verification})
        except LocalError as exc:
            rows.append({"verified": False, "name": path.stem, "error": exc.as_dict()})
    return rows
