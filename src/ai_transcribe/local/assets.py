from __future__ import annotations

import hashlib
import json
import os
import re
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from typing import Any


RUNTIME_SCHEMA = "ai-transcribe-local-runtime/1"
MODEL_SCHEMA = "ai-transcribe-model-manifest/1"
MODEL_MANIFEST = "model-manifest.json"
MODEL_ACQUISITION = "model-acquisition.json"
HEX_DIGEST = re.compile(r"[0-9a-f]{64}\Z")
REVISION = re.compile(r"[0-9a-fA-F]{40}\Z")


class LocalError(Exception):
    def __init__(self, code: str, detail: str, recovery: str):
        self.code = code
        self.detail = detail
        self.recovery = recovery
        super().__init__(f"{code}: {detail}; recovery: {recovery}")

    def as_dict(self) -> dict[str, str]:
        return {"code": self.code, "detail": self.detail, "recovery": self.recovery}


def canonical_bytes(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False).encode("utf-8")


def digest(value: Any) -> str:
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def file_digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path: Path, value: Any) -> None:
    with path.open("wb") as stream:
        stream.write(canonical_bytes(value) + b"\n")
        stream.flush()
        os.fsync(stream.fileno())


def read_json(path: Path) -> Any:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("asset record must be a JSON object")
    return value


def safe_relative(name: str) -> Path:
    if not isinstance(name, str) or not name or "\\" in name:
        raise ValueError("invalid asset path")
    path = Path(name)
    if path.is_absolute() or any(part in ("", ".", "..") for part in name.split("/")):
        raise ValueError("asset path must be a contained relative path")
    return path


def contained(root: Path, name: str) -> Path:
    path = root / safe_relative(name)
    for component in (path, *path.parents):
        if component == root:
            break
        if component.is_symlink():
            raise ValueError(f"symlink in asset path: {name}")
    if root.is_symlink():
        raise ValueError("asset root is a symlink")
    return path


def inventory(root: Path, *, runtime: bool = False) -> list[dict[str, Any]]:
    records = []
    for directory, dirs, files in os.walk(root, followlinks=False):
        base = Path(directory)
        links = [name for name in dirs if (base / name).is_symlink()]
        dirs[:] = [name for name in dirs if name not in links]
        for name in sorted(files + links):
            path = base / name
            relative = path.relative_to(root).as_posix()
            if relative in ({"runtime.json"} if runtime else {MODEL_MANIFEST, MODEL_ACQUISITION}):
                continue
            if path.is_symlink():
                if not runtime or not path.resolve().is_relative_to(root.resolve()):
                    raise ValueError(f"uncontained symlink: {relative}")
                records.append({"path": relative, "target": os.readlink(path)})
            elif path.is_file():
                records.append({"path": relative, "size": path.stat().st_size,
                                "sha256": file_digest(path)})
            else:
                raise ValueError(f"asset is not a regular file: {relative}")
    return sorted(records, key=lambda record: record["path"])


def _inventory_stamp(root: Path) -> tuple:
    def fail(error):
        raise error
    entries = [("", root)]
    for directory, dirs, files in os.walk(root, followlinks=False, onerror=fail):
        for name in dirs + files:
            path = Path(directory) / name
            entries.append((path.relative_to(root).as_posix(), path))
    facts = []
    for name, path in sorted(entries):
        value = path.lstat()
        facts.append((name, value.st_dev, value.st_ino, value.st_mode, value.st_size,
                      value.st_mtime_ns, value.st_ctime_ns))
    return tuple(facts)


@lru_cache(maxsize=64)
def _verified_inventory(root: str, records: bytes, runtime: bool, stamp: tuple) -> None:
    path = Path(root)
    if inventory(path, runtime=runtime) != json.loads(records):
        raise ValueError("asset inventory, size or SHA-256 mismatch")
    if _inventory_stamp(path) != stamp:
        raise ValueError("assets changed during verification")


def verify_files(root: Path, records: list[dict[str, Any]], *, runtime: bool = False,
                 use_cache: bool = False) -> None:
    if not records or len({record["path"] for record in records}) != len(records):
        raise ValueError("empty or duplicate asset inventory")
    for record in records:
        safe_relative(record["path"])
    if use_cache:
        stamp = _inventory_stamp(root)
        _verified_inventory(str(root.absolute()), canonical_bytes(records), runtime, stamp)
        if _inventory_stamp(root) != stamp:
            raise ValueError("assets changed during verification")
    else:
        _verified_inventory.cache_clear()
        if inventory(root, runtime=runtime) != records:
            raise ValueError("asset inventory, size or SHA-256 mismatch")


@contextmanager
def exclusive_lock(path: Path):
    import fcntl

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as stream:
        fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
        yield


class LocalPaths:
    def __init__(self, *, data: Path | None = None, cache: Path | None = None,
                 config: Path | None = None, hub: Path | None = None):
        self.data = data or Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local/share")) / "ai-transcribe"
        self.cache = cache or Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "ai-transcribe"
        self.config = config or Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config")) / "ai-transcribe"
        self.runtimes = self.data / "local/runtimes"
        self.models = self.cache / "models"
        self.names = self.config / "model-names.json"
        hf_home = Path(os.environ.get("HF_HOME", Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
                                     / "huggingface"))
        self.hub = hub or Path(os.environ.get("HF_HUB_CACHE", os.environ.get("HUGGINGFACE_HUB_CACHE", hf_home / "hub")))
