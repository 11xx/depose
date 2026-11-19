from __future__ import annotations

import hashlib
import json
import math
import os
import re
import stat
import tempfile
import time
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Any


RUNTIME_SCHEMA = "ai-transcribe-local-runtime/1"
MODEL_SCHEMA = "ai-transcribe-model-manifest/1"
MODEL_MANIFEST = "model-manifest.json"
MODEL_ACQUISITION = "model-acquisition.json"
HEX_DIGEST = re.compile(r"[0-9a-f]{64}\Z")
REVISION = re.compile(r"[0-9a-fA-F]{40}\Z")
VERIFICATION_SCHEMA = "ai-transcribe-asset-verification/1"
verification_scratch = ContextVar("verification_scratch", default=None)
STAT_FIELDS = ["path", "device", "inode", "mode", "size", "mtime_ns", "ctime_ns"]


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


def stat_fact(name: str, value: os.stat_result) -> list:
    return [name, value.st_dev, value.st_ino, value.st_mode, value.st_size,
            value.st_mtime_ns, value.st_ctime_ns]


def _inventory_stamp(root: Path) -> list:
    facts = [stat_fact("", root.lstat())]
    directories = [("", str(root))]
    while directories:
        prefix, directory = directories.pop()
        with os.scandir(directory) as entries:
            for entry in entries:
                name = prefix + entry.name
                value = entry.stat(follow_symlinks=False)
                facts.append(stat_fact(name, value))
                if stat.S_ISDIR(value.st_mode):
                    directories.append((name + "/", entry.path))
    return sorted(facts)


def _read_verification(path: Path, identity: dict, inventory_digest: str, facts: dict, *,
                       preserve_atime: bool = False) -> dict | None:
    try:
        if preserve_atime:
            if not hasattr(os, "O_NOATIME"):
                return None
            fd = os.open(path, os.O_RDONLY | os.O_NOATIME | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC)
            with os.fdopen(fd, encoding="utf-8") as stream:
                if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                    return None
                record = json.load(stream)
            if not isinstance(record, dict):
                return None
        else:
            record = read_json(path)
        checksum = record.pop("record_digest")
        if (checksum != digest(record) or record["schema"] != VERIFICATION_SCHEMA
                or record["identity"] != identity or record["inventory_digest"] != inventory_digest
                or record["stat_fields"] != STAT_FIELDS or record["stat_facts"] != facts
                or record["hash_method"] != "sha256"
                or type(record["hashed_at"]) not in (int, float)
                or not math.isfinite(record["hashed_at"]) or record["hashed_at"] <= 0):
            return None
        for rows in record["stat_facts"].values():
            if any(not isinstance(row, list) or len(row) != len(STAT_FIELDS)
                   or not isinstance(row[0], str) or any(type(value) is not int for value in row[1:])
                   for row in rows):
                return None
        return record
    except (OSError, ValueError, KeyError, TypeError, OverflowError, RecursionError):
        return None


def _write_verification(path: Path, record: dict) -> None:
    with tempfile.NamedTemporaryFile(prefix=".verification-", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        write_json(temporary, {**record, "record_digest": digest(record)})
        os.replace(temporary, path)
        descriptor = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
    finally:
        temporary.unlink(missing_ok=True)


def verify_inventory(identity: dict, records: list, observe, rehash, *, verification_dir: Path | None,
                     use_cache: bool, changed_error: str = "assets changed during verification") -> dict:
    """Bind a full hash to complete stat facts, with serialized atomic publication."""
    inventory_digest = digest(records)
    filename = f"{digest(identity)}.json"
    scratch = verification_scratch.get() if verification_dir is not None else None
    installed = verification_dir / filename if scratch is not None else None
    writable = scratch if scratch is not None else verification_dir
    path = writable / filename if writable is not None else None

    def observation(record, kind):
        return {"kind": kind, "verified": True, "observed_at": time.time(),
                "hashed_at": record["hashed_at"], "hash_method": record["hash_method"],
                "inventory_digest": inventory_digest, "file_count": len(records)}

    def matched(facts):
        record = _read_verification(path, identity, inventory_digest, facts) if path and use_cache else None
        if record is None and installed is not None and use_cache:
            record = _read_verification(installed, identity, inventory_digest, facts, preserve_atime=True)
        if record is not None and observe() != facts:
            raise ValueError(changed_error)
        return record

    def verify_locked():
        facts = observe()
        record = matched(facts)
        if record is not None:
            return observation(record, "stat-matched-record")
        if path is not None:
            path.unlink(missing_ok=True)
        rehash()
        if observe() != facts:
            raise ValueError(changed_error)
        record = {"schema": VERIFICATION_SCHEMA, "identity": identity, "inventory_digest": inventory_digest,
                  "stat_fields": STAT_FIELDS, "stat_facts": facts, "hash_method": "sha256",
                  "hashed_at": time.time()}
        if path is not None:
            _write_verification(path, record)
        return observation(record, "full-sha256")

    if path is None:
        return verify_locked()
    if use_cache:
        record = matched(observe())
        if record is not None:
            return observation(record, "stat-matched-record")
    with exclusive_lock(path.with_suffix(".lock")):
        return verify_locked()


def verify_files(root: Path, records: list[dict[str, Any]], *, runtime: bool = False,
                 use_cache: bool = False, verification_dir: Path | None = None) -> dict:
    if not records or len({record["path"] for record in records}) != len(records):
        raise ValueError("empty or duplicate asset inventory")
    for record in records:
        safe_relative(record["path"])
    def rehash():
        if inventory(root, runtime=runtime) != records:
            raise ValueError("asset inventory, size or SHA-256 mismatch")
    return verify_inventory({"kind": "runtime" if runtime else "owned-model", "root": str(root.resolve())},
                            records, lambda: {"entries": _inventory_stamp(root)}, rehash,
                            verification_dir=verification_dir, use_cache=use_cache)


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
        self.executables = self.data / "local/executables"
        self.verifications = self.data / "local/verification"
        self.models = self.cache / "models"
        self.names = self.config / "model-names.json"
        hf_home = Path(os.environ.get("HF_HOME", Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
                                     / "huggingface"))
        self.hub = hub or Path(os.environ.get("HF_HUB_CACHE", os.environ.get("HUGGINGFACE_HUB_CACHE", hf_home / "hub")))
