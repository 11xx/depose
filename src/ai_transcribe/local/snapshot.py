"""Read-only references to verified files in the standard Hugging Face cache."""
from __future__ import annotations

import hashlib
import json
import os
import stat
import tempfile
import time
from functools import lru_cache
from pathlib import Path

from .assets import MODEL_MANIFEST, MODEL_SCHEMA, LocalError, LocalPaths, _inventory_stamp, canonical_bytes, contained, digest, file_digest, read_json, safe_relative, write_json
from .families import MODEL_PINS
from .licensing import declaration, verify_declaration
from .models import HubFetcher, _provenance, _required, _set_name, _sync_directory, _sync_model


def snapshot_path(hub: Path, repo: str, revision: str) -> Path:
    _provenance(repo, revision)
    root = hub / ("models--" + repo.replace("/", "--")) / "snapshots" / revision
    for path in (root, root.parent, root.parent.parent, root.parent.parent / "blobs"):
        if path.is_symlink():
            raise ValueError("snapshot directories must not be symlinks")
    if not root.is_dir():
        raise ValueError("pinned Hugging Face snapshot is missing")
    return root


def resolve_blob(root: Path, name: str, hub: Path) -> Path:
    path = root / safe_relative(name)
    for parent in path.parents:
        if parent == root:
            break
        if parent.is_symlink():
            raise ValueError("snapshot file parent must not be a symlink")
    resolved = path.resolve(strict=True)
    if not resolved.is_relative_to(hub.resolve()) or not resolved.is_file():
        raise ValueError("snapshot blob escapes approved hub-cache root or is not a file")
    if path.is_symlink() and not resolved.is_relative_to((root.parent.parent / "blobs").resolve()):
        raise ValueError("snapshot symlink must resolve to its repository blob store")
    return resolved


def snapshot_inventory(root: Path, hub: Path) -> list[dict]:
    records = []

    def fail(error):
        raise error

    for directory, dirs, files in os.walk(root, followlinks=False, onerror=fail):
        if any((Path(directory) / name).is_symlink() for name in dirs):
            raise ValueError("snapshot directory symlink")
        for name in files:
            path = Path(directory) / name
            relative = path.relative_to(root).as_posix()
            blob = resolve_blob(root, relative, hub)
            before = blob.stat()
            sha256 = file_digest(blob)
            after = blob.stat()
            if ((before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns, before.st_ctime_ns)
                    != (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns)
                    or resolve_blob(root, relative, hub) != blob):
                raise ValueError("snapshot blob changed during verification")
            records.append({"path": relative, "size": before.st_size, "sha256": sha256,
                            "blob": blob.relative_to(hub.resolve()).as_posix()})
    return sorted(records, key=lambda row: row["path"])


def _snapshot_stamp(root: Path, hub: Path) -> tuple:
    entries = _inventory_stamp(root)
    blobs = []
    for name, _, _, mode, *_ in entries:
        if not name or stat.S_ISDIR(mode):
            continue
        blob = resolve_blob(root, name, hub)
        value = blob.stat()
        blobs.append((name, str(blob), value.st_dev, value.st_ino, value.st_mode, value.st_size,
                      value.st_mtime_ns, value.st_ctime_ns))
    return entries, tuple(blobs)


@lru_cache(maxsize=64)
def _verified_snapshot(root: str, hub: str, records: bytes, stamp: tuple) -> float:
    path, approved = Path(root), Path(hub)
    if snapshot_inventory(path, approved) != json.loads(records):
        raise ValueError("snapshot inventory, blob identity, size or SHA-256 mismatch")
    if _snapshot_stamp(path, approved) != stamp:
        raise ValueError("snapshot changed during verification")
    return time.time()


def _remote_identity(path: Path, remote) -> None:
    if path.stat().st_size != remote.size:
        raise ValueError(f"remote size mismatch: {remote.path}")
    if remote.sha256 is not None:
        if file_digest(path) != remote.sha256:
            raise ValueError(f"remote SHA-256 mismatch: {remote.path}")
    elif remote.git_blob is not None:
        content = path.read_bytes()
        if hashlib.sha1(f"blob {len(content)}\0".encode() + content).hexdigest() != remote.git_blob:
            raise ValueError(f"remote Git blob mismatch: {remote.path}")
    else:
        raise ValueError(f"remote file has no immutable identity: {remote.path}")


def verify_snapshot(manifest: dict, hub: Path, expected_digest: str, *, use_cache: bool = False) -> tuple[Path, dict]:
    if (manifest["schema"] != MODEL_SCHEMA or manifest["storage"] != {"kind": "borrowed-hf-snapshot"}
            or manifest["engine"] not in MODEL_PINS or digest(manifest) != expected_digest
            or (manifest["repo"], manifest["revision"]) != MODEL_PINS[manifest["engine"]]):
        raise ValueError("borrowed snapshot manifest identity mismatch")
    root = snapshot_path(hub, manifest["repo"], manifest["revision"])
    if not use_cache:
        _verified_snapshot.cache_clear()
    stamp = _snapshot_stamp(root, hub)
    hashed_at = _verified_snapshot(str(root.absolute()), str(hub.resolve()), canonical_bytes(manifest["files"]), stamp)
    if _snapshot_stamp(root, hub) != stamp:
        raise ValueError("snapshot changed during verification")
    _required(root, {row["path"] for row in manifest["files"]}, manifest["engine"],
              resolve=lambda directory, name: resolve_blob(directory, name, hub))
    if manifest["remote_code"] != {row["path"]: row["sha256"] for row in manifest["files"]
                                   if row["path"].endswith(".py")}:
        raise ValueError("remote-code identity mismatch")
    config = read_json(resolve_blob(root, "config.json", hub))
    for value in config.get("auto_map", {}).values():
        values = value if isinstance(value, list) else [value]
        for entry in values:
            if entry is not None and ("--" in entry or entry.split(".")[0] + ".py" not in manifest["remote_code"]):
                raise ValueError("remote-code module is not pinned in the snapshot")
    verify_declaration(manifest["licensing"], manifest["repo"], manifest["revision"])
    return root, {"kind": "full-sha256", "verified": True, "observed_at": time.time(), "hashed_at": hashed_at,
                  "manifest_digest": expected_digest, "storage_kind": "borrowed-hf-snapshot",
                  "file_count": len(manifest["files"])}


def verify_borrowed(owned: Path, manifest: dict, model_digest: str, paths: LocalPaths, *, use_cache: bool = False) -> dict:
    if {path.name for path in owned.iterdir()} != {MODEL_MANIFEST}:
        raise ValueError("borrowed registration contains unexpected files")
    root, observation = verify_snapshot(manifest, paths.hub, model_digest, use_cache=use_cache)
    return {"manifest_digest": model_digest, "path": str(root), "manifest_path": str(owned / MODEL_MANIFEST),
            "manifest": manifest, "acquisition": {"schema": "ai-transcribe-model-acquisition/1",
            "method": "hub-verified"}, "storage_kind": "borrowed-hf-snapshot", "verification": observation}


def borrow_snapshot(repo: str, revision: str, *, engine: str, paths: LocalPaths | None = None,
                    name: str | None = None, fetcher=None) -> dict:
    paths = paths or LocalPaths()
    try:
        if MODEL_PINS.get(engine) != (repo, revision):
            raise ValueError("borrowed family requires its immutable catalog revision")
        root = snapshot_path(paths.hub, repo, revision)
        files = snapshot_inventory(root, paths.hub)
        _required(root, {row["path"] for row in files}, engine,
                  resolve=lambda directory, filename: resolve_blob(directory, filename, paths.hub))
        fetcher = fetcher or HubFetcher()
        remote = {row.path: row for row in fetcher.files(repo, revision)}
        for row in files:
            _remote_identity(resolve_blob(root, row["path"], paths.hub), remote[row["path"]])
        paths.models.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".borrow-", dir=paths.models) as temporary:
            stage = Path(temporary)
            card = None
            if "README.md" in remote:
                if any(row["path"] == "README.md" for row in files):
                    card = resolve_blob(root, "README.md", paths.hub).read_bytes()
                else:
                    card_path = stage / "README.md"
                    fetcher.download(repo, revision, remote["README.md"], card_path)
                    _remote_identity(card_path, remote["README.md"])
                    card = card_path.read_bytes()
                    card_path.unlink()
            manifest = {"schema": MODEL_SCHEMA, "engine": engine, "repo": repo, "revision": revision,
                        "storage": {"kind": "borrowed-hf-snapshot"}, "files": files, "licenses": [],
                        "remote_code": {row["path"]: row["sha256"] for row in files if row["path"].endswith(".py")},
                        "licensing": declaration(repo, revision, card, getattr(fetcher, "metadata", None))}
            model_digest = digest(manifest)
            verify_snapshot(manifest, paths.hub, model_digest)
            write_json(stage / MODEL_MANIFEST, manifest)
            _sync_model(stage)
            destination = paths.models / model_digest
            if destination.exists():
                verify_borrowed(destination, read_json(contained(destination, MODEL_MANIFEST)), model_digest, paths)
            else:
                stage.rename(destination)
                _sync_directory(paths.models)
        if name is not None:
            _set_name(paths, name, model_digest)
        return verify_borrowed(destination, manifest, model_digest, paths)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise LocalError("model-not-verified", str(exc),
                         "Restore the complete pinned Hugging Face snapshot, then run ai-transcribe models borrow again.") from exc
