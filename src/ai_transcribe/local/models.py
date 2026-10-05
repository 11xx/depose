from __future__ import annotations

import hashlib
import json
import os
import re
import secrets
import shutil
import stat
import tempfile
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from .assets import (
    HEX_DIGEST, MODEL_ACQUISITION, MODEL_MANIFEST, MODEL_SCHEMA, REVISION, LocalError, LocalPaths,
    contained, digest, exclusive_lock, file_digest, inventory, read_json,
    safe_relative, verify_files, write_json,
)


REQUIRED_FILES = {"model.bin", "config.json", "tokenizer.json", "preprocessor_config.json"}
VOCABULARIES = {"vocabulary.json", "vocabulary.txt"}
_DIRECTORY_FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC


@dataclass(frozen=True)
class RemoteFile:
    path: str
    size: int
    sha256: str | None = None
    git_blob: str | None = None


class ModelFetcher(Protocol):
    def files(self, repo: str, revision: str) -> list[RemoteFile]: ...

    def download(self, repo: str, revision: str, file: RemoteFile, target: Path) -> None: ...


class HubFetcher:
    """Anonymous, explicit downloads from an exact Hugging Face revision."""

    def files(self, repo: str, revision: str) -> list[RemoteFile]:
        url = f"https://huggingface.co/api/models/{urllib.parse.quote(repo, safe='/')}/revision/{revision}?blobs=true"
        with urllib.request.urlopen(url, timeout=60) as response:
            metadata = json.load(response)
        if metadata["sha"].lower() != revision:
            raise ValueError("repository revision mismatch")
        files = []
        for entry in metadata["siblings"]:
            lfs = entry.get("lfs")
            files.append(RemoteFile(entry["rfilename"], entry["size"],
                                    lfs["sha256"] if lfs else None,
                                    None if lfs else entry["blobId"]))
        return files

    def download(self, repo: str, revision: str, file: RemoteFile, target: Path) -> None:
        url = (f"https://huggingface.co/{urllib.parse.quote(repo, safe='/')}/resolve/"
               f"{revision}/{urllib.parse.quote(file.path, safe='/')}")
        with urllib.request.urlopen(url, timeout=60) as response, target.open("wb") as stream:
            shutil.copyfileobj(response, stream)


def _provenance(repo: str, revision: str) -> None:
    if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repo):
        raise ValueError("repo must be an owner/name identifier")
    if not REVISION.fullmatch(revision):
        raise ValueError("revision must be an exact 40-hex commit")


def _required(root: Path, paths: set[str]) -> None:
    missing = REQUIRED_FILES - paths
    if missing or not paths.intersection(VOCABULARIES):
        raise ValueError(f"missing model assets: {', '.join(sorted(missing)) or 'vocabulary'}")
    for name in REQUIRED_FILES | paths.intersection(VOCABULARIES):
        if contained(root, name).stat().st_size == 0:
            raise ValueError(f"empty model asset: {name}")
    tokenizer = read_json(contained(root, "tokenizer.json"))
    if not isinstance(tokenizer, dict) or not tokenizer:
        raise ValueError("tokenizer.json must contain a tokenizer object")


def _licenses(root: Path, files: list[dict]) -> list[dict[str, str]]:
    return [{"path": record["path"], "text": contained(root, record["path"]).read_text(encoding="utf-8")}
            for record in files
            if Path(record["path"]).name.lower().split(".")[0] in ("license", "licence", "copying")]


def build_manifest(root: Path, *, repo: str, revision: str) -> dict:
    """Observe a converted model's complete file inventory for offline import."""
    _provenance(repo, revision)
    files = inventory(root)
    _required(root, {record["path"] for record in files})
    return {"schema": MODEL_SCHEMA, "engine": "faster-whisper", "repo": repo,
            "revision": revision.lower(), "files": files, "licenses": _licenses(root, files)}


def check_manifest(root: Path, manifest: dict, expected_digest: str | None = None, *, use_cache: bool = False) -> str:
    if manifest["schema"] != MODEL_SCHEMA or manifest["engine"] != "faster-whisper":
        raise ValueError("unsupported model manifest")
    _provenance(manifest["repo"], manifest["revision"])
    actual = digest(manifest)
    if expected_digest is not None and actual != expected_digest:
        raise ValueError("model manifest digest mismatch")
    verify_files(root, manifest["files"], use_cache=use_cache)
    _required(root, {record["path"] for record in manifest["files"]})
    if _licenses(root, manifest["files"]) != manifest["licenses"]:
        raise ValueError("retained licence text mismatch")
    return actual


def _acquisition(root: Path) -> dict | None:
    path = contained(root, MODEL_ACQUISITION)
    if not path.exists():
        return None
    value = read_json(path)
    if (value.get("schema") != "ai-transcribe-model-acquisition/1"
            or value.get("method") not in ("hub-verified", "supplier-asserted")):
        raise ValueError("unsupported model acquisition record")
    return value


def _record_acquisition(root: Path, method: str) -> dict:
    value = {"schema": "ai-transcribe-model-acquisition/1", "method": method}
    with tempfile.NamedTemporaryFile(prefix=".acquisition-", dir=root, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        write_json(temporary, value)
        os.replace(temporary, root / MODEL_ACQUISITION)
        _sync_directory(root)
    finally:
        temporary.unlink(missing_ok=True)
    return value


def _sync_directory(path: Path) -> None:
    descriptor = os.open(path, _DIRECTORY_FLAGS)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _sync_model(root: Path) -> None:
    for directory, _, files in os.walk(root, topdown=False):
        descriptor = os.open(directory, _DIRECTORY_FLAGS)
        try:
            for name in files:
                file = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC,
                               dir_fd=descriptor)
                try:
                    if not stat.S_ISREG(os.fstat(file).st_mode):
                        raise ValueError("model asset must be a regular file")
                    os.fsync(file)
                finally:
                    os.close(file)
            os.fsync(descriptor)
        finally:
            os.close(descriptor)


def _publish(stage: Path, manifest: dict, paths: LocalPaths, name: str | None, method: str) -> dict:
    model_digest = check_manifest(stage, manifest)
    destination = paths.models / model_digest
    write_json(stage / MODEL_MANIFEST, manifest)
    acquisition = _record_acquisition(stage, method)
    _sync_model(stage)
    with exclusive_lock(paths.models / ".publish.lock"):
        if destination.exists() or destination.is_symlink():
            try:
                check_manifest(destination, read_json(contained(destination, MODEL_MANIFEST)), model_digest)
                existing = _acquisition(destination)
            except (OSError, ValueError, KeyError, TypeError):
                quarantine = paths.models / f".quarantine-{model_digest}-{secrets.token_hex(8)}"
                destination.rename(quarantine)
                _sync_directory(paths.models)
        if destination.exists():
            acquisition = (existing if existing and existing["method"] == "hub-verified"
                           else _record_acquisition(destination, method))
        else:
            stage.rename(destination)
            _sync_directory(paths.models)
    if name is not None:
        _set_name(paths, name, model_digest)
    return {"manifest_digest": model_digest, "path": str(destination), "manifest": manifest,
            "acquisition": acquisition}


def _set_name(paths: LocalPaths, name: str, model_digest: str) -> None:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}", name) or HEX_DIGEST.fullmatch(name):
        raise ValueError("friendly name must be 1-64 characters and not a manifest digest")
    with exclusive_lock(paths.config / ".model-names.lock"):
        record = read_json(paths.names) if paths.names.exists() else {"schema": MODEL_SCHEMA, "names": {}}
        record["names"][name] = model_digest
        with tempfile.NamedTemporaryFile(dir=paths.config, delete=False) as stream:
            temporary = Path(stream.name)
        try:
            write_json(temporary, record)
            os.replace(temporary, paths.names)
            _sync_directory(paths.config)
        finally:
            temporary.unlink(missing_ok=True)


def fetch_model(repo: str, revision: str, *, paths: LocalPaths | None = None,
                name: str | None = None, fetcher: ModelFetcher | None = None) -> dict:
    paths = paths or LocalPaths()
    recovery = f"ai-transcribe models fetch --engine faster-whisper --repo {repo} --revision {revision}"
    try:
        _provenance(repo, revision)
        revision = revision.lower()
        fetcher = fetcher or HubFetcher()
        paths.models.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".fetch-", dir=paths.models) as directory:
            stage = Path(directory)
            files = fetcher.files(repo, revision)
            names = [file.path for file in files]
            if len(names) != len(set(names)) or {MODEL_MANIFEST, MODEL_ACQUISITION}.intersection(names):
                raise ValueError("duplicate or reserved model file")
            for file in files:
                target = contained(stage, file.path)
                target.parent.mkdir(parents=True, exist_ok=True)
                fetcher.download(repo, revision, file, target)
                if target.stat().st_size != file.size:
                    raise ValueError(f"partial download: {file.path}")
                if file.sha256 is not None and file_digest(target) != file.sha256:
                    raise ValueError(f"download SHA-256 mismatch: {file.path}")
                if file.git_blob is not None:
                    content = target.read_bytes()
                    blob = hashlib.sha1(f"blob {len(content)}\0".encode() + content).hexdigest()
                    if blob != file.git_blob:
                        raise ValueError(f"download Git blob mismatch: {file.path}")
            manifest = build_manifest(stage, repo=repo, revision=revision)
            return _publish(stage, manifest, paths, name, "hub-verified")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise LocalError("model-not-verified", str(exc), recovery) from exc


def import_model(directory: Path, *, paths: LocalPaths | None = None, name: str | None = None) -> dict:
    paths = paths or LocalPaths()
    try:
        directory = directory.expanduser()
        manifest = read_json(contained(directory, MODEL_MANIFEST))
        check_manifest(directory, manifest)
        paths.models.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".import-", dir=paths.models) as temporary:
            stage = Path(temporary)
            for record in manifest["files"]:
                target = stage / safe_relative(record["path"])
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(contained(directory, record["path"]), target)
            return _publish(stage, manifest, paths, name, "supplier-asserted")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise LocalError("model-not-verified", str(exc), "ai-transcribe models import DIR") from exc


def resolve_model(selector: str, paths: LocalPaths) -> str:
    if HEX_DIGEST.fullmatch(selector):
        return selector
    try:
        record = read_json(paths.names)
        if record["schema"] != MODEL_SCHEMA:
            raise ValueError("unsupported model name map")
        result = record["names"][selector]
        if not HEX_DIGEST.fullmatch(result):
            raise ValueError("name does not reference a manifest digest")
        return result
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise LocalError("model-not-verified", f"no pinned manifest for {selector}",
                         "ai-transcribe models import DIR --name NAME") from exc


def verify_model(selector: str, *, paths: LocalPaths | None = None, force: bool = True) -> dict:
    paths = paths or LocalPaths()
    model_digest = resolve_model(selector, paths)
    root = paths.models / model_digest
    try:
        manifest = read_json(contained(root, MODEL_MANIFEST))
        check_manifest(root, manifest, model_digest, use_cache=not force)
        return {"manifest_digest": model_digest, "path": str(root), "manifest": manifest,
                "acquisition": _acquisition(root)}
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise LocalError("model-not-verified", str(exc), "ai-transcribe models import DIR") from exc


def model_status(paths: LocalPaths, *, force: bool = False) -> list[dict]:
    records = []
    for root in sorted(paths.models.glob("*")):
        if not HEX_DIGEST.fullmatch(root.name):
            continue
        try:
            records.append({"verified": True, **verify_model(root.name, paths=paths, force=force)})
        except LocalError as exc:
            records.append({"verified": False, "manifest_digest": root.name, "error": exc.as_dict()})
    return records
