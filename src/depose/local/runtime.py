from __future__ import annotations

import os
import platform
import shutil
import subprocess
import tarfile
import tempfile
import urllib.request
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import Callable

from .assets import (
    HEX_DIGEST, RUNTIME_SCHEMA, LocalError, LocalPaths, contained, digest, exclusive_lock,
    file_digest, inventory, read_json, safe_relative, verify_files, write_json,
)
from .families import ENGINES, profiles


LOCKS = Path(__file__).parent / "locks"
# Last worker distributed under the ai_transcribe import. Its recorded files
# and lock are verified before launch just like those of the depose worker.
LEGACY_WORKER_DIGEST = "05d615774e7cc3b657050bad7ef97e637b2ea9398d65e711c6f11ea832d83443"


def worker_package(record: dict) -> str:
    return "ai_transcribe" if record["worker_digest"] == LEGACY_WORKER_DIGEST else "depose"
Installer = Callable[[Path, dict, Path], dict]


@contextmanager
def runtime_lock(root: Path, *, exclusive: bool = False):
    """Keep the stable sidecar inode locked for runtime use or maintenance."""
    import fcntl
    from ..pipeline.scratch import current

    read_only = current() is not None and not exclusive
    if not read_only:
        root.parent.mkdir(parents=True, exist_ok=True)
    try:
        lock_path = contained(root.parent, f".{root.name}.use.lock")
    except ValueError as exc:
        raise LocalError("runtime-invalid", str(exc), "Inspect the runtime usage lock path.") from exc
    try:
        stream = lock_path.open("r" if read_only else "a")
    except FileNotFoundError as exc:
        raise LocalError("engine-not-installed", "Runtime usage lock is missing",
                         "Verify the installed runtime before transcribing.") from exc
    with stream:
        try:
            mode = fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH
            fcntl.flock(stream.fileno(), mode | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise LocalError("runtime-in-use", f"runtime is in use: {root.name}",
                             "Unload the dictation model or stop the worker before maintaining this runtime.") from exc
        yield stream.fileno()


def load_lock(profile: str, *, locks: Path = LOCKS, engine: str = "faster-whisper") -> tuple[dict, str, Path]:
    if profile not in ("cpu", "cuda"):
        raise ValueError("profile must be cpu or cuda")
    if engine not in ENGINES:
        raise ValueError("unknown runtime family")
    if profile not in profiles(engine):
        raise ValueError(f"{engine} requires a CUDA runtime")
    lock = read_json(locks / f"{engine}-{profile}.json")
    if (lock["schema"] != RUNTIME_SCHEMA or lock["kind"] != "lock"
            or lock["engine"] != engine or lock["profile"] != profile):
        raise ValueError("unsupported runtime lock")
    requirements = contained(locks, lock["requirements"]["path"])
    if file_digest(requirements) != lock["requirements"]["sha256"]:
        raise ValueError("requirements lock SHA-256 mismatch")
    return lock, digest(lock), requirements


def isolated_environment() -> dict[str, str]:
    from ..pipeline.scratch import child_environment
    env = {key: value for key, value in os.environ.items()
           if not key.startswith(("PYTHON", "UV_", "PIP_", "HF_", "HUGGINGFACE_", "HUGGING_FACE_", "TRANSFORMERS_"))
           and not key.endswith(("_TOKEN", "_API_KEY", "_PASSWORD", "_SECRET"))
           and key not in ("VIRTUAL_ENV", "LD_LIBRARY_PATH")}
    env.update(ORT_DISABLE_TELEMETRY="1", HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", TRANSFORMERS_OFFLINE="1",
               PYTHONDONTWRITEBYTECODE="1")
    return child_environment(env, private_home=True)


def uv_installer(root: Path, lock: dict, requirements: Path) -> dict:
    """Install only hash-checked archives and wheels into the owned directory."""
    if platform.system() != "Linux" or platform.machine() != "x86_64":
        raise ValueError("runtime locks require Linux x86_64")
    if shutil.which("uv") is None:
        raise ValueError("uv is required to install the locked runtime")
    scratch = root / ".install"
    scratch.mkdir()
    archive = scratch / "python.tar.gz"
    python = lock["python"]
    with urllib.request.urlopen(python["url"], timeout=60) as response, archive.open("wb") as stream:
        shutil.copyfileobj(response, stream)
    if archive.stat().st_size != python["size"] or file_digest(archive) != python["sha256"]:
        raise ValueError("Python archive size or SHA-256 mismatch")
    with tarfile.open(archive, "r:gz") as bundle:
        bundle.extractall(root / "interpreter", filter="data")
    interpreter = root / "interpreter/python/bin/python3.12"
    env = isolated_environment()
    env["UV_CACHE_DIR"] = str(scratch / "cache")
    subprocess.run(["uv", "venv", "--no-config", "--no-python-downloads", "--python",
                    str(interpreter), str(root / "env")], check=True, env=env)
    executable = root / "env/bin/python"
    subprocess.run(["uv", "pip", "install", "--no-config", "--python", str(executable),
                    "--require-hashes", "--only-binary", ":all:", "--default-index",
                    "https://pypi.org/simple", "--index-strategy", "unsafe-best-match",
                    "-r", str(requirements)], check=True, env=env)
    probe = (
        "import importlib.metadata as m,json,platform,sysconfig;"
        f"names={list(lock['distributions'])!r};"
        "print(json.dumps({'python_version':platform.python_version(),"
        "'site_packages':sysconfig.get_path('purelib'),"
        "'versions':{name:m.version(name) for name in names}}))"
    )
    import json

    observed = json.loads(subprocess.check_output([str(executable), "-I", "-B", "-c", probe], env=env))
    site_packages = Path(observed.pop("site_packages"))
    observed["site_packages"] = site_packages.relative_to(root).as_posix()
    observed["python_path"] = executable.relative_to(root).as_posix()
    shutil.rmtree(scratch)
    return observed


# Modules executed inside the isolated local worker environment. Host-only
# command, admission, and installation modules stay outside the worker digest
# so UI or management edits do not invalidate verified runtimes.
WORKER_MODULES = (
    "__init__.py",
    "assets.py",
    "families.py",
    "fast_worker.py",
    "gpu.py",
    "hypotheses.py",
    "key_variables.py",
    "licensing.py",
    "models.py",
    "snapshot.py",
    "transformer_worker.py",
    "worker.py",
)


def _install_worker(root: Path, site_packages: str) -> None:
    package = root / safe_relative(site_packages) / "depose"
    package.mkdir(parents=True, exist_ok=True)
    (package / "__init__.py").write_text('"""Owned local transcription worker."""\n', encoding="utf-8")
    destination = package / "local"
    destination.mkdir()
    source_root = Path(__file__).parent
    for name in WORKER_MODULES:
        shutil.copyfile(source_root / name, destination / name)
    shutil.copytree(source_root / "licenses", destination / "licenses")


def _worker_digest() -> str:
    root = Path(__file__).parent
    sources = [*(root / name for name in WORKER_MODULES), *(root / "licenses").glob("*")]
    return digest({path.relative_to(root).as_posix(): file_digest(path) for path in sorted(sources)})


def _refresh_worker_in_place(root: Path, lock: dict, lock_digest: str, *,
                             verification_dir: Path | None = None) -> dict | None:
    """Refresh only the packaged worker when the locked environment is otherwise intact."""
    try:
        record = read_json(contained(root, "runtime.json"))
        identity = {key: value for key, value in record.items() if key != "identity_digest"}
        if (record["schema"] != RUNTIME_SCHEMA or record["kind"] != "installed"
                or record["lock_digest"] != lock_digest or record["lock"] != lock
                or record["identity_digest"] != digest(identity)
                or record["python_version"] != lock["python"]["version"]
                or record["versions"] != lock["distributions"]):
            return None
        executable = root / safe_relative(record["python_path"])
        if not executable.is_file() or not os.access(executable, os.X_OK):
            return None
        site_rel = safe_relative(record["site_packages"]).as_posix().rstrip("/")
        worker_prefixes = (f"{site_rel}/depose/", f"{site_rel}/ai_transcribe/")
        recorded_non_worker = [entry for entry in record["files"]
                               if not entry["path"].startswith(worker_prefixes)]
        actual_non_worker = [entry for entry in inventory(root, runtime=True)
                             if not entry["path"].startswith(worker_prefixes)]
        if actual_non_worker != recorded_non_worker:
            return None
    except (OSError, ValueError, KeyError, TypeError, LocalError):
        return None

    site_dir = root / site_rel
    depose_dir = site_dir / "depose"
    legacy_dir = site_dir / "ai_transcribe"
    runtime_json = root / "runtime.json"
    backup = Path(tempfile.mkdtemp(prefix=".worker-refresh-", dir=root.parent))
    try:
        if depose_dir.exists():
            depose_dir.rename(backup / "depose")
        if legacy_dir.exists():
            legacy_dir.rename(backup / "ai_transcribe")
        shutil.copyfile(runtime_json, backup / "runtime.json")
        _install_worker(root, record["site_packages"])
        worker_entries = [
            {**entry, "path": f"{site_rel}/depose/{entry['path']}"}
            for entry in inventory(depose_dir, runtime=True)
        ]
        updated = {
            **identity,
            "worker_digest": _worker_digest(),
            "files": sorted([*actual_non_worker, *worker_entries], key=lambda item: item["path"]),
        }
        updated["identity_digest"] = digest(updated)
        write_json(runtime_json, updated)
        result = _verify_root(root, lock, lock_digest, verification_dir=verification_dir)
        shutil.rmtree(backup)
        return result
    except BaseException:
        if depose_dir.exists():
            shutil.rmtree(depose_dir)
        if (backup / "depose").exists():
            (backup / "depose").rename(depose_dir)
        if (backup / "ai_transcribe").exists() and not legacy_dir.exists():
            (backup / "ai_transcribe").rename(legacy_dir)
        if (backup / "runtime.json").exists():
            shutil.copyfile(backup / "runtime.json", runtime_json)
        shutil.rmtree(backup, ignore_errors=True)
        return None


def install_runtime(profile: str, *, paths: LocalPaths | None = None,
                    installer: Installer = uv_installer, locks: Path = LOCKS,
                    engine: str = "faster-whisper") -> dict:
    paths = paths or LocalPaths()
    recovery = f"depose local runtime install {engine} --profile {profile}"
    try:
        lock, lock_digest, requirements = load_lock(profile, locks=locks, engine=engine)
        parent = paths.runtimes / engine
        root = parent / lock_digest
        with exclusive_lock(parent / ".install.lock"), runtime_lock(root, exclusive=True):
            backup = None
            if root.exists():
                try:
                    installed = verify_runtime(profile, paths=paths, locks=locks, force=True, engine=engine)
                    if worker_package(installed["record"]) == "depose":
                        return installed
                except LocalError:
                    pass
                refreshed = _refresh_worker_in_place(root, lock, lock_digest, verification_dir=paths.verifications)
                if refreshed is not None:
                    return refreshed
                backup = Path(tempfile.mkdtemp(prefix=".replaced-", dir=parent))
                backup.rmdir()
                root.rename(backup)
            root.mkdir()
            try:
                observed = installer(root, lock, requirements)
                if observed["python_version"] != lock["python"]["version"]:
                    raise ValueError("installed Python version mismatch")
                if observed["versions"] != lock["distributions"]:
                    raise ValueError("installed distribution versions mismatch")
                _install_worker(root, observed["site_packages"])
                record = {"schema": RUNTIME_SCHEMA, "kind": "installed", "lock": lock,
                          "lock_digest": lock_digest, "worker_digest": _worker_digest(),
                          **observed, "files": inventory(root, runtime=True)}
                record["identity_digest"] = digest(record)
                write_json(root / "runtime.json", record)
                result = _verify_root(root, lock, lock_digest, verification_dir=paths.verifications)
                if backup is not None:
                    shutil.rmtree(backup)
                return result
            except BaseException:
                shutil.rmtree(root)
                if backup is not None:
                    backup.rename(root)
                raise
    except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as exc:
        raise LocalError("engine-not-installed", str(exc), recovery) from exc


def _verify_root(root: Path, lock: dict, lock_digest: str, *, force: bool = False,
                 verification_dir: Path | None = None) -> dict:
    record = read_json(contained(root, "runtime.json"))
    identity = {key: value for key, value in record.items() if key != "identity_digest"}
    if record["schema"] != RUNTIME_SCHEMA or record["kind"] != "installed":
        raise ValueError("unsupported runtime identity")
    if record["lock_digest"] != lock_digest or record["lock"] != lock:
        raise ValueError("runtime lock identity mismatch")
    if record["identity_digest"] != digest(identity):
        raise ValueError("runtime identity digest mismatch")
    if record["worker_digest"] not in (LEGACY_WORKER_DIGEST, _worker_digest()):
        raise ValueError("runtime worker differs from packaged worker")
    if record["python_version"] != lock["python"]["version"] or record["versions"] != lock["distributions"]:
        raise ValueError("runtime versions differ from lock")
    observation = verify_files(root, record["files"], runtime=True, use_cache=not force,
                               verification_dir=verification_dir)
    executable = root / safe_relative(record["python_path"])
    if not executable.is_file() or not os.access(executable, os.X_OK):
        raise ValueError("runtime Python executable is missing")
    return {"path": str(root), "python": str(executable), "record": record,
            "verification": {**observation, "identity_digest": record["identity_digest"]}}


def verify_runtime(profile: str, *, paths: LocalPaths | None = None, locks: Path = LOCKS,
                   force: bool = False, engine: str = "faster-whisper") -> dict:
    paths = paths or LocalPaths()
    try:
        lock, lock_digest, _ = load_lock(profile, locks=locks, engine=engine)
        root = paths.runtimes / engine / lock_digest
        return _verify_root(root, lock, lock_digest, force=force, verification_dir=paths.verifications)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise LocalError("engine-not-installed", str(exc),
                         f"depose local runtime install {engine} --profile {profile}") from exc


def _current_selections(locks: Path, engine: str = "faster-whisper") -> dict[str, list[str]]:
    selections: dict[str, list[str]] = {}
    try:
        for profile in profiles(engine):
            _, lock_digest, _ = load_lock(profile, locks=locks, engine=engine)
            selections.setdefault(lock_digest, []).append(profile)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise LocalError("runtime-lock-invalid", str(exc),
                         "Restore the packaged runtime locks and requirements.") from exc
    return selections


def runtime_status(paths: LocalPaths, *, locks: Path = LOCKS, force: bool = False,
                   engine: str | None = None) -> list[dict]:
    if engine is None:
        return [row for family in ENGINES if (locks / f"{family}-cuda.json").exists()
                for row in runtime_status(paths, locks=locks, force=force, engine=family)]
    selections = _current_selections(locks, engine)
    records = []
    for root in sorted((paths.runtimes / engine).glob("*")):
        if not HEX_DIGEST.fullmatch(root.name):
            continue
        selection = {"lock_digest": root.name, "selected_by": selections.get(root.name, [])}
        try:
            installed = read_json(contained(root, "runtime.json"))
            record = _verify_root(root, installed["lock"], root.name, force=force, verification_dir=paths.verifications)
            if digest(installed["lock"]) != root.name:
                raise ValueError("runtime directory differs from lock digest")
            records.append({"verified": True, **selection, **record})
        except (OSError, ValueError, KeyError, TypeError) as exc:
            records.append({"verified": False, **selection, "path": str(root), "error": str(exc)})
    return records


def prune_runtimes(*, paths: LocalPaths | None = None, yes: bool = False, locks: Path = LOCKS,
                   engine: str = "faster-whisper") -> dict:
    """Remove unselected runtime directories only when every candidate is idle."""
    paths = paths or LocalPaths()
    selections = _current_selections(locks, engine)
    parent = paths.runtimes / engine
    result = {"dry_run": not yes, "runtimes": []}
    if not parent.exists():
        return result
    try:
        lock_path = contained(parent, ".install.lock")
    except ValueError as exc:
        raise LocalError("runtime-invalid", str(exc), "Inspect the runtime installation lock path.") from exc
    with exclusive_lock(lock_path), ExitStack() as leases:
        roots = [root for root in sorted(parent.iterdir())
                 if HEX_DIGEST.fullmatch(root.name) and root.name not in selections]
        for root in roots:
            if root.is_symlink() or not root.is_dir():
                raise LocalError("runtime-invalid", f"runtime is not a real directory: {root.name}",
                                 "Inspect the runtime directory before pruning.")
            leases.enter_context(runtime_lock(root, exclusive=True))
        for root in roots:
            if yes:
                shutil.rmtree(root)
            result["runtimes"].append({"lock_digest": root.name, "path": str(root), "removed": yes})
    return result
