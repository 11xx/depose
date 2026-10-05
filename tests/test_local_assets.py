from __future__ import annotations

import hashlib
import json
import os
import shutil
import socket
from pathlib import Path

import pytest

from ai_transcribe.cli import main
from ai_transcribe.local.assets import (
    MODEL_ACQUISITION, MODEL_MANIFEST, LocalError, LocalPaths, digest, read_json, write_json,
)
from ai_transcribe.local.models import (
    RemoteFile, build_manifest, fetch_model, import_model, model_status, verify_model,
)
from ai_transcribe.local.preflight import preflight
from ai_transcribe.local.runtime import (
    LOCKS, install_runtime, load_lock, prune_runtimes, runtime_lock, runtime_status, verify_runtime,
)


REVISION = "a" * 40
REPO = "example/whisper-model"
MODEL_FILES = {
    "model.bin": b"example weights",
    "config.json": b'{"model_type":"Whisper"}',
    "tokenizer.json": b'{"model":{"type":"BPE"}}',
    "preprocessor_config.json": b'{"sampling_rate":16000}',
    "vocabulary.json": b'["example"]',
    "LICENSE": b"Example licence text\n",
}


@pytest.fixture
def paths(tmp_path):
    return LocalPaths(data=tmp_path / "data", cache=tmp_path / "cache", config=tmp_path / "config")


class FakeFetcher:
    def __init__(self, files=None):
        self.content = dict(MODEL_FILES if files is None else files)
        self.attempts = []

    def files(self, repo, revision):
        self.attempts.append((repo, revision))
        return [RemoteFile(name, len(content), hashlib.sha256(content).hexdigest())
                for name, content in self.content.items()]

    def download(self, repo, revision, file, target):
        self.attempts.append(file.path)
        target.write_bytes(self.content[file.path])


def fake_installer(root, lock, requirements):
    executable = root / "env/bin/python"
    executable.parent.mkdir(parents=True)
    executable.write_bytes(b"example executable")
    executable.chmod(0o700)
    return {"python_version": lock["python"]["version"], "versions": lock["distributions"],
            "python_path": "env/bin/python", "site_packages": "env/lib/python3.12/site-packages"}


def model_directory(tmp_path):
    root = tmp_path / "supplied-model"
    root.mkdir()
    for name, content in MODEL_FILES.items():
        (root / name).write_bytes(content)
    write_json(root / MODEL_MANIFEST, build_manifest(root, repo=REPO, revision=REVISION))
    return root


def asset_identity(value):
    return {key: item for key, item in value.items() if key != "verification"}


def test_fetch_pins_every_file_and_retains_licence(paths):
    fetcher = FakeFetcher()
    model = fetch_model(REPO, REVISION, paths=paths, name="example-model", fetcher=fetcher)
    manifest = model["manifest"]
    assert manifest["revision"] == REVISION
    assert {file["path"] for file in manifest["files"]} == set(MODEL_FILES)
    assert manifest["licenses"] == [{"path": "LICENSE", "text": "Example licence text\n"}]
    assert model["manifest_digest"] == digest(manifest)
    assert Path(model["path"]).name == digest(manifest)
    assert asset_identity(verify_model("example-model", paths=paths)) == model
    assert fetcher.attempts[0] == (REPO, REVISION)


@pytest.mark.parametrize("revision", ["main", "v1", "a" * 39, "z" * 40])
def test_fetch_rejects_moving_or_invalid_revision_without_network(paths, revision):
    fetcher = FakeFetcher()
    with pytest.raises(LocalError, match="40-hex"):
        fetch_model(REPO, revision, paths=paths, fetcher=fetcher)
    assert fetcher.attempts == []


@pytest.mark.parametrize("failure", ["digest", "partial", "exception"])
def test_failed_download_publishes_nothing(paths, failure):
    class BrokenFetcher(FakeFetcher):
        def download(self, repo, revision, file, target):
            if file.path == "tokenizer.json":
                if failure == "exception":
                    raise OSError("example download failure")
                content = self.content[file.path]
                target.write_bytes(content[:-1] if failure == "partial" else b"x" * len(content))
            else:
                super().download(repo, revision, file, target)

    with pytest.raises(LocalError) as error:
        fetch_model(REPO, REVISION, paths=paths, name="example-model", fetcher=BrokenFetcher())
    assert error.value.code == "model-not-verified"
    assert "models fetch" in error.value.recovery
    assert list(paths.models.iterdir()) == []
    assert not paths.names.exists()


def test_missing_tokenizer_refuses_even_with_local_weights(paths):
    files = {key: value for key, value in MODEL_FILES.items() if key != "tokenizer.json"}
    with pytest.raises(LocalError, match="missing model assets: tokenizer.json"):
        fetch_model(REPO, REVISION, paths=paths, fetcher=FakeFetcher(files))


def test_corrupt_publication_is_quarantined_and_fetch_recovers(paths):
    fetched = fetch_model(REPO, REVISION, paths=paths, fetcher=FakeFetcher(), name="example-model")
    root = Path(fetched["path"])
    (root / "model.bin").write_bytes(b"corrupt")
    repaired = fetch_model(REPO, REVISION, paths=paths, fetcher=FakeFetcher(), name="example-model")
    assert asset_identity(verify_model("example-model", paths=paths)) == repaired
    quarantine, = paths.models.glob(".quarantine-*")
    assert (quarantine / "model.bin").read_bytes() == b"corrupt"
    assert [asset_identity(row) for row in model_status(paths)] == [{"verified": True, **repaired}]


def test_model_files_are_synced_before_rename_and_parent_after(paths, monkeypatch):
    synced = set()
    events = []
    fsync, rename = os.fsync, Path.rename
    def sync(descriptor):
        stat = os.fstat(descriptor)
        synced.add((stat.st_dev, stat.st_ino))
        events.append(("sync", stat.st_ino))
        return fsync(descriptor)
    def publish(stage, target):
        for file in stage.rglob("*"):
            if file.is_file():
                stat = file.stat()
                assert (stat.st_dev, stat.st_ino) in synced
        events.append(("rename", stage.stat().st_ino))
        return rename(stage, target)
    monkeypatch.setattr(os, "fsync", sync)
    monkeypatch.setattr(Path, "rename", publish)
    fetch_model(REPO, REVISION, paths=paths, fetcher=FakeFetcher())
    index = next(i for i, event in enumerate(events) if event[0] == "rename")
    assert ("sync", paths.models.stat().st_ino) in events[index + 1:]


def test_model_sync_failure_publishes_no_directory_or_name(paths, monkeypatch):
    def fail(root):
        raise OSError("Example fsync failure")
    monkeypatch.setattr("ai_transcribe.local.models._sync_model", fail)
    with pytest.raises(LocalError):
        fetch_model(REPO, REVISION, paths=paths, fetcher=FakeFetcher(), name="example-model")
    assert not list(paths.models.glob("[0-9a-f]*"))
    assert not paths.names.exists()


def test_import_requires_manifest_and_preserves_source(paths, tmp_path):
    root = model_directory(tmp_path)
    original = {path.name: path.read_bytes() for path in root.iterdir()}
    imported = import_model(root, paths=paths)
    assert {path.name: path.read_bytes() for path in root.iterdir()} == original
    assert asset_identity(verify_model(imported["manifest_digest"], paths=paths)) == imported
    assert import_model(root, paths=paths) == imported


def test_acquisition_is_outside_digest_and_import_cannot_assert_hub_verification(paths, tmp_path):
    root = model_directory(tmp_path)
    write_json(root / MODEL_ACQUISITION, {"schema": "ai-transcribe-model-acquisition/1", "method": "hub-verified"})
    imported = import_model(root, paths=paths)
    assert imported["acquisition"]["method"] == "supplier-asserted"
    assert build_manifest(root, repo=REPO, revision=REVISION) == imported["manifest"]
    fetched = fetch_model(REPO, REVISION, paths=paths, fetcher=FakeFetcher())
    assert fetched["manifest_digest"] == imported["manifest_digest"]
    assert fetched["acquisition"]["method"] == "hub-verified"
    assert import_model(root, paths=paths)["acquisition"] == fetched["acquisition"]
    (Path(fetched["path"]) / MODEL_ACQUISITION).unlink()
    assert verify_model(fetched["manifest_digest"], paths=paths)["acquisition"] is None


@pytest.mark.parametrize("asset", ["model.bin", "tokenizer.json", MODEL_MANIFEST])
def test_import_detects_corruption_before_copy(paths, tmp_path, asset):
    root = model_directory(tmp_path)
    (root / asset).write_bytes(b"corrupt")
    with pytest.raises(LocalError):
        import_model(root, paths=paths)
    assert not paths.models.exists()


def test_import_refuses_symlink_and_escape(paths, tmp_path):
    root = model_directory(tmp_path)
    (root / "tokenizer.json").unlink()
    (root / "tokenizer.json").symlink_to(tmp_path / "outside")
    with pytest.raises(LocalError, match="symlink"):
        import_model(root, paths=paths)
    manifest = read_json(root / MODEL_MANIFEST)
    manifest["files"][0]["path"] = "../outside"
    write_json(root / MODEL_MANIFEST, manifest)
    with pytest.raises(LocalError, match="contained"):
        import_model(root, paths=paths)


@pytest.mark.parametrize("profile", ["cpu", "cuda"])
def test_install_records_owned_identity_and_is_idempotent(paths, profile):
    calls = []

    def installer(*args):
        calls.append(args)
        return fake_installer(*args)

    result = install_runtime(profile, paths=paths, installer=installer)
    lock, lock_digest, requirements = load_lock(profile)
    assert Path(result["path"]) == paths.runtimes / "faster-whisper" / lock_digest
    assert result["record"]["versions"] == lock["distributions"]
    assert requirements.read_text().count("--hash=sha256:") >= len(lock["distributions"])
    package = Path(result["path"]) / result["record"]["site_packages"] / "ai_transcribe/local"
    assert (package / "__init__.py").is_file()
    assert asset_identity(verify_runtime(profile, paths=paths)) == asset_identity(result)
    assert asset_identity(install_runtime(profile, paths=paths, installer=installer)) == asset_identity(result)
    assert len(calls) == 1


def test_failed_install_is_unavailable_and_can_be_retried(paths):
    def failing(root, lock, requirements):
        (root / "partial").write_text("partial install")
        raise OSError("example install failure")

    with pytest.raises(LocalError, match="engine-not-installed"):
        install_runtime("cpu", paths=paths, installer=failing)
    assert runtime_status(paths) == []
    with pytest.raises(LocalError, match="engine-not-installed"):
        verify_runtime("cpu", paths=paths)
    assert install_runtime("cpu", paths=paths, installer=fake_installer)


def test_runtime_corruption_refuses_preflight_and_install_repairs(paths):
    installed = install_runtime("cpu", paths=paths, installer=fake_installer)
    Path(installed["python"]).write_bytes(b"corrupt executable")
    with pytest.raises(LocalError, match="engine-not-installed") as error:
        verify_runtime("cpu", paths=paths)
    assert "local install faster-whisper --profile cpu" in error.value.recovery
    assert not runtime_status(paths)[0]["verified"]
    install_runtime("cpu", paths=paths, installer=fake_installer)
    assert runtime_status(paths)[0]["verified"]


def test_failed_repair_retains_prior_assets(paths):
    installed = install_runtime("cpu", paths=paths, installer=fake_installer)
    Path(installed["python"]).write_bytes(b"corrupt executable")

    def failing(*args):
        raise OSError("example repair failure")

    with pytest.raises(LocalError):
        install_runtime("cpu", paths=paths, installer=failing)
    assert Path(installed["python"]).read_bytes() == b"corrupt executable"


def test_packaged_worker_drift_refuses_assets_and_reinstall_repairs(paths, monkeypatch):
    installed = install_runtime("cpu", paths=paths, installer=fake_installer)
    model = fetch_model(REPO, REVISION, paths=paths, fetcher=FakeFetcher())
    monkeypatch.setattr("ai_transcribe.local.runtime._worker_digest", lambda: "b" * 64)
    with pytest.raises(LocalError, match="packaged worker") as error:
        preflight("cpu", model["manifest_digest"], paths=paths)
    assert error.value.code == "engine-not-installed"
    assert "local install" in error.value.recovery
    assert not runtime_status(paths)[0]["verified"]
    repaired = install_runtime("cpu", paths=paths, installer=fake_installer)
    assert repaired["path"] == installed["path"]
    assert repaired["record"]["worker_digest"] == "b" * 64
    assert asset_identity(preflight("cpu", model["manifest_digest"], paths=paths).runtime) == asset_identity(repaired)


def test_lock_hash_mismatch_never_calls_installer(paths, tmp_path):
    from ai_transcribe.local.runtime import LOCKS
    import shutil

    locks = tmp_path / "locks"
    shutil.copytree(LOCKS, locks)
    (locks / "faster-whisper-cpu.txt").write_text("altered requirements")
    calls = []
    with pytest.raises(LocalError, match="lock SHA-256 mismatch"):
        install_runtime("cpu", paths=paths, locks=locks, installer=lambda *args: calls.append(args))
    assert calls == []


def test_preflight_is_offline_for_success_missing_and_corrupt_assets(paths, monkeypatch):
    install_runtime("cpu", paths=paths, installer=fake_installer)
    fetched = fetch_model(REPO, REVISION, paths=paths, fetcher=FakeFetcher())
    attempts = []

    def forbidden(*args, **kwargs):
        attempts.append(args)
        raise AssertionError("network forbidden")

    monkeypatch.setattr(socket, "create_connection", forbidden)
    monkeypatch.setattr("urllib.request.urlopen", forbidden)
    assets = preflight("cpu", fetched["manifest_digest"], paths=paths)
    assert assets.model_path == Path(fetched["path"])
    with pytest.raises(LocalError, match="engine-not-installed"):
        preflight("cuda", fetched["manifest_digest"], paths=paths)
    with pytest.raises(LocalError, match="model-not-verified"):
        preflight("cpu", "b" * 64, paths=paths)
    (assets.model_path / "tokenizer.json").unlink()
    with pytest.raises(LocalError, match="model-not-verified"):
        preflight("cpu", fetched["manifest_digest"], paths=paths)
    assert not model_status(paths)[0]["verified"]
    assert attempts == []


def test_preflight_checks_tokenizer_even_if_manifest_inventory_omits_it(paths):
    install_runtime("cpu", paths=paths, installer=fake_installer)
    fetched = fetch_model(REPO, REVISION, paths=paths, fetcher=FakeFetcher())
    root = Path(fetched["path"])
    (root / "tokenizer.json").unlink()
    manifest = fetched["manifest"]
    manifest["files"] = [record for record in manifest["files"] if record["path"] != "tokenizer.json"]
    modified = paths.models / digest(manifest)
    root.rename(modified)
    write_json(modified / MODEL_MANIFEST, manifest)
    with pytest.raises(LocalError, match="tokenizer.json"):
        preflight("cpu", modified.name, paths=paths)


def test_observations_and_preflight_reuse_inventory_hashes(paths, monkeypatch):
    from ai_transcribe.local import assets
    from ai_transcribe.provider import ProviderPolicy, provider_list
    install_runtime("cpu", paths=paths, installer=fake_installer)
    model = fetch_model(REPO, REVISION, paths=paths, fetcher=FakeFetcher(), name="large-v3")
    calls = []
    original = assets.file_digest
    def hashed(path):
        calls.append(path)
        return original(path)
    monkeypatch.setattr(assets, "file_digest", hashed)
    policy = ProviderPolicy(paths=paths, credentials={})
    provider_list(policy=policy)
    first = len(calls)
    assert first == 0
    for _ in range(2):
        provider_list(policy=policy)
        preflight("cpu", model["manifest_digest"], paths=paths)
    assert len(calls) == first
    runtime_status(paths, force=True)
    model_status(paths, force=True)
    assert len(calls) > first


@pytest.mark.parametrize("asset", ["runtime", "model"])
@pytest.mark.parametrize("mutation", ["rewrite", "extra", "missing", "symlink"])
def test_cached_inventory_invalidates_on_asset_changes(paths, tmp_path, asset, mutation):
    installed = install_runtime("cpu", paths=paths, installer=fake_installer)
    model = fetch_model(REPO, REVISION, paths=paths, fetcher=FakeFetcher())
    assert runtime_status(paths)[0]["verified"] and model_status(paths)[0]["verified"]
    root = Path(installed["path"] if asset == "runtime" else model["path"])
    target = Path(installed["python"]) if asset == "runtime" else root / "model.bin"
    if mutation == "rewrite":
        before = target.stat()
        target.write_bytes(b"x" * before.st_size)
        os.utime(target, ns=(before.st_atime_ns, before.st_mtime_ns))
    elif mutation == "extra":
        (root / "extra.bin").write_bytes(b"Example extra file")
    elif mutation == "missing":
        target.unlink()
    else:
        outside = tmp_path / "outside.bin"
        outside.write_bytes(target.read_bytes())
        target.unlink()
        target.symlink_to(outside)
    status = runtime_status(paths) if asset == "runtime" else model_status(paths)
    assert not status[0]["verified"]


def test_explicit_cli_verification_bypasses_successful_cache(paths, monkeypatch, capsys):
    install_runtime("cpu", paths=paths, installer=fake_installer)
    fetch_model(REPO, REVISION, paths=paths, fetcher=FakeFetcher(), name="example-model")
    assert runtime_status(paths)[0]["verified"] and model_status(paths)[0]["verified"]
    monkeypatch.setattr("ai_transcribe.local.cli.LocalPaths", lambda: paths)
    monkeypatch.setattr("ai_transcribe.local.assets.file_digest", lambda path: "0" * 64)
    assert main(["local", "status"]) == 0
    cached = json.loads(capsys.readouterr().out)
    assert cached["runtimes"][0]["verified"] and cached["models"][0]["verified"]
    assert main(["local", "status", "--verify"]) == 0
    fresh = json.loads(capsys.readouterr().out)
    assert not fresh["runtimes"][0]["verified"] and not fresh["models"][0]["verified"]
    assert main(["models", "verify"]) == 1
    assert not json.loads(capsys.readouterr().out)[0]["verified"]
    assert main(["local", "status"]) == 0
    refreshed = json.loads(capsys.readouterr().out)
    assert not refreshed["runtimes"][0]["verified"] and not refreshed["models"][0]["verified"]


def test_inventory_changed_during_hash_is_never_cached_as_verified(paths, monkeypatch):
    from ai_transcribe.local import assets
    model = fetch_model(REPO, REVISION, paths=paths, fetcher=FakeFetcher())
    for record in paths.verifications.glob("*.json"):
        record.unlink()
    original = assets.file_digest
    changed = False
    def hashed(path):
        nonlocal changed
        result = original(path)
        if path.name == "model.bin" and not changed:
            changed = True
            path.write_bytes(b"x" * path.stat().st_size)
        return result
    monkeypatch.setattr(assets, "file_digest", hashed)
    with pytest.raises(LocalError, match="changed during verification"):
        verify_model(model["manifest_digest"], paths=paths, force=False)
    with pytest.raises(LocalError, match="SHA-256 mismatch"):
        verify_model(model["manifest_digest"], paths=paths, force=False)


def test_asset_cli_dispatch_leaves_transcription_path_unused(paths, monkeypatch, capsys):
    monkeypatch.setattr("ai_transcribe.local.cli.LocalPaths", lambda: paths)
    monkeypatch.setattr("ai_transcribe.cli.run_everyday", lambda args: pytest.fail("transcription dispatched"))
    assert main(["local", "status"]) == 0
    assert json.loads(capsys.readouterr().out) == {"models": [], "runtimes": [], "executables": []}
    assert main(["models", "verify", "example-model"]) == 1
    assert json.loads(capsys.readouterr().err)["error"]["code"] == "model-not-verified"


def test_cli_import_and_verify(paths, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr("ai_transcribe.local.cli.LocalPaths", lambda: paths)
    root = model_directory(tmp_path)
    assert main(["models", "import", str(root), "--name", "example-model"]) == 0
    model = json.loads(capsys.readouterr().out)
    assert main(["models", "verify", "example-model"]) == 0
    assert asset_identity(json.loads(capsys.readouterr().out)) == model
    (Path(model["path"]) / "model.bin").unlink()
    assert main(["models", "verify"]) == 1
    assert not json.loads(capsys.readouterr().out)[0]["verified"]


@pytest.mark.parametrize("profile", ["cpu", "cuda"])
def test_cli_install_summary_and_full_identity(paths, monkeypatch, capsys, profile):
    monkeypatch.setattr("ai_transcribe.local.cli.LocalPaths", lambda: paths)
    monkeypatch.setattr("ai_transcribe.local.cli.install_runtime",
                        lambda profile, paths, engine: install_runtime(profile, paths=paths, engine=engine, installer=fake_installer))
    arguments = ["local", "install", "faster-whisper", "--profile", profile]
    assert main(arguments) == 0
    summary = json.loads(capsys.readouterr().out)
    _, lock_digest, _ = load_lock(profile)
    root = paths.runtimes / "faster-whisper" / lock_digest
    assert summary == {"engine": "faster-whisper", "profile": profile, "lock_digest": lock_digest,
                       "path": str(root), "verified": True}
    assert main([*arguments, "--json"]) == 0
    assert json.loads(capsys.readouterr().out) == read_json(root / "runtime.json")


def test_status_reports_current_lock_selection_even_when_invalid(paths, tmp_path):
    cpu = install_runtime("cpu", paths=paths, installer=fake_installer)
    cuda = install_runtime("cuda", paths=paths, installer=fake_installer)
    locks = tmp_path / "locks"
    shutil.copytree(LOCKS, locks)
    lock_path = locks / "faster-whisper-cpu.json"
    lock = read_json(lock_path)
    lock["python"]["version"] = "3.12.16"
    write_json(lock_path, lock)
    current = install_runtime("cpu", paths=paths, locks=locks, installer=fake_installer)
    Path(current["python"]).write_bytes(b"corrupt executable")
    statuses = {record["path"]: record for record in runtime_status(paths, locks=locks)}
    assert statuses[cpu["path"]]["selected_by"] == []
    assert statuses[cuda["path"]]["selected_by"] == ["cuda"]
    assert statuses[current["path"]]["selected_by"] == ["cpu"]
    assert not statuses[current["path"]]["verified"]
    assert statuses[current["path"]]["lock_digest"] == current["record"]["lock_digest"]


def test_prune_dry_run_then_removes_only_unselected_runtimes(paths, tmp_path):
    old = install_runtime("cpu", paths=paths, installer=fake_installer)
    cuda = install_runtime("cuda", paths=paths, installer=fake_installer)
    locks = tmp_path / "locks"
    shutil.copytree(LOCKS, locks)
    lock_path = locks / "faster-whisper-cpu.json"
    lock = read_json(lock_path)
    lock["python"]["version"] = "3.12.16"
    write_json(lock_path, lock)
    current = install_runtime("cpu", paths=paths, locks=locks, installer=fake_installer)
    Path(old["python"]).write_bytes(b"corrupt superseded runtime")
    Path(current["python"]).write_bytes(b"corrupt selected runtime")
    unrelated = paths.runtimes / "faster-whisper" / ".replaced-example"
    unrelated.mkdir()

    candidate = {"lock_digest": old["record"]["lock_digest"], "path": old["path"], "removed": False}
    assert prune_runtimes(paths=paths, locks=locks) == {"dry_run": True, "runtimes": [candidate]}
    assert Path(old["path"]).is_dir()
    assert prune_runtimes(paths=paths, locks=locks, yes=True) == {
        "dry_run": False, "runtimes": [{**candidate, "removed": True}],
    }
    assert not Path(old["path"]).exists()
    assert Path(current["path"]).is_dir() and Path(cuda["path"]).is_dir()
    assert unrelated.is_dir()
    assert prune_runtimes(paths=paths, locks=locks, yes=True)["runtimes"] == []


@pytest.mark.parametrize("yes", [False, True])
def test_prune_refuses_all_candidates_when_one_is_in_use(paths, yes):
    parent = paths.runtimes / "faster-whisper"
    idle, busy = parent / ("a" * 64), parent / ("b" * 64)
    idle.mkdir(parents=True)
    busy.mkdir()
    with runtime_lock(busy):
        with pytest.raises(LocalError) as error:
            prune_runtimes(paths=paths, yes=yes)
        assert error.value.code == "runtime-in-use"
        assert idle.is_dir() and busy.is_dir()
    assert len(prune_runtimes(paths=paths, yes=True)["runtimes"]) == 2


def test_prune_refuses_invalid_current_locks_before_deleting(paths, tmp_path):
    candidate = paths.runtimes / "faster-whisper" / ("b" * 64)
    candidate.mkdir(parents=True)
    locks = tmp_path / "locks"
    shutil.copytree(LOCKS, locks)
    (locks / "faster-whisper-cpu.txt").write_text("corrupt requirements")
    with pytest.raises(LocalError) as error:
        prune_runtimes(paths=paths, locks=locks, yes=True)
    assert error.value.code == "runtime-lock-invalid"
    assert candidate.is_dir()


def test_prune_refuses_symlink_candidates(paths, tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    sentinel = outside / "sentinel"
    sentinel.write_text("retain")
    parent = paths.runtimes / "faster-whisper"
    parent.mkdir(parents=True)
    candidate = parent / ("b" * 64)
    candidate.symlink_to(outside, target_is_directory=True)
    with pytest.raises(LocalError, match="not a real directory"):
        prune_runtimes(paths=paths, yes=True)
    assert candidate.is_symlink() and sentinel.read_text() == "retain"


def test_install_refuses_runtime_held_by_worker(paths):
    installed = install_runtime("cpu", paths=paths, installer=fake_installer)
    with runtime_lock(Path(installed["path"])):
        with pytest.raises(LocalError) as error:
            install_runtime("cpu", paths=paths, installer=lambda *args: pytest.fail("installed"))
        assert error.value.code == "runtime-in-use"
        assert asset_identity(verify_runtime("cpu", paths=paths)) == asset_identity(installed)


def test_cli_prune_requires_yes_and_reports_in_use(paths, monkeypatch, capsys):
    monkeypatch.setattr("ai_transcribe.local.cli.LocalPaths", lambda: paths)
    root = paths.runtimes / "faster-whisper" / ("b" * 64)
    root.mkdir(parents=True)
    assert main(["local", "prune"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["dry_run"] and not result["runtimes"][0]["removed"]
    assert root.is_dir()
    with runtime_lock(root):
        assert main(["local", "prune", "--yes"]) == 1
        assert json.loads(capsys.readouterr().err)["error"]["code"] == "runtime-in-use"
        assert root.is_dir()
    assert main(["local", "prune", "--yes"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert not result["dry_run"] and result["runtimes"][0]["removed"]
    assert not root.exists()


def test_prune_with_no_runtimes_does_not_create_directories(paths):
    assert prune_runtimes(paths=paths) == {"dry_run": True, "runtimes": []}
    assert not paths.runtimes.exists()
