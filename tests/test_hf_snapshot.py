from __future__ import annotations

import hashlib
import json
import os
import wave
from pathlib import Path
from types import SimpleNamespace

import pytest

from ai_transcribe.local.assets import LocalError, LocalPaths, MODEL_MANIFEST, digest, read_json, write_json
from ai_transcribe.local.families import MODEL_PINS, REQUIRED
from ai_transcribe.local.licensing import apache_text, declaration, verify_declaration
from ai_transcribe.local.models import RemoteFile, build_manifest, check_manifest
from ai_transcribe.local.snapshot import borrow_snapshot
from ai_transcribe.local.models import model_status, verify_model
from test_local_assets import model_directory


@pytest.fixture
def snapshot(tmp_path):
    paths = LocalPaths(data=tmp_path / "data", cache=tmp_path / "owned", config=tmp_path / "config",
                       hub=tmp_path / "hub")
    engine = "cohere-transcribe"
    repo, revision = MODEL_PINS[engine]
    parent = paths.hub / ("models--" + repo.replace("/", "--"))
    root = parent / "snapshots" / revision
    root.mkdir(parents=True)
    (parent / "blobs").mkdir()
    content = {name: b"example bytes" for name in REQUIRED[engine]}
    content.update({"config.json": b'{"auto_map":{"AutoModel":"modeling_cohere_asr.Model"}}',
                    "tokenizer.json": b'{"model":{"type":"BPE"}}'})
    for name, body in content.items():
        blob = parent / "blobs" / hashlib.sha256(body).hexdigest()
        blob.write_bytes(body)
        (root / name).symlink_to(blob)
    card = b"---\nlicense: apache-2.0\n---\nExample model\n"

    class Fetcher:
        metadata = {"repo": repo, "revision": revision, "license": "apache-2.0"}

        def files(self, *args):
            return [RemoteFile(name, len(body), hashlib.sha256(body).hexdigest())
                    for name, body in {**content, "README.md": card}.items()]

        def download(self, repo, revision, file, target):
            assert file.path == "README.md"
            target.write_bytes(card)

    return paths, root, engine, repo, revision, Fetcher()


def register(snapshot):
    paths, root, engine, repo, revision, fetcher = snapshot
    return borrow_snapshot(repo, revision, engine=engine, paths=paths, name="example-model", fetcher=fetcher)


def test_registration_borrows_verified_bytes_and_separates_licence(snapshot):
    paths, root, *_ = snapshot
    originals = {path.name: path.resolve() for path in root.iterdir()}
    model = register(snapshot)
    assert Path(model["path"]) == root
    owned = paths.models / model["manifest_digest"]
    assert [path.name for path in owned.iterdir()] == [MODEL_MANIFEST]
    assert {path.name: path.resolve() for path in root.iterdir()} == originals
    assert model["verification"]["kind"] == "full-sha256"
    assert model["manifest"]["remote_code"]["modeling_cohere_asr.py"]
    license = model["manifest"]["licensing"]
    assert license["declared_spdx"] == "Apache-2.0"
    assert license["text_artifact"]["shipped_by_model_repository"] is False
    assert license["text_artifact"] == apache_text()[0]
    assert len(license["observations"]) == 2
    assert verify_model("example-model", paths=paths)["manifest_digest"] == model["manifest_digest"]


def test_registration_reuses_a_verified_cached_model_card(snapshot):
    paths, root, engine, repo, revision, fetcher = snapshot
    (root / "README.md").write_bytes(b"---\nlicense: apache-2.0\n---\nExample model\n")
    fetcher.download = lambda *args: pytest.fail("cached card was downloaded")
    assert register(snapshot)["manifest"]["licensing"]["status"] == "declared"


def test_redirected_repository_blob_directory_is_refused(snapshot, tmp_path):
    paths, root, *_ = snapshot
    blobs = root.parent.parent / "blobs"
    moved = paths.hub / "alternate-blobs"
    blobs.rename(moved)
    blobs.symlink_to(moved, target_is_directory=True)
    with pytest.raises(LocalError):
        register(snapshot)


@pytest.mark.parametrize("damage", ["changed", "missing", "escape", "extra", "relinked", "directory-link"])
def test_cached_observation_rejects_changed_snapshot(snapshot, tmp_path, damage):
    paths, root, *_ = snapshot
    register(snapshot)
    verify_model("example-model", paths=paths, force=False)
    file = root / "model.safetensors"
    if damage == "changed":
        file.write_bytes(b"changed bytes")
    elif damage == "missing":
        file.resolve().unlink()
    elif damage == "extra":
        (root / "unexpected.py").write_bytes(b"extra code")
    else:
        replacement = tmp_path / "replacement"
        replacement.write_bytes(file.read_bytes())
        if damage == "relinked":
            replacement = root.parent.parent / "blobs" / "alternate"
            replacement.write_bytes(file.read_bytes())
        if damage == "directory-link":
            (root / "extra").symlink_to(tmp_path, target_is_directory=True)
        else:
            file.unlink()
            file.symlink_to(replacement)
    with pytest.raises(LocalError) as error:
        verify_model("example-model", paths=paths, force=False)
    assert error.value.code == "model-not-verified"
    assert error.value.recovery


def test_borrowed_observations_and_preflight_reuse_inventory_hashes(snapshot, monkeypatch):
    from ai_transcribe.local import snapshot as storage
    from ai_transcribe.local.preflight import preflight
    from ai_transcribe.local.runtime import install_runtime
    from ai_transcribe.provider import ProviderPolicy, provider_list
    from test_local_assets import fake_installer
    paths, root, *_ = snapshot
    model = register(snapshot)
    install_runtime("cpu", paths=paths, engine="cohere-transcribe", installer=fake_installer)
    for record in paths.verifications.glob("*.json"):
        record.unlink()
    calls = []
    original = storage.file_digest
    def hashed(path):
        calls.append(path)
        return original(path)
    monkeypatch.setattr(storage, "file_digest", hashed)
    policy = ProviderPolicy(paths=paths, credentials={})
    provider_list(policy=policy)
    first = len(calls)
    assert first == len(model["manifest"]["files"])
    before = verify_model("example-model", paths=paths, force=False)["verification"]
    for _ in range(2):
        provider_list(policy=policy)
        preflight("cpu", model["manifest_digest"], paths=paths, engine="cohere-transcribe")
        assert model_status(paths)[0]["verified"]
    after = verify_model("example-model", paths=paths, force=False)["verification"]
    assert len(calls) == first
    assert before["hashed_at"] == after["hashed_at"] <= after["observed_at"]
    verify_model("example-model", paths=paths)
    assert len(calls) == 2 * first


def test_blob_edit_invalidates_cache_even_with_same_size_and_restored_mtime(snapshot):
    paths, root, *_ = snapshot
    register(snapshot)
    verify_model("example-model", paths=paths, force=False)
    link = root / "model.safetensors"
    link_stat, before = link.lstat(), link.stat()
    link.write_bytes(b"x" * before.st_size)
    os.utime(link.resolve(), ns=(before.st_atime_ns, before.st_mtime_ns))
    assert link.lstat() == link_stat
    assert link.stat().st_size == before.st_size and link.stat().st_mtime_ns == before.st_mtime_ns
    with pytest.raises(LocalError, match="SHA-256 mismatch"):
        verify_model("example-model", paths=paths, force=False)


@pytest.mark.parametrize("mutation", ["blob-replacement", "empty-directory", "permissions"])
def test_stat_changes_rehash_even_when_snapshot_bytes_match(snapshot, monkeypatch, mutation):
    from ai_transcribe.local import snapshot as storage
    paths, root, *_ = snapshot
    model = register(snapshot)
    verify_model("example-model", paths=paths, force=False)
    blob = (root / "model.safetensors").resolve()
    if mutation == "blob-replacement":
        replacement = blob.with_name("replacement")
        replacement.write_bytes(blob.read_bytes())
        replacement.replace(blob)
    elif mutation == "permissions":
        blob.chmod(0o600)
    else:
        (root / "empty").mkdir()
    calls = []
    original = storage.file_digest
    def hashed(path):
        calls.append(path)
        return original(path)
    monkeypatch.setattr(storage, "file_digest", hashed)
    assert verify_model("example-model", paths=paths, force=False)["manifest_digest"] == model["manifest_digest"]
    assert len(calls) == len(model["manifest"]["files"])


@pytest.mark.parametrize("command", [["local", "status", "--verify"], ["models", "verify"],
                                      ["models", "verify", "example-model"]])
def test_explicit_borrowed_verification_bypasses_and_invalidates_cache(snapshot, monkeypatch, capsys, command):
    from ai_transcribe.local.cli import main
    paths, root, *_ = snapshot
    register(snapshot)
    verify_model("example-model", paths=paths, force=False)
    monkeypatch.setattr("ai_transcribe.local.cli.LocalPaths", lambda: paths)
    monkeypatch.setattr("ai_transcribe.local.snapshot.file_digest", lambda path: "0" * 64)
    assert main(["local", "status"]) == 0
    assert json.loads(capsys.readouterr().out)["models"][0]["verified"]
    assert main(command) == (0 if command[0] == "local" else 1)
    output = capsys.readouterr()
    if len(command) == 3 and command[1] == "verify":
        assert json.loads(output.err)["error"]["code"] == "model-not-verified"
    else:
        value = json.loads(output.out)
        assert not (value["models"] if command[0] == "local" else value)[0]["verified"]
    assert not model_status(paths)[0]["verified"]


@pytest.mark.parametrize("mutation", ["blob", "inventory"])
def test_changes_during_snapshot_hashing_are_not_cached(snapshot, monkeypatch, mutation):
    from ai_transcribe.local import snapshot as storage
    paths, root, *_ = snapshot
    register(snapshot)
    for record in paths.verifications.glob("*.json"):
        record.unlink()
    blob = (root / "model.safetensors").resolve()
    changed, calls = [], []
    original = storage.file_digest
    def hashed(path):
        calls.append(path)
        result = original(path)
        if path == blob and not changed:
            changed.append(True)
            if mutation == "blob":
                blob.write_bytes(b"x" * blob.stat().st_size)
            else:
                (root / "empty").mkdir()
        return result
    monkeypatch.setattr(storage, "file_digest", hashed)
    with pytest.raises(LocalError, match="changed during verification"):
        verify_model("example-model", paths=paths, force=False)
    first = len(calls)
    if mutation == "blob":
        with pytest.raises(LocalError, match="SHA-256 mismatch"):
            verify_model("example-model", paths=paths, force=False)
    else:
        assert verify_model("example-model", paths=paths, force=False)["verification"]["verified"]
    assert len(calls) > first


@pytest.mark.parametrize("bad_hash", [False, True])
def test_worker_checks_persistent_borrowed_snapshot_before_load(snapshot, tmp_path, monkeypatch, bad_hash):
    from ai_transcribe.local import snapshot as storage, transformer_worker as worker
    paths, root, *_ = snapshot
    model = register(snapshot)
    verify_model("example-model", paths=paths, force=False)
    audio = tmp_path / "reference.wav"
    with wave.open(str(audio), "wb") as stream:
        stream.setparams((1, 2, 16000, 16000, "NONE", "not compressed"))
        stream.writeframes(b"\0" * 32000)
    request, output = tmp_path / "request.json", tmp_path / "output.jsonl"
    write_json(request, {"audio_path": str(audio), "language": "pt", "decoding": worker.COHERE_DECODING,
                         "chunks": [{"id": "example-window", "input_start": 0.0, "core_start": 0.0,
                                     "core_end": 1.0, "input_end": 1.0}]})
    calls = []
    original = storage.file_digest
    def hashed(path):
        calls.append(path)
        return "0" * 64 if bad_hash else original(path)
    if bad_hash:
        blob = (root / "model.safetensors").resolve()
        blob.chmod(blob.stat().st_mode ^ 0o100)
    def load(*args):
        assert not bad_hash and calls == []
        return SimpleNamespace(infer=lambda *args: {"text": "Example text", "raw": ["Example text"]})
    monkeypatch.setattr(storage, "file_digest", hashed)
    monkeypatch.setattr(worker, "load_backend", load)
    monkeypatch.setattr(worker, "read_window", lambda *args: [0.0])
    cache = tmp_path / "isolated-hub"
    cache.mkdir()
    result = worker.run_worker(request, output, model_path=root, model_manifest_digest=model["manifest_digest"],
        hub_cache=cache, device="cpu", compute_type="float32", approved_hub=paths.hub,
        manifest_path=Path(model["manifest_path"]), verification_dir=paths.verifications)
    assert result == (3 if bad_hash else 0)
    rows = [json.loads(line) for line in output.read_text().splitlines()]
    assert bool(calls) == bad_hash
    if bad_hash:
        assert rows[-1]["error"]["code"] == "model-not-verified"
        assert not any(row["record"] == "loaded" for row in rows)
    else:
        observation = next(row for row in rows if row["record"] == "model-verified")["verification"]
        assert observation["kind"] == "stat-matched-record"
        assert observation["hashed_at"] == model["verification"]["hashed_at"]


@pytest.mark.parametrize("damage", ["missing-required", "unlisted-required", "remote-code", "remote-hash"])
def test_registration_rejects_incomplete_or_unverified_files(snapshot, damage):
    paths, root, engine, repo, revision, fetcher = snapshot
    if damage == "missing-required":
        (root / "tokenizer.model").unlink()
    elif damage == "unlisted-required":
        files = fetcher.files
        fetcher.files = lambda *args: [row for row in files(*args) if row.path != "model.safetensors"]
    elif damage == "remote-code":
        (root / "config.json").write_bytes(b'{"auto_map":{"AutoModel":"unlisted.Model"}}')
    else:
        (root / "model.safetensors").write_bytes(b"altered weights")
    with pytest.raises(LocalError):
        register(snapshot)
    assert not paths.names.exists()


def test_licence_unknown_is_not_inferred_and_old_manifests_remain_valid(tmp_path):
    assert declaration("example/model", "a" * 40, None)["status"] == "unknown"
    root = model_directory(tmp_path)
    manifest = read_json(root / MODEL_MANIFEST)
    manifest.pop("licensing")
    assert check_manifest(root, manifest) == digest(manifest)
    card = b"---\nlicense: apache-2.0\n---\nExample\n"
    (root / "README.md").write_bytes(card)
    updated = build_manifest(root, repo="example/model", revision="a" * 40)
    assert updated["licensing"]["declared_spdx"] == "Apache-2.0"
    updated["licensing"]["observations"][0]["sha256"] = "0" * 64
    with pytest.raises(ValueError):
        verify_declaration(updated["licensing"], "example/model", "a" * 40)
