from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from ai_transcribe.local.assets import LocalError, LocalPaths, MODEL_MANIFEST, digest, read_json, write_json
from ai_transcribe.local.families import MODEL_PINS, REQUIRED
from ai_transcribe.local.licensing import apache_text, declaration, verify_declaration
from ai_transcribe.local.models import RemoteFile, build_manifest, check_manifest
from ai_transcribe.local.snapshot import borrow_snapshot
from ai_transcribe.local.models import verify_model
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
def test_launch_observation_rehashes_and_rejects_changed_snapshot(snapshot, tmp_path, damage):
    paths, root, *_ = snapshot
    register(snapshot)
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
