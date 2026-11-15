from __future__ import annotations

import hashlib

import pytest

from ai_transcribe.local.assets import LocalPaths
from ai_transcribe.local.families import MODEL_PINS, REQUIRED
from ai_transcribe.local.models import RemoteFile
from ai_transcribe.local.snapshot import borrow_snapshot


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
