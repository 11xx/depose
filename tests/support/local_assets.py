from __future__ import annotations

import hashlib

import pytest

from ai_transcribe.local.assets import (
    MODEL_MANIFEST, LocalPaths, write_json,
)
from ai_transcribe.local.models import (
    RemoteFile, build_manifest,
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
