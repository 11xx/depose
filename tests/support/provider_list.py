from __future__ import annotations


import pytest

from ai_transcribe.local.assets import MODEL_MANIFEST, LocalPaths, write_json
from ai_transcribe.local.models import build_manifest, import_model
from ai_transcribe.local.runtime import install_runtime
from ai_transcribe.provider import ProviderBounds, ProviderPolicy, provider_list
from ai_transcribe.setups import resolve


@pytest.fixture
def policy(tmp_path):
    paths = LocalPaths(data=tmp_path / "data", cache=tmp_path / "cache", config=tmp_path / "config")
    return ProviderPolicy(resolve(call={"cloud.price_max_age_days": 30}), as_of="2026-10-05", paths=paths, credentials={"openai": True, "openrouter": True})


def fake_installer(root, lock, requirements):
    executable = root / "env/bin/python"
    executable.parent.mkdir(parents=True)
    executable.write_bytes(b"example executable")
    executable.chmod(0o700)
    return {"python_version": lock["python"]["version"], "versions": lock["distributions"],
            "python_path": "env/bin/python", "site_packages": "env/lib/python3.12/site-packages"}


def install_assets(policy, directory, *, profile="cuda", name="large-v3"):
    install_runtime(profile, paths=policy.paths, installer=fake_installer)
    root = directory / "supplied-model"
    root.mkdir()
    for filename, content in {
        "model.bin": b"example weights", "config.json": b'{"model_type":"Whisper"}',
        "tokenizer.json": b'{"model":{"type":"BPE"}}',
        "preprocessor_config.json": b'{"sampling_rate":16000}', "vocabulary.json": b'["example"]',
    }.items():
        (root / filename).write_bytes(content)
    write_json(root / MODEL_MANIFEST, build_manifest(root, repo="example/whisper-model", revision="a" * 40))
    return import_model(root, paths=policy.paths, name=name)


def rows(policy, *, duration=600):
    envelope = provider_list(policy, duration, bounds=ProviderBounds(100))
    return {row["id"]: row for row in envelope.data["routes"]}
