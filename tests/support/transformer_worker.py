from __future__ import annotations

import json
import wave

import numpy as np
import pytest

from ai_transcribe.local import transformer_worker as worker
from ai_transcribe.local.assets import MODEL_MANIFEST, write_json
from ai_transcribe.local.families import MODEL_PINS, REQUIRED
from ai_transcribe.local.models import build_manifest


def model(tmp_path, engine="cohere-transcribe"):
    root = tmp_path / engine
    root.mkdir()
    for name in REQUIRED[engine]:
        (root / name).write_bytes(b"example asset")
    (root / "config.json").write_text('{}')
    (root / "tokenizer.json").write_text('{"model":{"type":"BPE"}}')
    repo, revision = MODEL_PINS[engine]
    manifest = build_manifest(root, repo=repo, revision=revision, engine=engine)
    write_json(root / MODEL_MANIFEST, manifest)
    from ai_transcribe.local.assets import digest
    return root, digest(manifest)


@pytest.fixture
def job(tmp_path):
    root, model_digest = model(tmp_path)
    audio = tmp_path / "reference.wav"
    pcm = np.arange(3 * 16000, dtype=np.int16)
    with wave.open(str(audio), "wb") as stream:
        stream.setparams((1, 2, 16000, len(pcm), "NONE", "not compressed"))
        stream.writeframes(pcm.astype("<i2").tobytes())
    request = {"audio_path": str(audio), "language": "pt-BR", "decoding": worker.COHERE_DECODING,
               "chunks": [{"id": "example-window", "input_start": 1.0, "core_start": 1.5,
                           "core_end": 2.0, "input_end": 2.5}]}
    path = tmp_path / "request.json"
    write_json(path, request)
    hub = tmp_path / "isolated-hub"
    hub.mkdir()
    return dict(request_path=path, output_path=tmp_path / "output.jsonl", model_path=root,
                model_manifest_digest=model_digest, hub_cache=hub, device="cpu", compute_type="float32")


def records(job):
    return [json.loads(line) for line in job["output_path"].read_text().splitlines()]
