from __future__ import annotations

import json
import os
import shlex
import sys
import wave

import pytest

from ai_transcribe.evidence import read_bytes
from ai_transcribe.domain import EvidenceRecord
from ai_transcribe.jobs import JobStore
from ai_transcribe.local.assets import LocalPaths, MODEL_MANIFEST, write_json
from ai_transcribe.local.models import build_manifest, import_model
from ai_transcribe.local.runtime import install_runtime
from ai_transcribe.provider import ProviderPolicy
from ai_transcribe.setups import resolve


@pytest.fixture
def context(tmp_path, monkeypatch):
    from ai_transcribe.cloud import TransportUnavailable
    def unavailable(request):
        raise TransportUnavailable
    monkeypatch.setattr("ai_transcribe.surface.HTTPTransport", lambda **options: unavailable)
    paths = LocalPaths(data=tmp_path / "data", cache=tmp_path / "cache", config=tmp_path / "config")
    source = tmp_path / "example.webm"
    source.write_bytes(b"example native opus")
    info = tmp_path / "example.info.json"
    info.write_text('{ "id": "example-video", "title": "Example", "extractor_key": "Example", '
                    '"webpage_url": "https://example.invalid/watch/example-video" }\n')
    request = resolve(call={"source.location": str(source), "output.bundle_dir": str(tmp_path / "bundle"),
                            "source.info_json": str(info), "regions.mode": "off"})
    policy = ProviderPolicy(request, paths=paths, as_of="2026-10-05", credentials={"openai": True, "openrouter": True})
    with JobStore(tmp_path / "jobs") as store:
        yield request, policy, store


def records(directory):
    return [EvidenceRecord.from_bytes(read_bytes(path)) for path in (directory / "records").glob("*.json")]


def summary(directory):
    rows = [r for r in records(directory) if r.kind == "transcription-summary"]
    assert len(rows) == 1
    return rows[0].data


def fake_worker(request_path, output_path, *, status="complete", text=" Example", **options):
    request = json.loads(read_bytes(request_path))
    rows = [{"record": "start"},
            {"record": "loaded", "device": "cpu", "compute_type": "int8", "versions": {"faster-whisper": "example"},
             "model_manifest_digest": options.get("model_digest")},
            {"record": "audio", "sample_rate": 16000}]
    for chunk in request["chunks"]:
        offset = chunk["core_start"] - chunk["input_start"]
        rows.append({"record": "chunk-start", "chunk": {"id": chunk["id"]}, "bounds": chunk,
                     "sample_start": round(chunk["input_start"] * 16000), "sample_end": round(chunk["input_end"] * 16000)})
        rows.append({"record": "chunk-info", "chunk": {"id": chunk["id"]}, "native": {"language": "en"}})
        if text is not None:
            rows.append({"record": "segment", "chunk": {"id": chunk["id"]},
                         "native": {"text": text, "start": offset + .25, "end": offset + .75,
                                    "words": [{"word": text, "start": offset + .25, "end": offset + .75}]}})
        rows.append({"record": "chunk-end", "chunk": {"id": chunk["id"]}, "status": status})
        if status != "complete":
            break
    rows.append({"record": "terminal", "status": status, "stage": "infer"})
    output_path.write_bytes(b"".join(json.dumps({"schema": "ai-transcribe-worker-output/1", **row}).encode() + b"\n" for row in rows))
    return {"complete": 0, "partial": 3, "interrupted": 130}[status]


FAKE_ENGINE = '''
from dataclasses import dataclass, field
from types import SimpleNamespace
import time
@dataclass
class Word:
    word: str = " Example"
    start: float = 0.25
    end: float = 0.75
@dataclass
class Segment:
    text: str = " Example"
    start: float = 0.25
    end: float = 0.75
    words: list = field(default_factory=lambda: [Word()])
    avg_logprob: float = -0.5
    no_speech_prob: float = 0.1
class WhisperModel:
    def __init__(self, path, device, compute_type, local_files_only, download_root):
        print("example worker diagnostic", flush=True)
        if LOAD_FAIL:
            raise RuntimeError("example load failure")
        assert device == "cpu" and local_files_only
        self.model = SimpleNamespace(device=device, compute_type=compute_type)
        self.feature_extractor = SimpleNamespace(sampling_rate=16000)
    def transcribe(self, audio, **options):
        assert options["vad_filter"] is False
        def segments():
            yield Segment()
            if FAIL:
                raise RuntimeError("example generator failure")
            if PAUSE:
                time.sleep(30)
        return segments(), {"language": "en"}
'''


def subprocess_assets(tmp_path, pause, *, fail=False, load_fail=False):
    env = {**os.environ, **{f"XDG_{key}_HOME": str(tmp_path / key.lower()) for key in ("DATA", "CACHE", "CONFIG", "STATE")}}
    paths = LocalPaths(data=tmp_path / "data" / "ai-transcribe", cache=tmp_path / "cache" / "ai-transcribe",
                       config=tmp_path / "config" / "ai-transcribe")
    root = tmp_path / "model"
    root.mkdir()
    for name, content in {"model.bin": b"example", "config.json": b"{}", "tokenizer.json": b'{"model":{}}',
                          "preprocessor_config.json": b"{}", "vocabulary.json": b"[]"}.items():
        (root / name).write_bytes(content)
    write_json(root / MODEL_MANIFEST, build_manifest(root, repo="example/model", revision="a" * 40))
    import_model(root, paths=paths, name="large-v3")

    def installer(directory, lock, requirements):
        site = directory / "env/lib/python3.12/site-packages"
        site.mkdir(parents=True)
        (site / "faster_whisper.py").write_text(f"PAUSE={pause!r}\nFAIL={fail!r}\nLOAD_FAIL={load_fail!r}\n" + FAKE_ENGINE)
        binary = directory / "env/bin/python"
        binary.parent.mkdir(parents=True)
        bootstrap = f"import sys,runpy;sys.path.insert(0,{str(site)!r});runpy.run_module('ai_transcribe.local.worker',run_name='__main__')"
        binary.write_text("#!/bin/sh\nshift 4\nexec " + shlex.quote(sys.executable) + " -I -B -c " + shlex.quote(bootstrap) + ' "$@"\n')
        binary.chmod(0o700)
        return {"python_path": "env/bin/python", "site_packages": site.relative_to(directory).as_posix(),
                "python_version": lock["python"]["version"], "versions": lock["distributions"]}

    install_runtime("cpu", paths=paths, installer=installer)
    source = tmp_path / "example.wav"
    with wave.open(str(source), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(16000)
        out.writeframes(b"\x00\x00" * 16000)
    info = tmp_path / "info.json"
    info.write_text('{"id":"example-video","title":"Example","extractor_key":"Youtube"}\n')
    return env, source, info


def load_failure_worker(message, *, error_type="RuntimeError", error_code=None, stage="load", started=False):
    def worker(request_path, output_path, **options):
        error = {"type": error_type, "message": message}
        if error_code:
            error["code"] = error_code
        rows = [{"record": "start", "requested_device": options["profile"],
                 "requested_compute_type": options["compute_type"]}]
        if started:
            chunk = json.loads(read_bytes(request_path))["chunks"][0]
            rows.extend(({"record": "audio", "sample_rate": 16000},
                {"record": "chunk-start", "chunk": {"id": chunk["id"]}, "bounds": chunk,
                 "sample_start": round(chunk["input_start"] * 16000), "sample_end": round(chunk["input_end"] * 16000)}))
        if stage == "load":
            rows.append({"record": "load-failed", "error": error, "load_wall_seconds": .1})
        rows.append({"record": "terminal", "status": "partial", "stage": stage, "error": error})
        output_path.write_bytes(b"".join(json.dumps({"schema": "ai-transcribe-worker-output/1", **r}).encode() + b"\n" for r in rows))
        return 3
    return worker
