from __future__ import annotations
import json
import pytest
from ai_transcribe.local import worker
from ai_transcribe.local.assets import write_json
import dataclasses
import wave
from types import ModuleType, SimpleNamespace
from ai_transcribe.local.assets import MODEL_MANIFEST
from ai_transcribe.local.models import build_manifest


@dataclasses.dataclass
class Word:
    start: float = 0.25
    end: float = 0.75
    word: str = " Example"
    probability: float = 0.875


@dataclasses.dataclass
class Segment:
    id: int = 1
    seek: int = 0
    start: float = 0.25
    end: float = 0.75
    text: str = " Example."
    tokens: tuple[int, ...] = (42, 43)
    temperature: float = 0.0
    avg_logprob: float = -0.375
    compression_ratio: float = 1.25
    no_speech_prob: float = 0.125
    words: tuple[Word, ...] = dataclasses.field(default_factory=lambda: (Word(),))


@dataclasses.dataclass
class Info:
    language: str = "en"
    language_probability: float = 0.9375
    transcription_options: dict = dataclasses.field(default_factory=lambda: dict(worker.DECODING))


class FakeEngine(ModuleType):
    def __init__(self, outcomes):
        super().__init__("faster_whisper")
        self.__version__ = "example-engine-version"
        self.outcomes = outcomes
        self.loads = []
        self.calls = []
        engine = self

        class Model:
            def __init__(self, path, **kwargs):
                engine.loads.append((path, kwargs))
                self.model = SimpleNamespace(device=kwargs["device"], compute_type=kwargs["compute_type"])
                self.feature_extractor = SimpleNamespace(sampling_rate=100)

            def transcribe(self, audio, **kwargs):
                outcome = engine.outcomes[len(engine.calls)]
                engine.calls.append((audio, kwargs))

                def generate():
                    for value in outcome:
                        if isinstance(value, BaseException):
                            raise value
                        yield value

                return generate(), Info()

        self.WhisperModel = Model


def write_wav(path, samples, *, rate=100, channels=1, width=2):
    with wave.open(str(path), "wb") as out:
        out.setnchannels(channels)
        out.setsampwidth(width)
        out.setframerate(rate)
        out.writeframes(b"".join(int(value).to_bytes(width, "little", signed=True) * channels
                                 for value in samples))


@pytest.fixture
def job(tmp_path, monkeypatch):
    root = tmp_path / "model"
    root.mkdir()
    for name, content in {
        "model.bin": b"example weights", "config.json": b"{}",
        "tokenizer.json": b'{"model":{}}', "preprocessor_config.json": b"{}",
        "vocabulary.json": b"[]",
    }.items():
        (root / name).write_bytes(content)
    manifest = build_manifest(root, repo="example/whisper-model", revision="a" * 40)
    write_json(root / MODEL_MANIFEST, manifest)
    from ai_transcribe.local.assets import digest

    audio = tmp_path / "example.wav"
    write_wav(audio, range(600))
    request = {
        "audio_path": str(audio), "language": "auto", "decoding": dict(worker.DECODING),
        "chunks": [
            {"id": "chunk-1", "core_start": 0.0, "core_end": 2.0, "input_start": 0.0, "input_end": 2.5},
            {"id": "chunk-2", "core_start": 2.0, "core_end": 4.0, "input_start": 1.5, "input_end": 4.5},
        ],
    }
    request_path = tmp_path / "request.json"
    write_json(request_path, request)
    hub = tmp_path / "hub"
    hub.mkdir()
    monkeypatch.setattr(worker, "_version", lambda name: None)
    return SimpleNamespace(root=root, request=request, request_path=request_path,
                           output=tmp_path / "worker.jsonl", hub=hub,
                           manifest_digest=digest(manifest), tmp_path=tmp_path)


def run(job):
    return worker.run_worker(job.request_path, job.output, model_path=job.root,
                             model_manifest_digest=job.manifest_digest, hub_cache=job.hub,
                             device="cpu", compute_type="int8")


def records(job, kind=None):
    result = [json.loads(line) for line in job.output.read_text().splitlines()]
    assert all(record["schema"] == worker.WORKER_SCHEMA for record in result)
    return result if kind is None else [record for record in result if record["record"] == kind]
