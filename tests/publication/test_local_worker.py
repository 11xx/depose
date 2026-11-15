from __future__ import annotations
import json
import os
from pathlib import Path
import pytest
from ai_transcribe.local import worker
from ai_transcribe.local.assets import write_json
from ai_transcribe.local.launch import launch_worker
import dataclasses
import shlex
import shutil
import signal
import subprocess
import sys
import time
import wave
from types import ModuleType, SimpleNamespace
from ai_transcribe.local.assets import MODEL_MANIFEST, LocalError, LocalPaths, read_json
from ai_transcribe.local.models import build_manifest, import_model
from ai_transcribe.local.runtime import LOCKS, install_runtime, prune_runtimes, runtime_lock, verify_runtime
from support.local_assets import asset_identity


@pytest.mark.owned_runtime
@pytest.mark.skipif(os.environ.get("AI_TRANSCRIBE_LOCAL_SMOKE") != "1",
                    reason="set AI_TRANSCRIBE_LOCAL_SMOKE=1 to use owned runtime and real hardware")
def test_real_owned_worker_smoke(tmp_path):
    required = ["AI_TRANSCRIBE_SMOKE_MODEL", "AI_TRANSCRIBE_SMOKE_AUDIO", "AI_TRANSCRIBE_SMOKE_SECONDS"]
    missing = [name for name in required if not os.environ.get(name)]
    assert not missing, f"smoke test requires {', '.join(missing)}"
    seconds = float(os.environ["AI_TRANSCRIBE_SMOKE_SECONDS"])
    request = tmp_path / "request.json"
    write_json(request, {"audio_path": str(Path(os.environ["AI_TRANSCRIBE_SMOKE_AUDIO"]).resolve()),
                         "language": os.environ.get("AI_TRANSCRIBE_SMOKE_LANGUAGE", "auto"),
                         "decoding": worker.DECODING,
                         "chunks": [{"id": "smoke", "core_start": 0.0, "core_end": seconds,
                                     "input_start": 0.0, "input_end": seconds}]})
    output = tmp_path / "worker.jsonl"
    profile = os.environ.get("AI_TRANSCRIBE_SMOKE_PROFILE", "cpu")
    compute_type = os.environ.get("AI_TRANSCRIBE_SMOKE_COMPUTE_TYPE", "int8" if profile == "cpu" else "float16")
    assert launch_worker(request, output, profile=profile, model_digest=os.environ["AI_TRANSCRIBE_SMOKE_MODEL"],
                         compute_type=compute_type) == 0
    rows = [json.loads(line) for line in output.read_text().splitlines()]
    assert rows[-1]["status"] == "complete"
    assert rows[-1]["completed_chunks"] == 1
    loaded = next(row for row in rows if row["record"] == "loaded")
    assert loaded["versions"]["faster-whisper"] and loaded["versions"]["ctranslate2"]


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


FAKE_MODULE = '''
from dataclasses import dataclass
from types import SimpleNamespace
import time
@dataclass
class Segment:
    text: str = " Example"
    start: float = 0.25
    end: float = 0.75
    words: list = None
    avg_logprob: float = -0.5
    no_speech_prob: float = 0.1
    compression_ratio: float = 1.0
    temperature: float = 0.0
class WhisperModel:
    def __init__(self, path, device, compute_type, local_files_only, download_root):
        assert local_files_only
        self.model = SimpleNamespace(device=device, compute_type=compute_type)
        self.feature_extractor = SimpleNamespace(sampling_rate=100)
    def transcribe(self, audio, **options):
        assert options == {"language": None, "vad_filter": False, "temperature": 0.0,
                           "beam_size": 5, "condition_on_previous_text": False, "word_timestamps": True}
        def segments():
            yield Segment()
            if PAUSE:
                time.sleep(30)
        return segments(), {"language": "en"}
'''


@pytest.mark.parametrize("free,completed", [([1024, 511], 1), ([511], 0), ([512, 512], 2), ([None, None], 2)])
def test_cuda_yields_between_chunks_without_discarding_completed_output(job, monkeypatch, free, completed):
    from ai_transcribe.local import gpu
    observations = iter(free)
    monkeypatch.setattr(gpu, "measure_gpu", lambda: {"free_mb": next(observations), "total_mb": 8192,
        "device_index": 0, "device_uuid": "GPU-example", "device_selector": "GPU-example", "reason": None})
    engine = FakeEngine([(Segment(),), (Segment(),)])
    monkeypatch.setattr(worker, "load_engine", lambda: engine)
    code = worker.run_worker(job.request_path, job.output, model_path=job.root,
        model_manifest_digest=job.manifest_digest, hub_cache=job.hub, device="cuda", compute_type="float16")
    assert len(engine.calls) == len(records(job, "segment")) == completed
    assert records(job, "terminal")[0]["completed_chunks"] == completed
    if completed < 2:
        assert code == 3
        assert records(job, "terminal")[0]["stage"] == "between-chunks"
        assert records(job, "terminal")[0]["error"]["code"] == "local-resources-unavailable"
        assert records(job, "gpu-memory")[-1]["observation"]["status"] == "yielded"
        assert len(records(job, "chunk-start")) == completed
    else:
        assert code == 0


def test_cpu_boundary_does_not_query_gpu(job, monkeypatch):
    from ai_transcribe.local import gpu
    monkeypatch.setattr(gpu, "measure_gpu", lambda: pytest.fail("CPU queried CUDA"))
    monkeypatch.setattr(worker, "load_engine", lambda: FakeEngine([(Segment(),), (Segment(),)]))
    assert run(job) == 0


def test_language_only_mode_uses_detection_api_without_transcription(job, monkeypatch):
    job.request.update(mode="identify-language", decoding=dict(worker.LID_DECODING))
    write_json(job.request_path, job.request)
    calls = []

    class Model:
        def __init__(self, *args, **options):
            self.model = SimpleNamespace(device="cpu", compute_type="int8")
            self.feature_extractor = SimpleNamespace(sampling_rate=100)

        def detect_language(self, *, audio, **options):
            assert options == worker.LID_DECODING
            calls.append(len(audio))
            return "pt", .875, [("pt", .875), ("en", .125)]

        def transcribe(self, *args, **kwargs):
            pytest.fail("language detection decoded transcript text")

    monkeypatch.setattr(worker, "load_engine", lambda: SimpleNamespace(WhisperModel=Model))
    assert run(job) == 0
    assert calls == [250, 300]
    observed = records(job, "language-identification")
    assert len(observed) == 2 and observed[0]["native"]["probabilities"] == [["pt", .875], ["en", .125]]
    assert not records(job, "segment")


def test_load_once_exact_decoding_native_segments_and_padded_slices(job, monkeypatch):
    engine = FakeEngine([[Segment()], [Segment()]])
    monkeypatch.setitem(sys.modules, "faster_whisper", engine)
    assert run(job) == 0
    assert len(engine.loads) == 1
    assert engine.loads[0] == (str(job.root), {
        "device": "cpu", "compute_type": "int8", "local_files_only": True, "download_root": str(job.hub),
    })
    assert [[round(sample * 32768) for sample in call[0].tolist()] for call in engine.calls] == [
        list(range(250)), list(range(150, 450))]
    assert all(call[1] == {"language": None, **worker.DECODING} for call in engine.calls)
    assert records(job, "audio")[0]["reader"] == "wav-pcm-s16le-mono"
    native = records(job, "segment")[0]["native"]
    assert native == {**dataclasses.asdict(Segment()), "tokens": [42, 43],
                      "words": [dataclasses.asdict(Word())]}
    assert records(job, "loaded")[0]["versions"]["faster-whisper"] == "example-engine-version"
    assert records(job, "loaded")[0]["device"] == "cpu"
    assert records(job, "loaded")[0]["compute_type"] == "int8"
    assert records(job, "start")[0]["representation"] == "native-object-serialization"
    assert records(job, "start")[0]["verbatim_response"] is False
    assert records(job, "start")[0]["temperature_fallback"] is False
    assert records(job, "terminal")[0]["completed_chunks"] == 2
    assert all(record["timing_origin"] == "padded-input-relative" for record in records(job, "chunk-start"))


@pytest.mark.parametrize("fmt", [{"rate": 200}, {"channels": 2}, {"width": 4}])
def test_reference_audio_format_is_enforced(job, monkeypatch, fmt):
    write_wav(Path(job.request["audio_path"]), range(600), **fmt)
    monkeypatch.setitem(sys.modules, "faster_whisper", FakeEngine([[Segment()], [Segment()]]))
    assert run(job) == 3
    terminal = records(job, "terminal")[0]
    assert terminal["stage"] == "decode-audio"
    assert "16-bit mono PCM WAV at 100 Hz" in terminal["error"]["message"]


def test_timing_includes_generator_exhaustion(job, monkeypatch):
    engine = FakeEngine([[Segment()], []])
    original = engine.WhisperModel.transcribe
    clock = [0.0]

    def timed(self, *args, **kwargs):
        segments, info = original(self, *args, **kwargs)

        def delayed():
            for segment in segments:
                clock[0] += 37.0
                yield segment
            clock[0] += 13.0

        return delayed(), info

    monkeypatch.setattr(engine.WhisperModel, "transcribe", timed)
    monkeypatch.setattr(worker.time, "perf_counter", lambda: clock[0])
    monkeypatch.setitem(sys.modules, "faster_whisper", engine)
    assert run(job) == 0
    assert [end["inference_wall_seconds"] for end in records(job, "chunk-end")] == [50.0, 13.0]


def test_generator_failure_keeps_yielded_evidence_and_stops_future_chunks(job, monkeypatch):
    engine = FakeEngine([[Segment()], [Segment(), RuntimeError("example generator failure")]])
    monkeypatch.setitem(sys.modules, "faster_whisper", engine)
    assert run(job) == 3
    assert len(records(job, "segment")) == 2
    end = records(job, "chunk-end")[-1]
    assert end["status"] == "partial" and end["result_kind"] == "partial"
    terminal = records(job)[-1]
    assert terminal["record"] == "terminal" and terminal["status"] == "partial"
    assert terminal["failing_chunk"] == {"id": "chunk-2", "index": 1}
    assert terminal["completed_chunks"] == 1
    assert terminal["error"] == {"type": "RuntimeError", "message": "example generator failure"}


@pytest.mark.parametrize("outcome,exit_code,kind", [([], 0, "successful-empty"),
                                                   ([RuntimeError("example failure")], 3, "none")])
def test_empty_success_is_distinct_from_failure(job, monkeypatch, outcome, exit_code, kind):
    engine = FakeEngine([outcome, []])
    monkeypatch.setitem(sys.modules, "faster_whisper", engine)
    assert run(job) == exit_code
    assert records(job, "chunk-end")[0]["result_kind"] == kind
    assert records(job, "terminal")[0]["status"] == ("complete" if exit_code == 0 else "partial")


@pytest.mark.parametrize("interrupt", [KeyboardInterrupt(), worker.WorkerInterrupted(signal.SIGTERM)])
def test_interruption_retains_partial_chunk_and_terminal(job, monkeypatch, interrupt):
    engine = FakeEngine([[Segment(), interrupt], []])
    monkeypatch.setitem(sys.modules, "faster_whisper", engine)
    assert run(job) == 130
    assert len(engine.calls) == 1
    assert len(records(job, "segment")) == 1
    assert records(job, "chunk-end")[0]["status"] == "interrupted"
    terminal = records(job)[-1]
    assert terminal["status"] == "interrupted"
    assert terminal["failing_chunk"] == {"id": "chunk-1", "index": 0}


def test_worker_preflight_requires_tokenizer_without_import_or_network(job, monkeypatch):
    calls = []
    (job.root / "tokenizer.json").unlink()
    monkeypatch.setattr(worker, "load_engine", lambda: calls.append("import"))
    monkeypatch.setattr("urllib.request.urlopen", lambda *args: calls.append("network"))
    assert run(job) == 3
    assert calls == []
    assert records(job, "terminal")[0]["error"]["code"] == "model-not-verified"


def test_offline_environment_is_set_before_engine_import(job, monkeypatch):
    engine = FakeEngine([[], []])

    def load():
        assert os.environ["HF_HUB_OFFLINE"] == "1"
        assert os.environ["HF_HOME"] == str(job.hub)
        assert os.environ["HF_HUB_CACHE"] == str(job.hub / "hub")
        assert not any(job.hub.iterdir())
        return engine

    monkeypatch.setattr(worker, "load_engine", load)
    assert run(job) == 0


def test_nonempty_hub_cache_is_rejected_before_loading(job, monkeypatch):
    (job.hub / "unrelated").write_text("example")
    monkeypatch.setattr(worker, "load_engine", lambda: pytest.fail("engine loaded"))
    assert run(job) == 3
    assert "isolated empty" in records(job, "terminal")[0]["error"]["message"]


@pytest.mark.parametrize("change", [
    {"decoding": {**worker.DECODING, "temperature": [0.0, 0.2]}},
    {"decoding": {**worker.DECODING, "vad_filter": True}},
    {"decoding": {**worker.DECODING, "beam_size": True}},
    {"chunks": [{"id": "example", "core_start": 1, "core_end": 2, "input_start": 1.5, "input_end": 3}]},
    {"chunks": [{"id": "example", "core_start": 0, "core_end": float("inf"), "input_start": 0, "input_end": 3}]},
    {"audio_path": "relative.wav"},
])
def test_request_rejects_ambiguous_or_changed_settings(job, change):
    with pytest.raises((ValueError, TypeError)):
        worker.WorkerRequest.from_dict({**job.request, **change})


def test_chunk_bounds_are_not_silently_clipped(job, monkeypatch):
    job.request["chunks"][1]["input_end"] = 7.0
    write_json(job.request_path, job.request)
    engine = FakeEngine([[], []])
    monkeypatch.setitem(sys.modules, "faster_whisper", engine)
    assert run(job) == 3
    assert len(engine.calls) == 1
    assert "exceed audio" in records(job, "terminal")[0]["error"]["message"]


def test_model_load_failure_has_timing_and_no_successful_chunks(job, monkeypatch):
    class Engine:
        @staticmethod
        def WhisperModel(*args, **kwargs):
            raise RuntimeError("example load failure")

    monkeypatch.setitem(sys.modules, "faster_whisper", Engine())
    assert run(job) == 3
    assert records(job, "load-failed")[0]["load_wall_seconds"] >= 0
    assert records(job, "terminal")[0]["stage"] == "load"
    assert records(job, "terminal")[0]["failing_chunk"] is None


def test_native_serialization_preserves_nonfinite_diagnostics():
    assert worker.serialize_native({"avg_logprob": float("-inf")}) == {
        "avg_logprob": {"native_type": "float", "value": "-inf"},
    }


def test_output_is_not_overwritten(job):
    job.output.write_text("existing attempt\n")
    with pytest.raises(FileExistsError):
        run(job)
    assert job.output.read_text() == "existing attempt\n"


@pytest.mark.parametrize("outcome", ["complete", "startup-error", "interrupted", "killed"])
@pytest.mark.parametrize("capture_log", [False, True])
def test_launcher_uses_verified_owned_interpreter_and_empty_cache(job, monkeypatch, outcome, capture_log):
    paths = LocalPaths(data=job.tmp_path / "data", cache=job.tmp_path / "cache", config=job.tmp_path / "config")
    model = import_model(job.root, paths=paths)

    def installer(root, lock, requirements):
        binary = root / "env/bin/python"
        binary.parent.mkdir(parents=True)
        binary.write_text("example executable")
        binary.chmod(0o700)
        return {"python_path": "env/bin/python", "site_packages": "env/lib/python3.12/site-packages",
                "python_version": lock["python"]["version"], "versions": lock["distributions"]}

    runtime = install_runtime("cpu", paths=paths, installer=installer)
    caches = []
    signals = []
    log_path = job.tmp_path / "worker.log" if capture_log else None

    class Process:
        def __init__(self, command, env, start_new_session, pass_fds, stdout=None, stderr=None):
            assert command[:5] == [runtime["python"], "-I", "-B", "-m", "ai_transcribe.local.worker"]
            assert command[command.index("--model") + 1] == model["path"]
            assert command[command.index("--model-manifest-digest") + 1] == model["manifest_digest"]
            assert command[command.index("--verification-dir") + 1] == str(paths.verifications)
            cache = Path(command[command.index("--hub-cache") + 1])
            assert cache.is_dir() and list(cache.iterdir()) == []
            assert env["HF_HUB_OFFLINE"] == "1"
            assert env["HF_HOME"] == str(cache)
            assert "PYTHONPATH" not in env and env["LD_LIBRARY_PATH"] == ""
            assert start_new_session is True
            assert len(pass_fds) == 1
            os.fstat(pass_fds[0])
            self.lease = pass_fds[0]
            if capture_log:
                assert stdout is stderr and Path(stdout.name) == log_path
                assert stdout.fileno() != self.lease
                stdout.write(b"example stdout\n")
                stderr.write(b"example stderr\n")
                self.log = stdout
            else:
                assert stdout is stderr is None
            with pytest.raises(LocalError, match="runtime-in-use"):
                with runtime_lock(Path(runtime["path"]), exclusive=True):
                    pytest.fail("unprotected runtime")
            assert asset_identity(verify_runtime("cpu", paths=paths)) == asset_identity(runtime)
            caches.append(cache)
            self.waits = 0
            if outcome == "startup-error":
                raise OSError("example start failure")

        def wait(self, timeout=None):
            os.fstat(self.lease)
            if capture_log:
                assert not self.log.closed
            with pytest.raises(LocalError, match="runtime-in-use"):
                with runtime_lock(Path(runtime["path"]), exclusive=True):
                    pytest.fail("runtime unlocked while worker was active")
            self.waits += 1
            if outcome in ("interrupted", "killed") and self.waits == 1:
                raise KeyboardInterrupt
            if outcome == "killed" and timeout is not None:
                raise subprocess.TimeoutExpired("worker", timeout)
            return 0

        def send_signal(self, sig):
            signals.append(sig)

        def kill(self):
            signals.append("kill")

    monkeypatch.setenv("PYTHONPATH", "/example/unrelated")
    monkeypatch.setenv("LD_LIBRARY_PATH", "/example/unrelated")
    monkeypatch.setattr("ai_transcribe.local.launch.subprocess.Popen", Process)
    if outcome == "startup-error":
        with pytest.raises(LocalError, match="worker cannot start"):
            launch_worker(job.request_path, job.output, profile="cpu", model_digest=model["manifest_digest"],
                          compute_type="int8", paths=paths, log_path=log_path)
    else:
        expected = 130 if outcome in ("interrupted", "killed") else 0
        assert launch_worker(job.request_path, job.output, profile="cpu", model_digest=model["manifest_digest"],
                             compute_type="int8", paths=paths, log_path=log_path) == expected
    assert signals == ([signal.SIGINT, "kill"] if outcome == "killed" else
                       [signal.SIGINT] if outcome == "interrupted" else [])
    assert caches and not caches[0].exists()
    if capture_log:
        assert log_path.read_bytes() == b"example stdout\nexample stderr\n"
    with runtime_lock(Path(runtime["path"]), exclusive=True):
        assert asset_identity(verify_runtime("cpu", paths=paths)) == asset_identity(runtime)


def test_launcher_child_keeps_lease_after_launcher_failure(job, monkeypatch, command_timeout):
    paths = LocalPaths(data=job.tmp_path / "data", cache=job.tmp_path / "cache", config=job.tmp_path / "config")
    model = import_model(job.root, paths=paths)

    def installer(root, lock, requirements):
        binary = root / "env/bin/python"
        binary.parent.mkdir(parents=True)
        binary.write_text("example executable")
        binary.chmod(0o700)
        return {"python_path": "env/bin/python", "site_packages": "env/lib/python3.12/site-packages",
                "python_version": lock["python"]["version"], "versions": lock["distributions"]}

    runtime = install_runtime("cpu", paths=paths, installer=installer)
    locks = job.tmp_path / "locks"
    shutil.copytree(LOCKS, locks)
    lock_path = locks / "faster-whisper-cpu.json"
    lock = read_json(lock_path)
    lock["python"]["version"] = "3.12.16"
    write_json(lock_path, lock)
    children = []
    popen = subprocess.Popen

    class Process:
        def __init__(self, command, env, start_new_session, pass_fds):
            child = popen([sys.executable, "-I", "-B", "-c",
                           "import sys;print('ready',flush=True);sys.stdin.buffer.read(1)"],
                          pass_fds=pass_fds, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
            children.append(child)
            assert child.stdout.readline() == b"ready\n"

        def wait(self):
            raise RuntimeError("example launcher failure")

    monkeypatch.setattr("ai_transcribe.local.launch.subprocess.Popen", Process)
    try:
        with pytest.raises(RuntimeError, match="launcher failure"):
            launch_worker(job.request_path, job.output, profile="cpu", model_digest=model["manifest_digest"],
                          compute_type="int8", paths=paths)
        with pytest.raises(LocalError, match="runtime-in-use"):
            prune_runtimes(paths=paths, locks=locks, yes=True)
        assert Path(runtime["path"]).is_dir()
    finally:
        for child in children:
            child.stdin.close()
            try:
                child.wait(timeout=command_timeout)
            finally:
                if child.poll() is None:
                    child.kill()
                    child.wait()
                child.stdout.close()
    assert prune_runtimes(paths=paths, locks=locks, yes=True)["runtimes"][0]["removed"]


def test_launcher_refuses_runtime_selection_changed_during_preflight(job, monkeypatch):
    from ai_transcribe.local.preflight import LocalAssets

    paths = LocalPaths(data=job.tmp_path / "data", cache=job.tmp_path / "cache", config=job.tmp_path / "config")
    changed = LocalAssets(runtime={"record": {"lock_digest": "b" * 64}}, model={})
    monkeypatch.setattr("ai_transcribe.local.launch.preflight", lambda *args, **kwargs: changed)
    monkeypatch.setattr("ai_transcribe.local.launch.subprocess.Popen", lambda *args, **kwargs: pytest.fail("started"))
    with pytest.raises(LocalError, match="lock changed during preflight"):
        launch_worker(job.request_path, job.output, profile="cpu", model_digest=job.manifest_digest,
                      compute_type="int8", paths=paths)
    assert not job.output.exists()


def test_launcher_does_not_start_without_offline_preflight(job, monkeypatch):
    paths = LocalPaths(data=job.tmp_path / "data", cache=job.tmp_path / "cache", config=job.tmp_path / "config")
    monkeypatch.setattr("ai_transcribe.local.launch.subprocess.Popen", lambda *args, **kwargs: pytest.fail("started"))
    with pytest.raises(LocalError, match="engine-not-installed"):
        launch_worker(job.request_path, job.output, profile="cpu", model_digest=job.manifest_digest,
                      compute_type="int8", paths=paths)
    assert not job.output.exists()


def test_transcription_preflight_requires_digest_instead_of_name(job):
    from ai_transcribe.local.preflight import preflight

    with pytest.raises(LocalError, match="pinned manifest digest"):
        preflight("cpu", "example-model")


@pytest.mark.parametrize("interrupt", [False, True])
def test_owned_worker_subprocess_with_fake_engine(job, monkeypatch, command_timeout, interrupt):
    paths = LocalPaths(data=job.tmp_path / "data", cache=job.tmp_path / "cache", config=job.tmp_path / "config")
    model = import_model(job.root, paths=paths)

    def installer(root, lock, requirements):
        site = root / "env/lib/python3.12/site-packages"
        site.mkdir(parents=True)
        (site / "faster_whisper.py").write_text(f"PAUSE={interrupt!r}\n" + FAKE_MODULE)
        binary = root / "env/bin/python"
        binary.parent.mkdir(parents=True)
        bootstrap = f"import sys,runpy;sys.path.insert(0,{str(site)!r});runpy.run_module('ai_transcribe.local.worker',run_name='__main__')"
        binary.write_text("#!/bin/sh\nshift 4\nexec " + shlex.quote(sys.executable) + " -I -B -c " +
                          shlex.quote(bootstrap) + ' "$@"\n')
        binary.chmod(0o700)
        return {"python_path": "env/bin/python", "site_packages": site.relative_to(root).as_posix(),
                "python_version": lock["python"]["version"], "versions": lock["distributions"]}

    runtime = install_runtime("cpu", paths=paths, installer=installer)
    if not interrupt:
        launched = []

        # The launcher waits on its worker without a limit; the test gives that wait the command budget.
        class Launched(subprocess.Popen):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                launched.append(self)

            def wait(self, timeout=None):
                return super().wait(command_timeout if timeout is None else timeout)

        monkeypatch.setattr("ai_transcribe.local.launch.subprocess.Popen", Launched)
        try:
            assert launch_worker(job.request_path, job.output, profile="cpu", model_digest=model["manifest_digest"],
                                 compute_type="int8", paths=paths) == 0
        finally:
            for process in launched:
                if process.poll() is None:
                    process.kill()
                    process.wait()
        assert records(job)[-1]["status"] == "complete"
        assert len(records(job, "segment")) == 2
        assert records(job, "model-verified")[0]["verification"]["kind"] == "stat-matched-record"
    else:
        command = [runtime["python"], "-I", "-B", "-m", "ai_transcribe.local.worker",
                   "--request", str(job.request_path), "--output", str(job.output), "--model", model["path"],
                   "--model-manifest-digest", model["manifest_digest"], "--hub-cache", str(job.hub),
                   "--verification-dir", str(paths.verifications),
                   "--device", "cpu", "--compute-type", "int8"]
        process = subprocess.Popen(command)
        try:
            deadline = time.monotonic() + command_timeout
            while time.monotonic() < deadline:
                if job.output.exists() and '"record": "segment"' in job.output.read_text():
                    break
                if process.poll() is not None:
                    pytest.fail("worker exited before first segment")
                time.sleep(0.01)
            else:
                pytest.fail("worker did not reach inference")
            process.send_signal(signal.SIGTERM)
            # The launcher's documented interrupt grace: a worker still running after ten seconds is killed.
            assert process.wait(timeout=10) == 130
            assert records(job)[-1]["status"] == "interrupted"
            assert records(job)[-1]["error"]["signal"] == signal.SIGTERM
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()


@pytest.mark.parametrize("damage", ["unchanged", "mode", "replacement", "corrupt"])
def test_worker_verifies_persistent_model_before_loading(job, monkeypatch, damage):
    from ai_transcribe.local import assets
    from ai_transcribe.local.models import verify_manifest

    verification_dir = job.tmp_path / "data/local/verification"
    before = verify_manifest(job.root, read_json(job.root / MODEL_MANIFEST), job.manifest_digest,
                             verification_dir=verification_dir)
    target = job.root / "model.bin"
    if damage == "mode":
        target.chmod(target.stat().st_mode ^ 0o100)
    elif damage == "replacement":
        replacement = job.tmp_path / "replacement"
        replacement.write_bytes(target.read_bytes())
        replacement.replace(target)
    elif damage == "corrupt":
        target.write_bytes(b"corrupt weights")
    calls = []
    original_digest = assets.file_digest

    def hashed(path):
        calls.append(path)
        return original_digest(path)

    engine = FakeEngine([[Segment()], [Segment()]])
    monkeypatch.setattr(assets, "file_digest", hashed)
    monkeypatch.setitem(sys.modules, "faster_whisper", engine)
    result = worker.run_worker(job.request_path, job.output, model_path=job.root,
                              model_manifest_digest=job.manifest_digest, hub_cache=job.hub,
                              device="cpu", compute_type="int8", verification_dir=verification_dir)
    assert bool(calls) == (damage != "unchanged")
    if damage == "corrupt":
        assert result == 3 and not engine.loads
        assert records(job, "terminal")[0]["error"]["code"] == "model-not-verified"
    else:
        assert result == 0 and engine.loads
        observation = records(job, "model-verified")[0]["verification"]
        assert observation["kind"] == ("stat-matched-record" if damage == "unchanged" else "full-sha256")
        assert observation["hashed_at"] >= before["hashed_at"]
