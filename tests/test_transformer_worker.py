from __future__ import annotations

import json
import wave
import contextlib
from types import SimpleNamespace
from pathlib import Path

import numpy as np
import pytest

from ai_transcribe.local import transformer_worker as worker
from ai_transcribe.local.assets import LocalPaths, MODEL_MANIFEST, write_json
from ai_transcribe.local.families import MODEL_PINS, REQUIRED
from ai_transcribe.local.models import build_manifest, import_model
from ai_transcribe.local.runtime import install_runtime, load_lock, verify_runtime
from ai_transcribe.local.launch import worker_environment
from test_local_assets import asset_identity, fake_installer


class Tensor(np.ndarray):
    def to(self, device):
        assert device == "cpu"
        return self

    def cpu(self):
        return self


def tensor(values):
    return np.asarray(values).view(Tensor)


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


def test_transformer_yields_under_cuda_pressure_after_completed_chunk(job, monkeypatch):
    from ai_transcribe.local import gpu
    request = json.loads(job["request_path"].read_text())
    first = request["chunks"][0]
    request["chunks"].append({**first, "id": "second-window", "core_start": 2., "core_end": 2.5})
    write_json(job["request_path"], request)
    observed = iter([1024, 127])
    monkeypatch.setattr(gpu, "measure_gpu", lambda: {"free_mb": next(observed), "total_mb": 8192})
    calls = []
    class Backend:
        def infer(self, audio, language):
            calls.append(language)
            return {"text": "Example", "raw": ["Example"]}
    monkeypatch.setattr(worker, "load_backend", lambda *args: Backend())
    assert worker.run_worker(**{**job, "device": "cuda", "compute_type": "bfloat16", "gpu_memory_margin_mb": 128}) == 3
    rows = records(job)
    assert calls == ["pt"]
    assert rows[-1]["completed_chunks"] == 1 and rows[-1]["stage"] == "between-chunks"
    assert rows[-1]["error"]["code"] == "local-resources-unavailable"
    assert len([r for r in rows if r["record"] == "segment"]) == 1


def test_cohere_retains_pcm_hypothesis_and_sample_clock(job, monkeypatch):
    calls = []
    class Backend:
        def infer(self, audio, language):
            assert audio.dtype == np.float32
            assert len(audio) == 24000
            assert audio[0] == np.int16(16000) / 32768.0
            calls.append(language)
            return {"text": " Example text ", "raw": [" Example text "]}
    monkeypatch.setattr(worker, "load_backend", lambda *args: Backend())
    assert worker.run_worker(**job) == 0
    assert calls == ["pt"]
    rows = records(job)
    hypothesis = next(row for row in rows if row["record"] == "hypothesis")
    assert hypothesis["sample_start"] == 16000 and hypothesis["sample_end"] == 40000
    assert hypothesis["native"]["text"] == " Example text "
    assert rows[-1]["status"] == "complete"
    segment = next(row for row in rows if row["record"] == "segment")
    assert segment["native"]["start"] is None and not segment["native"]["words"]


@pytest.mark.parametrize("language", [None, "auto", "unsupported"])
def test_cohere_refuses_unset_language_before_import(job, monkeypatch, language):
    request = json.loads(job["request_path"].read_text())
    request["language"] = language
    write_json(job["request_path"], request)
    monkeypatch.setattr(worker, "load_backend", lambda *args: pytest.fail("model imported"))
    assert worker.run_worker(**job) == 3
    assert records(job)[-1]["error"]["code"] == "language-required"


@pytest.mark.parametrize("damage", ["stereo", "rate", "float16", "oversized", "corrupt-model"])
def test_invalid_input_or_precision_fails_before_engine_import(job, monkeypatch, damage):
    if damage in ("stereo", "rate"):
        request = json.loads(job["request_path"].read_text())
        with wave.open(request["audio_path"], "wb") as stream:
            stream.setparams((2 if damage == "stereo" else 1, 2, 8000 if damage == "rate" else 16000,
                              16000, "NONE", "not compressed"))
            stream.writeframes(b"\0" * 32000)
    elif damage == "float16":
        job["compute_type"] = "float16"
    elif damage == "corrupt-model":
        (job["model_path"] / "model.safetensors").write_bytes(b"wrong")
    else:
        request = json.loads(job["request_path"].read_text())
        request["chunks"][0]["input_end"] = 36.0
        write_json(job["request_path"], request)
    monkeypatch.setattr(worker, "load_backend", lambda *args: pytest.fail("model imported"))
    assert worker.run_worker(**job) == 3
    assert records(job)[-1]["stage"] == "preflight"


def test_cohere_runtime_locks_and_installation_are_isolated(tmp_path):
    paths = LocalPaths(data=tmp_path / "data", cache=tmp_path / "cache", config=tmp_path / "config")
    for profile in ("cpu", "cuda"):
        lock, digest, requirements = load_lock(profile, engine="cohere-transcribe")
        assert lock["distributions"]["transformers"] == "4.57.6"
        assert lock["distributions"]["torch"] == "2.10.0+" + ("cpu" if profile == "cpu" else "cu128")
        assert "--hash=sha256:" in requirements.read_text()
        installed = install_runtime(profile, paths=paths, engine="cohere-transcribe", installer=fake_installer)
        assert Path(installed["path"]).parent.name == "cohere-transcribe"
        assert asset_identity(verify_runtime(profile, paths=paths, engine="cohere-transcribe")) == asset_identity(installed)


def test_worker_environment_drops_authentication_and_keeps_jit_caches_owned(tmp_path, monkeypatch):
    for key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_HUB_TOKEN", "EXAMPLE_API_KEY"):
        monkeypatch.setenv(key, "example-token")
    runtime = {"path": str(tmp_path), "record": {"site_packages": "site"}}
    hub = tmp_path / "worker-cache"
    env = worker_environment(runtime, hub)
    assert all(key not in env for key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_HUB_TOKEN", "EXAMPLE_API_KEY"))
    assert env["NUMBA_CACHE_DIR"] == str(hub / "numba")
    assert env["TORCH_HOME"] == str(hub / "torch")


@pytest.mark.parametrize("engine", ["cohere-transcribe", "qwen3-align"])
def test_native_api_adapter_accepts_prepared_pcm_and_offline_loads(job, monkeypatch, engine):
    calls = []
    class Inputs(dict):
        def to(self, device, dtype):
            assert device == "cpu" and dtype == "float32"
            return self
    class Logits:
        def argmax(self, dim):
            assert dim == -1
            return self
        def cpu(self):
            return self
        def tolist(self):
            return [[1, 2]]
    class Processor:
        timestamp_segment_time = 80
        tokenizer = SimpleNamespace(eos_token_id=3, batch_decode=lambda tokens, **options: [" Example text "])
        def __call__(self, *, audio, text, **options):
            assert audio[0].dtype == np.float32 and text == ["example prompt"]
            assert options == {"sampling_rate": 16000, "return_tensors": "pt", "return_attention_mask": True}
            calls.append("asr-input")
            return {"input_ids": tensor([[7, 4, 6, 8, 8, 5, 9, 11, 12]]),
                    "attention_mask": tensor([[1] * 9]), "input_features": tensor([[1, 2]]),
                    "length": tensor([2])}
        def prepare_forced_aligner_inputs(self, *, audio, transcript, language, **options):
            assert isinstance(audio, np.ndarray) and audio.dtype == np.float32
            assert transcript == " Example text " and language == "pt"
            assert options == {"sampling_rate": 16000, "return_tensors": "pt"}
            calls.append("alignment-input")
            return Inputs(input_ids=[[3, 4]]), [["Example", "text"]]
        def decode_forced_alignment(self, **options):
            assert options["timestamp_token_id"] == 123
            return [[{"text": "Example", "start_time": .1, "end_time": .3},
                     {"text": "text", "start_time": .4, "end_time": .7}]]
    class Model:
        device, dtype = "cpu", "float32"
        config = SimpleNamespace(timestamp_token_id=123)
        def to(self, device):
            assert device == "cpu"
            return self
        def eval(self):
            return self
        def __call__(self, **inputs):
            return SimpleNamespace(logits=Logits())
        def build_prompt(self, **options):
            assert options == {"language": "pt", "punctuation": True}
            return "example prompt"
        def generate(self, **options):
            assert options["max_new_tokens"] == 39
            assert worker.COHERE_DECODING["max_new_tokens"] == 1000
            assert options["do_sample"] is False and options["num_beams"] == 1
            assert options["decoder_start_token_id"] == 7 and options["use_cache"] is True
            assert options["return_dict_in_generate"] is False
            assert "input_ids" not in options and "attention_mask" not in options
            assert options["decoder_attention_mask"].tolist() == [[1] * 9]
            return tensor([options["decoder_input_ids"][0].tolist() + [20, 21, 3]])
    def load_processor(path, **options):
        assert options["local_files_only"] and options["token"] is False
        assert options["trust_remote_code"] == (engine == "cohere-transcribe")
        return Processor()
    def load_model(path, **options):
        assert options["local_files_only"] and options["token"] is False
        assert options["trust_remote_code"] == (engine == "cohere-transcribe")
        if engine == "qwen3-align":
            assert options["dtype"] == "float32" and options["attn_implementation"] == "eager"
        else:
            assert options["torch_dtype"] == "float32"
        return Model()
    factory = SimpleNamespace(from_pretrained=load_model)
    transformers = SimpleNamespace(AutoProcessor=SimpleNamespace(from_pretrained=load_processor),
        AutoModelForSpeechSeq2Seq=factory, AutoModelForTokenClassification=factory)
    torch = SimpleNamespace(manual_seed=lambda seed: calls.append(("seed", seed)),
                            float32="float32", inference_mode=contextlib.nullcontext)
    original = worker.importlib.import_module
    monkeypatch.setattr(worker.importlib, "import_module",
                        lambda name: {"torch": torch, "transformers": transformers}.get(name) or original(name))
    audio = worker.read_window(Path(json.loads(job["request_path"].read_text())["audio_path"]), 16000, 40000)
    backend = worker.load_backend(engine, job["model_path"], "cpu", "float32")
    result = backend.infer(audio, "pt", " Example text " if engine == "qwen3-align" else None)
    assert result["text"] == (" Example text " if engine == "qwen3-align" else "Example text")
    if engine == "qwen3-align":
        assert len(result["units"]) == 2 and result["class_ids"] == [[1, 2]]
    else:
        assert result["generation"]["generated_tokens"] == 3
        assert result["generation"]["stop_reason"] == "eos"
        assert result["raw"]["sequences"][0][-3:] == [20, 21, 3]
    assert calls[0] == ("seed", 0)


@pytest.fixture
def generator():
    prompt = [7, 4, 6, 8, 8, 5, 9, 11, 12]
    decoded = []
    state = SimpleNamespace(tokens=[20, 21, 3], prompt=prompt, decoded=decoded, calls=[])
    def process(**options):
        return {"input_ids": tensor([state.prompt]), "attention_mask": tensor([[1] * len(state.prompt)])}
    def decode(tokens, **options):
        assert options == {"skip_special_tokens": True}
        decoded.extend(tokens)
        return ["Example text"]
    def generate(**options):
        state.calls.append(options)
        return tensor([state.prompt + state.tokens])
    state.model = SimpleNamespace(device="cpu", build_prompt=lambda **options: "example prompt", generate=generate)
    class Processor:
        tokenizer = SimpleNamespace(eos_token_id=3, batch_decode=decode)
        def __call__(self, **options):
            return process(**options)
    state.processor = Processor()
    return state


@pytest.mark.parametrize("count,eos", [(12, True), (26, True), (26, False)])
def test_generation_counts_tokens_excluding_prompt_and_distinguishes_eos(generator, count, eos):
    generator.tokens = [20] * (count - int(eos)) + ([3] if eos else [])
    result = worker.cohere_hypothesis(generator.model, generator.processor, np.zeros(16000), "pt")
    assert result["generation"] == {"generated_tokens": count, "max_new_tokens": 26,
        "limit_reached": count == 26, "eos_reached": eos, "stop_reason": "eos" if eos else "max-new-tokens"}
    assert len(result["raw"]["sequences"][0]) == 9 + count
    assert generator.decoded == [[20] * (count - int(eos))]


def test_generation_capacity_is_checked_before_inference(generator):
    generator.prompt = [7] * 1000
    with pytest.raises(ValueError, match="decoder capacity"):
        worker.cohere_hypothesis(generator.model, generator.processor, np.zeros(16000), "pt")
    assert not generator.calls


def test_generation_without_eos_or_bound_is_not_complete(generator):
    generator.tokens = [20] * 12
    with pytest.raises(ValueError, match="without EOS"):
        worker.cohere_hypothesis(generator.model, generator.processor, np.zeros(16000), "pt")


@pytest.mark.parametrize("samples,limit", [(1, 2), (8000, 14), (16000, 26), (24000, 39),
    (16000 * 10, 251), (16000 * 35, 876), (16000 * 40, 1000)])
def test_generation_budget_scales_with_pcm_duration_and_keeps_outer_limit(generator, samples, limit):
    generator.tokens = [20] * (limit - 1) + [3]
    result = worker.cohere_hypothesis(generator.model, generator.processor, np.zeros(samples), "pt")
    assert generator.calls[0]["max_new_tokens"] == limit
    assert result["generation"]["max_new_tokens"] == limit
    assert result["generation"]["generated_tokens"] == limit
    assert limit >= min(1000, np.ceil(samples / 16000 * (600 / 60) * 2.5) + 1)


@pytest.mark.parametrize("text,unit", [(" Repeat this! repeat this, REPEAT THIS.", "word"),
    ("你好世界你好世界你好世界", "character"), ("こんにちはこんにちはこんにちは", "character")])
def test_worker_records_typed_repetition_without_trimming_text(job, monkeypatch, text, unit):
    from ai_transcribe.local.hypotheses import RepetitionObservation
    class Backend:
        def infer(self, audio, language):
            return {"text": text, "raw": [text]}
    monkeypatch.setattr(worker, "load_backend", lambda *args: Backend())
    assert worker.run_worker(**job) == 0
    rows = records(job)
    repeated = next(row for row in rows if row["record"] == "repetition-loop")
    observation = RepetitionObservation(**repeated["observation"])
    assert observation.unit == unit and observation.repeats == 3
    assert observation.code == "repetition-loop" and repeated["chunk"]["id"] == "example-window"
    assert next(row for row in rows if row["record"] == "hypothesis")["native"]["text"] == text
    assert next(row for row in rows if row["record"] == "segment")["native"]["text"] == text


@pytest.mark.parametrize("text", ["", "Example text", "repeat this repeat this", "你好世界你好世界"])
def test_repetition_detector_requires_three_complete_repetitions(text):
    assert worker.repetition_observation(text) is None


def test_truncation_retains_partial_text_and_continues_other_windows(job, monkeypatch):
    request = json.loads(job["request_path"].read_text())
    request["chunks"].append({"id": "second-window", "input_start": 2.0, "core_start": 2.0,
                              "core_end": 2.5, "input_end": 3.0})
    write_json(job["request_path"], request)
    calls = []
    class Backend:
        def infer(self, audio, language):
            calls.append(language)
            return {"text": "Example text", "raw": [20], "generation": {
                "generated_tokens": 1000 if len(calls) == 1 else 3, "max_new_tokens": 1000,
                "limit_reached": len(calls) == 1, "eos_reached": len(calls) != 1,
                "stop_reason": "max-new-tokens" if len(calls) == 1 else "eos"}}
    monkeypatch.setattr(worker, "load_backend", lambda *args: Backend())
    assert worker.run_worker(**job) == 3
    rows = records(job)
    assert len([row for row in rows if row["record"] == "hypothesis"]) == 2
    assert len([row for row in rows if row["record"] == "segment"]) == 2
    observation = next(row for row in rows if row["record"] == "truncation")
    assert observation["chunk"]["id"] == "example-window"
    assert observation["observation"]["code"] == "generation-truncated"
    assert [row["status"] for row in rows if row["record"] == "chunk-end"] == ["partial", "complete"]
    assert rows[-1]["status"] == "partial" and rows[-1]["completed_chunks"] == 1
    assert rows[-1]["error"]["code"] == "generation-truncated"
