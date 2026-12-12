from __future__ import annotations

import argparse
import ctypes
import dataclasses
import importlib
import importlib.metadata
import json
import math
import os
import select
import signal
import sys
import time
import wave
from functools import lru_cache
from pathlib import Path
from typing import Any, TextIO

from .assets import HEX_DIGEST, MODEL_MANIFEST, LocalError, read_json, verification_scratch
from .gpu import check_chunk_margin
from .models import verify_manifest


WORKER_SCHEMA = "ai-transcribe-worker-output/1"
DECODING = {
    "vad_filter": False,
    "temperature": 0.0,
    "beam_size": 5,
    "condition_on_previous_text": False,
    "word_timestamps": True,
}

LID_DECODING = {"vad_filter": False, "language_detection_segments": 1, "language_detection_threshold": 0.5}


@dataclasses.dataclass(frozen=True)
class Chunk:
    id: str
    core_start: float
    core_end: float
    input_start: float
    input_end: float

    def __post_init__(self):
        bounds = (self.input_start, self.core_start, self.core_end, self.input_end)
        if (not isinstance(self.id, str) or not self.id
                or any(isinstance(value, bool) or not isinstance(value, (int, float))
                       or not math.isfinite(value) for value in bounds)
                or not 0 <= self.input_start <= self.core_start < self.core_end <= self.input_end):
            raise ValueError("chunk requires finite ordered input and core bounds")


@dataclasses.dataclass(frozen=True)
class WorkerRequest:
    audio_path: Path
    chunks: tuple[Chunk, ...]
    language: str | None
    decoding: dict[str, Any]
    mode: str = "transcribe"

    @classmethod
    def from_dict(cls, record: dict, *, decoding_options: dict | None = None) -> WorkerRequest:
        if set(record) - {"mode"} != {"audio_path", "chunks", "language", "decoding"}:
            raise ValueError("request requires audio_path, chunks, language and decoding only")
        if not isinstance(record["audio_path"], str) or not Path(record["audio_path"]).is_absolute():
            raise ValueError("audio_path must be an absolute path")
        mode = record.get("mode", "transcribe")
        if mode not in ("transcribe", "identify-language"):
            raise ValueError("unsupported worker mode")
        expected = (LID_DECODING if mode == "identify-language" else DECODING) if decoding_options is None else decoding_options
        decoding = record["decoding"]
        if (not isinstance(decoding, dict) or decoding != expected
                or any(type(decoding[key]) is not type(value) for key, value in expected.items())):
            raise ValueError("request decoding must match the fixed worker options exactly")
        language = record["language"]
        if language == "auto":
            language = None
        if language is not None and (not isinstance(language, str) or not language):
            raise ValueError("language must be a language code, auto or null")
        chunks = tuple(Chunk(**chunk) for chunk in record["chunks"])
        if len({chunk.id for chunk in chunks}) != len(chunks):
            raise ValueError("chunk IDs must be unique")
        if any(left.core_end > right.core_start for left, right in zip(chunks, chunks[1:])):
            raise ValueError("chunk cores must be ordered and non-overlapping")
        return cls(Path(record["audio_path"]), chunks, language, dict(expected), mode)


def load_engine():
    """The import seam used by the owned runtime and fake-engine tests."""
    return importlib.import_module("faster_whisper")


def read_reference_audio(path: Path, sample_rate: int):
    """The prepared reference audio as float samples: 16-bit mono PCM WAV at the
    engine's rate, read here so no second decoder stands between it and the model."""
    with wave.open(str(path), "rb") as reader:
        if (reader.getcomptype() != "NONE" or reader.getnchannels() != 1
                or reader.getsampwidth() != 2 or reader.getframerate() != sample_rate):
            raise ValueError(f"input audio must be 16-bit mono PCM WAV at {sample_rate} Hz")
        frames = reader.readframes(reader.getnframes())
    numpy = importlib.import_module("numpy")
    return numpy.frombuffer(frames, dtype="<i2").astype(numpy.float32) / 32768.0


def serialize_native(value: Any) -> Any:
    if dataclasses.is_dataclass(value):
        return {field.name: serialize_native(getattr(value, field.name))
                for field in dataclasses.fields(value)}
    if hasattr(value, "_asdict"):
        return serialize_native(value._asdict())
    if isinstance(value, dict):
        return {key: serialize_native(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [serialize_native(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return {"native_type": "float", "value": repr(value)}
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if hasattr(value, "tolist"):
        return serialize_native(value.tolist())
    if hasattr(value, "item"):
        return serialize_native(value.item())
    raise TypeError(f"unsupported native value: {type(value).__name__}")


def _version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _versions(engine) -> dict[str, Any]:
    versions = {name: _version(name) for name in (
        "faster-whisper", "ctranslate2", "nvidia-cuda-runtime-cu12",
        "nvidia-cublas-cu12", "nvidia-cudnn-cu12",
    )}
    versions["faster-whisper"] = versions["faster-whisper"] or getattr(engine, "__version__", None)
    versions["cuda_runtime_api"] = None
    if versions["nvidia-cuda-runtime-cu12"]:
        try:
            runtime = ctypes.CDLL("libcudart.so.12")
            version = ctypes.c_int()
            runtime.cudaRuntimeGetVersion.argtypes = [ctypes.POINTER(ctypes.c_int)]
            runtime.cudaRuntimeGetVersion.restype = ctypes.c_int
            if runtime.cudaRuntimeGetVersion(ctypes.byref(version)) == 0:
                versions["cuda_runtime_api"] = version.value
        except (OSError, AttributeError):
            pass
    return versions


def configure_offline(hub_cache: Path) -> None:
    if hub_cache.is_symlink() or not hub_cache.is_dir() or any(hub_cache.iterdir()):
        raise ValueError("hub cache must be an isolated empty directory")
    for name in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_HUB_TOKEN"):
        os.environ.pop(name, None)
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
                      HF_HOME=str(hub_cache), HF_HUB_CACHE=str(hub_cache / "hub"),
                      HUGGINGFACE_HUB_CACHE=str(hub_cache / "hub"),
                      TRANSFORMERS_CACHE=str(hub_cache / "transformers"),
                      NUMBA_CACHE_DIR=str(hub_cache / "numba"), TORCH_HOME=str(hub_cache / "torch"))


def _error(exc: BaseException) -> dict[str, Any]:
    record = {"type": type(exc).__name__, "message": str(exc)}
    if isinstance(exc, LocalError):
        record.update(exc.as_dict())
    if isinstance(exc, WorkerInterrupted):
        record["signal"] = exc.signum
    return record


class WorkerInterrupted(BaseException):
    def __init__(self, signum: int):
        self.signum = signum
        super().__init__(f"worker interrupted by signal {signum}")


def _interrupt(signum, frame):
    raise WorkerInterrupted(signum)


class RecordWriter:
    def __init__(self, stream: TextIO):
        self.stream = stream

    def emit(self, kind: str, **fields: Any) -> None:
        record = {"schema": WORKER_SCHEMA, "record": kind, **fields}
        previous = signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGINT, signal.SIGTERM})
        try:
            self.stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
            self.stream.flush()
        finally:
            signal.pthread_sigmask(signal.SIG_SETMASK, previous)


def _load_model(model_path, device, compute_type, hub_cache):
    engine = load_engine()
    return engine, engine.WhisperModel(str(model_path), device=device, compute_type=compute_type,
                                       local_files_only=True, download_root=str(hub_cache))


def verify_worker_model(model_path, model_manifest_digest, verification_dir):
    if not HEX_DIGEST.fullmatch(model_manifest_digest):
        raise ValueError("model manifest digest must be SHA-256")
    try:
        observation = verify_manifest(model_path, read_json(model_path / MODEL_MANIFEST), model_manifest_digest,
                                      use_cache=True, verification_dir=verification_dir)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise LocalError("model-not-verified", str(exc), "depose local model import DIR") from exc
    return observation


def run_worker(request_path: Path, output_path: Path, *, model_path: Path,
               model_manifest_digest: str, hub_cache: Path, device: str, compute_type: str,
               verification_dir: Path | None = None, gpu_memory_margin_mb: int = 512,
               model_loader=_load_model, configure_cache=True) -> int:
    """Stream native objects and explicit outcomes; never overwrite an attempt."""
    with output_path.open("x", encoding="utf-8") as stream:
        writer = RecordWriter(stream)
        writer.emit("start", engine="faster-whisper", representation="native-object-serialization",
                    verbatim_response=False, model_manifest_digest=model_manifest_digest,
                    requested_device=device, requested_compute_type=compute_type,
                    temperature_fallback=False)
        stage = "preflight"
        current = None
        completed = 0
        segment_count = 0
        started = time.perf_counter()
        load_started = None
        inference_started = None
        status = "complete"
        error = None
        try:
            if configure_cache:
                configure_offline(hub_cache)
            if device not in ("cpu", "cuda") or not compute_type or compute_type in ("auto", "default"):
                raise ValueError("worker requires an explicit device and compute type")
            observation = verify_worker_model(model_path, model_manifest_digest, verification_dir)
            writer.emit("model-verified", storage_kind="owned", verification=observation)
            request = WorkerRequest.from_dict(read_json(request_path))
            if not request.audio_path.is_file():
                raise ValueError("input audio does not exist")
            writer.emit("request", audio_path=str(request.audio_path), language=request.language,
                        chunks=[dataclasses.asdict(chunk) for chunk in request.chunks],
                        decoding=request.decoding, mode=request.mode)
            stage = "load"
            load_started = time.perf_counter()
            engine, model = model_loader(model_path, device, compute_type, hub_cache)
            load_seconds = time.perf_counter() - load_started
            load_started = None
            writer.emit("loaded", load_wall_seconds=load_seconds, versions=_versions(engine),
                        device=model.model.device, compute_type=model.model.compute_type,
                        model_manifest_digest=model_manifest_digest)
            stage = "decode-audio"
            decode_started = time.perf_counter()
            sample_rate = model.feature_extractor.sampling_rate
            audio = read_reference_audio(request.audio_path, sample_rate)
            writer.emit("audio", reader="wav-pcm-s16le-mono", sample_rate=sample_rate, samples=len(audio),
                        decode_wall_seconds=time.perf_counter() - decode_started)
            for index, chunk in enumerate(request.chunks):
                stage = "between-chunks"
                check_chunk_margin(device, gpu_memory_margin_mb, writer, {"id": chunk.id, "index": index})
                current = {"index": index, "id": chunk.id}
                segment_count = 0
                stage = "infer"
                inference_started = time.perf_counter()
                first, last = round(chunk.input_start * sample_rate), round(chunk.input_end * sample_rate)
                writer.emit("chunk-start", chunk=current, bounds=dataclasses.asdict(chunk),
                            sample_start=first, sample_end=last, timing_origin="padded-input-relative")
                if last > len(audio) or first >= last:
                    raise ValueError("chunk input bounds exceed audio or contain no samples")
                if request.mode == "identify-language":
                    language, probability, probabilities = model.detect_language(audio=audio[first:last], **request.decoding)
                    if (not isinstance(language, str) or not language or not math.isfinite(probability)
                            or not 0 <= probability <= 1 or any(not math.isfinite(p) or not 0 <= p <= 1 for _, p in probabilities)):
                        raise ValueError("language identification must return finite probabilities")
                    writer.emit("language-identification", chunk=current,
                        native={"language": language, "probability": probability,
                                "probabilities": serialize_native(probabilities)},
                        sample_start=first, sample_end=min(last, first + sample_rate * 30))
                else:
                    segments, info = model.transcribe(audio[first:last], language=request.language, **request.decoding)
                    writer.emit("chunk-info", chunk=current, native=serialize_native(info))
                    for segment in segments:
                        writer.emit("segment", chunk=current, segment_index=segment_count,
                                    native=serialize_native(segment))
                        segment_count += 1
                infer_seconds = time.perf_counter() - inference_started
                writer.emit("chunk-end", chunk=current, status="complete", segment_count=segment_count,
                            result_kind="nonempty" if segment_count else "successful-empty",
                            inference_wall_seconds=infer_seconds)
                completed += 1
                current = None
                inference_started = None
        except (KeyboardInterrupt, WorkerInterrupted) as exc:
            status, error = "interrupted", _error(exc)
        except Exception as exc:
            status, error = "partial", _error(exc)
        if load_started is not None:
            writer.emit("load-failed", load_wall_seconds=time.perf_counter() - load_started, error=error)
        if current is not None:
            writer.emit("chunk-end", chunk=current, status=status, segment_count=segment_count,
                        result_kind="partial" if segment_count else "none", error=error,
                        inference_wall_seconds=time.perf_counter() - inference_started)
        writer.emit("terminal", status=status, completed_chunks=completed, failing_chunk=current,
                    stage=stage, error=error, wall_seconds=time.perf_counter() - started)
        os.fsync(stream.fileno())
    return {"complete": 0, "partial": 3, "interrupted": 130}[status]


def _serve_attempts(args, options, attempt, load):
    # The parent passes paths only. Each attempt still verifies its runtime input and writes its own stream.
    configure_offline(args.hub_cache)
    loader = lru_cache(maxsize=1)(load)
    with os.fdopen(args.control_fd, "w", encoding="ascii", buffering=1) as responses:
        while select.select([sys.stdin], [], [], args.warm_seconds)[0]:
            line = sys.stdin.readline()
            if not line:
                break
            command = json.loads(line)
            if command == {"action": "preload"}:
                try:
                    verify_worker_model(args.model, args.model_manifest_digest, args.verification_dir)
                    loader(args.model, args.device, args.compute_type, args.hub_cache)
                except Exception:
                    loader.cache_clear()
                    print(3, file=responses, flush=True)
                else:
                    print(0, file=responses, flush=True)
                continue
            request, output, scratch = command
            token = verification_scratch.set(Path(scratch) if scratch else None)
            try:
                code = attempt(Path(request), Path(output), model_loader=loader, configure_cache=False, **options)
                # Mark the idle state before acknowledging the completed attempt.
                if code:
                    loader.cache_clear()
                print(code, file=responses, flush=True)
            finally:
                verification_scratch.reset(token)
    return 0


def main(argv: list[str] | None = None, *, attempt=None, load=None) -> int:
    from . import key_variables
    key_variables.remove()  # before an engine loads or a child starts
    attempt = attempt or run_worker
    load = load or _load_model
    parser = argparse.ArgumentParser(description="Owned offline transcription worker")
    parser.add_argument("--request", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--control-fd", type=int)
    parser.add_argument("--warm-seconds", type=int)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--model-manifest-digest", required=True)
    parser.add_argument("--hub-cache", type=Path, required=True)
    parser.add_argument("--verification-dir", type=Path)
    parser.add_argument("--verification-scratch", type=Path)
    parser.add_argument("--gpu-memory-margin-mb", type=int, default=512)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--compute-type", required=True)
    args = parser.parse_args(argv)
    if args.control_fd is None:
        if args.request is None or args.output is None or args.warm_seconds is not None:
            parser.error("--request and --output are required for one attempt")
    elif (args.request is not None or args.output is not None
            or args.warm_seconds is not None and args.warm_seconds < 1):
        parser.error("a controlled worker accepts only a positive idle expiry when supplied")
    token = verification_scratch.set(args.verification_scratch)
    previous = {signum: signal.signal(signum, _interrupt) for signum in (signal.SIGINT, signal.SIGTERM)}
    try:
        options = dict(model_path=args.model, model_manifest_digest=args.model_manifest_digest,
                       hub_cache=args.hub_cache, device=args.device, compute_type=args.compute_type,
                       verification_dir=args.verification_dir, gpu_memory_margin_mb=args.gpu_memory_margin_mb)
        if args.control_fd is not None:
            return _serve_attempts(args, options, attempt, load)
        return attempt(args.request, args.output, **options)
    finally:
        verification_scratch.reset(token)
        for signum, handler in previous.items():
            signal.signal(signum, handler)


if __name__ == "__main__":
    raise SystemExit(main())
