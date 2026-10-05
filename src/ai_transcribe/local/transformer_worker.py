"""Bounded offline transformer inference over prepared reference samples."""
from __future__ import annotations

import argparse
import dataclasses
import importlib
import os
import signal
import time
import wave
from pathlib import Path

from .assets import MODEL_MANIFEST, LocalError, read_json
from .families import compute_types
from .models import check_manifest
from .snapshot import verify_snapshot
from .worker import RecordWriter, WorkerInterrupted, WorkerRequest, _error, _interrupt, _version, configure_offline, serialize_native

COHERE_DECODING = {"batch_size": 1, "compile": False, "pipeline_detokenization": False,
                   "punctuation": True, "do_sample": False, "num_beams": 1,
                   "max_new_tokens": 256, "seed": 0}
COHERE_LANGUAGES = ("en", "fr", "de", "es", "it", "pt", "nl", "pl", "el", "ar", "ja", "zh", "vi", "ko")


def language_code(language: str | None) -> str:
    code = (language or "").lower().split("-", 1)[0]
    if code not in COHERE_LANGUAGES:
        raise LocalError("language-required", "Cohere requires one explicit supported language and has no LID",
                         "Supply an explicit --language code, or select a language-identifying route.")
    return code


def load_backend(engine: str, model_path: Path, device: str, compute_type: str):
    torch = importlib.import_module("torch")
    transformers = importlib.import_module("transformers")
    torch.manual_seed(0)
    processor = transformers.AutoProcessor.from_pretrained(str(model_path), trust_remote_code=True,
                                                           local_files_only=True, token=False)
    model = transformers.AutoModelForSpeechSeq2Seq.from_pretrained(
        str(model_path), trust_remote_code=True, local_files_only=True, token=False,
        torch_dtype=getattr(torch, compute_type)).to(device).eval()

    class Backend:
        def infer(self, audio, language, text=None):
            with torch.inference_mode():
                result = model.transcribe(processor=processor, language=language, audio_arrays=[audio],
                                          sample_rates=[16000], batch_size=1, compile=False,
                                          pipeline_detokenization=False, punctuation=True)
            if not isinstance(result, list) or len(result) != 1 or not isinstance(result[0], str):
                raise ValueError("Cohere must return one text hypothesis per window")
            return {"text": result[0], "raw": result}

    return Backend()


def validate_pcm(path: Path, chunks) -> int:
    with wave.open(str(path), "rb") as reader:
        if (reader.getcomptype() != "NONE" or reader.getnchannels() != 1
                or reader.getsampwidth() != 2 or reader.getframerate() != 16000):
            raise ValueError("input audio must be 16-bit mono PCM WAV at 16000 Hz")
        samples = reader.getnframes()
    for chunk in chunks:
        first, last = round(chunk.input_start * 16000), round(chunk.input_end * 16000)
        if not 0 <= first < last <= samples or last - first > 35 * 16000:
            raise ValueError("window must contain reference samples and fit the 35 second cap")
    return samples


def read_window(path: Path, first: int, last: int):
    with wave.open(str(path), "rb") as reader:
        reader.setpos(first)
        pcm = reader.readframes(last - first)
    if len(pcm) != 2 * (last - first):
        raise ValueError("prepared PCM is truncated")
    numpy = importlib.import_module("numpy")
    return numpy.frombuffer(pcm, dtype="<i2").astype(numpy.float32) / 32768.0


def run_worker(request_path: Path, output_path: Path, *, model_path: Path, model_manifest_digest: str,
               hub_cache: Path, device: str, compute_type: str, engine: str = "cohere-transcribe",
               manifest_path: Path | None = None, approved_hub: Path | None = None) -> int:
    with output_path.open("x", encoding="utf-8") as stream:
        writer = RecordWriter(stream)
        writer.emit("start", engine=engine, requested_device=device, requested_compute_type=compute_type,
                    model_manifest_digest=model_manifest_digest, decoding=COHERE_DECODING,
                    representation="native-object-serialization", verbatim_response=False)
        started = time.perf_counter()
        status, error, stage = "complete", None, "preflight"
        current, completed, load_started, infer_started = None, 0, None, None
        try:
            configure_offline(hub_cache)
            os.environ["HF_MODULES_CACHE"] = str(hub_cache / "modules")
            if engine != "cohere-transcribe" or compute_type not in compute_types(engine, device):
                raise ValueError("runtime family requires an explicit supported precision")
            manifest = read_json(manifest_path or model_path / MODEL_MANIFEST)
            if manifest["engine"] != engine:
                raise ValueError("worker and model family differ")
            try:
                if manifest.get("storage", {}).get("kind") == "borrowed-hf-snapshot":
                    root, observation = verify_snapshot(manifest, approved_hub, model_manifest_digest)
                    if root.resolve() != model_path.resolve():
                        raise ValueError("borrowed model path differs from the approved snapshot")
                else:
                    check_manifest(model_path, manifest, model_manifest_digest)
                    observation = {"verified": True, "kind": "full-sha256", "observed_at": time.time()}
            except (OSError, ValueError, KeyError, TypeError) as exc:
                raise LocalError("model-not-verified", str(exc), "Restore and verify the pinned model assets.") from exc
            writer.emit("model-verified", storage_kind=manifest.get("storage", {}).get("kind", "owned"),
                        verification=observation)
            request = WorkerRequest.from_dict(read_json(request_path), decoding_options=COHERE_DECODING)
            language = language_code(request.language)
            writer.emit("request", audio_path=str(request.audio_path), language=language,
                        requested_language=request.language, chunks=[dataclasses.asdict(c) for c in request.chunks],
                        decoding=request.decoding)
            samples = validate_pcm(request.audio_path, request.chunks)
            writer.emit("audio", reader="wav-pcm-s16le-mono", sample_rate=16000, samples=samples,
                        decode_wall_seconds=0.0, allocation="bounded-window")
            stage, load_started = "load", time.perf_counter()
            backend = load_backend(engine, model_path, device, compute_type)
            writer.emit("loaded", load_wall_seconds=time.perf_counter() - load_started, device=device,
                        compute_type=compute_type, model_manifest_digest=model_manifest_digest,
                        versions={name: _version(name) for name in ("torch", "transformers")})
            load_started = None
            for index, chunk in enumerate(request.chunks):
                stage, current, infer_started = "infer", {"id": chunk.id, "index": index}, time.perf_counter()
                first, last = round(chunk.input_start * 16000), round(chunk.input_end * 16000)
                writer.emit("chunk-start", chunk=current, bounds=dataclasses.asdict(chunk),
                            sample_start=first, sample_end=last, timing_origin="padded-input-relative")
                audio = read_window(request.audio_path, first, last)
                native = backend.infer(audio, language)
                writer.emit("hypothesis", chunk=current, sample_start=first, sample_end=last,
                            language=language, native=serialize_native(native))
                if native["text"]:
                    writer.emit("segment", chunk=current, segment_index=0,
                                native={"text": native["text"], "start": None, "end": None, "words": []})
                writer.emit("chunk-end", chunk=current, status="complete", segment_count=int(bool(native["text"])),
                            result_kind="nonempty" if native["text"] else "successful-empty",
                            inference_wall_seconds=time.perf_counter() - infer_started)
                completed += 1
                current, infer_started = None, None
        except (KeyboardInterrupt, WorkerInterrupted) as exc:
            status, error = "interrupted", _error(exc)
        except Exception as exc:
            status, error = "partial", _error(exc)
        if load_started is not None:
            writer.emit("load-failed", load_wall_seconds=time.perf_counter() - load_started, error=error)
        if current is not None:
            writer.emit("chunk-end", chunk=current, status=status, segment_count=0, result_kind="none",
                        error=error, inference_wall_seconds=time.perf_counter() - infer_started)
        writer.emit("terminal", status=status, completed_chunks=completed, failing_chunk=current,
                    stage=stage, error=error, wall_seconds=time.perf_counter() - started)
        os.fsync(stream.fileno())
    return {"complete": 0, "partial": 3, "interrupted": 130}[status]


def main(argv=None):
    parser = argparse.ArgumentParser(description="Owned offline transformer worker")
    for name in ("request", "output", "model", "hub-cache", "manifest", "approved-hub"):
        parser.add_argument("--" + name, type=Path, required=name not in ("manifest", "approved-hub"))
    parser.add_argument("--engine", default="cohere-transcribe")
    parser.add_argument("--model-manifest-digest", required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--compute-type", required=True)
    args = parser.parse_args(argv)
    previous = {sig: signal.signal(sig, _interrupt) for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        return run_worker(args.request, args.output, model_path=args.model, model_manifest_digest=args.model_manifest_digest,
                          hub_cache=args.hub_cache, device=args.device, compute_type=args.compute_type,
                          engine=args.engine, manifest_path=args.manifest, approved_hub=args.approved_hub)
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


if __name__ == "__main__":
    raise SystemExit(main())
