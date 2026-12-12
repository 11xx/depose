"""Bounded offline transformer inference over prepared reference samples."""
from __future__ import annotations

import argparse
import dataclasses
import importlib
import math
import os
import signal
import time
import wave
from pathlib import Path

from .assets import MODEL_MANIFEST, LocalError, read_json, verification_scratch
from .families import (FAST_ENGINE, FAST_WINDOW_SECONDS, COHERE_DECODER_POSITIONS, COHERE_MAX_INPUT_SECONDS, COHERE_MAX_NEW_TOKENS,
                       COHERE_TOKENS_PER_SECOND, ALIGNER_MAX_INPUT_SECONDS, compute_types)
from .gpu import check_chunk_margin
from .hypotheses import repetition_observation
from .models import verify_manifest
from .snapshot import verify_snapshot
from .worker import RecordWriter, WorkerInterrupted, WorkerRequest, _error, _interrupt, _version, configure_offline, serialize_native

COHERE_DECODING = {"batch_size": 1, "compile": False, "pipeline_detokenization": False,
                   "punctuation": True, "do_sample": False, "num_beams": 1,
                   "max_new_tokens": COHERE_MAX_NEW_TOKENS,
                   "tokens_per_second": COHERE_TOKENS_PER_SECOND, "seed": 0}
COHERE_LANGUAGES = ("en", "fr", "de", "es", "it", "pt", "nl", "pl", "el", "ar", "ja", "zh", "vi", "ko")
ALIGN_LANGUAGES = ("en", "pt", "zh", "yue", "fr", "de", "it", "ja", "ko", "ru", "es")
ALIGN_DECODING = {"batch_size": 1, "compile": False, "seed": 0, "attention": "eager",
                  "normalization": "Qwen3ASRProcessor.split_words_for_alignment"}


def language_code(language: str | None, engine: str = "cohere-transcribe") -> str:
    code = (language or "").lower().split("-", 1)[0]
    supported = COHERE_LANGUAGES if engine == "cohere-transcribe" else ALIGN_LANGUAGES
    if code not in supported:
        raise LocalError("language-required", "This stage requires one explicit supported language",
                         "Supply an explicit --language code, or select a language-identifying route.")
    return code


def parse_request(record: dict, engine: str):
    options = COHERE_DECODING if engine == "cohere-transcribe" else ALIGN_DECODING
    base = {key: value for key, value in record.items() if key not in ("transcripts", "window_languages")}
    request = WorkerRequest.from_dict(base, decoding_options=options)
    texts = record.get("transcripts")
    if engine == "qwen3-align":
        if (not isinstance(texts, dict) or set(texts) != {chunk.id for chunk in request.chunks}
                or any(not isinstance(text, str) for text in texts.values())):
            raise ValueError("alignment requires the exact text for every retained window")
    elif texts is not None:
        raise ValueError("ASR requests do not accept transcript inputs")
    windows = record.get("window_languages")
    if windows is not None:
        if (not isinstance(windows, dict) or set(windows) != {c.id for c in request.chunks}
                or any(not isinstance(item, dict) or set(item) - {"language", "source", "probability"}
                       or "language" not in item for item in windows.values())):
            raise ValueError("window_languages must identify every retained window and its source")
    else:
        language_code(request.language, engine)
    return request, texts


def alignment_units(words, timestamps, duration):
    units = []
    for index, word in enumerate(words):
        item = timestamps[index] if index < len(timestamps) else {}
        start, end = item.get("start_time"), item.get("end_time")
        valid = (item.get("text") == word and type(start) in (int, float) and type(end) in (int, float)
                 and math.isfinite(start) and math.isfinite(end) and 0 <= start < end <= duration)
        units.append({"word": word, "start": start if valid else None, "end": end if valid else None,
                      "matched": valid, "reason": None if valid else "missing-null-or-invalid-boundary"})
    return units


def cohere_hypothesis(model, processor, audio, language):
    prompt = model.build_prompt(language=language, punctuation=COHERE_DECODING["punctuation"])
    inputs = processor(audio=[audio], text=[prompt], sampling_rate=16000, return_tensors="pt",
                       return_attention_mask=True)
    inputs = {key: value.to(model.device) for key, value in inputs.items()}
    inputs["decoder_input_ids"] = inputs.pop("input_ids")
    inputs["decoder_attention_mask"] = inputs.pop("attention_mask")
    prompt_ids = inputs["decoder_input_ids"].cpu().tolist()[0]
    limit = min(COHERE_DECODING["max_new_tokens"],
                math.ceil(len(audio) * COHERE_DECODING["tokens_per_second"] / 16000) + 1)
    if len(prompt_ids) + limit > COHERE_DECODER_POSITIONS:
        raise ValueError("Cohere prompt and generation bound exceed decoder capacity")
    sequences = model.generate(**inputs, max_new_tokens=limit, do_sample=COHERE_DECODING["do_sample"],
                               num_beams=COHERE_DECODING["num_beams"], use_cache=True,
                               decoder_start_token_id=prompt_ids[0], return_dict_in_generate=False).cpu().tolist()
    if len(sequences) != 1 or sequences[0][:len(prompt_ids)] != prompt_ids:
        raise ValueError("Cohere generation must retain the single window's decoder prompt")
    generated = sequences[0][len(prompt_ids):]
    eos = processor.tokenizer.eos_token_id
    eos_reached = eos in generated
    count = generated.index(eos) + 1 if eos_reached else len(generated)
    if count > limit or not eos_reached and count != limit:
        raise ValueError("Cohere generation stopped without EOS or the recorded token bound")
    tokens = generated[:count - 1] if eos_reached else generated
    text = processor.tokenizer.batch_decode([tokens], skip_special_tokens=True)[0].strip()
    return {"text": text, "raw": {"sequences": sequences},
            "generation": {"generated_tokens": count, "max_new_tokens": limit,
                           "limit_reached": count == limit, "eos_reached": eos_reached,
                           "stop_reason": "eos" if eos_reached else "max-new-tokens"}}


def load_backend(engine: str, model_path: Path, device: str, compute_type: str):
    torch = importlib.import_module("torch")
    transformers = importlib.import_module("transformers")
    torch.manual_seed(0)
    remote_code = engine == "cohere-transcribe"
    processor = transformers.AutoProcessor.from_pretrained(str(model_path), trust_remote_code=remote_code,
                                                           local_files_only=True, token=False)
    if remote_code:
        model = transformers.AutoModelForSpeechSeq2Seq.from_pretrained(
            str(model_path), trust_remote_code=True, local_files_only=True, token=False,
            torch_dtype=getattr(torch, compute_type)).to(device).eval()
    else:
        model = transformers.AutoModelForTokenClassification.from_pretrained(
            str(model_path), local_files_only=True, token=False, trust_remote_code=False,
            dtype=getattr(torch, compute_type), attn_implementation="eager").to(device).eval()

    class Backend:
        def infer(self, audio, language, text=None):
            if engine == "qwen3-align":
                if not text:
                    return {"text": text, "raw": [], "word_lists": [[]], "units": []}
                inputs, words = processor.prepare_forced_aligner_inputs(
                    audio=audio, transcript=text, language=language, sampling_rate=16000, return_tensors="pt")
                inputs = inputs.to(model.device, model.dtype)
                with torch.inference_mode():
                    outputs = model(**inputs)
                timestamps = processor.decode_forced_alignment(
                    logits=outputs.logits, input_ids=inputs["input_ids"], word_lists=words,
                    timestamp_token_id=model.config.timestamp_token_id)[0]
                return {"text": text, "raw": timestamps, "word_lists": words,
                        "class_ids": outputs.logits.argmax(dim=-1).cpu().tolist(),
                        "timestamp_token_id": model.config.timestamp_token_id,
                        "timestamp_segment_time": processor.timestamp_segment_time,
                        "units": alignment_units(words[0], timestamps, len(audio) / 16000)}
            with torch.inference_mode():
                return cohere_hypothesis(model, processor, audio, language)

    return Backend()


def validate_pcm(path: Path, chunks, *, engine="cohere-transcribe") -> int:
    cap = {"cohere-transcribe": COHERE_MAX_INPUT_SECONDS, FAST_ENGINE: FAST_WINDOW_SECONDS}.get(engine, ALIGNER_MAX_INPUT_SECONDS)
    with wave.open(str(path), "rb") as reader:
        if (reader.getcomptype() != "NONE" or reader.getnchannels() != 1
                or reader.getsampwidth() != 2 or reader.getframerate() != 16000):
            raise ValueError("input audio must be 16-bit mono PCM WAV at 16000 Hz")
        samples = reader.getnframes()
    for chunk in chunks:
        first, last = round(chunk.input_start * 16000), round(chunk.input_end * 16000)
        if not 0 <= first < last <= samples or last - first > cap * 16000:
            raise ValueError(f"window must contain reference samples and fit the {cap:g} second {engine} cap")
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
               manifest_path: Path | None = None, approved_hub: Path | None = None,
               verification_dir: Path | None = None, gpu_memory_margin_mb: int = 512) -> int:
    with output_path.open("x", encoding="utf-8") as stream:
        writer = RecordWriter(stream)
        decoding = COHERE_DECODING if engine == "cohere-transcribe" else ALIGN_DECODING
        writer.emit("start", engine=engine, requested_device=device, requested_compute_type=compute_type,
                    model_manifest_digest=model_manifest_digest, decoding=decoding,
                    representation="native-object-serialization", verbatim_response=False)
        started = time.perf_counter()
        status, error, stage = "complete", None, "preflight"
        current, completed, load_started, infer_started = None, 0, None, None
        try:
            configure_offline(hub_cache)
            os.environ["HF_MODULES_CACHE"] = str(hub_cache / "modules")
            if engine not in ("cohere-transcribe", "qwen3-align") or compute_type not in compute_types(engine, device):
                raise ValueError("runtime family requires an explicit supported precision")
            manifest = read_json(manifest_path or model_path / MODEL_MANIFEST)
            if manifest["engine"] != engine:
                raise ValueError("worker and model family differ")
            try:
                if manifest.get("storage", {}).get("kind") == "borrowed-hf-snapshot":
                    root, observation = verify_snapshot(manifest, approved_hub, model_manifest_digest,
                                                         use_cache=True, verification_dir=verification_dir)
                    if root.resolve() != model_path.resolve():
                        raise ValueError("borrowed model path differs from the approved snapshot")
                else:
                    observation = verify_manifest(model_path, manifest, model_manifest_digest,
                                                  use_cache=True, verification_dir=verification_dir)
            except (OSError, ValueError, KeyError, TypeError) as exc:
                raise LocalError("model-not-verified", str(exc), "Restore and verify the pinned model assets.") from exc
            writer.emit("model-verified", storage_kind=manifest.get("storage", {}).get("kind", "owned"),
                        verification=observation)
            payload = read_json(request_path)
            request, texts = parse_request(payload, engine)
            window_languages = payload.get("window_languages")
            language = language_code(request.language, engine) if window_languages is None else None
            writer.emit("request", audio_path=str(request.audio_path), language=language,
                        requested_language=request.language, chunks=[dataclasses.asdict(c) for c in request.chunks],
                        decoding=request.decoding)
            samples = validate_pcm(request.audio_path, request.chunks, engine=engine)
            writer.emit("audio", reader="wav-pcm-s16le-mono", sample_rate=16000, samples=samples,
                        decode_wall_seconds=0.0, allocation="bounded-window")
            stage, load_started = "load", time.perf_counter()
            backend = load_backend(engine, model_path, device, compute_type)
            writer.emit("loaded", load_wall_seconds=time.perf_counter() - load_started, device=device,
                        compute_type=compute_type, model_manifest_digest=model_manifest_digest,
                        versions={name: _version(name) for name in ("torch", "transformers")})
            load_started = None
            for index, chunk in enumerate(request.chunks):
                stage = "between-chunks"
                check_chunk_margin(device, gpu_memory_margin_mb, writer, {"id": chunk.id, "index": index})
                stage, current, infer_started = "infer", {"id": chunk.id, "index": index}, time.perf_counter()
                first, last = round(chunk.input_start * 16000), round(chunk.input_end * 16000)
                writer.emit("chunk-start", chunk=current, bounds=dataclasses.asdict(chunk),
                            sample_start=first, sample_end=last, timing_origin="padded-input-relative")
                language_source = window_languages.get(chunk.id) if window_languages is not None else None
                if language_source is not None:
                    try:
                        language = language_code(language_source["language"], engine)
                    except LocalError:
                        error = {"code": "language-unsupported", "identified_language": language_source["language"],
                                 "language_source": language_source, "engine": engine,
                                 "recovery": "Select a route supporting the observed language."}
                        writer.emit("window-outcome", chunk=current, observation=error)
                        writer.emit("chunk-end", chunk=current, status="partial", result_kind="none", segment_count=0,
                                    error=error, inference_wall_seconds=time.perf_counter() - infer_started)
                        status, current, infer_started = "partial", None, None
                        continue
                audio = read_window(request.audio_path, first, last)
                native = (backend.infer(audio, language, texts[chunk.id]) if texts is not None
                          else backend.infer(audio, language))
                writer.emit("alignment" if texts is not None else "hypothesis", chunk=current, sample_start=first, sample_end=last,
                            language=language, language_source=language_source, native=serialize_native(native))
                repetition = repetition_observation(native["text"]) if texts is None else None
                if repetition:
                    writer.emit("repetition-loop", chunk=current, observation=repetition.to_dict())
                truncation = None
                if native.get("generation", {}).get("stop_reason") == "max-new-tokens":
                    truncation = {"code": "generation-truncated", "message": "Cohere reached its token bound without EOS",
                                  "recovery": "Submit a fresh job with shorter input windows.",
                                  **native["generation"]}
                    writer.emit("truncation", chunk=current, observation=truncation)
                    status, error = "partial", truncation
                if native["text"]:
                    writer.emit("segment", chunk=current, segment_index=0,
                                native={"text": native["text"], "start": None, "end": None,
                                        "words": native.get("units", []),
                                        "timing_origin": "aligned" if texts is not None else "untimed",
                                        "word_joiner": "" if language == "zh" else " "})
                writer.emit("chunk-end", chunk=current, status="partial" if truncation else "complete",
                            error=truncation, segment_count=int(bool(native["text"])),
                            result_kind="nonempty" if native["text"] else "successful-empty",
                            inference_wall_seconds=time.perf_counter() - infer_started)
                completed += int(truncation is None)
                current, infer_started = None, None
        except (KeyboardInterrupt, WorkerInterrupted) as exc:
            status, error = "interrupted", _error(exc)
        except Exception as exc:
            status, error = "partial", _error(exc)
            if engine == "qwen3-align" and stage == "infer":
                error.update(code="alignment-failed", recovery="Retain ASR text and rerun alignment explicitly.")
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
    from . import key_variables
    key_variables.remove()  # before an engine loads or a child starts
    parser = argparse.ArgumentParser(description="Owned offline transformer worker")
    for name in ("request", "output", "model", "hub-cache", "manifest", "approved-hub"):
        parser.add_argument("--" + name, type=Path, required=name not in ("manifest", "approved-hub"))
    parser.add_argument("--verification-dir", type=Path)
    parser.add_argument("--verification-scratch", type=Path)
    parser.add_argument("--engine", default="cohere-transcribe")
    parser.add_argument("--model-manifest-digest", required=True)
    parser.add_argument("--gpu-memory-margin-mb", type=int, default=512)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--compute-type", required=True)
    args = parser.parse_args(argv)
    token = verification_scratch.set(args.verification_scratch)
    previous = {sig: signal.signal(sig, _interrupt) for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        return run_worker(args.request, args.output, model_path=args.model, model_manifest_digest=args.model_manifest_digest,
                          hub_cache=args.hub_cache, device=args.device, compute_type=args.compute_type,
                          engine=args.engine, manifest_path=args.manifest, approved_hub=args.approved_hub,
                          verification_dir=args.verification_dir, gpu_memory_margin_mb=args.gpu_memory_margin_mb)
    finally:
        verification_scratch.reset(token)
        for sig, handler in previous.items():
            signal.signal(sig, handler)


if __name__ == "__main__":
    raise SystemExit(main())
