"""Bounded FP16 transcription of prepared PCM with the native CUDA pipeline."""
from __future__ import annotations

import dataclasses
import math
import os
import re
import time

from .assets import MODEL_MANIFEST, read_json
from .families import FAST_DECODING, FAST_ENGINE, FAST_MODEL, FAST_WINDOW_SECONDS
from .gpu import check_chunk_margin
from .transformer_worker import read_window, validate_pcm
from .worker import (RecordWriter, WorkerInterrupted, WorkerRequest, _error, _version,
                     configure_offline, main as worker_main, verify_worker_model)


def load_model(model_path, device, compute_type, hub_cache):
    import scriptrs

    if (device, compute_type, scriptrs.BACKEND) != ("cuda", "float16", "cuda"):
        raise ValueError("Parakeet requires the FP16 CUDA runtime")
    if read_json(model_path / MODEL_MANIFEST)["engine"] != FAST_ENGINE:
        raise ValueError("worker and model family differ")
    # The native loader requires a versioned subdirectory. Keep the verified store immutable.
    directory = hub_cache / FAST_MODEL
    directory.symlink_to(model_path, target_is_directory=True)
    try:
        model = scriptrs.Pipeline.from_dir(hub_cache, "parakeet/v3", precision=FAST_DECODING["precision"])
    finally:
        directory.unlink()
    if model.max_chunk_seconds < FAST_WINDOW_SECONDS:
        raise ValueError("The runtime cannot process the planned window size")
    return model


def segment(result, duration):
    """Keep subword scores at token scope. Group visible words for overlap ownership."""
    tokens = []
    pieces = []
    for token in result.tokens:
        if (not 0 <= token.start <= token.end or not math.isfinite(token.end)
                or not 0 <= token.confidence <= 1):
            raise ValueError("Invalid token timing or confidence")
        tokens.append({"id": token.token_id, "text": token.text, "start": token.start,
                       "end": token.end, "confidence": token.confidence})
        for piece in re.findall(r"\s+|\S+", token.text):
            if piece.isspace() or not pieces:
                pieces.append({"word": piece, "start": token.start, "end": token.end})
            else:
                pieces[-1]["word"] += piece
                pieces[-1]["end"] = token.end
    words = [word for word in pieces if word["word"].strip()]
    if "".join(word["word"] for word in words).split() != result.text.split():
        raise ValueError("Token text does not match the transcript")
    for word in words:
        word["start"] = min(word["start"], duration)
        word["end"] = min(word["end"], duration)
    return {"text": result.text, "tokens": tokens, "words": words, "text_timing_basis": "engine-token-spans",
            "chunks": [{"start": c.start, "end": c.end, "text": c.text} for c in result.chunks]}


def run_worker(request_path, output_path, *, model_path, model_manifest_digest, hub_cache,
               device, compute_type, verification_dir=None, gpu_memory_margin_mb=512,
               model_loader=load_model, configure_cache=True):
    started = time.perf_counter()
    completed, current = 0, None
    status, error, stage = "complete", None, "preflight"
    with output_path.open("x", encoding="utf-8") as stream:
        writer = RecordWriter(stream)
        writer.emit("start", engine=FAST_ENGINE, requested_device=device, requested_compute_type=compute_type,
                    model_manifest_digest=model_manifest_digest, representation="native-object-serialization",
                    verbatim_response=False)
        try:
            if configure_cache:
                configure_offline(hub_cache)
            observation = verify_worker_model(model_path, model_manifest_digest, verification_dir)
            writer.emit("model-verified", storage_kind="owned", verification=observation)
            request = WorkerRequest.from_dict(read_json(request_path), decoding_options=FAST_DECODING)
            if request.mode != "transcribe":
                raise ValueError("Parakeet supports transcription only")
            language = request.language.lower().split("-", 1)[0] if request.language else None
            writer.emit("request", audio_path=str(request.audio_path), language=language,
                        requested_language=request.language, decoding=request.decoding,
                        chunks=[dataclasses.asdict(c) for c in request.chunks])
            samples = validate_pcm(request.audio_path, request.chunks, engine=FAST_ENGINE)
            writer.emit("audio", reader="wav-pcm-s16le-mono", sample_rate=16000, samples=samples,
                        allocation="bounded-batch")
            stage, load_start = "load", time.perf_counter()
            model = model_loader(model_path, device, compute_type, hub_cache)
            writer.emit("loaded", device=device, compute_type=compute_type, model_manifest_digest=model_manifest_digest,
                        load_wall_seconds=time.perf_counter() - load_start, versions={FAST_ENGINE: _version(FAST_ENGINE)})
            width = request.decoding["max_batch"]
            for base in range(0, len(request.chunks), width):
                batch = request.chunks[base:base + width]
                stage = "between-chunks"
                check_chunk_margin(device, gpu_memory_margin_mb, writer, {"id": batch[0].id, "index": base})
                stage = "decode-audio"
                bounds = [(round(c.input_start * 16000), round(c.input_end * 16000)) for c in batch]
                audio = [read_window(request.audio_path, first, last) for first, last in bounds]
                stage, begin = "infer", time.perf_counter()
                for index, (chunk, (first, last)) in enumerate(zip(batch, bounds), base):
                    writer.emit("chunk-start", chunk={"index": index, "id": chunk.id},
                                bounds=dataclasses.asdict(chunk), sample_start=first, sample_end=last,
                                timing_origin="padded-input-relative")
                results = model.transcribe_many(audio, language=language, max_batch=width)
                if len(results) != len(batch):
                    raise ValueError("Incomplete transcription batch")
                writer.emit("batch", first_index=base, count=len(batch), inference_wall_seconds=time.perf_counter() - begin)
                for index, (chunk, result, (first, last)) in enumerate(zip(batch, results, bounds), base):
                    current = {"index": index, "id": chunk.id}
                    native = segment(result, (last - first) / 16000)
                    has_text = bool(native["text"].strip())
                    if has_text:
                        writer.emit("segment", chunk=current, segment_index=0, native=native)
                    writer.emit("chunk-end", chunk=current, status="complete", segment_count=int(has_text),
                                result_kind="nonempty" if has_text else "successful-empty")
                    completed += 1
                    current = None
        except (KeyboardInterrupt, WorkerInterrupted) as exc:
            status, error = "interrupted", _error(exc)
        except Exception as exc:
            status, error = "partial", _error(exc)
        if stage == "load" and error:
            writer.emit("load-failed", error=error, load_wall_seconds=time.perf_counter() - load_start)
        writer.emit("terminal", status=status, completed_chunks=completed, failing_chunk=current,
                    stage=stage, error=error, wall_seconds=time.perf_counter() - started)
        os.fsync(stream.fileno())
    return {"complete": 0, "partial": 3, "interrupted": 130}[status]


def main(argv=None):
    return worker_main(argv, attempt=run_worker, load=load_model)


if __name__ == "__main__":
    raise SystemExit(main())
