"""Requests and observations for the installed local worker protocols."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .._archive import read_bytes
from ..domain import ChunkPlan, EngineLimits, Producer, ProviderFailure
from ..local.assets import HEX_DIGEST
from ..local.families import (ALIGNER_MAX_INPUT_SECONDS, COHERE_MAX_INPUT_SECONDS, FAST_ENGINE,
                              FAST_DECODING, FAST_WINDOW_SECONDS, window_seconds)
from ..local.transformer_worker import ALIGN_DECODING, COHERE_DECODING
from ..local.worker import LID_DECODING, WorkerRequest
from ..stage_tools import invalid, json_object
from .contract import ProviderAdapter, Reading, join_utterances

DEFAULT_ENGINE = "faster-whisper"
LANGUAGE_PROBE = DEFAULT_ENGINE
ALIGNMENT_ENGINE = "qwen3-align"


@dataclass(frozen=True)
class WorkerOptions:
    transcripts: dict | None = None
    window_languages: dict | None = None
    mode: str | None = None


@dataclass(frozen=True)
class LocalAdapter(ProviderAdapter[ChunkPlan, WorkerRequest, WorkerOptions, dict, Path]):
    engine: str
    decoding: dict | None = None
    limit: float | None = None
    composed: bool = False
    direct_pcm: bool = False
    automatic_hint: bool = False
    native_language: bool = False
    native_segment_timing: bool = False
    automatic_language_probe: bool = False
    arbitrary_models: bool = False
    scales_with_input: bool = False
    auxiliary_models: tuple[str, ...] = ()

    @property
    def producer(self):
        return Producer(f"ai-transcribe.{self.engine}-worker", "1")

    @property
    def selector_alias(self):
        return f"local:{self.engine}"

    def media(self, candidate=None):
        return "wav-pcm-s16le-mono"

    def limits(self, *, skips_audio=False):
        return EngineLimits(self.producer, max_input_seconds=self.limit or (60 if skips_audio else None))

    def engine_runner(self, infer_worker, worker):
        from ..engines import LocalEngine
        from ..local.composition import TransformerEngine
        return (TransformerEngine if self.composed else LocalEngine)(infer_worker, worker)

    def admission(self, model, chunks, sample_rate=16000):
        return (model if not self.composed and not self.scales_with_input else self.engine,
                {"input_seconds": window_seconds(chunks, sample_rate)} if self.scales_with_input else {})

    def worker_options(self):
        return {} if self.arbitrary_models else {"engine": self.engine}

    def request(self, candidate, source, options):
        decoding = LID_DECODING if options.mode == "identify-language" else self.decoding or source.decoding
        request = {"audio_path": str(source.audio_path), "language": source.language, "decoding": decoding,
                   "chunks": [chunk.worker_chunk() for chunk in candidate.chunks]}
        for name in ("transcripts", "window_languages", "mode"):
            value = getattr(options, name)
            if value is not None:
                request[name] = value
        return request

    def read(self, route, response, **context):
        rows = read_worker_output(response)
        segment_rows = [row for row in rows if row["record"] == "segment"]
        segments = tuple(row["native"] for row in segment_rows)
        loaded = next((row for row in rows if row["record"] == "loaded"), {})
        requested_language = next((row.get("language") for row in rows if row["record"] == "request"), None)
        info = [row for row in rows if row["record"] == "chunk-info"]
        hypotheses = [row for row in rows if row["record"] in ("hypothesis", "alignment")]
        # The response annotation describes the worker's language for that window.
        # Its retained language_source distinguishes identified input from a hint.
        annotations = [(row["chunk"]["id"], row.get("language")) for row in hypotheses]
        annotations += [(row["chunk"]["id"], row["native"].get("language")) for row in info]
        languages = {value if isinstance(value, str) and value.strip() else None for _, value in annotations}
        if {row["chunk"]["id"] for row in segment_rows} - {identifier for identifier, _ in annotations}:
            languages.add(None)
        language = next(iter(languages)) if len(languages) == 1 else None
        text = join_utterances(s["text"] for s in segments if isinstance(s.get("text"), str))
        return Reading(route, text=text or None, segments=segments,
                       language=language, reported_model=loaded.get("model_manifest_digest"), stream=rows,
                       evidence={"loaded": loaded, "requested_language": requested_language,
                                 "native_language": info[0]["native"].get("language") if info else None})


LOCAL = {
    FAST_ENGINE: LocalAdapter(FAST_ENGINE, FAST_DECODING, FAST_WINDOW_SECONDS, direct_pcm=True, automatic_hint=True,
                              native_segment_timing=True),
    DEFAULT_ENGINE: LocalAdapter(DEFAULT_ENGINE, native_language=True, native_segment_timing=True, arbitrary_models=True,
                                 auxiliary_models=("large-v3", "turbo")),
    "cohere-transcribe": LocalAdapter("cohere-transcribe", COHERE_DECODING, COHERE_MAX_INPUT_SECONDS,
                                     composed=True, automatic_language_probe=True),
    ALIGNMENT_ENGINE: LocalAdapter(ALIGNMENT_ENGINE, ALIGN_DECODING, ALIGNER_MAX_INPUT_SECONDS,
                                   scales_with_input=True),
}


def local_adapter(engine) -> LocalAdapter:
    return LOCAL[engine]


def supports_model_residency(engine):
    return engine in (DEFAULT_ENGINE, FAST_ENGINE)


def local_engines_with_segment_timing():
    return {adapter.engine for adapter in LOCAL.values() if adapter.native_segment_timing}


def composed_selector(route):
    return next((adapter for adapter in LOCAL.values() if adapter.composed and adapter.selector_alias == route), None)


def route_adapter(route):
    parts = route.split(":", 2)
    return LOCAL.get(parts[1]) if len(parts) > 1 and parts[0] == "local" else None


def observed_local_model(data):
    """Name a loaded model only when the inference binds it to verified assets."""
    verification = data.get("model_verification")
    digest = data.get("model_manifest_digest")
    model = data.get("model")
    # Older inferences stored the loaded device without a separate loaded digest.
    loaded_digest = data.get("loaded_model_manifest_digest", digest)
    if (isinstance(verification, dict) and verification.get("verified") is True
            and isinstance(digest, str) and HEX_DIGEST.fullmatch(digest) and loaded_digest == digest
            and verification.get("manifest_digest", digest) == digest
            and data.get("device") in ("cpu", "cuda") and not data.get("load_error")
            and isinstance(model, str) and model.strip() and model != digest):
        return model
    return None


def read_worker_output(path: Path) -> tuple[dict, ...]:
    """Read flushed records; a torn final record remains only in the raw artifact."""
    body = read_bytes(path)
    rows = []
    for line in body.splitlines(keepends=True):
        try:
            row = json_object(line, "worker_output")
        except ProviderFailure:
            if not line.endswith(b"\n") and body.endswith(line):
                break
            raise
        if row.get("schema") != "ai-transcribe-worker-output/1":
            raise invalid("worker_output", "Unsupported worker output schema")
        rows.append(row)
    return tuple(rows)
