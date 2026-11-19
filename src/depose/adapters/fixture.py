"""Scripted observations for offline contract tests."""
from __future__ import annotations

import os
from dataclasses import dataclass
from math import isfinite

from .. import _durability
from ..domain import (ErrorCode, EvidenceRecord, IdKind, OpaqueId, Problem, Processing,
                      Producer, Sha256, Status)
from ..engines import EngineResult
from ..pipeline.effects import publish_bytes, record_to
from ..stage_tools import invalid, json_object
from .contract import Reading

BACKEND = "fixture"
MODEL = "script"
ROUTE = f"{BACKEND}:{MODEL}"
SCRIPT_ENV = "DEPOSE_FIXTURE"
SCHEMA = "ai-transcribe-fixture/1"
PRODUCER = Producer("ai-transcribe.fixture", "1")
MAX_BYTES = 1024 * 1024


def _object(value, required, optional=()):
    if not isinstance(value, dict) or not set(required) <= value.keys() <= set(required) | set(optional):
        raise ValueError("unexpected or missing fields")


def _text(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("expected nonblank text")


def _interval(value):
    start, end = value.get("start"), value.get("end")
    if not (type(start) in (int, float) and type(end) in (int, float)
            and 0 <= start < end and isfinite(end)):
        raise ValueError("expected finite, positive intervals")


@dataclass(frozen=True)
class Script:
    body: bytes
    windows: tuple[dict, ...]

    @property
    def digest(self):
        return str(Sha256.of(self.body))

    @property
    def layers(self):
        supplied = {"text"}
        segments = [s for w in self.windows for s in w["segments"]]
        if segments and all("start" in s or s.get("words") for s in segments):
            supplied.add("segments")
        if segments and all(s.get("words") for s in segments):
            supplied.add("words")
        if segments and all(s.get("speaker") for s in segments):
            supplied.add("speakers")
        completed = [w for w in self.windows if not w.get("failed")]
        if completed and all(w.get("language") for w in completed):
            supplied.add("language")
        return supplied

    @classmethod
    def from_environment(cls, expected_digest=None):
        path = os.environ.get(SCRIPT_ENV, os.environ.get("AI_TRANSCRIBE_FIXTURE"))
        if not path or not os.path.isabs(path):
            raise invalid("routing.backend", f"Set {SCRIPT_ENV} to the absolute path of a fixture script")
        try:
            with os.fdopen(_durability.open_regular(None, path), "rb") as source:
                body = source.read(MAX_BYTES + 1)
        except OSError as exc:
            raise invalid("routing.backend", f"Cannot read the regular file named by {SCRIPT_ENV}") from exc
        if len(body) > MAX_BYTES:
            raise invalid("routing.backend", f"{SCRIPT_ENV} exceeds {MAX_BYTES} bytes")
        document = json_object(body, "fixture")
        try:
            _object(document, ("schema", "windows"))
            windows = document["windows"]
            if document["schema"] != SCHEMA or not isinstance(windows, list) or not windows:
                raise ValueError(f"expected {SCHEMA} with a nonempty windows array")
            for window in windows:
                _object(window, ("segments",), ("language", "failed"))
                if not isinstance(window["segments"], list) or type(window.get("failed", False)) is not bool:
                    raise ValueError("expected a segments array and an optional boolean failed")
                if "language" in window:
                    _text(window["language"])
                for segment in window["segments"]:
                    _object(segment, ("text",), ("start", "end", "speaker", "words"))
                    _text(segment["text"])
                    if "start" in segment or "end" in segment:
                        _interval(segment)
                    if "speaker" in segment:
                        _text(segment["speaker"])
                    if "words" in segment:
                        if not isinstance(segment["words"], list) or not segment["words"]:
                            raise ValueError("expected a nonempty words array")
                        for word in segment["words"]:
                            _object(word, ("word", "start", "end"))
                            _text(word["word"])
                            _interval(word)
        except (ValueError, OverflowError) as exc:
            raise invalid("fixture", str(exc)) from exc
        script = cls(body, tuple(windows))
        if expected_digest is not None and script.digest != expected_digest:
            raise invalid("routing.fixture_sha256", "The fixture script differs from the pinned request")
        return script


def _read(window, *, speakers):
    segments = []
    for segment in window["segments"]:
        native = dict(segment)
        label = native.pop("speaker", None)
        if label is not None and speakers:
            native.update(speaker=label, speaker_scope="chunk-local", speaker_id=label)
        segments.append(native)
    return Reading(ROUTE, segments=tuple(segments), language=window.get("language"))


class FixtureEngine:
    def infer(self, route, context, fallback_reason):
        script = Script.from_environment(route.price_evidence["fixture_sha256"])
        chunks = context.planned.plan.chunks
        if len(script.windows) != len(chunks):
            raise invalid("fixture", "Supply one scripted window for each planned chunk")
        rate = context.planned.plan.sample_rate
        rows = [{"record": "audio", "sample_rate": rate}]
        languages, speakers = [], []
        failures = 0
        for chunk, window in zip(chunks, script.windows, strict=True):
            reading = _read(window, speakers=context.speakers)
            failed = window.get("failed", False)
            failures += failed
            if any(observation.get("end", 0) > chunk.input_end - chunk.input_start + 1 / rate
                   for segment in reading.segments for observation in (segment, *segment.get("words", ()))):
                raise invalid("fixture", "A scripted interval exceeds its planned input window")
            identifier = {"id": chunk.id}
            rows.append({"record": "chunk-start", "chunk": identifier, "bounds": chunk.worker_chunk(),
                         "sample_start": round(chunk.input_start * rate), "sample_end": round(chunk.input_end * rate)})
            rows.extend(reading.segment_rows(chunk))
            rows.append({"record": "chunk-end", "chunk": identifier, "status": "failed" if failed else "complete"})
            if reading.language and not failed:
                languages.append({"window": chunk.id, "language": reading.language, "basis": "scripted"})
            labelled = sum("speaker" in s for s in reading.segments)
            speakers.append({"interval": identifier, "route": ROUTE, "status": "failed" if failed else "succeeded",
                             "speakers": {"requested": bool(context.speakers), "forwarded": bool(context.speakers),
                                          "exposed": bool(labelled),
                                          "observed": {"labelled_segments": labelled,
                                                       "unlabelled_segments": len(reading.segments) - labelled}}})
        language_set = {item["language"] for item in languages}
        language = next(iter(language_set)) if len(language_set) == 1 and len(languages) == len(chunks) else None
        status = Processing.FAILED if failures == len(chunks) else Processing.SUCCEEDED
        raw = yield from publish_bytes(script.body, extension="json", role="fixture-script", field="fixture")
        inference = EvidenceRecord(OpaqueId.mint(IdKind.RECORD), "inference", PRODUCER, {}, Status(status),
            (context.planned.record, context.prepared.record, context.route_ref, context.price_ref, raw),
            {"backend": BACKEND, "engine": BACKEND, "engine_version": PRODUCER.version, "model": MODEL,
             "route_kind": BACKEND, "fixture_sha256": script.digest, "fixture_script": raw.to_dict(),
             "language": language, "language_observations": languages, "speaker_observations": speakers,
             "estimated_cost_usd": 0.0, "actual_cost_usd": 0.0})
        evidence = yield from record_to(inference)
        problems = (Problem.make(ErrorCode.ROUTE_EXHAUSTED, "Scripted fixture inference failed"),) if failures else ()
        return EngineResult(context.planned, evidence, tuple(rows), status, problems=problems, observation=inference)
