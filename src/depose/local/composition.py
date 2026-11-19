"""Bounded transformer transcription with attributed per-window inputs."""
from __future__ import annotations

from dataclasses import dataclass, replace

from ..domain import ErrorCode, Problem
from ..engines import EngineResult, yield_problems
from ..segment import bound_plan_stage
from .families import COHERE_MAX_INPUT_SECONDS


def stage_route(route, stage):
    return replace(route, engine=stage["engine"], model=stage["model"], model_digest=stage["model_digest"],
                   model_repo=stage["model_repo"], model_revision=stage["model_revision"],
                   runtime_digest=stage["runtime_digest"], stages=(),
                   id=route.id + "/" + stage["engine"])


def merge_alignment(asr_rows, alignment_rows, *, preserve_native=True):
    aligned = {row["chunk"]["id"]: row for row in alignment_rows if row["record"] == "segment"}
    if preserve_native:
        native_windows = {r["chunk"]["id"] for r in asr_rows if r["record"] == "segment"
                          and any(w.get("start") is not None and w.get("end") is not None
                                  for w in r["native"].get("words", []))}
        aligned = {key: row for key, row in aligned.items() if key not in native_windows}
    results, emitted = [], set()
    for row in asr_rows:
        key = row.get("chunk", {}).get("id")
        if row["record"] == "segment" and key in aligned:
            if key not in emitted:
                results.append(aligned[key])
                emitted.add(key)
        else:
            results.append(row)
    return tuple(results)


@dataclass(frozen=True)
class TransformerEngine:
    infer_worker: object
    worker: object

    def infer(self, route, context, fallback_reason):
        planned = yield from bound_plan_stage(context.prepared, context.planned, max_input_seconds=COHERE_MAX_INPUT_SECONDS)
        stages = route.stages
        asr_route = stage_route(route, stages[0])
        failure, asr_ref, asr_rows, status = yield from self.infer_worker(
            asr_route, context.policy, self.worker, context.work, planned, context.prepared,
            context.route_ref, context.price_ref, fallback_reason, compute_type=context.local_compute_type,
            available_local_profiles=context.available_local_profiles, recovery_preset=context.recovery_preset,
            languages=context.languages, recovery_route=route, window_languages=context.window_languages,
            language_ref=context.language_ref, progress=context.progress)
        truncations = [row for row in asr_rows if row["record"] == "truncation"]
        problems = yield_problems(asr_rows, route, context)
        if truncations:
            problems += (Problem.make(ErrorCode.GENERATION_TRUNCATED,
                "ASR reached its generation bound; partial hypotheses are retained",
                arguments={"route": route.id, "windows": [{"chunk": row["chunk"], **row["observation"]}
                           for row in truncations], "operation": "submit a fresh job with shorter input windows"}),)
        unsupported = [row for row in asr_rows if row["record"] == "window-outcome"]
        if unsupported:
            problems += (Problem.make(ErrorCode.LANGUAGE_UNSUPPORTED, "Observed languages are unsupported for some windows",
                arguments={"route": route.id, "windows": [{"chunk": row["chunk"], **row["observation"]}
                           for row in unsupported]}),)
        return EngineResult(planned, asr_ref, asr_rows, status, failure, problems=problems)
