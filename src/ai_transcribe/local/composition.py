"""Serial ASR and alignment with independently retained stage outcomes."""
from __future__ import annotations

from dataclasses import dataclass, replace

from ..domain import ErrorCode, EvidenceRecord, IdKind, OpaqueId, Problem, Processing, Producer, ResultKind, Status
from ..engines import EngineResult
from ..segment import bound_plan
from ..stage_tools import record
from .families import COHERE_MAX_INPUT_SECONDS

PRODUCER = Producer("ai-transcribe.serial-alignment", "1")


def stage_route(route, stage):
    return replace(route, engine=stage["engine"], model=stage["model"], model_digest=stage["model_digest"],
                   model_repo=stage["model_repo"], model_revision=stage["model_revision"],
                   runtime_digest=stage["runtime_digest"], stages=(),
                   id=route.id + "/" + stage["engine"])


def merge_alignment(asr_rows, alignment_rows):
    aligned = {row["chunk"]["id"]: row for row in alignment_rows if row["record"] == "segment"}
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
        planned = bound_plan(context.prepared, context.planned, context.writer, max_input_seconds=COHERE_MAX_INPUT_SECONDS)
        stages = route.stages
        asr_route = stage_route(route, stages[0])
        failure, asr_ref, asr_rows, status = self.infer_worker(
            asr_route, context.policy, self.worker, context.writer, context.work, planned, context.prepared,
            context.route_ref, context.price_ref, fallback_reason, compute_type=context.local_compute_type,
            available_local_profiles=context.available_local_profiles, recovery_preset=context.recovery_preset,
            languages=context.languages, recovery_route=route)
        truncations = [row for row in asr_rows if row["record"] == "truncation"]
        problems = ()
        if truncations:
            problems = (Problem.make(ErrorCode.GENERATION_TRUNCATED,
                "ASR reached its generation bound; partial hypotheses are retained",
                arguments={"route": route.id, "windows": [{"chunk": row["chunk"], **row["observation"]}
                           for row in truncations], "operation": "submit a fresh job with shorter input windows"}),)
        return EngineResult(planned, asr_ref, asr_rows, status, failure, problems=problems)
