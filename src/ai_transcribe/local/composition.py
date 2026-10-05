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
    results = []
    for row in asr_rows:
        if row["record"] == "segment":
            replacement = aligned.get(row["chunk"]["id"])
            results.append(replacement if replacement is not None else row)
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
        if failure is not None or status is not Processing.SUCCEEDED or len(stages) == 1:
            truncations = [row for row in asr_rows if row["record"] == "truncation"]
            problems = ()
            if truncations:
                problems = (Problem.make(ErrorCode.GENERATION_TRUNCATED,
                    "ASR reached its generation bound; partial hypotheses are retained",
                    arguments={"route": route.id, "windows": [{"chunk": row["chunk"], **row["observation"]}
                               for row in truncations], "operation": "submit a fresh job with shorter input windows"}),)
            return EngineResult(planned, asr_ref, asr_rows, status, failure, problems=problems)
        texts = {chunk.id: "" for chunk in planned.plan.chunks}
        for row in asr_rows:
            if row["record"] == "hypothesis":
                texts[row["chunk"]["id"]] = row["native"]["text"]
        align_route = stage_route(route, stages[1])
        unavailable, align_ref, align_rows, align_status = self.infer_worker(
            align_route, context.policy, self.worker, context.writer, context.work, planned, context.prepared,
            asr_ref, context.price_ref, None, compute_type=context.local_compute_type,
            available_local_profiles=context.available_local_profiles, recovery_preset=context.recovery_preset,
            languages=context.languages, transcripts=texts, recovery_route=route)
        missing = {chunk.id for chunk in planned.plan.chunks if texts[chunk.id]} - {
            row["chunk"]["id"] for row in align_rows if row["record"] == "segment"}
        unmatched = any(not word.get("matched", True) for row in align_rows if row["record"] == "segment"
                        for word in row["native"].get("words", []))
        problems = ()
        if unavailable is not None or align_status is not Processing.SUCCEEDED or missing or unmatched:
            terminal = next((row for row in reversed(align_rows) if row["record"] == "terminal"), {})
            problem = Problem.make(ErrorCode.ALIGNMENT_FAILED, "Alignment is incomplete; original ASR text is retained",
                arguments={"route": route.id, "cause": unavailable.to_dict() if unavailable else terminal.get("error"),
                           "missing_windows": sorted(missing), "unmatched_units": unmatched,
                           "operation": "submit a fresh job with verified alignment assets"})
            problems = (problem,)
        rows = merge_alignment(asr_rows, align_rows)
        status = Processing.CANCELLED if align_status is Processing.CANCELLED else (
            Processing.FAILED if problems else Processing.SUCCEEDED)
        evidence = record(context.writer, EvidenceRecord(OpaqueId.mint(IdKind.RECORD), "inference", PRODUCER,
            {"serial": True, "language": context.languages, "max_input_seconds": COHERE_MAX_INPUT_SECONDS},
            Status(status, ResultKind.PARTIAL if problems else ResultKind.NONEMPTY if any(texts.values()) else ResultKind.SUCCESSFUL_EMPTY),
            (asr_ref, align_ref, planned.record, context.route_ref),
            {"engine": route.engine, "model": route.model, "route_kind": "local", "stages": list(stages),
             "asr": asr_ref.to_dict(), "alignment": align_ref.to_dict(),
             "source_plan_id": str(context.planned.plan.id), "plan_id": str(planned.plan.id),
             "alignment_status": "unavailable" if unavailable else align_status.value, "actual_cost_usd": 0.0,
             "estimated_cost_usd": route.cost.estimated_usd,
             "problems": [problem.to_dict() for problem in problems]}))
        return EngineResult(planned, evidence, rows, status, problems=problems)
