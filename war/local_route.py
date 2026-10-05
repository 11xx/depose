"""Benchmark adapter for the provider's serial ASR and alignment engine."""
from __future__ import annotations

import time
from dataclasses import replace

from ai_transcribe.domain import CostEstimate, EvidenceRecord, Processing, Reference, Status
from ai_transcribe.engines import EngineContext
from ai_transcribe.local.composition import TransformerEngine
from ai_transcribe.project import project, read_worker_output
from ai_transcribe.provider import ProviderPolicy, RouteObservation
from ai_transcribe.surface import _infer
from ai_transcribe.passes import align, pass_record
from ai_transcribe.local.composition import stage_route

from local_corpus import LANGUAGES
from local_scores import score


def run_composed(clip, variant, assets, reference, plan, directory, settings, preparation, *,
                 paths, launcher, sampler_factory, writer, segmentation):
    from local_benchmark import PRODUCER, SCHEMA, write_json

    directory.mkdir()
    stages = [{"engine": asset.model["manifest"]["engine"], "model": asset.model["manifest"]["engine"],
               "model_digest": asset.model["manifest_digest"], "model_repo": asset.model["manifest"]["repo"],
               "model_revision": asset.model["manifest"]["revision"],
               "runtime_digest": asset.runtime["record"]["identity_digest"],
               "runtime_lock_digest": asset.runtime["record"]["lock_digest"], "verified": True,
               "storage_kind": asset.model.get("storage_kind", "owned")} for asset in assets]
    first = stages[0]
    route = RouteObservation(f"local:cohere-transcribe:{variant['profile']}:cohere-transcribe", "local",
        variant["engine"], variant["model"], variant["profile"], first["model_digest"], first["model_repo"],
        first["model_revision"], first["runtime_digest"], "aligned", "aligned", ("en", "pt", "zh"),
        "unqualified", {"kind": "local-zero-cost"}, CostEstimate(reference.duration, 0.0, 0.0, 0.0), (), stages=tuple(stages))
    policy = ProviderPolicy(paths=paths, offline=True, allow_cloud=False, credentials={})
    context = EngineContext(policy, None, None, None, writer, directory, plan, reference,
                            plan.record, plan.record, None, local_compute_type=variant["compute_type"],
                            languages=(LANGUAGES[clip["language"]],), timing="word")
    with sampler_factory(settings.get("sample_interval_seconds", .5)) as sampler:
        started = time.perf_counter()
        result = TransformerEngine(_infer, launcher).infer(route, context, None)
        text_entry, text_ref = pass_record(writer, "transcribe", route.id, result.planned, segmentation,
            status=Status(result.status), inference=result.evidence)
        rows, align_entry, align_ref, problems = align(writer, result.planned, segmentation, reference, result.rows,
            policy=policy, work=directory, worker=launcher, infer_worker=_infer, text_ref=text_ref,
            language=context.languages, route=stage_route(route, stages[1]))
        result = replace(result, rows=rows,
            status=Processing.FAILED if problems else result.status, problems=problems)
        elapsed = time.perf_counter() - started
    projection = project(result.rows, result.planned.plan, segmentation.speech_map,
                         job_id=writer.manifest.job_id, references=(result.evidence, result.planned.record, segmentation.record))
    writer.add_projection(projection.header, projection.records)
    words = []
    for utterance in projection.utterances:
        for word in utterance.words:
            if word.start is not None:
                words.append({"text": word.text, "start": word.start, "end": word.end,
                              "timing": "word", "timing_origin": word.timing_origin.value})
        if not utterance.words:
            words.append({"text": utterance.text, "start": utterance.start, "end": utterance.end, "timing": "chunk-only"})
    outcome = EvidenceRecord.from_bytes((writer.directory / result.evidence.path).read_bytes())
    stage_reports = []
    stage_refs = (result.evidence, Reference.from_dict(align_entry["inference"])) if align_entry["inference"] else (result.evidence,)
    inventory = {artifact.path: artifact for artifact in writer.manifest.files}
    for stage_ref in stage_refs:
        record = EvidenceRecord.from_bytes((writer.directory / stage_ref.path).read_bytes())
        raw = next((ref for ref in record.references if ref.path in inventory and inventory[ref.path].role == "worker-output"), None)
        rows = read_worker_output(writer.directory / raw.path) if raw else ()
        loaded = next((row for row in rows if row["record"] == "loaded"), {})
        terminal = next((row for row in reversed(rows) if row["record"] == "terminal"), {})
        expected = next(stage for stage in stages if stage["engine"] == record.data["engine"])
        identities = (loaded.get("device") == variant["profile"] and loaded.get("compute_type") == variant["compute_type"]
                      and loaded.get("model_manifest_digest") == expected["model_digest"])
        stage_reports.append({"engine": record.data["engine"], "identity_matches_request": identities,
            "model_manifest_digest": expected["model_digest"], "runtime_identity_digest": expected["runtime_digest"],
            "evidence": stage_ref.to_dict(), "loaded": loaded, "terminal": terminal,
            "gpu_admission": record.data.get("gpu_admission"), "wall_seconds": {
                "load": loaded.get("load_wall_seconds"),
                "inference": sum(row["inference_wall_seconds"] for row in rows if row["record"] == "chunk-end")},
            "problem": record.data.get("problem")})
    identities = len(stage_reports) == 2 and all(stage["identity_matches_request"] for stage in stage_reports)
    complete = result.status is Processing.SUCCEEDED and result.unavailable is None
    load = sum(stage["wall_seconds"]["load"] or 0 for stage in stage_reports)
    inference = sum(stage["wall_seconds"]["inference"] for stage in stage_reports)
    report = {"schema": SCHEMA, "recording": clip, "variant": variant,
              "status": "complete" if complete else "interrupted" if result.status is Processing.CANCELLED else "failed",
              "stages": stage_reports, "words": words, "scores": score(clip, words),
              "source_plan_id": str(plan.plan.id), "plan_id": str(result.planned.plan.id),
              "plan_record": result.planned.record.to_dict(), "reference_sha256": str(reference.content.sha256),
              "clock": reference.clock.to_dict(), "preparation": preparation, "manifest_sha256": preparation["manifest_sha256"],
              "resident_context": settings.get("resident_context", "unspecified"), "resources": sampler.report(),
              "error": result.unavailable.to_dict() if result.unavailable else [p.to_dict() for p in result.problems],
              "wall_seconds": {"worker": elapsed, "load": load, "decode": None, "inference": inference},
              "rtf": {"worker": elapsed / reference.duration, "inference": inference / reference.duration,
                      "with_media_stages": (elapsed + preparation["wall_seconds"]) / reference.duration},
              "identity_matches_request": identities, "qualification_eligible": complete and identities}
    write_json(directory / "report.json", report)
    return report
