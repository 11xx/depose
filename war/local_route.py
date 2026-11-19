"""Benchmark transcription and optional alignment over retained evidence."""
from __future__ import annotations

import hashlib
import time
from pathlib import Path

from ai_transcribe.evidence import read_bytes
from ai_transcribe.attribution import read_map
from ai_transcribe.domain import (ChunkPlan, CostEstimate, EvidenceRecord, Processing, Reference,
                                 ResultKind, Status)
from ai_transcribe.engines import EngineContext
from ai_transcribe.enrich import _copy_source, _native, _prepared, _selected
from ai_transcribe.everyday import _artifact_bytes, _records
from ai_transcribe.evidence import EvidenceWriter, _projection
from ai_transcribe.local.composition import TransformerEngine, stage_route
from ai_transcribe.passes import align, partial_windows, pass_record
from ai_transcribe.project import project, read_worker_output
from ai_transcribe.provider import ProviderPolicy, RouteObservation
from ai_transcribe.segment import PlannedAudio, SegmentedAudio
from ai_transcribe.surface import _infer_stage as _infer
from ai_transcribe.pipeline.retention import retain

from local_corpus import LANGUAGES
from local_scores import score
from ai_transcribe.setups import resolve


def stage_identity(asset):
    engine = asset.model["manifest"]["engine"]
    return {"engine": engine, "model": engine, "model_digest": asset.model["manifest_digest"],
            "model_repo": asset.model["manifest"]["repo"], "model_revision": asset.model["manifest"]["revision"],
            "runtime_digest": asset.runtime["record"]["identity_digest"],
            "runtime_lock_digest": asset.runtime["record"]["lock_digest"], "verified": True,
            "storage_kind": asset.model.get("storage_kind", "owned")}


def local_route(variant, stages, duration):
    first = stages[0]
    return RouteObservation(f"local:{first['engine']}:{variant['profile']}:{first['model']}", "local",
        first["engine"], first["model"], variant["profile"], first["model_digest"], first["model_repo"],
        first["model_revision"], first["runtime_digest"], "unavailable", "unavailable", ("en", "pt", "zh"),
        "unqualified", {"kind": "local-zero-cost"}, CostEstimate(duration, 0.0, 0.0, 0.0), (), stages=tuple(stages))


class MeasuredInference:
    def __init__(self, factory, interval):
        self.factory, self.interval = factory, interval
        self.resources = {}

    def __call__(self, route, *args, **kwargs):
        engine = route.engine
        sampler = self.factory(self.interval)
        try:
            with sampler:
                return (yield from _infer(route, *args, **kwargs))
        finally:
            self.resources[engine] = sampler.report()


def projection_words(projection):
    words = []
    for utterance in projection.utterances:
        if utterance.words:
            for word in utterance.words:
                words.append({"text": word.text, "start": word.start, "end": word.end,
                    "timing": "word" if word.start is not None else "untimed",
                    "timing_origin": word.timing_origin.value,
                    "scoring_span": {"start": utterance.start, "end": utterance.end}})
        else:
            words.append({"text": utterance.text, "start": utterance.start, "end": utterance.end,
                          "timing": "chunk-only", "timing_origin": utterance.timing_origin.value})
    return words


def stage_report(writer, entry, stages, variant, resources):
    if not entry.get("inference"):
        return {"engine": entry["route"], "status": entry["status"], "identity_matches_request": False,
                "resources": None, "wall_seconds": {"load": None, "inference": 0}}
    ref = Reference.from_dict(entry["inference"])
    record = EvidenceRecord.from_bytes(read_bytes(writer.directory / ref.path))
    inventory = {artifact.path: artifact for artifact in writer.manifest.files}
    raw = next((r for r in record.references if r.path in inventory and inventory[r.path].role == "worker-output"), None)
    rows = read_worker_output(writer.directory / raw.path) if raw else ()
    loaded = next((row for row in rows if row["record"] == "loaded"), {})
    terminal = next((row for row in reversed(rows) if row["record"] == "terminal"), {})
    expected = next(stage for stage in stages if stage["engine"] == record.data["engine"])
    identity = (loaded.get("device") == variant["profile"] and loaded.get("compute_type") == variant["compute_type"]
                and loaded.get("model_manifest_digest") == expected["model_digest"])
    return {"engine": expected["engine"], "status": entry["status"], "identity_matches_request": identity,
            "model_manifest_digest": expected["model_digest"], "runtime_identity_digest": expected["runtime_digest"],
            "evidence": ref.to_dict(), "loaded": loaded, "terminal": terminal,
            "gpu_admission": record.data.get("gpu_admission"), "resources": resources.get(expected["engine"]),
            "wall_seconds": {"load": loaded.get("load_wall_seconds"),
                             "inference": sum(row["inference_wall_seconds"] for row in rows if row["record"] == "chunk-end")},
            "problem": record.data.get("problem")}


def finish_attempt(clip, variant, reference, plan, source_plan, directory, preparation, settings, writer,
                   segmentation, rows, text_ref, entries, stages, measured, sampler, elapsed, error=None,
                   source=None, cloud=None):
    from local_benchmark import SCHEMA, write_json

    projection = project(rows, plan.plan, segmentation.speech_map, job_id=writer.manifest.job_id,
                         language=LANGUAGES[clip["language"]],
                         references=tuple(dict.fromkeys((text_ref, plan.record, segmentation.record,
                             *(Reference.from_dict(e["record"]) for e in entries)))))
    writer.add_projection(projection.header, projection.records)
    words = projection_words(projection)
    stage_reports = [stage_report(writer, e, stages, variant, measured.resources) for e in entries
                     if e["kind"] == "align" or variant["engine"] not in ("retained-cloud", "openai", "openrouter")]
    identities = all(stage["identity_matches_request"] for stage in stage_reports)
    statuses = [e["status"] for e in entries]
    complete = (all(s["processing"] == "succeeded" and s["result_kind"] != "partial" for s in statuses)
                and len(entries) == 1 + len(variant["passes"]))
    status = "complete" if complete else "interrupted" if any(s["processing"] == "cancelled" for s in statuses) else "failed"
    load = sum(stage["wall_seconds"]["load"] or 0 for stage in stage_reports)
    inference = sum(stage["wall_seconds"]["inference"] for stage in stage_reports)
    report = {"schema": SCHEMA, "recording": clip, "variant": variant, "status": status,
              "passes": entries, "stages": stage_reports, "words": words, "scores": score(clip, words, timing_producer="qwen3-align" if variant["passes"] else variant["engine"]),
              "chunk_text_overlap": projection.header.options["chunk_text_overlap"],
              "source_plan_id": str(source_plan.plan.id), "plan_id": str(plan.plan.id),
              "plan_record": plan.record.to_dict(), "reference_sha256": str(reference.content.sha256),
              "clock": reference.clock.to_dict(), "preparation": preparation,
              "manifest_sha256": preparation["manifest_sha256"], "retained_source": source,
              "resident_context": settings.get("resident_context", "unspecified"), "resources": sampler.report(),
              "error": error, "wall_seconds": {"worker": elapsed, "load": load, "decode": None, "inference": inference},
              "rtf": {"worker": elapsed / reference.duration, "inference": inference / reference.duration,
                      "with_media_stages": (elapsed + preparation["wall_seconds"]) / reference.duration},
              "identity_matches_request": identities, "qualification_eligible": complete and identities}
    report["asr_seconds_dispatched"] = 0 if source else sum(r["sample_end"] - r["sample_start"] for r in rows
        if r["record"] == "chunk-start") / reference.sample_rate
    if cloud is not None:
        report["cloud"] = cloud
        report["asr_seconds_dispatched"] = cloud["dispatched_audio_seconds"]
    write_json(directory / "report.json", report)
    return report


def run_passes(clip, variant, assets, reference, plan, directory, settings, preparation, *,
               paths, launcher, sampler_factory, writer, segmentation, runner):
    from local_benchmark import skipped_report

    directory.mkdir()
    policy = ProviderPolicy(resolve(call={"routing.offline": True, "routing.cloud": False}), paths=paths, credentials={})
    stages = [stage_identity(asset) for asset in assets]
    measured = MeasuredInference(sampler_factory, settings.get("sample_interval_seconds", .5))
    if variant["engine"] == "retained-cloud":
        source = variant["bundles"].get(clip["id"])
        if source is None:
            return skipped_report(clip, variant, directory, preparation, "no retained cloud bundle for recording", created=True)
        return run_retained(clip, variant, source, stages, reference, plan, directory, preparation, settings,
                            policy, measured, launcher, sampler_factory, runner)
    route = local_route(variant, stages, reference.duration)
    context = EngineContext(policy, directory, plan, reference,
                            plan.record, plan.record, None, local_compute_type=variant["compute_type"],
                            languages=(LANGUAGES[clip["language"]],), timing="word" if variant["passes"] else "any")
    with sampler_factory(settings.get("sample_interval_seconds", .5)) as sampler:
        started = time.perf_counter()
        result = retain(writer, TransformerEngine(measured, launcher).infer(route, context, None))
        partial = partial_windows(result.rows) or result.status is not Processing.SUCCEEDED
        nonempty = any(r["record"] == "segment" and r["native"]["text"].strip() for r in result.rows)
        kind = ResultKind.PARTIAL if partial else ResultKind.NONEMPTY if nonempty else ResultKind.SUCCESSFUL_EMPTY
        entry, text_ref = pass_record(writer, "transcribe", route.id, result.planned, segmentation,
            status=Status(result.status, kind), inference=result.evidence)
        entries, rows = [entry], result.rows
        if variant["passes"] and result.status is Processing.SUCCEEDED and not partial_windows(rows):
            rows, entry, _, _ = align(writer, result.planned, segmentation, reference, rows,
                policy=policy, work=directory, worker=launcher, infer_worker=measured, text_ref=text_ref,
                language=context.languages, route=stage_route(route, stages[1]))
            entries.append(entry)
        elapsed = time.perf_counter() - started
    return finish_attempt(clip, variant, reference, result.planned, plan, directory, preparation, settings,
        writer, segmentation, rows, text_ref, entries, stages, measured, sampler, elapsed,
        error=result.unavailable.to_dict() if result.unavailable else [p.to_dict() for p in result.problems])


def run_retained(clip, variant, source, stages, reference, source_plan, directory, preparation, settings,
                 policy, measured, launcher, sampler_factory, runner):
    from local_benchmark import PRODUCER, REPOSITORY

    source = Path(source).expanduser().resolve()
    if source.is_relative_to(REPOSITORY):
        raise ValueError("retained cloud bundles must be outside the repository")
    manifest, records = _records(source)
    if manifest.status.processing is not Processing.SUCCEEDED:
        raise ValueError("retained cloud bundle must contain successful transcription")
    artifact = _selected(manifest, records, None)
    header, _ = _projection(read_bytes(source / artifact.path))
    plan = PlannedAudio(ChunkPlan.from_dict(next(r.data["plan"] for r in records if r.id == header.plan_id)),
                        Reference(f"records/{header.plan_id}.json"))
    segmentation = SegmentedAudio(read_map(f"records/{header.segmentation_id}.json",
                                          lambda path: _artifact_bytes(source, manifest, path)),
                                  Reference(f"records/{header.segmentation_id}.json"), plan.plan.reference_sha256)
    inference = next(r for r in records if r.kind == "inference" and Reference(f"records/{r.id}.json") in header.references)
    if inference.data.get("engine") not in ("openai", "openrouter"):
        raise ValueError("retained:cloud requires cloud transcription evidence")
    text_ref = Reference(f"records/{inference.id}.json")
    origin = {"bundle_id": str(manifest.id), "manifest_sha256": hashlib.sha256(read_bytes(source / "manifest.json")).hexdigest(),
              "projection": artifact.path, "route": f"{inference.data['engine']}:{inference.data['model']}"}
    with EvidenceWriter(directory / "evidence", job_id=manifest.job_id, producer=PRODUCER) as writer:
        _copy_source(source, manifest, writer)
        with sampler_factory(settings.get("sample_interval_seconds", .5)) as sampler:
            started = time.perf_counter()
            prepared = _prepared(writer, records, plan, directory, runner, source_path=clip["path"])
            if (prepared.content != reference.content or prepared.samples != reference.samples or prepared.clock != reference.clock):
                raise ValueError("retained bundle PCM and clock must match the benchmark recording")
            rows = _native(writer, inference)
            entry = {"kind": "transcribe", "route": origin["route"], "inference": text_ref.to_dict(),
                     "record": text_ref.to_dict(), "status": manifest.status.to_dict(), "retained": True}
            entries = [entry]
            if variant["passes"]:
                route = local_route(variant, stages, prepared.duration)
                rows, entry, _, _ = align(writer, plan, segmentation, prepared, rows, policy=policy, work=directory,
                    worker=launcher, infer_worker=measured, text_ref=text_ref, language=(LANGUAGES[clip["language"]],), route=route)
                entries.append(entry)
            elapsed = time.perf_counter() - started
        report = finish_attempt(clip, variant, prepared, plan, source_plan, directory, preparation, settings, writer,
            segmentation, rows, text_ref, entries, stages, measured, sampler, elapsed, source=origin)
        writer.finish()
        return report
