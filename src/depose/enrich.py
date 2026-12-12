"""Durable contributions over verified immutable transcription evidence."""
from __future__ import annotations

import json
import hashlib
import os
import tempfile
from dataclasses import replace
from pathlib import Path

from .adapters.local import ALIGNMENT_ENGINE, LANGUAGE_PROBE, local_adapter, read_worker_output
from ._archive import read_bytes
from . import _durability as disk
from . import _archive as archive
from .domain import (ChunkPlan, ContextCurrency, ErrorCode, EvidenceManifest, EvidenceRecord,
                     IdKind, OpaqueId, Problem, Processing, ProviderEnvelope, ProviderFailure,
                     Reference, ReferenceIntegrity, ResultKind, SampleClock, Sha256, SpeechMap, Status, json_bytes)
from .evidence import EvidenceWriter, _projection, verify_bundle
from .everyday import _artifact_bytes, _records
from .jobs import AttemptOutcome, JobStore, default_job_directory
from .local.assets import LocalError
from .local.launch import launch_worker
from .passes import (PRODUCER, align as align_pass, auxiliary_route, identify_language, inputs,
                     layer_outcomes, pass_record, select_layers, job_outcome)
from .prepare import PreparedAudio
from .project import Projection, merge_timing, project
from .provider import ProviderPolicy, RouteObservation
from .segment import PlannedAudio, SegmentedAudio
from .stage_tools import ByteObservation, invalid, observe, published, record, subprocess_runner


def _source(source, store):
    if str(source).startswith("job-"):
        from .surface import job_result
        result = job_result(source, store=store)
        if not any(r.path == "manifest.json" for r in result.handles):
            raise invalid("source", "Source job has no published bundle")
        directory = Path(result.data["bundle_dir"])
    else:
        directory = Path(source).expanduser().absolute()
    manifest, records = _records(directory)
    return directory, manifest, records


def _selected(manifest, records, projection):
    if projection is None:
        contributions = [r for r in records if r.kind == "contribution"]
        if contributions:
            projection = contributions[-1].data["projection"]["id"]
        else:
            inventory = next((r for r in records if r.kind == "transcription-passes"), None)
            summary = next((r for r in records if r.kind == "transcription-summary"), None)
            projection = inventory.options["primary_projection_id"] if inventory else summary.data["projection"]["id"] if summary else None
    artifact = next((a for a in manifest.projections if a.path == f"projections/{projection}.jsonl"), None)
    if artifact is None:
        raise invalid("projection", "Source must contain the selected transcript projection")
    return artifact


def _route(policy, engine, selector, profile):
    model = None
    if selector:
        parts = selector.split(":", 3)
        if len(parts) == 2 and parts == ["local", engine]:
            pass
        elif len(parts) == 4 and parts[0] == "local" and parts[1] == engine and parts[2] in ("cpu", "cuda"):
            profile, model = parts[2:]
        else:
            raise invalid("route", f"Select a local {engine} pass route")
    try:
        return auxiliary_route(policy, engine, profile=profile, model=model).to_dict()
    except LocalError as exc:
        problem = Problem.make(ErrorCode(exc.code), exc.detail, arguments={"engine": engine, "operation": "local runtime status"})
        return {"engine": engine, "selector": selector, "profile": profile, "unavailable": problem.to_dict()}


def _prior_languages(header, records):
    by_path = {f"records/{r.id}.json": r for r in records}
    for ref in reversed(header.references):
        candidate = by_path.get(ref.path)
        if candidate and candidate.kind == "evidence-pass" and candidate.data["kind"] == "identify-language":
            observed = next((by_path[r.path] for r in candidate.references if r.path in by_path
                             and by_path[r.path].kind == "language-identification"), None)
            if observed:
                return ref, {w["window"]: {"language": w["language"], "probability": w["probability"],
                                          "source": ref.to_dict()} for w in observed.data["windows"]}
    return None, None


def enrich(source, *, align=False, identify_language=False, language=None, route=None, profile=None,
           projection=None, bundle_dir=None, operation_key=None, wait=True, store=None, setup=None, jobs_dir=None,
           policy=None, runner=subprocess_runner, worker=launch_worker, authority=None, source_path=None, custody=None):
    if store is None:
        is_handle = str(source).startswith("job-") and "/" not in str(source)
        with JobStore(default_job_directory(setup=setup, jobs_dir=jobs_dir), create=not is_handle) as owned:
            return enrich(source, align=align, identify_language=identify_language, language=language, route=route,
                profile=profile, projection=projection, bundle_dir=bundle_dir, operation_key=operation_key,
                wait=wait, store=owned, policy=policy, runner=runner, worker=worker, authority=authority,
                source_path=source_path, custody=custody)
    if not align and not identify_language:
        raise invalid("passes", "Request --align or --identify-language")
    if language is not None and (not isinstance(language, str) or not language or language == "auto"):
        raise invalid("language", "Supply a language hint or omit it for a language pass")
    policy = policy or _local_policy()
    directory, manifest, records = _source(source, store)
    selected = _selected(manifest, records, projection)
    header, _ = _projection(_artifact_bytes(directory, manifest, selected.path))
    native_language = any(r.kind == "inference" and r.data.get("language") for r in records
                          if Reference(f"records/{r.id}.json") in header.references)
    prior_language, _ = _prior_languages(header, records)
    lid = identify_language or align and language is None and not native_language and prior_language is None
    request = {"operation": "enrich", "source": str(directory), "source_job_id": str(manifest.job_id),
        "source_bundle_id": str(manifest.id), "source_manifest_sha256": str(Sha256.of(read_bytes(directory / "manifest.json"))),
        "projection": selected.to_dict(), "align": align, "identify_language": lid, "language": language,
        "align_route": _route(policy, ALIGNMENT_ENGINE, route if align else None, profile) if align else None,
        "language_route": _route(policy, LANGUAGE_PROBE, route if not align else None, profile) if lid else None,
        "policy": {key: value for key, value in policy.scope().items() if key != "as_of"}}
    from .custody import configured_custody, load_custody_evidence
    request["source_path"] = str(Path(source_path).expanduser().absolute()) if source_path else None
    request["custody"] = configured_custody(custody)
    custody_warnings = []
    attachments = load_custody_evidence(directory, manifest, store.custody_locations(manifest.job_id), warnings=custody_warnings)
    if attachments:
        request["custody_evidence"] = [location.to_dict() for location, _, _ in attachments]
    digest = str(Sha256.of(json_bytes(request)))
    destination = Path(bundle_dir).expanduser().absolute() if bundle_dir else directory.parent / "contributions" / digest
    if destination == directory or destination.is_relative_to(directory):
        raise invalid("bundle_dir", "Contribution storage must be outside the source bundle")
    request["bundle_dir"] = str(destination)
    receipt = store.submit(request, operation_key=operation_key or f"enrich:{Sha256.of(json_bytes(request))}")
    from .surface import run as run_job
    result = run_job(receipt.job_id, store=store, policy=policy, runner=runner, worker=worker, authority=authority) if wait else (
        ProviderEnvelope("submit", receipt.job_id, receipt, store.job_status(receipt.job_id).status))
    return replace(result, operation="enrich", receipt=receipt,
                   data={**(result.data or {}), "custody_warnings": custody_warnings})


def _local_policy():
    """A policy that reaches no cloud route and no key."""
    from .setups import resolve
    return ProviderPolicy(resolve(call={"routing.offline": True, "routing.cloud": False}), credentials={})


def run_enrichment(identifier, snapshot, *, store, policy, runner, worker, authority):
    request = snapshot.submission.request
    policy = policy or _local_policy()
    policy = policy.with_values({"local.gpu_memory_margin_mb": request["policy"]["gpu_memory_margin_mb"]})
    try:
        store.dispatch(identifier, route="evidence-enrichment", request=request, authority=authority,
                       require_unattempted=True,
                       executor=lambda attempt: _execute(request, attempt, policy, runner, worker))
    except ProviderFailure as exc:
        if exc.problem.code not in (ErrorCode.INVALID_REQUEST, ErrorCode.DISPATCH_INDETERMINATE):
            raise
    from .surface import job_result
    return replace(job_result(identifier, store=store), operation="run")


def _copy_source(directory, manifest, writer):
    for artifact in manifest.files:
        def chunks():
            parent = disk.open_directory(directory / Path(artifact.path).parent)
            digest, length = hashlib.sha256(), 0
            try:
                with os.fdopen(disk.open_regular(parent, Path(artifact.path).name), "rb") as source:
                    for block in archive.logical_chunks(source, limit=artifact.bytes):
                        digest.update(block)
                        length += len(block)
                        yield block
                if digest.hexdigest() != str(artifact.sha256) or length != artifact.bytes:
                    raise invalid("source", "Source artifact changed during contribution import")
            finally:
                os.close(parent)
        ref = published(writer.add_chunks(chunks(), extension=artifact.path.rsplit(".", 1)[1],
                                          role=artifact.role), artifact.path)
        observed = next(a for a in writer.manifest.files if a.path == ref.path)
        if (observed.path, observed.sha256, observed.bytes) != (artifact.path, artifact.sha256, artifact.bytes):
            raise invalid("source", "Source artifact changed during contribution import")
    for artifact in manifest.records:
        published(writer.add_record_bytes(_artifact_bytes(directory, manifest, artifact.path)), artifact.path)
    for artifact in manifest.projections:
        published(writer.add_projection_bytes(OpaqueId.parse(Path(artifact.path).stem),
                  _artifact_bytes(directory, manifest, artifact.path)), artifact.path)
    writer.manifest = replace(writer.manifest, gaps=manifest.gaps)


def _prepared(writer, records, planned, work, runner, *, source_path=None, custody=None):
    preparation = next((r for r in records if r.kind == "preparation"
                        and r.data["output"]["sha256"] == str(planned.plan.reference_sha256)), None)
    if preparation is None:
        raise invalid("preparation", "Source plan has no matching preparation evidence")
    data = preparation.data
    retained_record = next(r for r in records if r.kind == "retained-audio"
                           and Reference(f"records/{r.id}.json") in preparation.references)
    retained = next((ref for ref in retained_record.references if ref.path.startswith("files/") and
        any(a.path == ref.path and str(a.sha256) == data["input"]["sha256"] for a in writer.manifest.files)), None)
    pcm = Reference.from_dict(data["pcm"]) if data["pcm"] else None
    from .custody import reference_audio
    path = reference_audio(writer.directory, writer.manifest, records, preparation, work,
                           runner=runner, source_path=source_path, custody=custody)
    clock = SampleClock.from_dict(data["clock"])
    if (clock != planned.plan.clock or data["samples"] != planned.plan.samples
            or data["sample_rate"] != planned.plan.sample_rate):
        raise invalid("clock", "Preparation and executed plan clocks must agree")
    content = observe(path)
    record(writer, EvidenceRecord(OpaqueId.mint(IdKind.RECORD), "reference-reuse", PRODUCER,
        {"source_path": str(source_path) if source_path else None}, Status(Processing.SUCCEEDED),
        tuple(ref for ref in (Reference(f"records/{preparation.id}.json"), retained, pcm) if ref),
        {"clock": clock.to_dict(), "samples": data["samples"], "expected_pcm": data["output"]}))
    retained_content = ByteObservation.from_dict(data["input"])
    return PreparedAudio(path, content, data["samples"], data["sample_rate"], clock,
        Reference(f"records/{preparation.id}.json"), pcm, retained, Reference(f"records/{retained_record.id}.json"), retained_content)


def _native(writer, inference, *, prefer_alignment=False):
    inventory = {a.path: a for a in writer.manifest.files}
    raw = next((ref for ref in inference.references if ref.path in inventory
                and inventory[ref.path].role in ("worker-output", "engine-output")), None)
    if raw is None and inference.data.get("asr"):
        child = EvidenceRecord.from_bytes(read_bytes(writer.directory / Reference.from_dict(inference.data["asr"]).path))
        rows = _native(writer, child)
        if prefer_alignment and inference.data.get("alignment"):
            from .local.composition import merge_alignment
            aligned = EvidenceRecord.from_bytes(read_bytes(writer.directory / Reference.from_dict(inference.data["alignment"]).path))
            return merge_alignment(rows, _native(writer, aligned), preserve_native=False)
        return rows
    if raw is None:
        raise invalid("inference", "Source transcription has no retained native output")
    if inventory[raw.path].role == "worker-output":
        return read_worker_output(writer.directory / raw.path)
    return tuple(json.loads(line) for line in read_bytes(writer.directory / raw.path).splitlines())


def _execute(request, attempt, policy, runner, worker):
    try:
        source = Path(request["source"])
        source_manifest, records = _records(source)
        body = read_bytes(source / "manifest.json")
        if (str(Sha256.of(body)) != request["source_manifest_sha256"]
                or str(source_manifest.id) != request["source_bundle_id"]):
            raise invalid("source", "Source bundle differs from the submitted digest")
        with EvidenceWriter(Path(request["bundle_dir"]), job_id=source_manifest.job_id, producer=PRODUCER) as writer:
            _copy_source(source, source_manifest, writer)
            from .custody import load_custody_evidence, import_custody_evidence
            attachments = load_custody_evidence(source, source_manifest, request.get("custody_evidence", []))
            import_custody_evidence(writer, attachments)
            records = [*records, *(evidence for _, _, evidence in attachments)]
            manifest_ref = published(writer.add_bytes(body, extension="json", role="source-manifest"), "source")
            with tempfile.TemporaryDirectory(prefix=".enrich-", dir=writer.directory.parent) as temporary:
                return _pipeline(request, attempt, policy, runner, worker, writer, records, Path(temporary), manifest_ref)
    except ProviderFailure as exc:
        return AttemptOutcome(Status(Processing.FAILED), problems=(exc.problem,))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return AttemptOutcome(Status(Processing.FAILED), problems=(invalid("source", "Source pass inputs are incomplete").problem,))


def _pipeline(request, attempt, policy, runner, worker, writer, records, work, manifest_ref):
    from .surface import _infer_stage
    projection_ref = Reference(request["projection"]["path"])
    header, source_rows = _projection(read_bytes(writer.directory / projection_ref.path))
    from .attribution import hydrate
    source_rows = hydrate(header, source_rows, lambda path: read_bytes(writer.directory / path))
    original_projection = Projection(header, tuple(r for r in source_rows if r.kind == "utterance"),
        tuple(r for r in source_rows if r.kind == "coverage"), tuple(r for r in source_rows if r.kind == "review-flag"))
    prior_selection = header.options.get("layer_selection")
    prior_units = {}
    if prior_selection:
        prior = EvidenceRecord.from_bytes(read_bytes(writer.directory / prior_selection["path"]))
        prior_units = {u["utterance_id"]: u for u in prior.data["units"]}
    planned = PlannedAudio(ChunkPlan.from_dict(next(r.data["plan"] for r in records if r.id == header.plan_id)),
                           Reference(f"records/{header.plan_id}.json"))
    from .attribution import read_map
    segmentation = SegmentedAudio(read_map(f"records/{header.segmentation_id}.json",
                                           lambda path: read_bytes(writer.directory / path)),
                                 Reference(f"records/{header.segmentation_id}.json"), planned.plan.reference_sha256)
    prepared = _prepared(writer, records, planned, work, runner, source_path=request.get("source_path"),
                         custody=request.get("custody"))
    inference = next((r for r in records if r.kind == "inference" and Reference(f"records/{r.id}.json") in header.references), None)
    if inference is None:
        raise invalid("inference", "Selected projection has no transcription inference source")
    inference_ref = Reference(f"records/{inference.id}.json")
    text_ref = next((ref for ref in header.references if any(r.kind == "evidence-pass" and r.data["kind"] == "transcribe"
                    and ref.path == f"records/{r.id}.json" for r in records)), inference_ref)
    rows = _native(writer, inference)
    if not header.options.get("source_units"):
        replay = project(_native(writer, inference, prefer_alignment=True), planned.plan, segmentation.speech_map,
                         job_id=writer.manifest.job_id, references=header.references,
                         text_ownership="chunk_text_overlap" in header.options)
        if len(replay.utterances) != len(original_projection.utterances) or any(
            (a.text, a.start, a.end, a.words, a.speaker) != (b.text, b.start, b.end, b.words, b.speaker)
            for a, b in zip(replay.utterances, original_projection.utterances)):
            raise invalid("projection", "Source utterance windows cannot be reproduced from retained inference")
        source_units = {str(original.id): replay.header.options["source_units"][str(rebuilt.id)]
                        for original, rebuilt in zip(original_projection.utterances, replay.utterances)}
        original_projection = replace(original_projection, header=replace(header,
            options={**header.options, "source_units": source_units}))
    language_ref, windows = _prior_languages(header, records)
    if request["language"]:
        windows = None
        language_ref = record(writer, EvidenceRecord(OpaqueId.mint(IdKind.RECORD), "language-hint", PRODUCER,
            {}, Status(Processing.SUCCEEDED), (), {"language": request["language"], "supplier_asserted": True}))
    if windows is None and request["language"] is None:
        observed = {r["chunk"]["id"]: r["native"] for r in rows if r["record"] == "chunk-info"}
        if observed:
            windows = {c.id: {"language": observed.get(c.id, {}).get("language"),
                       "probability": observed.get(c.id, {}).get("language_probability"),
                       "source": text_ref.to_dict()} for c in planned.plan.chunks}
            language_ref = text_ref
    if windows is not None:
        windows = {c.id: windows.get(c.id, {"language": None, "probability": None,
                                          "source": language_ref.to_dict()}) for c in planned.plan.chunks}
    passes, problems, timing_ref = [], [], None
    if request["identify_language"]:
        if request["language_route"].get("unavailable"):
            failures = (Problem.from_dict(request["language_route"]["unavailable"]),)
            entry, language_ref = pass_record(writer, "identify-language", local_adapter(LANGUAGE_PROBE).selector_alias, planned, segmentation,
                status=Status(Processing.UNAVAILABLE), consumed=(prepared.record,), problems=failures)
            windows = {c.id: {"language": None, "probability": None, "source": language_ref.to_dict()} for c in planned.plan.chunks}
        else:
            windows, entry, language_ref, failures = identify_language(writer, planned, segmentation, prepared, policy=policy,
                work=work, worker=worker, infer_worker=_infer_stage, route=RouteObservation.from_dict(request["language_route"]))
        passes.append(entry)
        problems.extend(failures)
    language = (request["language"],) if request["language"] else (inference.data["language"],) if inference.data.get("language") else ()
    if request["align"]:
        if request["align_route"].get("unavailable") or windows is not None and not any(w["language"] for w in windows.values()):
            cause = request["align_route"].get("unavailable")
            failures = (Problem.make(ErrorCode.ALIGNMENT_UNAVAILABLE, "Alignment inputs or runtime are unavailable",
                                     arguments={"cause": cause, "operation": "enrich"}),)
            entry, timing_ref = pass_record(writer, "align", local_adapter(ALIGNMENT_ENGINE).selector_alias, planned, segmentation,
                status=Status(Processing.UNAVAILABLE), consumed=(text_ref, prepared.record), problems=failures)
        else:
            rows, entry, timing_ref, failures = align_pass(writer, planned, segmentation, prepared, rows, policy=policy,
                work=work, worker=worker, infer_worker=_infer_stage, text_ref=text_ref, language=language,
                window_languages=windows, route=RouteObservation.from_dict(request["align_route"]), explicit=True)
        passes.append(entry)
        problems.extend(failures)
        projection = project(rows, planned.plan, segmentation.speech_map, job_id=writer.manifest.job_id,
                             references=(inference_ref, planned.record, segmentation.record, projection_ref),
                             language=language[0] if language else None, text_ownership=False)
        owned = {r["chunk"]["id"] for r in rows if r["record"] == "segment"
                 and r["native"].get("timing_origin") == "aligned"
                 and any(w.get("start") is not None and w.get("end") is not None
                         for w in r["native"].get("words", []))} if entry["status"]["processing"] == "succeeded" else set()
        raw_source = project(_native(writer, inference, prefer_alignment=True), planned.plan, segmentation.speech_map,
            job_id=writer.manifest.job_id, references=header.references, text_ownership=False)
        # A correction may have been selected several projections ago. Only
        # the current per-row text supplier establishes whether it still applies.
        corrections = {f"records/{r.id}.json" for r in records if r.kind == "transcript-correction"}
        corrected = {uid for uid, unit in prior_units.items()
                     if (unit.get("text") or {}).get("path") in corrections}
        projection = merge_timing(original_projection, projection, aligned_windows=owned,
            raw_source=raw_source, plan=planned.plan, corrected_ids=corrected, language=language[0] if language else None)
        if any(f.reason.startswith("alignment-text-mapping-unavailable:") for f in projection.flags):
            problems.append(Problem.make(ErrorCode.ALIGNMENT_FAILED,
                "Aligned units cannot reproduce attributed source text", arguments={"operation": "enrich"}))
    else:
        projection = Projection(replace(header, id=OpaqueId.mint(IdKind.PROJECTION)),
            tuple(r for r in source_rows if r.kind == "utterance"), tuple(r for r in source_rows if r.kind == "coverage"),
            tuple(r for r in source_rows if r.kind == "review-flag"))
    # Word observations describe the source projection's words; the merged projection carries none.
    options = {key: value for key, value in projection.header.options.items() if key != "word_observations"}
    projection = replace(projection, header=replace(projection.header,
        options={**options, "source_plan_id": header.options.get("source_plan_id", str(header.plan_id)),
                 "route": header.options.get("route"), "source_projection": projection_ref.to_dict()}))
    projection = select_layers(writer, projection, text_ref=text_ref, timing_ref=timing_ref, language_ref=language_ref,
                               language_basis="supplier-hint" if request["language"] else "identified" if language_ref and language_ref != text_ref else "native",
                               prior_units=prior_units)
    merged_ref = published(writer.add_projection(projection.header, projection.records), "projection")
    processing, result_kind = job_outcome(passes, nonempty=bool(projection.utterances),
        partial=any(c.state.value in ("failed", "not-attempted") for c in projection.coverage))
    if any(p.code is ErrorCode.ALIGNMENT_FAILED for p in problems):
        processing, result_kind = Processing.FAILED, ResultKind.PARTIAL
    status = Status(processing, result_kind, ReferenceIntegrity.INTACT, ContextCurrency.CURRENT)
    writer.manifest = replace(writer.manifest, status=status)
    refs = tuple(Reference.from_dict(p["record"]) for p in passes)
    layers_ref = layer_outcomes(writer, projection, timing="word" if request["align"] else "any", languages=language, passes=passes)
    source_summary = next(r for r in records if r.kind == "transcription-summary")
    summary_data = dict(source_summary.data)
    artifact = next(a for a in writer.manifest.projections if a.path == merged_ref.path)
    summary_data["projection"] = {**summary_data["projection"], "id": str(projection.header.id), "file": artifact.path,
        "sha256": str(artifact.sha256), "timing_origins": sorted({u.timing_origin.value for u in projection.utterances}),
        "references": [r.to_dict() for r in dict.fromkeys((merged_ref, planned.record, segmentation.record, *projection.header.references))]}
    summary_data["status"] = {**status.to_dict(), "references": [ref.to_dict() for ref in refs]}
    from .summary import coverage_summary
    summary_data["coverage"] = coverage_summary(projection, references=[merged_ref.to_dict()], planned=planned)
    selection = EvidenceRecord.from_bytes(read_bytes(writer.directory / projection.header.options["layer_selection"]["path"]))
    suppliers = {layer: list({u[layer]["path"]: u[layer] for u in selection.data["units"] if u.get(layer)}.values())
                 for layer in ("text", "timing", "language")}
    summary_ref = record(writer, EvidenceRecord(OpaqueId.mint(IdKind.RECORD), "enrichment-summary", PRODUCER,
        {"layer_suppliers": suppliers}, status, tuple(dict.fromkeys((*source_summary.references, merged_ref, planned.record, segmentation.record,
                                   *selection.references, *refs))), summary_data))
    contribution_ref = record(writer, EvidenceRecord(OpaqueId.mint(IdKind.RECORD), "contribution", PRODUCER, {}, status,
        tuple(dict.fromkeys((manifest_ref, projection_ref, prepared.record, planned.record, segmentation.record,
                             inference_ref, text_ref, merged_ref, summary_ref, layers_ref, *refs))),
        {"schema": "ai-transcribe-contribution/1", "source": {"bundle_id": request["source_bundle_id"],
         "job_id": request["source_job_id"], "manifest_sha256": request["source_manifest_sha256"], "manifest": manifest_ref.to_dict()},
         "operation_job_id": str(attempt.job_id), "request_sha256": str(attempt.request_sha256), "consumed": inputs(writer, (projection_ref, prepared.record,
         planned.record, segmentation.record, inference_ref)), "passes": passes,
         "projection": {"id": str(projection.header.id), **merged_ref.to_dict()}, "summary": summary_ref.to_dict()}))
    manifest = writer.finish()
    return AttemptOutcome(manifest.status, (Reference("manifest.json"), merged_ref, contribution_ref), tuple(problems))
