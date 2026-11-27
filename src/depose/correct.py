"""Explicit literal corrections published as a contribution over a complete, verified projection."""
from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

from ._archive import read_bytes
from .attribution import hydrate, read_map
from .corrections import LITERAL_TOKENIZER, CorrectionRules, correct_text
from .domain import (ChunkPlan, Classification, ContextCurrency, CoverageState, ErrorCode, EvidenceRecord, IdKind,
                     OpaqueId, Problem, Processing, Producer, ProviderEnvelope, ProviderFailure, Reference, ReferenceIntegrity,
                     ResultKind, Selection, Sha256, Status, Utterance, json_bytes)
from .enrich import _copy_source, _selected, _source
from .evidence import EvidenceWriter, _projection
from .everyday import _artifact_bytes, _records
from .jobs import AttemptOutcome, JobStore, default_job_directory
from .passes import inputs
from .stage_tools import invalid, published, record

PRODUCER = Producer("ai-transcribe.correct", "1")
SCHEMA = "ai-transcribe-transcript-correction/1"
INCOMPLETE = (CoverageState.FAILED, CoverageState.NOT_ATTEMPTED)


def _document(rules):
    if isinstance(rules, CorrectionRules):
        return rules.to_bytes(), rules
    try:
        document = rules if isinstance(rules, bytes) else Path(rules).expanduser().read_bytes()
    except (OSError, TypeError) as exc:
        raise invalid("rules", "Correction rules must be a readable file") from exc
    try:
        return document, CorrectionRules.from_bytes(document)
    except (ValueError, TypeError, UnicodeError) as exc:
        raise invalid("rules", f"Correction rules are invalid: {exc}") from exc


def completeness(header, coverage, read):
    """Account for every selected window from the recorded map, plan and coverage, refusing any incomplete one."""
    plan = ChunkPlan.from_dict(EvidenceRecord.from_bytes(read(f"records/{header.plan_id}.json")).data["plan"])
    speech_map = read_map(f"records/{header.segmentation_id}.json", read)
    if plan.id != header.plan_id or plan.segmentation_id != speech_map.id:
        raise invalid("projection", "Selected projection, plan and map lineage disagree")

    def source(seconds):
        return plan.clock.offset + seconds * plan.sample_rate * plan.clock.rate

    incomplete = []
    for region in speech_map.regions:
        if region.selection is Selection.SELECTED:
            cores = sorted((c.core_start, c.core_end) for c in plan.chunks if c.region_id == region.id)
            edges = [region.start, *(edge for core in cores for edge in core), region.end]
            if not cores or any(left != right for left, right in zip(edges[::2], edges[1::2])):
                incomplete.append({"region": str(region.id), "state": "missing-executable-cores"})
        elif not (region.selection is Selection.NOT_SELECTED and region.classification is Classification.NON_SPEECH):
            incomplete.append({"region": str(region.id), "state": f"unselected-{region.classification.value}"})
    for item in coverage:
        if item.state in INCOMPLETE:
            windows = [c.id for c in plan.chunks if source(c.core_start) < item.end and source(c.core_end) > item.start]
            incomplete.append({"coverage": str(item.id), "state": item.state.value, "windows": windows})
    if incomplete:
        raise ProviderFailure(Problem.make(ErrorCode.INVALID_REQUEST, "Corrections require every selected window to be complete",
            field="projection", arguments={"field": "projection", "operation": "submit", "incomplete": incomplete}))
    counts = {state.value: sum(c.state is state for c in coverage) for state in CoverageState}
    return {"windows": len(plan.chunks), "skipped_non_vocal_regions": sum(
        r.selection is Selection.NOT_SELECTED for r in speech_map.regions), "coverage": counts}


def _window_languages(record_at, worker_languages, path, basis):
    supplier = record_at(path)
    if basis == "identified":
        referenced = (record_at(r.path) for r in supplier.references if r.path.startswith("records/"))
        observed = next((r for r in referenced if r.kind == "language-identification"), None)
        return {w["window"]: w["language"] for w in observed.data["windows"]} if observed else {}
    inference = supplier if supplier.kind == "inference" else (
        record_at(supplier.data["inference"]["path"]) if supplier.data.get("inference") else None)
    if inference is None:
        return {}
    if inference.data.get("route_kind") != "local":
        return {interval["id"]: row.get("language") for row in inference.data.get("requests", ())
                if row.get("status") == "succeeded" and (interval := row.get("interval")) and "id" in interval}
    return worker_languages(inference) if basis == "native" else {}


def _stored_worker_languages(read, inventory, inference):
    raw = next((r for r in inference.references if r.path in inventory
                and inventory[r.path].role == "worker-output"), None)
    languages = {}
    if raw is None:
        return languages
    for line in read(raw.path).splitlines(keepends=True):
        try:
            row = json.loads(line)
        except ValueError:
            if line.endswith(b"\n"):
                raise invalid("language", "Native language evidence is malformed")
            break
        if row.get("record") == "chunk-info":
            languages[row["chunk"]["id"]] = row["native"].get("language")
    return languages


def utterance_languages(record_at, worker_languages, units):
    """Use identified or producer-observed window languages, never caller hints."""
    cache, languages = {}, {}
    for unit in units:
        basis, window = unit.get("language_basis"), (unit.get("source") or {}).get("window")
        supplier = unit["language"] if basis in ("identified", "native") else unit["text"]
        if supplier and window is not None:
            key = (supplier["path"], basis)
            if key not in cache:
                cache[key] = _window_languages(record_at, worker_languages, *key)
            languages[unit["utterance_id"]] = cache[key].get(window)
    return languages


def _placements(text, words):
    cursor, spans = 0, []
    for word in words:
        index = text.find(word.text, cursor)
        if index < 0:
            return None
        spans.append((index, index + len(word.text)))
        cursor = index + len(word.text)
    return spans


def _corrected_words(utterance, edits):
    """Replace each edited token inside the one word that holds it, naming that word on the edit."""
    spans = _placements(utterance.text, utterance.words) if utterance.words else ()
    words, owners = list(utterance.words), set()
    for edit in reversed(edits):
        start, end = edit["span"]
        owner = next((i for i, (left, right) in enumerate(spans or ()) if left <= start and end <= right), None)
        if owner is None and utterance.words:
            raise invalid("projection", "A correction cannot be attributed to exactly one word")
        edit["word_index"] = owner
        if owner is not None:
            left, text = spans[owner][0], words[owner].text
            words[owner] = replace(words[owner], text=text[:start - left] + edit["after"] + text[end - left:])
            owners.add(owner)
    return tuple(words), owners


def _apply(header, rows, rules, read, inventory, projection_sha256):
    """Correct each utterance once; refuse rule sets that overlap, cascade or cannot name the edited word."""
    prior = EvidenceRecord.from_bytes(read(header.options["layer_selection"]["path"]))
    languages = utterance_languages(lambda path: EvidenceRecord.from_bytes(read(path)),
                                    lambda inference: _stored_worker_languages(read, inventory, inference),
                                    prior.data["units"])
    corrected, entries, edits, candidates, owners = {}, [], [], [], {}
    for row in rows:
        if not isinstance(row, Utterance):
            continue
        language = languages.get(str(row.id))
        try:
            result = correct_text(row.text, rules, projection_sha256=projection_sha256, utterance_id=str(row.id),
                                  language=language)
        except ValueError as exc:
            raise invalid("rules", f"Correction rules refuse utterance {row.id}: {exc}") from exc
        if result["edits"]:
            if rules.tokenizer == LITERAL_TOKENIZER:
                # A phrase edit has text spans. Native words belong to the source reading.
                words = ()
                for edit in result["edits"]:
                    edit["word_index"] = None
            else:
                words, owners[str(row.id)] = _corrected_words(row, result["edits"])
            corrected[str(row.id)] = replace(row, text=result["text"], words=words)
        if result["edits"] or result["candidates"]:
            entries.append({"utterance_id": str(row.id), "language": language,
                            "source_text_sha256": str(Sha256.of(row.text.encode("utf-8"))),
                            "output_text_sha256": result["output_text_sha256"]})
        edits.extend(result["edits"])
        candidates.extend(result["candidates"])
    return prior, corrected, owners, {"utterances": entries, "edits": edits, "candidates": candidates}


def correct(source, rules, *, projection=None, bundle_dir=None, operation_key=None, wait=True, store=None,
            setup=None, jobs_dir=None, authority=None, manifest_sha256=None, only_matches=False):
    """Submit and run an explicit correction of a verified projection; source evidence is never modified."""
    if store is None:
        is_handle = str(source).startswith("job-") and "/" not in str(source)
        with JobStore(default_job_directory(setup=setup, jobs_dir=jobs_dir), create=not is_handle) as owned:
            return correct(source, rules, projection=projection, bundle_dir=bundle_dir, operation_key=operation_key,
                           wait=wait, store=owned, authority=authority, manifest_sha256=manifest_sha256,
                           only_matches=only_matches)
    document, parsed = _document(rules)
    directory, manifest, records = _source(source, store)
    source_digest = str(Sha256.of(read_bytes(directory / "manifest.json")))
    if manifest_sha256 is not None and source_digest != str(manifest_sha256):
        raise invalid("manifest_sha256", "Source manifest differs from the requested digest")
    selected = _selected(manifest, records, projection)
    read = lambda path: _artifact_bytes(directory, manifest, path)
    header, rows = _projection(read(selected.path))
    if not header.options.get("layer_selection"):
        raise invalid("projection", "Corrections require a projection with a recorded layer selection")
    completeness(header, [r for r in rows if r.kind == "coverage"], read)
    inventory = {a.path: a for a in (*manifest.files, *manifest.records, *manifest.projections)}
    _, _, _, changes = _apply(header, hydrate(header, rows, read), parsed, read, inventory, str(selected.sha256))
    if only_matches and not (changes["edits"] or changes["candidates"]):
        return None
    request = {"operation": "correct", "source": str(directory), "source_job_id": str(manifest.job_id),
               "source_bundle_id": str(manifest.id), "source_manifest_sha256": source_digest,
               "projection": selected.to_dict(), "rules": document.decode("utf-8"),
               "rule_document_sha256": str(Sha256.of(document)), "rules_sha256": str(Sha256.of(parsed.to_bytes()))}
    digest = str(Sha256.of(json_bytes(request)))
    destination = Path(bundle_dir).expanduser().absolute() if bundle_dir else directory.parent / "corrections" / digest
    if destination == directory or destination.is_relative_to(directory):
        raise invalid("bundle_dir", "Correction storage must be outside the source bundle")
    request["bundle_dir"] = str(destination)
    receipt = store.submit(request, operation_key=operation_key or f"correct:{Sha256.of(json_bytes(request))}")
    from .surface import run as run_job
    result = run_job(receipt.job_id, store=store, authority=authority) if wait else (
        ProviderEnvelope("submit", receipt.job_id, receipt, store.job_status(receipt.job_id).status))
    return replace(result, operation="correct", receipt=receipt)


def dictionary_contribution(envelope, bundle, rules, store, *, authority=None):
    """Attach an optional local contribution to the original job result."""
    from .result import Bundle, status_word

    if envelope.status is None or envelope.status.processing is not Processing.SUCCEEDED:
        return envelope
    original = envelope.data or {}
    digest = original.get("manifest_sha256")
    if not digest:
        return envelope
    try:
        contribution = correct(bundle, rules, store=store, authority=authority,
                               manifest_sha256=digest, only_matches=True)
    except ProviderFailure as exc:
        binding = {"state": "unavailable", "problems": [exc.problem.to_dict()]}
    except OSError:
        binding = {"state": "unavailable", "problems": [
            Problem.make(ErrorCode.STORAGE_FAILURE, "Dictionary correction storage could not be used").to_dict()]}
    else:
        if contribution is None:
            return envelope
        data = contribution.data or {}
        binding = {"state": status_word(contribution.status, contribution.problems)}
        if "corrected_projection_id" in data:
            binding.update(bundle=Bundle(data["bundle_dir"], data["content_job_id"], data["bundle_id"],
                                        data["manifest_sha256"]).to_dict(),
                           projection_id=data["corrected_projection_id"])
        if contribution.problems:
            binding["problems"] = [problem.to_dict() for problem in contribution.problems]
    return replace(envelope, data={**original, "dictionary_correction": binding})


def run_correction(identifier, snapshot, *, store, authority):
    request = snapshot.submission.request
    try:
        store.dispatch(identifier, route="transcript-correction", request=request, authority=authority,
                       require_unattempted=True, executor=lambda attempt: _execute(request, attempt))
    except ProviderFailure as exc:
        if exc.problem.code not in (ErrorCode.INVALID_REQUEST, ErrorCode.DISPATCH_INDETERMINATE):
            raise
    from .surface import job_result
    return replace(job_result(identifier, store=store), operation="run")


def _execute(request, attempt):
    try:
        source = Path(request["source"])
        manifest, records = _records(source)
        body = read_bytes(source / "manifest.json")
        if str(Sha256.of(body)) != request["source_manifest_sha256"] or str(manifest.id) != request["source_bundle_id"]:
            raise invalid("source", "Source bundle differs from the submitted digest")
        with EvidenceWriter(Path(request["bundle_dir"]), job_id=manifest.job_id, producer=PRODUCER) as writer:
            _copy_source(source, manifest, writer)
            manifest_ref = published(writer.add_bytes(body, extension="json", role="source-manifest"), "source")
            return _publish(request, attempt, writer, records, manifest_ref)
    except ProviderFailure as exc:
        return AttemptOutcome(Status(Processing.FAILED), problems=(exc.problem,))
    except (OSError, ValueError, KeyError, TypeError):
        return AttemptOutcome(Status(Processing.FAILED), problems=(invalid("source", "Source correction inputs are incomplete").problem,))


def _publish(request, attempt, writer, records, manifest_ref):
    read = lambda path: read_bytes(writer.directory / path)
    inventory = {a.path: a for a in (*writer.manifest.files, *writer.manifest.records, *writer.manifest.projections)}
    projection_ref = Reference(request["projection"]["path"])
    if inventory[projection_ref.path].to_dict() != request["projection"]:
        raise invalid("projection", "Selected projection differs from the submitted digest")
    header, rows = _projection(read(projection_ref.path))
    rows = hydrate(header, rows, read)
    accounting = completeness(header, [r for r in rows if r.kind == "coverage"], read)
    document = request["rules"].encode("utf-8")
    rules = CorrectionRules.from_bytes(document)
    if str(Sha256.of(document)) != request["rule_document_sha256"] or str(Sha256.of(rules.to_bytes())) != request["rules_sha256"]:
        raise invalid("rules", "Correction rules differ from the submitted digests")
    rules_ref = published(writer.add_bytes(document, extension="json", role="correction-rules"), "rules")
    prior, corrected, corrected_words, results = _apply(header, rows, rules, read, inventory, request["projection"]["sha256"])
    prior_ref = Reference(header.options["layer_selection"]["path"])
    transformation_id = OpaqueId.mint(IdKind.RECORD)
    transformation_ref = Reference(f"records/{transformation_id}.json")
    utterances = [r for r in rows if isinstance(r, Utterance)]
    data = {"schema": SCHEMA, "projection": {"id": str(header.id), **request["projection"]},
            "rules": {"document": rules_ref.to_dict(), "document_sha256": request["rule_document_sha256"],
                      "rules_sha256": request["rules_sha256"], "snapshot": rules.to_dict()},
            "completeness": {"segmentation": f"records/{header.segmentation_id}.json",
                             "plan": f"records/{header.plan_id}.json", **accounting},
            "no_op": not results["edits"], "counts": {"utterances": len(utterances), "corrected_utterances": len(corrected),
                                                     "edits": len(results["edits"]), "candidates": len(results["candidates"])},
            **results}
    language_refs = tuple(dict.fromkeys(Reference.from_dict(u["language"]) for u in prior.data["units"]
                                        if u.get("language") and u.get("language_basis") in ("identified", "native")))
    transformation = EvidenceRecord(transformation_id, "transcript-correction", PRODUCER, {}, Status(Processing.SUCCEEDED),
        tuple(dict.fromkeys((projection_ref, rules_ref, Reference(data["completeness"]["segmentation"]),
                             Reference(data["completeness"]["plan"]), prior_ref, *language_refs))), data)
    if record(writer, transformation) != transformation_ref:
        raise invalid("transformation", "Correction record identity differs")
    corrected_id = OpaqueId.mint(IdKind.PROJECTION)
    units = []
    for unit in prior.data["units"]:
        owned = corrected_words.get(unit["utterance_id"])
        if unit["utterance_id"] in corrected:
            words = ([{**w, "text": transformation_ref.to_dict()} if w["index"] in owned else w for w in unit["words"]]
                     if owned is not None else [])
            unit = {**unit, "text": transformation_ref.to_dict(), "words": words}
        units.append(unit)
    selection_ref = record(writer, EvidenceRecord(OpaqueId.mint(IdKind.RECORD), "layer-selection", PRODUCER, prior.options,
        Status(Processing.SUCCEEDED), tuple(dict.fromkeys((*prior.references, transformation_ref))),
        {**prior.data, "projection_id": str(corrected_id), "units": units}))
    swap = lambda refs: tuple(dict.fromkeys(selection_ref if r == prior_ref else r for r in refs))
    # Word observations describe the source projection's words; a correction carries none.
    options = {key: value for key, value in header.options.items() if key not in ("reference_sets", "word_observations")}
    corrected_header = replace(header, id=corrected_id,
        references=swap((*header.references, projection_ref, transformation_ref)),
        options={**options, "layer_selection": selection_ref.to_dict(), "source_projection": projection_ref.to_dict(),
                 "correction": transformation_ref.to_dict()})
    def output(row):
        if str(row.id) in corrected:
            row = replace(corrected[str(row.id)], references=(*row.references, transformation_ref))
        return replace(row, references=swap(row.references), reference_set=None)
    corrected_rows = [output(r) if isinstance(r, Utterance) else r for r in rows]
    corrected_ref = published(writer.add_projection(corrected_header, corrected_rows), "projection")
    artifact = next(a for a in writer.manifest.projections if a.path == corrected_ref.path)
    contributions = [r for r in records if r.kind == "contribution"]
    summary = (next(r for r in records if f"records/{r.id}.json" == contributions[-1].data["summary"]["path"]) if contributions
               else next(r for r in records if r.kind == "transcription-summary"))
    summary_ref = Reference(f"records/{summary.id}.json")
    segmentation_ref, plan_ref = Reference(data["completeness"]["segmentation"]), Reference(data["completeness"]["plan"])
    status = Status(Processing.SUCCEEDED, ResultKind.NONEMPTY if utterances else ResultKind.SUCCESSFUL_EMPTY,
                    ReferenceIntegrity.INTACT, ContextCurrency.CURRENT)
    contribution_ref = record(writer, EvidenceRecord(OpaqueId.mint(IdKind.RECORD), "contribution", PRODUCER, {}, status,
        tuple(dict.fromkeys((manifest_ref, projection_ref, segmentation_ref, plan_ref, prior_ref, summary_ref,
                             rules_ref, transformation_ref, selection_ref, corrected_ref))),
        {"schema": "ai-transcribe-contribution/1", "source": {"bundle_id": request["source_bundle_id"],
         "job_id": request["source_job_id"], "manifest_sha256": request["source_manifest_sha256"], "manifest": manifest_ref.to_dict()},
         "operation_job_id": str(attempt.job_id), "request_sha256": str(attempt.request_sha256),
         "consumed": inputs(writer, (projection_ref, segmentation_ref, plan_ref, prior_ref)), "passes": [],
         "projection": {"id": str(header.id), **projection_ref.to_dict()}, "summary": summary_ref.to_dict(),
         "correction": {"transformation": transformation_ref.to_dict(),
                        "projection": {"id": str(corrected_id), **artifact.to_dict()}}}))
    writer.manifest = replace(writer.manifest, status=status)
    manifest = writer.finish()
    return AttemptOutcome(manifest.status, (Reference("manifest.json"), corrected_ref, contribution_ref))
