"""Explicit evidence passes and independently selected layer suppliers."""
from __future__ import annotations

from dataclasses import replace
import math

from .pipeline.effects import record_to
from ._archive import read_bytes
from .adapters.local import ALIGNMENT_ENGINE, LANGUAGE_PROBE, local_adapter, route_adapter
from .domain import (CostEstimate, EvidenceRecord, IdKind, OpaqueId, Problem, ErrorCode,
                     Processing, Producer, Reference, ResultKind, Status, TimingOrigin)
from .local.assets import LocalError, LocalPaths
from .local.models import resolve_model
from .local.preflight import preflight
from .provider import RouteObservation

PRODUCER = Producer("ai-transcribe.passes", "1")


def auxiliary_route(policy, engine, *, profile=None, model=None):
    paths = policy.paths or LocalPaths()
    names = (model,) if model else local_adapter(engine).auxiliary_models or (engine,)
    failure = None
    for name in names:
        for device in ((profile,) if profile else ("cuda", "cpu")):
            try:
                digest = resolve_model(name, paths)
                assets = preflight(device, digest, paths=paths, engine=engine)
                manifest, runtime = assets.model["manifest"], assets.runtime["record"]
                return RouteObservation(f"local:{engine}:{device}:{name}", "local", engine, name, device,
                    digest, manifest.get("repo"), manifest.get("revision"), runtime["identity_digest"],
                    "unavailable", "unavailable", None, "unqualified", {},
                    CostEstimate(0, 0, 0, policy.max_cost_usd), ())
            except LocalError as exc:
                failure = exc
    raise failure or LocalError("model-not-verified", "No verified auxiliary model is available",
                                "Install the runtime and register the model explicitly.")


def input_artifacts(observations, references):
    pending, seen = list(references), {}
    while pending:
        ref = pending.pop(0)
        if ref.path in seen:
            continue
        artifact = observations.artifacts[ref.path]
        seen[ref.path] = artifact.to_dict()
        if ref.path.startswith("records/"):
            prior = observations.records[ref.path]
            pending.extend(prior.references)
    return list(seen.values())


def record_pass(observations, kind, route, planned, segmentation, *, status, inference=None,
                consumed=(), outputs=(), problems=(), alignment=None, chunk_routes=None):
    refs = tuple(dict.fromkeys((planned.record, segmentation.record, *consumed,
                              *((inference,) if inference else ()), *outputs)))
    entry = {"kind": kind, "route": route, "inference": inference.to_dict() if inference else None,
             "projection_id": None, "projection": None, "plan_id": str(planned.plan.id),
             "source_plan_id": planned.plan.options.get("source_plan_id", str(planned.plan.id)),
             "segmentation_id": str(segmentation.speech_map.id), "status": status.to_dict(),
             "inputs": input_artifacts(observations, (planned.record, segmentation.record, *consumed)),
             "outputs": input_artifacts(observations, outputs), "problems": [p.to_dict() for p in problems],
             "references": [ref.to_dict() for ref in refs]}
    if chunk_routes:
        entry["chunk_routes"] = chunk_routes
    if alignment is not None:
        entry["alignment"] = alignment
    ref = yield from record_to(EvidenceRecord(OpaqueId.mint(IdKind.RECORD), "evidence-pass", PRODUCER,
                                      {"kind": kind}, status, refs, entry))
    return {**entry, "id": ref.path.split("/")[1][:-5], "record": ref.to_dict(),
            "references": [*entry["references"], ref.to_dict()]}, ref


def partial_windows(rows):
    return any(r["record"] == "chunk-end" and r["status"] != "complete" for r in rows)


def controlled_partial(rows):
    endings = [r for r in rows if r["record"] == "chunk-end"]
    return (any(r["status"] == "complete" for r in endings)
            and all(r["status"] == "complete" or (r.get("error") or {}).get("code") in
                    ("generation-truncated", "language-unsupported") for r in endings))


def job_outcome(passes, *, nonempty, partial=False):
    statuses = [Status.from_dict(p["status"]) for p in passes]
    required = [Status.from_dict(p["status"]) for p in passes if p["kind"] != "classify-regions"]
    active = required or statuses
    selected_empty = bool(active) and all(s.processing is Processing.ABSTAINED for s in active)
    processing = Processing.SUCCEEDED
    if any(s.processing is Processing.CANCELLED for s in statuses):
        processing = Processing.CANCELLED
    elif any(s.processing is Processing.INDETERMINATE for s in statuses):
        processing = Processing.INDETERMINATE
    elif any(s.processing is Processing.FAILED for s in required):
        processing = Processing.FAILED
    elif active and not any(s.processing is Processing.SUCCEEDED for s in active) and not (
            selected_empty and any(s.processing is Processing.SUCCEEDED for s in statuses)):
        processing = Processing.UNAVAILABLE if any(s.processing is Processing.UNAVAILABLE for s in active) else Processing.ABSTAINED
    incomplete = partial or any(s.result_kind is ResultKind.PARTIAL or s.processing not in
                               (Processing.SUCCEEDED, Processing.ABSTAINED) for s in statuses)
    result = ResultKind.PARTIAL if incomplete else ResultKind.NONEMPTY if nonempty else ResultKind.SUCCESSFUL_EMPTY
    return processing, result


def alignment_observations(rows, planned):
    native = [r for r in rows if r["record"] == "alignment"]
    if not native:
        native = [r for r in rows if r["record"] == "segment"]
    chunks = {c.id: c for c in planned.plan.chunks}
    units = []
    for row in native:
        window = row["chunk"]["id"]
        duration = chunks[window].input_end - chunks[window].input_start
        for index, word in enumerate(row["native"].get("units", row["native"].get("words", []))):
            start, end = word.get("start"), word.get("end")
            matched = (word.get("matched", True) and type(start) in (int, float) and type(end) in (int, float)
                       and math.isfinite(start) and math.isfinite(end) and 0 <= start < end <= duration)
            units.append({"window": window, "index": index, "text": word["word"], "start": start, "end": end,
                          "matched": bool(matched), "reason": word.get("reason") if matched else
                          word.get("reason") or "missing-null-or-invalid-boundary"})
    matched = sum(u["matched"] for u in units)
    return {"matched_units": matched, "unmatched_units": len(units) - matched, "units": units,
            "timing_origin": "padded-input-relative",
            "unavailable_windows": [{"window": r["chunk"]["id"], **r["observation"]}
                                    for r in rows if r["record"] == "window-outcome"]}


def plan_pass(observations, kind, route, planned, segmentation, prepared, *, consumed=(), options=None):
    refs = tuple(dict.fromkeys((prepared.record, planned.record, segmentation.record, *consumed)))
    return (yield from record_to(EvidenceRecord(OpaqueId.mint(IdKind.RECORD), "pass-plan", PRODUCER,
        options or {}, Status(Processing.SUCCEEDED), refs,
        {"kind": kind, "provider": route.to_dict(), "inputs": input_artifacts(observations, refs),
         "reference_pcm": prepared.content.to_dict(), "clock": prepared.clock.to_dict(),
         "plan_id": str(planned.plan.id), "segmentation_id": str(segmentation.speech_map.id)})))


def _window_text(segments):
    if segments and all(row["native"].get("verbatim_fragments") for row in segments):
        text = ""
        for row in segments:
            piece = row["native"]["text"]
            if text and piece and not (text[-1].isspace() or piece[0].isspace()):
                text += " "
            text += piece
        return text
    return "\n".join(row["native"]["text"] for row in segments)


def window_texts(rows, planned):
    texts = {chunk.id: [] for chunk in planned.plan.chunks}
    hypotheses = {row["chunk"]["id"]: row["native"]["text"] for row in rows if row["record"] == "hypothesis"}
    for row in rows:
        if row["record"] == "segment" and not row["native"].get("audio_event"):
            texts[row["chunk"]["id"]].append(row)
    return {key: hypotheses.get(key, _window_text(value)) for key, value in texts.items()}


def identify_language_stage(observations, planned, segmentation, prepared, *, policy, work, worker,
                      infer_worker, profile=None, route=None):
    rows, inference, selected, state, problems = (), None, route, Processing.UNAVAILABLE, ()
    plan_ref = None
    try:
        selected = selected or auxiliary_route(policy, LANGUAGE_PROBE, profile=profile)
        plan_ref = yield from plan_pass(observations, "identify-language", selected, planned, segmentation, prepared,
                             options={"mode": "identify-language"})
        failure, inference, rows, state = yield from infer_worker(
            selected, policy, worker, work, planned, prepared, plan_ref, planned.record, None,
            mode="identify-language")
        if failure or state is not Processing.SUCCEEDED:
            problems = (failure or Problem.make(ErrorCode.LANGUAGE_REQUIRED,
                        "Language identification is incomplete", arguments={"operation": "enrich"}),)
    except LocalError as exc:
        problems = (Problem.make(ErrorCode(exc.code), exc.detail, arguments={"operation": "local runtime status"}),)
    detected = [{"window": row["chunk"]["id"], "sample_start": row["sample_start"],
                     "sample_end": row["sample_end"], **row["native"]}
                    for row in rows if row["record"] == "language-identification"]
    observed_ref = yield from record_to(EvidenceRecord(OpaqueId.mint(IdKind.RECORD), "language-identification", PRODUCER,
        {"mode": "identify-language"}, Status(state),
        tuple(ref for ref in (planned.record, prepared.record, inference) if ref),
        {"schema": "ai-transcribe-language-identification/1", "windows": detected}))
    entry, ref = yield from record_pass(observations, "identify-language", selected.id if selected else local_adapter(LANGUAGE_PROBE).selector_alias, planned,
        segmentation, status=Status(state), inference=inference, consumed=(prepared.record, *((plan_ref,) if plan_ref else ())),
        outputs=(observed_ref,), problems=problems)
    windows = {chunk.id: {"language": None, "probability": None, "source": ref.to_dict()} for chunk in planned.plan.chunks}
    for item in detected:
        windows[item["window"]] = {"language": item["language"], "probability": item["probability"], "source": ref.to_dict()}
    return windows, entry, ref, problems


def align_stage(observations, planned, segmentation, prepared, rows, *, policy, work, worker, infer_worker,
          text_ref, language=(), profile=None, route=None, window_languages=None, explicit=False):
    from .local.composition import merge_alignment
    from .local.families import ALIGNER_MAX_INPUT_SECONDS, ALIGNER_LIMIT_SOURCE
    align_rows, inference, problems, selected = (), None, (), route
    language_refs = tuple(dict.fromkeys(Reference.from_dict(w["source"]) for w in (window_languages or {}).values() if w.get("source")))
    consumed = (prepared.record, text_ref, *language_refs)
    state = Processing.UNAVAILABLE
    try:
        selected = selected or auxiliary_route(policy, ALIGNMENT_ENGINE, profile=profile)
        plan_ref = yield from plan_pass(observations, "align", selected, planned, segmentation, prepared, consumed=(text_ref, *language_refs),
                             options={"languages": list(language), "window_languages": window_languages,
                                      "max_input_seconds": ALIGNER_MAX_INPUT_SECONDS, "input_limit_source": ALIGNER_LIMIT_SOURCE})
        consumed = (*consumed, plan_ref)
        if any(round(c.input_end * prepared.sample_rate) - round(c.input_start * prepared.sample_rate)
               > ALIGNER_MAX_INPUT_SECONDS * prepared.sample_rate for c in planned.plan.chunks):
            raise LocalError("alignment-failed", "Alignment windows exceed the published 300 second input limit",
                             "Select a pass supporting the retained window length.")
        failure, inference, align_rows, state = yield from infer_worker(
            selected, policy, worker, work, planned, prepared, plan_ref, planned.record, None,
            languages=language, transcripts=window_texts(rows, planned), window_languages=window_languages)
        observed = alignment_observations(align_rows, planned)
        if failure:
            state = Processing.UNAVAILABLE
            problems = (Problem.make(ErrorCode.ALIGNMENT_UNAVAILABLE, "Alignment could not start; transcription text is retained",
                arguments={"cause": failure.to_dict(), "route": selected.id, "operation": "enrich"}),)
        elif state is not Processing.SUCCEEDED or any(t.strip() for t in window_texts(rows, planned).values()) and not observed["matched_units"]:
            terminal = next((r for r in reversed(align_rows) if r["record"] == "terminal"), {})
            problems = (Problem.make(ErrorCode.ALIGNMENT_FAILED, "Alignment errored or placed no usable units; transcription text is retained",
                arguments={"cause": terminal.get("error"), "route": selected.id, "operation": "enrich"}),)
            if state is Processing.SUCCEEDED:
                state = Processing.FAILED
    except LocalError as exc:
        problems = (Problem.make(ErrorCode.ALIGNMENT_UNAVAILABLE, exc.detail,
                                arguments={"cause": exc.code, "operation": "enrich"}),)
    observed = alignment_observations(align_rows, planned)
    incomplete = observed["unmatched_units"] > 0 or bool(observed["unavailable_windows"]) or partial_windows(align_rows)
    result_kind = ResultKind.PARTIAL if incomplete or state is not Processing.SUCCEEDED else (
        ResultKind.NONEMPTY if observed["matched_units"] else ResultKind.SUCCESSFUL_EMPTY)
    entry, ref = yield from record_pass(observations, "align", selected.id if selected else local_adapter(ALIGNMENT_ENGINE).selector_alias, planned, segmentation,
        status=Status(state, result_kind), inference=inference, consumed=consumed, problems=problems, alignment=observed)
    merged = merge_alignment(rows, align_rows, preserve_native=not explicit) if observed["matched_units"] else rows
    return merged, entry, ref, problems


def select_layers_stage(projection, *, text_ref, timing_ref=None, language_ref=None, language_basis=None, prior_units=None):
    from .attribution import publish_attribution
    header, _ = yield from publish_attribution(projection.header, projection.records,
                                               catalogue=projection.label_catalogue)
    projection = replace(projection, header=header)
    units = []
    for utterance in projection.utterances:
        prior = (prior_units or {}).get(str(utterance.id), {})
        unit_text = Reference.from_dict(prior["text"]) if prior.get("text") else text_ref
        unit_language = language_ref or (Reference.from_dict(prior["language"]) if prior.get("language") else None)
        timing = timing_ref if utterance.timing_origin is TimingOrigin.ALIGNED and timing_ref else text_ref
        if prior.get("timing"):
            timing = Reference.from_dict(prior["timing"])
        units.append({"utterance_id": str(utterance.id),
                      "source": projection.header.options.get("source_units", {}).get(str(utterance.id)),
                      "text": unit_text.to_dict(), "timing": timing.to_dict(),
                      "language": unit_language.to_dict() if unit_language else None,
                      "language_basis": language_basis if language_ref else prior.get("language_basis", language_basis),
                      "timing_basis": utterance.timing_origin.value,
                      "speaker": {"value": utterance.speaker, "source": unit_text.to_dict()} if utterance.speaker is not None else None,
                      "region_labels": ({"source": {"path": projection.header.options["region_attribution"]["path"]},
                                         "label_set": utterance.label_set} if utterance.label_set else
                                        {"source": {"path": f"records/{projection.header.segmentation_id}.json"},
                                         "labels": [label.to_dict() for label in utterance.labels]}) if utterance.labels else None,
                      "words": [{"index": i, "text": unit_text.to_dict(),
                                 "timing": (Reference.from_dict(prior["words"][i]["timing"]) if prior.get("words") else
                                            timing_ref if word.timing_origin in (TimingOrigin.ALIGNED, TimingOrigin.UNTIMED) and timing_ref
                                            else text_ref).to_dict(), "timing_basis": word.timing_origin.value}
                                for i, word in enumerate(utterance.words)]})
    supplier_refs = [Reference.from_dict(unit[layer]) for unit in units for layer in ("text", "timing", "language") if unit.get(layer)]
    supplier_refs.extend(Reference.from_dict(unit[layer]["source"]) for unit in units
                         for layer in ("speaker", "region_labels") if unit.get(layer))
    refs = tuple(dict.fromkeys((text_ref, *supplier_refs)))
    selection = yield from record_to(EvidenceRecord(OpaqueId.mint(IdKind.RECORD), "layer-selection", PRODUCER,
        {"precedence": ["explicit", "native", "aligned", "derived", "chunk"]}, Status(Processing.SUCCEEDED), refs,
        {"schema": "ai-transcribe-layer-selection/2" if projection.header.schema == "ai-transcribe-transcript/2" else
                   "ai-transcribe-layer-selection/1", "projection_id": str(projection.header.id), "units": units}))
    return replace(projection, header=replace(projection.header,
        references=tuple(dict.fromkeys((*projection.header.references, *refs, selection))),
        options={**projection.header.options, "layer_selection": selection.to_dict()}),
        utterances=tuple(replace(u, references=tuple(dict.fromkeys((*u.references, *refs, selection))))
                         for u in projection.utterances))


SPEAKER_REASONS = {"omitted": "provider-omitted-requested-speakers",
                   "unconfirmed": "unconfirmed-supplier-identity", "unsupported": "route-unsupported"}


def speaker_layer(requested, requests, *, text_available):
    """Speakers layer from each chunk's final successful cloud request; `requested` is a mode or None."""
    if not requested:
        return {"state": "not-requested", "requested": False}
    final = {request["interval"]["id"]: request for request in requests if request.get("status") == "succeeded"}
    if not final:
        return {"state": "unavailable", "requested": requested, "scope": "chunk",
                "reason": "route-unsupported" if text_available else "text-unavailable"}
    chunks = {kind: [] for kind in ("supplied", "empty", *SPEAKER_REASONS)}
    for identifier, request in final.items():
        observed = request.get("speakers") or {}
        counts = observed.get("observed", {})
        chunks["unsupported" if not observed.get("forwarded") or not observed.get("requested")
               else "empty" if not counts.get("labelled_segments") and not counts.get("unlabelled_segments")
               else "unconfirmed" if not observed.get("exposed")
               else "omitted" if counts.get("unlabelled_segments")
               else "supplied"].append(identifier)
    return _chunk_layer(requested, "chunk", chunks, SPEAKER_REASONS)


def _chunk_layer(requested, scope, chunks, reasons):
    """A feature layer from its chunks by kind: supplied, empty, then each missing kind in `reasons`."""
    missing = next((kind for kind in reasons if chunks.get(kind)), None)
    state = ("available" if chunks.get("supplied") and not missing else "successful-empty" if not missing
             else "partial" if chunks.get("supplied") else "failed" if missing == "omitted" else "unavailable")
    return {"state": state, "requested": requested, "scope": scope,
            "reason": reasons[missing] if missing else None,
            "chunks": {kind: identifiers for kind, identifiers in chunks.items() if identifiers}}


CONFIDENCE_REASONS = {"omitted": "producer-omitted-word-confidence", "untimed": "native-word-timing-unavailable",
                      "unsupported": "route-unsupported"}


def word_confidence_layer(requested, chunks, *, binding=None):
    """Word-confidence layer from each window's supply; `chunks` is None when no route supplied text."""
    if not requested:
        return {"state": "not-requested", "requested": False}
    if chunks is None:
        return {"state": "unavailable", "requested": requested, "scope": "word", "reason": "text-unavailable"}
    layer = _chunk_layer(requested, "word", chunks, CONFIDENCE_REASONS)
    return {**layer, "suppliers": [{"path": binding["path"]}] if binding else []}


def layer_incomplete(layer):
    """Whether a required feature layer leaves the job partial."""
    return layer["requested"] == "require" and layer["state"] not in ("available", "successful-empty")


def layer_outcomes_stage(projection, *, timing, languages, passes, speakers=None, word_confidence=None,
                         requested_layers=None):
    word_confidence = word_confidence or {"state": "not-requested", "requested": False}
    suppliers = [Reference.from_dict(p["record"]) for p in passes]
    suppliers.extend(Reference.from_dict(ref) for ref in word_confidence.get("suppliers", ()))
    align_passes = [p for p in passes if p["kind"] == "align"]
    origins = {w.timing_origin for u in projection.utterances for w in u.words} if projection else set()
    available_detail = "word" if origins - {TimingOrigin.UNTIMED} else (
        "segment" if projection and any(u.timing_origin not in (TimingOrigin.UNTIMED, TimingOrigin.CHUNK_ONLY)
                                       for u in projection.utterances) else
        "chunk" if projection and any(u.timing_origin is TimingOrigin.CHUNK_ONLY for u in projection.utterances) else None)
    timing_state = "available"
    if timing == "any":
        timing_state = "deferred"
    elif align_passes and any(p["status"]["processing"] != "succeeded" for p in align_passes):
        timing_state = "unavailable" if all(p["status"]["processing"] == "unavailable" for p in align_passes) else "failed"
    elif timing == "word" and projection and projection.utterances and not origins - {TimingOrigin.UNTIMED}:
        timing_state = "unavailable"
    language_passes = [p for p in passes if p["kind"] == "identify-language"]
    native_language = any(adapter.native_language for p in passes
        if p["kind"] == "transcribe" and p["status"]["processing"] == "succeeded"
        and (adapter := route_adapter(p["route"] or "")) is not None)
    language_state = "available" if languages or native_language or language_passes and all(
        p["status"]["processing"] == "succeeded" for p in language_passes) else (
        "unavailable" if language_passes and all(p["status"]["processing"] == "unavailable" for p in language_passes)
        else "failed" if language_passes else "not-requested")
    transcriptions = [p for p in passes if p["kind"] == "transcribe"]
    text_state = "available" if projection and (projection.utterances or any(
        p["status"]["processing"] == "succeeded" for p in transcriptions)) else (
        "unavailable" if transcriptions and all(p["status"]["processing"] == "unavailable" for p in transcriptions)
        else "deferred" if transcriptions and all(p["status"]["processing"] == "abstained" for p in transcriptions)
        else "failed")
    region_passes = [p for p in passes if p["kind"] == "classify-regions"]
    region_state = ("available" if any(p["status"]["processing"] == "succeeded" for p in region_passes) else
                    "failed" if any(p["status"]["processing"] == "failed" for p in region_passes) else
                    "unavailable" if region_passes else "available" if projection and any(u.labels for u in projection.utterances)
                    else "not-requested")
    layers = {"text": {"state": text_state, "requested": True},
              "timing": {"state": timing_state, "requested": timing, "available_detail": available_detail,
                         "reason": "finer timing deferred" if timing == "any" else None},
              "language": {"state": language_state, "requested": bool(languages or language_passes)},
              "regions": {"state": region_state, "requested": bool(region_passes),
                          "suppliers": [p["record"] for p in region_passes]},
              "speakers": speakers or {"state": "not-requested", "requested": False},
              "word_confidence": word_confidence}
    if requested_layers:
        layers.update(requested_layers)
        suppliers.extend(Reference.from_dict(ref)
                         for layer in requested_layers.values() for ref in layer.get("suppliers", ()))
    return (yield from record_to(EvidenceRecord(OpaqueId.mint(IdKind.RECORD), "evidence-layers", PRODUCER,
        {}, Status(Processing.SUCCEEDED), tuple(suppliers), {"schema": "ai-transcribe-evidence-layers/2", "layers": layers})))


def inputs(writer, references):
    from .pipeline.retention import persisted_observations
    return input_artifacts(persisted_observations(writer), references)


def pass_record(writer, *args, **options):
    from .pipeline.retention import persisted_observations, retain
    observations = persisted_observations(writer)
    return retain(writer, record_pass(observations, *args, **options), observations)


def identify_language(writer, *args, **options):
    from .pipeline.retention import persisted_observations, retain
    observations = persisted_observations(writer)
    return retain(writer, identify_language_stage(observations, *args, **options), observations)


def align(writer, *args, **options):
    from .pipeline.retention import persisted_observations, retain
    observations = persisted_observations(writer)
    return retain(writer, align_stage(observations, *args, **options), observations)


def select_layers(writer, projection, **options):
    from .attribution import _stored_catalogue
    from .pipeline.retention import retain

    if not projection.label_catalogue and any(u.label_set for u in projection.utterances):
        catalogue = _stored_catalogue(f"records/{projection.header.segmentation_id}.json",
                                       lambda path: read_bytes(writer.directory / path))
        projection = replace(projection, label_catalogue=catalogue)
    return retain(writer, select_layers_stage(projection, **options))


def layer_outcomes(writer, projection, **options):
    from .pipeline.retention import retain
    return retain(writer, layer_outcomes_stage(projection, **options))
