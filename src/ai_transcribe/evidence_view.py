"""The consumer document over a verified logical evidence closure."""
from __future__ import annotations

from dataclasses import replace

from .cloud_generation import export_request
from .domain import ChunkPlan, Coverage, Reference, ReviewFlag, SchemaError, Sha256, Utterance
from .evidence import inspect_bundle, primary_projection
from .everyday import _cost_outcome
from .project import Projection
from .segment import PlannedAudio
from .summary import coverage_summary


def _fields(data, names):
    return {key: data.get(key) for key in names.split()}


def _object(value):
    return value if isinstance(value, dict) else {}


def _ref(record):
    return {"path": f"records/{record.id}.json"} if record else None


def _lookup(records, reference, kind):
    path = _object(reference).get("path")
    record = records.get(path) if isinstance(path, str) else None
    return record if record and record.kind == kind else None


def _bound_media(data, files, summary, *, fields):
    if not isinstance(data, dict):
        return None
    result = _fields(data, fields)
    path = data.get("file")
    artifact = files.get(path) if isinstance(path, str) else None
    result["member"] = (artifact.to_dict() if artifact and Reference(path) in summary.references
                        and str(artifact.sha256) == result["sha256"]
                        and ("bytes" not in result or artifact.bytes == result["bytes"]) else None)
    return result


def _source_identity(summary, records, manifest):
    if summary is None:
        return None, None, None
    data = _object(summary.data)
    files = {a.path: a for a in manifest.files}
    source = _fields(_object(data.get("source")), "platform extractor_key video_id url title supplier_asserted")
    source["evidence"] = _ref(summary)
    acquisition = _object(data.get("acquisition"))
    acquired = _fields(acquisition, "acquired_at tool tool_version format_id")
    captures = [records[ref.path] for ref in summary.references
                if ref.path in records and records[ref.path].kind == "acquisition"]
    acquired.update(id=str(captures[0].id) if len(captures) == 1 else None,
                    evidence=_ref(summary),
                    info_json=_bound_media(acquisition.get("info_json"), files, summary, fields="sha256"),
                    media=_bound_media(acquisition.get("media"), files, summary,
                                       fields="sha256 bytes codec bitrate_kbps duration_ms"))
    retained = _bound_media(data.get("retained_audio"), files, summary,
                            fields="sha256 bytes codec bitrate_kbps derivation derived_from_sha256")
    if retained is not None:
        retained["evidence"] = _ref(summary)
    return source, acquired, retained


def _plan(header, records):
    path = f"records/{header.plan_id}.json"
    record = records.get(path)
    if not record or record.kind not in ("chunk-plan", "transport-plan"):
        return None
    try:
        plan = ChunkPlan.from_dict(_object(record.data).get("plan"))
    except SchemaError:
        return None
    if plan.id != header.plan_id or plan.segmentation_id != header.segmentation_id:
        return None
    return PlannedAudio(plan, Reference(path))


def _attempt(data, evidence):
    data = export_request(data)
    interval = _object(data.get("interval"))
    timing = _object(data.get("timing"))
    return {
        **_fields(data, "attempt_id route status requested_model reported_model reported_provider "
                        "estimated_cost_usd provider_reported_cost_usd cost_source cost_confirmation billing"),
        "window": interval.get("id"),
        "requested_provider": data.get("requested_provider") or timing.get("requested_provider"),
        "timing_basis": timing.get("basis"),
        "evidence": _ref(evidence),
    }


def _attempts(records):
    originals = {path: r for path, r in records.items() if r.kind == "cloud-request"}
    lineage = {path: path for path in originals}
    overlays = {}
    for path, r in records.items():
        if r.kind != "cloud-generation-request" or not _object(r.data).get("attempt_id"):
            continue
        for ref in r.references:
            root = lineage.get(ref.path)
            if root and _object(originals[root].data).get("attempt_id") == r.data["attempt_id"]:
                lineage[path] = root
                overlays[root] = r
                break
    attempts = {}
    for path, original in originals.items():
        selected = overlays.get(path, original)
        attempt = _attempt(_object(selected.data), selected)
        attempt["price_evidence"] = [ref.to_dict() for ref in original.references
                                     if ref.path in records and records[ref.path].kind == "price-evidence"]
        attempts[path] = attempt
    return list(attempts.values()), {path: attempts[root] for path, root in lineage.items()}


def _reported(attempts, key):
    values = {a[key] for a in attempts if isinstance(a[key], str) and a[key].strip()}
    observed = next(iter(values)) if len(values) == 1 else None
    return observed if observed and all(a[key] == observed for a in attempts) else None


def _reading(artifact, header, rows, records, attempts, pass_entry, contribution):
    options = header.options
    route = pass_entry.get("route") or options.get("route")
    inference = _lookup(records, pass_entry.get("inference"), "inference")
    reconciled = _lookup(records, pass_entry.get("inference"), "cloud-generation-inference")
    if reconciled and any(ref in header.references and ref.path in records and records[ref.path].kind == "inference"
                          for ref in reconciled.references):
        inference = reconciled
    elif inference and Reference(_ref(inference)["path"]) not in header.references:
        inference = None
    if inference is None:
        candidates = [records[ref.path] for ref in header.references
                      if ref.path in records and records[ref.path].kind == "inference"]
        inference = candidates[0] if len(candidates) == 1 else None
    data = _object(inference.data) if inference else {}
    # An auxiliary pass can reference an earlier reading's requests as context.
    # Only this inference's own attempt IDs attribute its transcript.
    requests = [r for r in (data.get("requests") or ()) if isinstance(r, dict)]
    by_id = {}
    if inference:
        for ref in inference.references:
            attempt = attempts.get(ref.path)
            if attempt and isinstance(attempt["attempt_id"], str):
                by_id[attempt["attempt_id"]] = attempt
    supplied = [by_id[r["attempt_id"]] if isinstance(r.get("attempt_id"), str) and r["attempt_id"] in by_id
                else _attempt(r, inference) for r in requests]
    successful = [a for a in supplied if a["status"] == "succeeded"]
    local = data.get("route_kind") == "local"
    model = _reported(successful, "reported_model")
    if local and _object(data.get("model_verification")).get("verified") is True:
        model = data.get("model_manifest_digest")
    producer = {**_fields(data, "engine engine_version backend model_revision model_manifest_digest"),
                "projection": header.producer.to_dict(), "inference": _ref(inference), "route": route,
                "requested_model": data.get("requested_model", data.get("model")),
                "reported_model": model, "reported_provider": _reported(successful, "reported_provider")}
    plan = _plan(header, records)
    selection = _lookup(records, options.get("layer_selection"), "layer-selection")
    layers = {unit["utterance_id"]: unit for unit in selection.data["units"]} if selection else {}
    words = _lookup(records, options.get("word_observations"), "word-observations")
    confidence = {}
    if words:
        for item in words.data["words"]:
            value = item["confidence"]
            confidence[item["utterance_id"], item["index"]] = {
                **value, "producer": words.data["producers"][value["comparable_within"]], "evidence": _ref(words)}
    utterances = []
    source_units = _object(options.get("source_units"))
    chunk_routes = _object(pass_entry.get("chunk_routes") or options.get("chunk_routes"))
    supplied_by_window = {}
    for attempt in successful:
        key = attempt["window"], attempt["route"]
        if all(isinstance(part, str) for part in key):
            supplied_by_window.setdefault(key, []).append(attempt)
    for row in rows:
        if not isinstance(row, Utterance):
            continue
        identifier = str(row.id)
        value = replace(row, label_set=None, reference_set=None).to_dict()
        unit = _object(source_units.get(identifier))
        value["source_unit"] = unit or None
        value["layers"] = layers.get(identifier)
        window = unit.get("window")
        value["route"] = chunk_routes.get(window, route)
        matching = supplied_by_window.get((window, value["route"]), ()) if isinstance(window, str) else ()
        value["reported_model"] = _reported(matching, "reported_model") if not local else model
        value["reported_provider"] = _reported(matching, "reported_provider")
        for index, word in enumerate(value["words"]):
            observed = confidence.get((identifier, index))
            if observed is not None:
                word["confidence"] = observed
        utterances.append(value)
    coverage = tuple(row for row in rows if isinstance(row, Coverage))
    flag_rows = [row.to_dict() for row in rows if isinstance(row, ReviewFlag)]
    projection = Projection(header, tuple(row for row in rows if isinstance(row, Utterance)), coverage, ())
    coverage_info = coverage_summary(projection, references=[{"path": artifact.path}], planned=plan)
    return {
        "id": str(header.id), "member": artifact.to_dict(), "projection_schema": header.schema,
        "producer": producer, "status": pass_entry.get("status") or
        (contribution.status.to_dict() if contribution else None),
        "subject": {"job_id": str(header.job_id), "plan_id": str(header.plan_id),
                    "segmentation_id": str(header.segmentation_id),
                    "reference_audio_sha256": str(plan.plan.reference_sha256) if plan else None},
        "clock": {"unit": "seconds", "domain": "source-time", "basis": options.get("timing"),
                  "reference_sample_clock": plan.plan.clock.to_dict() if plan else None,
                  "reference_sample_rate": plan.plan.sample_rate if plan else None},
        "speaker_scope": options.get("speaker_scope") or data.get("speaker_scope"),
        "chunk_routes": chunk_routes,
        "cost": {**_fields(data, "estimated_cost_usd actual_cost_usd"), "evidence": _ref(inference),
                 "attempts": [a["evidence"] for a in supplied]},
        "contribution": {"record": _ref(contribution),
                         "input_readings": [item["path"] for item in contribution.data["consumed"]
                                            if item["path"].startswith("projections/")]} if contribution else None,
        "utterances": utterances,
        "coverage": {**coverage_info, "records": [row.to_dict() for row in coverage]},
        "review_flags": flag_rows,
    }


def view(bundle, *, manifest_sha256=None):
    records, projections = [], {}
    body, manifest = inspect_bundle(bundle, records=records, projections=projections,
                                    manifest_sha256=manifest_sha256)
    by_path = {_ref(record)["path"]: record for record in records}
    attempts, attempts_by_ref = _attempts(by_path)
    passes, contributions, syntheses = {}, {}, []
    for record in records:
        if record.kind == "transcription-passes":
            for entry in _object(record.data).get("passes") or ():
                if isinstance(entry, dict) and isinstance(entry.get("projection_id"), str):
                    passes[entry["projection_id"]] = entry
        elif record.kind == "contribution":
            source_paths = {item["path"] for item in record.data["consumed"]}
            output = record.data.get("correction", record.data)["projection"]
            if output["path"] not in source_paths:
                contributions[output["path"]] = record
        elif record.kind == "transcript-synthesis":
            syntheses.append({**record.data["synthesis"], "id": str(record.id),
                              "source_bundle_id": record.data["source"]["bundle_id"],
                              "source_manifest_sha256": record.data["source"]["manifest_sha256"],
                              "record": _ref(record)})
    readings = []
    for artifact in manifest.projections:
        header, rows = projections[artifact.path]
        readings.append(_reading(artifact, header, rows, by_path, attempts_by_ref, passes.get(str(header.id), {}),
                                 contributions.get(artifact.path)))
    primary_id = primary_projection(records)
    primary = next((r for r in readings if r["id"] == primary_id), None)
    summary = next((r for r in records if r.kind == "transcription-summary"), None)
    source, acquisition, retained = _source_identity(summary, by_path, manifest)
    outcome = _cost_outcome(records)
    cost_data = _object(outcome.data) if outcome else {}
    return {
        "schema": "ai-transcribe-view/1",
        "bundle": {"bundle_id": str(manifest.id), "job_id": str(manifest.job_id),
                   "manifest_sha256": str(Sha256.of(body))},
        "status": manifest.status.to_dict(),
        "gaps": [gap.to_dict() for gap in manifest.gaps],
        "source": source, "acquisition": acquisition, "retained_audio": retained,
        "primary_reading_id": primary["id"] if primary else None,
        "producer": primary["producer"] if primary else None,
        "utterances": primary["utterances"] if primary else [],
        "coverage": primary["coverage"] if primary else None,
        "readings": readings,
        "syntheses": syntheses,
        "cost": {**_fields(cost_data, "estimated_cost_usd actual_cost_usd confirmed_cost_usd "
                           "conservative_cost_usd reserved_unconfirmed_cost_usd"),
                 "currency": "USD", "evidence": _ref(outcome), "attempts": attempts},
    }
