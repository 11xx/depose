"""The consumer document over a verified logical evidence closure."""
from __future__ import annotations

import math
from dataclasses import replace
from decimal import Decimal

from .adapters import fixture
from .adapters.local import observed_local_model
from .cloud_generation import _cost, export_request
from .domain import ChunkPlan, Coverage, Reference, ReviewFlag, SchemaError, Sha256, Utterance
from .evidence import inspect_bundle, primary_projection
from .everyday import _cost_outcome
from .project import Projection
from .result import projection_text
from .segment import PlannedAudio
from .summary import coverage_summary


_INFERENCE_KINDS = ("inference", "cloud-continuation", "cloud-generation-inference")
_PRODUCER_FIELDS = "engine engine_version backend model_revision model_manifest_digest"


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


def _group_paths(group, summary):
    if "references" not in group:
        return [ref.path for ref in summary.references]
    references = group["references"]
    return [_object(ref).get("path") for ref in references] if isinstance(references, list) else []


def _bound_media(data, files, paths, *, fields):
    if not isinstance(data, dict):
        return None
    result = _fields(data, fields)
    path = data.get("file")
    artifact = files.get(path) if isinstance(path, str) else None
    result["member"] = None
    if artifact and path in paths and str(artifact.sha256) == result["sha256"]:
        length = data.get("bytes", artifact.bytes if "bytes" not in result else None)
        if type(length) is int and length == artifact.bytes:
            result["member"] = artifact.to_dict()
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
    paths = _group_paths(acquisition, summary)
    captures = {str(records[path].id) for path in paths if isinstance(path, str) and path in records
                and records[path].kind == "acquisition"}
    capture_id = next(iter(captures)) if len(captures) == 1 else None
    acquired.update(id=capture_id,
                    evidence=_ref(summary),
                    info_json=_bound_media(acquisition.get("info_json"), files, paths, fields="sha256"),
                    media=_bound_media(acquisition.get("media"), files, paths,
                                       fields="sha256 bytes codec bitrate_kbps duration_ms"))
    if capture_id is not None:
        acq_path = f"records/{capture_id}.json"
        acq_record = records.get(acq_path)
        hold_source = _object(acq_record.data).get("hold_source") if acq_record else None
        media = acquired["media"]
        if (isinstance(hold_source, dict) and isinstance(hold_source.get("archive_id"), str)
                and isinstance(hold_source.get("subject"), dict)
                and isinstance(media, dict)
                and hold_source.get("sha256") == media.get("sha256")
                and hold_source.get("size") == media.get("bytes")):
            custody_record = next(
                (record for record in reversed(tuple(records.values()))
                 if record.kind == "source-custody"
                 and (Reference(acq_path) in record.references
                      or _object(record.data).get("acquisition_id") == capture_id)),
                None,
            )
            acquired["hold"] = {
                "custodian": hold_source.get("custodian"),
                "archive_id": hold_source.get("archive_id"),
                "subject": hold_source.get("subject"),
                "acquisition_id": hold_source.get("acquisition_id"),
                "artifact_id": hold_source.get("artifact_id"),
                "disposition": _object(custody_record.data).get("disposition") if custody_record else None,
                "evidence": _ref(acq_record),
                **({"custody_evidence": _ref(custody_record)} if custody_record else {}),
            }
    audio = _object(data.get("retained_audio"))
    retained = _bound_media(data.get("retained_audio"), files, _group_paths(audio, summary),
                            fields="sha256 bytes codec bitrate_kbps derivation derived_from_sha256")
    if retained is not None:
        retained["evidence"] = _ref(summary)
    return source, acquired, retained


def _recorded_inference(summary, artifact, header):
    data = _object(summary.data) if summary else {}
    selected = _object(data.get("projection"))
    if (data.get("schema") != "ai-transcribe-transcription-summary/1"
            or selected.get("id") != str(header.id) or selected.get("file") != artifact.path
            or selected.get("sha256") != str(artifact.sha256)
            or selected.get("plan_id", str(header.plan_id)) != str(header.plan_id)
            or selected.get("segmentation_id", str(header.segmentation_id)) != str(header.segmentation_id)
            or artifact.path not in _group_paths(selected, summary)):
        return None
    identity = _fields(_object(data.get("inference")), _PRODUCER_FIELDS + " model")
    if any(isinstance(value, str) and value.strip() for value in identity.values()):
        return {key: value if isinstance(value, str) and value.strip() else None
                for key, value in identity.items()} | {"evidence": _ref(summary), "producer": summary.producer.to_dict()}
    return None


def _plan(header, records):
    path = f"records/{header.plan_id}.json"
    record = records.get(path)
    if not record or record.kind not in ("chunk-plan", "transport-plan", "cloud-continuation-plan"):
        return None
    try:
        plan = ChunkPlan.from_dict(_object(record.data).get("plan"))
    except SchemaError:
        return None
    if plan.id != header.plan_id or plan.segmentation_id != header.segmentation_id:
        return None
    return PlannedAudio(plan, Reference(path))


def _attempt(data, evidence):
    route = data.get("route")
    if not isinstance(route, str):
        data = {**data, "route": ""}
    data = export_request(data)
    interval = _object(data.get("interval"))
    timing = _object(data.get("timing"))
    return {
        **_fields(data, "attempt_id status requested_model reported_model reported_provider "
                        "estimated_cost_usd provider_reported_cost_usd cost_source cost_confirmation billing"),
        "route": route if isinstance(route, str) else None,
        "window": interval.get("id"),
        "requested_provider": data.get("requested_provider") or timing.get("requested_provider"),
        "timing_basis": timing.get("basis"),
        **({"language": data.get("language"), "language_probability": data.get("language_probability")}
           if "native_word_confidence" in data else {}),
        "evidence": _ref(evidence),
    }


def _attempt_key(data):
    key = data.get("attempt_id"), data.get("route"), _object(data.get("interval")).get("id")
    return key if all(isinstance(part, str) and part for part in key) else None


def _attempts(records):
    originals = {path: r for path, r in records.items() if r.kind == "cloud-request"}
    lineage = {path: path for path in originals}
    overlays = {}
    for path, r in records.items():
        if r.kind != "cloud-generation-request":
            continue
        key = _attempt_key(_object(r.data))
        if key is None:
            continue
        for ref in r.references:
            root = lineage.get(ref.path)
            if root and _attempt_key(_object(originals[root].data)) == key:
                lineage[path] = root
                overlays[root] = r
                break
    attempts = {}
    for path, original in originals.items():
        selected = overlays.get(path, original)
        attempt = _attempt(_object(selected.data), selected)
        attempt["dispatch_evidence"] = _ref(original)
        attempt["price_evidence"] = [ref.to_dict() for ref in original.references
                                     if ref.path in records and records[ref.path].kind == "price-evidence"]
        attempts[path] = attempt
    return list(attempts.values()), {path: attempts[root] for path, root in lineage.items()}


def _inference(header, records, pass_entry):
    candidates = [records[ref.path] for ref in header.references
                  if ref.path in records and records[ref.path].kind in _INFERENCE_KINDS]
    cited = pass_entry.get("inference")
    for candidate in candidates:
        if _ref(candidate) == cited:
            return candidate
    reconciled = _lookup(records, cited, "cloud-generation-inference")
    if reconciled and any(Reference(_ref(candidate)["path"]) in reconciled.references for candidate in candidates
                          if candidate.kind in ("inference", "cloud-continuation")):
        return reconciled
    return candidates[0] if len(candidates) == 1 else None


def _reading_attempts(inference, records, attempts):
    if inference is None:
        return []
    origins = [inference]
    if inference.kind == "cloud-generation-inference":
        origins.extend(records[ref.path] for ref in inference.references
                       if ref.path in records and records[ref.path].kind in ("inference", "cloud-continuation"))
    for origin in tuple(origins):
        if origin.kind == "cloud-continuation":
            origins.extend(records[ref.path] for ref in origin.references
                           if ref.path in records and records[ref.path].kind == "inference")
    # An inference can reference the job's earlier dispatches as budget context.
    # Its request list selects which dispatches belong to this reading.
    bound = {}
    for origin in origins:
        for ref in origin.references:
            if ref.path in attempts:
                attempt = attempts[ref.path]
                path = attempt["dispatch_evidence"]["path"]
                original = _object(records[path].data)
                bound.setdefault(_attempt_key(original), {})[path] = (attempt, original)
    supplied = {}
    requests = _object(inference.data).get("requests")
    for index, request in enumerate(requests if isinstance(requests, list) else ()):
        if not isinstance(request, dict):
            continue
        key = _attempt_key(request)
        matches = bound.get(key, {})
        if key is None:
            matches = {path: pair for path, pair in matches.items() if pair[1] == request}
        pair = next(iter(matches.values())) if len(matches) == 1 else (_attempt(request, inference), None)
        identity = pair[0]["dispatch_evidence"]["path"] if pair[1] is not None else key
        supplied.setdefault(identity if identity is not None else index, pair)
    return list(supplied.values())


def _total(amounts):
    if amounts and all(value is not None for value in amounts):
        return float(sum(Decimal(str(value)) for value in amounts))
    return None


def _reading_cost(data, inference, supplied):
    if data.get("route_kind") in ("local", fixture.BACKEND):
        estimated = _cost(data.get("estimated_cost_usd"))
        actual = _cost(data.get("actual_cost_usd"))
    else:
        dispatched = [(attempt, original) for attempt, original in supplied if original is None or (
            original.get("billing") != "not-dispatched" and
            ("dispatched_at_utc" not in original or original["dispatched_at_utc"] is not None))]
        estimated = _total([_cost(original.get("estimated_cost_usd")) if original is not None else None
                            for _, original in dispatched])
        actual = _total([_cost(attempt.get("provider_reported_cost_usd")) if original is not None else None
                         for attempt, original in dispatched])
    return {"estimated_cost_usd": estimated, "actual_cost_usd": actual, "evidence": _ref(inference),
            "attempts": list({a["evidence"]["path"]: a["evidence"] for a, _ in supplied}.values())}


def _audio_events(plan, supplied):
    if plan is None:
        return []
    chunks = {chunk.id: chunk for chunk in plan.plan.chunks}
    clock, sample_rate = plan.plan.clock, plan.plan.sample_rate
    events = []
    for attempt, native in supplied:
        if native is None or attempt["status"] != "succeeded" or attempt["window"] not in chunks:
            continue
        chunk = chunks[attempt["window"]]
        for event in native.get("audio_events", ()):
            start, end = event.get("start"), event.get("end")
            if (type(start) in (int, float) and type(end) in (int, float)
                    and math.isfinite(start) and math.isfinite(end)
                    and not chunk.owns_word(chunk.input_start + start, chunk.input_start + end)):
                continue
            timing = {key: clock.offset + (chunk.input_start + event[key]) * sample_rate * clock.rate
                      for key in ("start", "end") if key in event}
            events.append({"text": event["text"], "speaker_id": event.get("speaker_id"),
                           "native": event, **timing, "route": attempt["route"],
                           "window": chunk.id, "evidence": attempt["evidence"]})
    return events


def _reported(attempts, key):
    values = {a[key] for a in attempts if isinstance(a[key], str) and a[key].strip()}
    observed = next(iter(values)) if len(values) == 1 else None
    return observed if observed and all(a[key] == observed for a in attempts) else None


def _reading(artifact, header, rows, records, attempts, pass_entry, contribution, summary):
    options = header.options
    route = pass_entry.get("route") or options.get("route")
    inference = _inference(header, records, pass_entry)
    data = _object(inference.data) if inference else {}
    supplied = _reading_attempts(inference, records, attempts)
    successful = [a for a, _ in supplied if a["status"] == "succeeded"]
    local = data.get("route_kind") == "local"
    model = observed_local_model(data) if local else _reported(successful, "reported_model")
    recorded = _recorded_inference(summary, artifact, header)
    identity = {key: data.get(key) or (recorded or {}).get(key) for key in _PRODUCER_FIELDS.split()}
    if data.get("route_kind") == fixture.BACKEND:
        identity.update(fixture_sha256=data.get("fixture_sha256"), fixture_script=data.get("fixture_script"))
    producer = {**identity, "recorded_inference": recorded,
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
    chunk_routes = _object(options.get("chunk_routes") or data.get("chunk_routes") or pass_entry.get("chunk_routes"))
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
    audio_events = _audio_events(plan, supplied)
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
        "cost": _reading_cost(data, inference, supplied),
        "contribution": {"record": _ref(contribution),
                         "input_readings": [item["path"] for item in contribution.data["consumed"]
                                            if item["path"].startswith("projections/")],
                         **({"correction": contribution.data["correction"], "source": contribution.data["source"]}
                            if "correction" in contribution.data else {})} if contribution else None,
        "utterances": utterances,
        **({"text": projection_text(header, projection.utterances)} if options.get("verbatim_fragments") else {}),
        **({"audio_events": audio_events} if audio_events else {}),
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
            entry = {**record.data["synthesis"], "id": str(record.id),
                     "source_bundle_id": record.data["source"]["bundle_id"],
                     "source_manifest_sha256": record.data["source"]["manifest_sha256"],
                     "record": _ref(record)}
            if record.data.get("extra_sources"):
                entry["extra_sources"] = [
                    {
                        "bundle_id": item["bundle_id"],
                        "job_id": item["job_id"],
                        "manifest_sha256": item["manifest_sha256"],
                        "readings": item["readings"],
                    }
                    for item in record.data["extra_sources"]
                ]
            syntheses.append(entry)
    readings = []
    summary = next((r for r in records if r.kind == "transcription-summary"), None)
    for artifact in manifest.projections:
        header, rows = projections[artifact.path]
        readings.append(_reading(artifact, header, rows, by_path, attempts_by_ref, passes.get(str(header.id), {}),
                                 contributions.get(artifact.path), summary))
    primary_id = primary_projection(records)
    primary = next((r for r in readings if r["id"] == primary_id), None)
    source, acquisition, retained = _source_identity(summary, by_path, manifest)
    outcome = _cost_outcome(records)
    cost_data = _object(outcome.data) if outcome else {}
    layer_members = {}
    for member in manifest.records:
        kind = by_path[member.path].kind
        if kind in ("layer-plan", "layer-observations"):
            layer_members.setdefault(kind.replace("-", "_"), []).append(member.to_dict())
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
        **layer_members,
        "syntheses": syntheses,
        "authoritative_synthesis": next((item for item in reversed(syntheses) if item.get("authoritative") is True), None),
        "cost": {**_fields(cost_data, "estimated_cost_usd actual_cost_usd confirmed_cost_usd "
                           "conservative_cost_usd reserved_unconfirmed_cost_usd"),
                 "currency": "USD", "evidence": _ref(outcome), "attempts": attempts},
    }
