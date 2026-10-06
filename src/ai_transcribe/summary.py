"""Referenced consumer facts over retained transcription evidence."""
from __future__ import annotations

import json
import math

from ._archive import read_bytes
from .domain import EvidenceRecord, IdKind, OpaqueId, Producer, Reference
from .project import Projection
from .stage_tools import record

PRODUCER = Producer("ai-transcribe.provider", "1")


def _references(*items):
    return [item.to_dict() for item in dict.fromkeys(item for item in items if item is not None)]


def _artifact(writer, reference):
    if reference is None:
        return None
    return next(item for item in (*writer.manifest.files, *writer.manifest.records,
                                  *writer.manifest.projections) if item.path == reference.path)


def _file(writer, reference):
    artifact = _artifact(writer, reference)
    return {"file": artifact.path, "sha256": str(artifact.sha256)} if artifact else None


def _record(writer, reference):
    return EvidenceRecord.from_bytes(read_bytes(writer.directory / reference.path))


def _union(intervals):
    merged = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(end, merged[-1][1])
        elif end > start:
            merged.append([start, end])
    return merged


def coverage_summary(projection: Projection | None, *, references, planned=None):
    if projection is None:
        return {"counts": {}, "covered": [], "missing": [], "references": references}
    from .domain import CoverageState

    counts = {state.value: sum(row.state is state for row in projection.coverage) for state in CoverageState}
    selected = []
    if planned:
        plan = planned.plan
        selected = _union((plan.clock.offset + chunk.core_start * plan.sample_rate * plan.clock.rate,
                           plan.clock.offset + chunk.core_end * plan.sample_rate * plan.clock.rate)
                          for chunk in plan.chunks)
    missing_rows = [row for row in projection.coverage if row.state in (CoverageState.FAILED, CoverageState.NOT_ATTEMPTED)
                    or row.state is CoverageState.CLASSIFICATION_UNKNOWN
                    and not any(start <= row.start and end >= row.end for start, end in selected)]
    missing = _union((row.start, row.end) for row in missing_rows)
    intervals = [(u.start, u.end) for u in projection.utterances if u.start is not None]
    intervals += [(c.start, c.end) for c in projection.coverage
                  if c not in missing_rows]
    covered = []
    for start, end in _union(intervals):
        cursor = start
        for left, right in missing:
            if right <= cursor or left >= end:
                continue
            if left > cursor:
                covered.append([cursor, left])
            cursor = max(cursor, right)
        if end > cursor:
            covered.append([cursor, end])
    return {"counts": counts, "covered": covered, "missing": missing, "references": references}


def write_summary(writer, *, acquired, acquisition_ref, prepared, segmentation, planned,
                  projection, projection_ref, inference_ref, outcome_ref):
    acquisition = _record(writer, acquisition_ref) if acquisition_ref else None
    info = json.loads(read_bytes(writer.directory / acquired.info_json.path)) if acquired and acquired.info_json else {}
    extractor_key = info.get("extractor_key")
    extractor = extractor_key or info.get("extractor")
    source = {"platform": extractor.lower() if isinstance(extractor, str) else None,
              "extractor_key": extractor_key,
              "video_id": info.get("id"), "url": info.get("webpage_url") or info.get("original_url")
              or (acquisition.data.get("url") if acquisition else None),
              "title": info.get("title"),
              "supplier_asserted": bool(acquisition and acquisition.data["supplier_asserted"]),
              "references": _references(acquisition_ref, acquired.record if acquired else None,
                                        acquired.info_json if acquired else None)}
    if not source["references"]:
        source["references"] = _references(outcome_ref)
    media = None
    media_ref = acquired.source if acquired else None
    if acquired and media_ref is None:
        artifact = next((item for item in writer.manifest.files if item.sha256 == acquired.facts.content.sha256
                         and item.bytes == acquired.facts.content.bytes), None)
        media_ref = Reference(artifact.path) if artifact else None
    bitrate = _observed_bitrate(writer, acquired.facts.probe_output) if acquired else None
    if acquired:
        media = {**(_file(writer, media_ref) or {"file": None, "sha256": str(acquired.facts.content.sha256)}),
                 "bytes": acquired.facts.content.bytes, "codec": acquired.facts.codec,
                 "bitrate_kbps": bitrate,
                 "duration_ms": round(acquired.facts.duration * 1000)}
    acquisition_data = acquisition.data if acquisition else {}
    acquisition_group = {key: acquisition_data.get(key) for key in
                         ("acquired_at", "tool", "tool_version", "format_id")}
    acquisition_group.update(info_json=_file(writer, acquired.info_json) if acquired else None,
                             media=media, references=_references(
                                 *(Reference(item["path"]) for item in source["references"]),
                                 media_ref,
                                 acquired.facts.probe_output if acquired else None))
    retained = {"file": None, "sha256": None, "bytes": None, "codec": None, "bitrate_kbps": None,
                "derivation": None, "derived_from_sha256": None, "references": _references(outcome_ref)}
    if prepared:
        observation = _record(writer, prepared.retained_record)
        derived = observation.data["derived"]
        remuxed = observation.options["policy"] == "opus-remux"
        retained_probe = (next(ref for ref in observation.references
                               if _artifact(writer, ref).role == "ffprobe-observation")
                          if remuxed else acquired.facts.probe_output)
        retained_bitrate = _observed_bitrate(writer, retained_probe) if remuxed else bitrate
        retained.update(**(_file(writer, prepared.retained_audio) or {"file": None, "sha256": str(prepared.retained_content.sha256)}), bytes=prepared.retained_content.bytes,
                        codec="opus", bitrate_kbps=observation.options.get("opus_kbps") if derived and not remuxed
                        else retained_bitrate, derivation="remux" if remuxed else "transcode" if derived else "native",
                        derived_from_sha256=str(acquired.facts.content.sha256) if derived else None,
                        references=_references(prepared.retained_record, prepared.retained_audio,
                                               acquired.record, media_ref, acquired.facts.probe_output, retained_probe))
    inference = {key: None for key in ("engine", "engine_version", "backend", "model", "route_suppliers", "model_repo", "model_revision",
                 "model_manifest_digest", "model_acquisition", "device", "compute_type", "decoding", "language", "route_kind",
                 "fallback_reason", "estimated_cost_usd", "actual_cost_usd", "started_at", "finished_at")}
    if inference_ref:
        inference_record = _record(writer, inference_ref)
        inference.update({key: inference_record.data.get(key) for key in inference})
        inference["references"] = _references(inference_ref, *inference_record.references)
    else:
        inference["references"] = _references(outcome_ref)
    projection_group = {"id": str(projection.header.id) if projection else None,
                        **(_file(writer, projection_ref) or {"file": None, "sha256": None}),
                        "segmentation_id": str(segmentation.speech_map.id) if segmentation else None,
                        "plan_id": str(planned.plan.id) if planned else None,
                        "timing_origins": sorted({u.timing_origin.value for u in projection.utterances}
                                                 | {w.timing_origin.value for u in projection.utterances for w in u.words})
                        if projection else [],
                        "references": _references(projection_ref, segmentation.record if segmentation else None,
                                                  planned.record if planned else None, outcome_ref)}
    status = {**writer.manifest.status.to_dict(), "references": _references(outcome_ref)}
    coverage = coverage_summary(projection, references=_references(projection_ref, outcome_ref), planned=planned)
    region_passes = [_record(writer, Reference(a.path)) for a in writer.manifest.records if a.role == "evidence-pass"]
    region_passes = [p for p in region_passes if p.data["kind"] == "classify-regions"]
    regions = {"passes": [{"kind": p.data["kind"], "provider": p.data["route"], "status": p.data["status"],
                          "record": {"path": f"records/{p.id}.json"}} for p in region_passes],
               "references": _references(*(Reference(f"records/{p.id}.json") for p in region_passes))}
    groups = (source, acquisition_group, retained, inference, projection_group, status, coverage, regions)
    if projection:
        projection_group["references"] = _references(
            *(Reference.from_dict(r) for r in projection_group["references"]), *projection.header.references)
    refs = tuple(dict.fromkeys(Reference(r["path"]) for group in groups for r in group["references"]))
    suppliers = {}
    selection_ref = projection.header.options.get("layer_selection") if projection else None
    if selection_ref:
        selection = _record(writer, Reference.from_dict(selection_ref))
        suppliers = {layer: list({item[layer]["path"]: item[layer] for item in selection.data["units"]
                                 if item.get(layer)}.values()) for layer in ("text", "timing", "language")}
    return record(writer, EvidenceRecord(OpaqueId.mint(IdKind.RECORD), "transcription-summary", PRODUCER,
        {"layer_suppliers": suppliers}, writer.manifest.status, refs,
        {"schema": "ai-transcribe-transcription-summary/1", "source": source, "acquisition": acquisition_group,
         "retained_audio": retained, "inference": inference, "projection": projection_group,
         "status": status, "coverage": coverage, "regions": regions}))


def _observed_bitrate(writer, reference):
    probe = json.loads(read_bytes(writer.directory / reference.path))
    bitrate = _bitrate(next(stream for stream in probe["streams"] if stream["codec_type"] == "audio"))
    if bitrate is not None:
        return bitrate
    return _bitrate(probe.get("format", {}))


def _bitrate(observation):
    try:
        value = float(observation["bit_rate"]) / 1000
        return value if math.isfinite(value) and value >= 0 else None
    except (KeyError, TypeError, ValueError):
        return None
