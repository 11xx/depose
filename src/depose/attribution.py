"""Shared, digest-bound region label sets for transcript projections."""
from __future__ import annotations

from dataclasses import replace
import json
import math

from .pipeline.effects import Record
from ._archive import read_bytes
from .compact import unpack
from .domain import EvidenceRecord, IdKind, OpaqueId, Producer, Reference, RegionLabel, Sha256, SpeechMap, Status, Utterance, json_bytes

SCHEMA = "ai-transcribe-region-attribution/1"


def share_references(header, rows):
    if header.schema != "ai-transcribe-transcript/2":
        return header, rows
    identifiers, sets, shared = {}, {}, []
    for row in rows:
        if isinstance(row, Utterance):
            if row.references not in identifiers:
                key = f"refs-{len(identifiers)}"
                identifiers[row.references] = key
                sets[key] = [ref.to_dict() for ref in row.references]
            row = replace(row, reference_set=identifiers[row.references])
        shared.append(row)
    return replace(header, options={**header.options, "reference_sets": sets}), tuple(shared)


def read_map(path, read, cache=None):
    cache = {} if cache is None else cache
    if path in cache:
        if cache[path] is None:
            raise ValueError("Cyclic region map reference")
        return cache[path]
    cache[path] = None
    record = EvidenceRecord.from_bytes(read(path))
    result = SpeechMap.from_dict(record.data["speech_map"])
    if record.kind != "segmentation" or path != f"records/{result.id}.json":
        raise ValueError("Region map identity differs")
    binding = result.options.get("label_regions_reference")
    if binding:
        if Reference(binding["path"]) not in record.references:
            raise ValueError("Shared label regions require a closure reference")
        source = read_map(binding["path"], read, cache)
        if source.duration != result.duration:
            raise ValueError("Shared region map duration differs")
        source_record = EvidenceRecord.from_bytes(read(binding["path"]))
        source_wire = unpack(source_record.data["speech_map"])
        fields = {"label_regions": source_wire["regions"],
                  "active_labels": source.options.get("active_labels", {}),
                  "disagreements": source.options.get("disagreements", [])}
        shared = {key: fields[key] for key in binding["fields"]}
        if str(Sha256.of(json_bytes(shared))) != binding["sha256"]:
            raise ValueError("Shared label regions differ from their digest")
        result = replace(result, options={**{key: value for key, value in result.options.items()
                                            if key != "label_regions_reference"}, **shared})
    cache[path] = result
    return result


_REGION_LABEL_KEYS = frozenset(("label", "detector", "score"))


def _decode_region_catalogue(regions):
    seen: dict[RegionLabel, None] = {}
    last_det_dict = None
    last_det_obj = None
    for region in regions:
        for raw in region["labels"]:
            if type(raw) is dict and len(raw) == 3 and _REGION_LABEL_KEYS.issuperset(raw):
                lbl = raw["label"]
                score = raw["score"]
                det = raw["detector"]
                st = type(score)
                if type(lbl) is str and lbl and (st is float or st is int) and math.isfinite(score) and 0 <= score <= 1:
                    if det == last_det_dict and last_det_obj is not None:
                        det_obj = last_det_obj
                    else:
                        det_obj = Producer.from_dict(det)
                        last_det_dict = det
                        last_det_obj = det_obj
                    seen[RegionLabel(lbl, det_obj, float(score))] = None
                    continue
            seen[RegionLabel.from_dict(raw)] = None
    return tuple(seen)


def _canonical_json_bytes(value) -> bytes:
    """Canonical wire JSON bytes for values already verified as plain JSON objects."""
    return (json.dumps(value, sort_keys=True, ensure_ascii=False,
                       separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8")


def _stored_catalogue(path, read):
    record = EvidenceRecord.from_bytes(read(path))
    wire = unpack(record.data["speech_map"])
    if record.kind != "segmentation" or path != f"records/{wire['id']}.json":
        raise ValueError("Region catalogue identity differs")
    options = wire.get("options", {})
    binding = options.get("label_regions_reference")
    if binding:
        if Reference(binding["path"]) not in record.references or binding["path"] == path:
            raise ValueError("Region catalogue requires a distinct closure reference")
        parent = EvidenceRecord.from_bytes(read(binding["path"]))
        source = unpack(parent.data["speech_map"])
        if source["duration"] != wire["duration"] or binding["path"] != f"records/{source['id']}.json":
            raise ValueError("Region catalogue source differs")
        shared = {"label_regions": source["regions"], "active_labels": source.get("options", {}).get("active_labels", {}),
                  "disagreements": source.get("options", {}).get("disagreements", [])}
        if str(Sha256.of(_canonical_json_bytes({key: shared[key] for key in binding["fields"]}))) != binding["sha256"]:
            raise ValueError("Region catalogue source digest differs")
        regions = shared["label_regions"]
    else:
        regions = options.get("label_regions") or wire["regions"]
    return _decode_region_catalogue(regions)


def _label_json(label: RegionLabel, det_cache: dict[Producer, str], lbl_cache: dict[str, str]) -> str:
    det_json = det_cache.get(label.detector)
    if det_json is None:
        det_json = json.dumps(label.detector.to_dict(), sort_keys=True, ensure_ascii=False,
                              separators=(",", ":"), allow_nan=False)
        det_cache[label.detector] = det_json
    lbl_json = lbl_cache.get(label.label)
    if lbl_json is None:
        lbl_json = json.dumps(label.label, ensure_ascii=False)
        lbl_cache[label.label] = lbl_json
    return f'{{"detector":{det_json},"label":{lbl_json},"score":{repr(float(label.score))}}}'


def label_key(labels, *, _item_cache: dict[RegionLabel, str] | None = None,
              _det_cache: dict[Producer, str] | None = None,
              _lbl_cache: dict[str, str] | None = None):
    if _item_cache is None:
        return str(Sha256.of(json_bytes(_labels_wire(labels))))
    det_cache = {} if _det_cache is None else _det_cache
    lbl_cache = {} if _lbl_cache is None else _lbl_cache
    parts = []
    for label in labels:
        encoded = _item_cache.get(label)
        if encoded is None:
            encoded = _label_json(label, det_cache, lbl_cache)
            _item_cache[label] = encoded
        parts.append(encoded)
    return str(Sha256.of(("[" + ",".join(parts) + "]\n").encode("utf-8")))


def _labels_wire(labels):
    det_cache: dict[Producer, dict] = {}
    out = []
    for label in labels:
        det = det_cache.get(label.detector)
        if det is None:
            det = label.detector.to_dict()
            det_cache[label.detector] = det
        out.append({"detector": det, "label": label.label, "score": float(label.score)})
    return out


def publish_attribution(header, rows, *, catalogue):
    if header.schema != "ai-transcribe-transcript/2":
        return header, rows
    sets = {}
    for row in rows:
        if isinstance(row, Utterance) and row.label_set is not None:
            sets.setdefault(row.label_set, row.labels)
    prior = header.options.get("region_attribution")
    if (prior and prior.get("label_set_ids") == sorted(sets)
            and prior.get("segmentation_id") == str(header.segmentation_id)):
        return header, rows
    source = f"records/{header.segmentation_id}.json"
    indices = {label: index for index, label in enumerate(catalogue)}
    data = {"schema": SCHEMA, "segmentation_id": str(header.segmentation_id), "source": {"path": source},
            "sets": {key: {"indices": [indices[label] for label in labels]} for key, labels in sets.items()}}
    digest = str(Sha256.of(json_bytes(data)))
    record = EvidenceRecord(OpaqueId.mint(IdKind.RECORD), "region-attribution", Producer("ai-transcribe.attribution", "1"),
                            {}, Status(), (Reference(source),), data)
    publication = Record(record, failure="Region attribution could not be published")
    artifact = yield publication
    ref = publication.reference
    binding = {**artifact.to_dict(), "data_sha256": digest, "label_set_ids": sorted(sets),
               "segmentation_id": str(header.segmentation_id)}
    return replace(header, references=tuple(dict.fromkeys((*header.references, ref))),
                   options={**header.options, "region_attribution": binding}), rows



def publish(writer, header, rows, *, catalogue=None):
    from .pipeline.retention import retain

    if catalogue is None:
        source = f"records/{header.segmentation_id}.json"
        prior = header.options.get("region_attribution")
        sets = {row.label_set for row in rows if isinstance(row, Utterance) and row.label_set is not None}
        needs_catalogue = header.schema == "ai-transcribe-transcript/2" and sets and not (
            prior and prior.get("label_set_ids") == sorted(sets)
            and prior.get("segmentation_id") == str(header.segmentation_id))
        catalogue = _stored_catalogue(source, lambda path: read_bytes(writer.directory / path)) if needs_catalogue else ()
    return retain(writer, publish_attribution(header, rows, catalogue=catalogue))


def hydrate(header, rows, read, *, catalogue_cache=None):
    if header.schema != "ai-transcribe-transcript/2":
        return rows
    reference_sets = header.options.get("reference_sets", {})
    decoded_refs: dict[str, tuple[Reference, ...]] = {}
    if reference_sets:
        hydrated_refs = []
        for row in rows:
            if isinstance(row, Utterance) and row.reference_set:
                refs = decoded_refs.get(row.reference_set)
                if refs is None:
                    refs = tuple(Reference.from_dict(ref) for ref in reference_sets[row.reference_set])
                    decoded_refs[row.reference_set] = refs
                row = replace(row, references=refs)
            hydrated_refs.append(row)
        rows = tuple(hydrated_refs)
    else:
        rows = tuple(replace(row, references=tuple(Reference.from_dict(ref) for ref in reference_sets[row.reference_set]))
                     if isinstance(row, Utterance) and row.reference_set else row for row in rows)
    binding = header.options.get("region_attribution")
    if not binding:
        if any(isinstance(row, Utterance) and row.label_set for row in rows):
            raise ValueError("Referenced region labels require an attribution inventory")
        return rows
    body = read(binding["path"])
    if len(body) != binding["bytes"] or str(Sha256.of(body)) != binding["sha256"]:
        raise ValueError("Region attribution artifact differs from its binding")
    record = EvidenceRecord.from_bytes(body)
    data = unpack(record.data)
    if (record.kind != "region-attribution" or data["schema"] != SCHEMA
            or data["segmentation_id"] != str(header.segmentation_id)
            or str(Sha256.of(json_bytes(data))) != binding["data_sha256"]):
        raise ValueError("Region attribution identity or digest differs")
    if data.get("source"):
        source_path = data["source"]["path"]
        if catalogue_cache is not None and source_path in catalogue_cache:
            catalogue = catalogue_cache[source_path]
        else:
            catalogue = _stored_catalogue(source_path, read)
            if catalogue_cache is not None:
                catalogue_cache[source_path] = catalogue
    else:
        catalogue = ()
    sets = {key: (tuple(catalogue[index] for index in value["indices"]) if isinstance(value, dict) else
                  tuple(RegionLabel.from_dict(label) for label in value)) for key, value in data["sets"].items()}
    item_cache = catalogue_cache.setdefault("_label_json", {}) if catalogue_cache is not None else {}
    det_cache = catalogue_cache.setdefault("_det_json", {}) if catalogue_cache is not None else {}
    lbl_cache = catalogue_cache.setdefault("_lbl_json", {}) if catalogue_cache is not None else {}
    if any(label_key(labels, _item_cache=item_cache, _det_cache=det_cache, _lbl_cache=lbl_cache) != key
           for key, labels in sets.items()):
        raise ValueError("Region label set digest differs")
    return tuple(replace(row, labels=sets[row.label_set]) if isinstance(row, Utterance) and row.label_set else row
                 for row in rows)
