"""Shared, digest-bound region label sets for transcript projections."""
from __future__ import annotations

from dataclasses import replace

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
        if str(Sha256.of(json_bytes({key: shared[key] for key in binding["fields"]}))) != binding["sha256"]:
            raise ValueError("Region catalogue source digest differs")
        regions = shared["label_regions"]
    else:
        regions = options.get("label_regions") or wire["regions"]
    return tuple(dict.fromkeys(RegionLabel.from_dict(label) for region in regions for label in region["labels"]))


def label_key(labels):
    return str(Sha256.of(json_bytes(_labels_wire(labels))))


def _labels_wire(labels):
    return [{**label.to_dict(), "score": float(label.score)} for label in labels]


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


def hydrate(header, rows, read):
    if header.schema != "ai-transcribe-transcript/2":
        return rows
    reference_sets = header.options.get("reference_sets", {})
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
    catalogue = _stored_catalogue(data["source"]["path"], read) if data.get("source") else ()
    sets = {key: (tuple(catalogue[index] for index in value["indices"]) if isinstance(value, dict) else
                  tuple(RegionLabel.from_dict(label) for label in value)) for key, value in data["sets"].items()}
    if any(label_key(labels) != key for key, labels in sets.items()):
        raise ValueError("Region label set digest differs")
    return tuple(replace(row, labels=sets[row.label_set]) if isinstance(row, Utterance) and row.label_set else row
                 for row in rows)
