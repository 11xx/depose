from ai_transcribe.evidence import read_bytes
import json
from dataclasses import replace

import pytest

from ai_transcribe.compact import pack, unpack
from ai_transcribe.convert import convert, read_projection, unit_provenance, verify_conversion
from ai_transcribe.domain import (Classification, EvidenceRecord, IdKind, OpaqueId, Producer,
                                 RegionLabel, SpeechMap, Status)
from ai_transcribe.evidence import EvidenceWriter, verify_bundle
from ai_transcribe.passes import select_layers
from test_project import end, fixture, projection, segment, start


def attributed_bundle(tmp_path):
    plan, speech_map = fixture([Classification.SPEECH])
    interval = plan.chunks[0]
    labels = (RegionLabel("speech", Producer("example", "1"), .125),
              RegionLabel("singing", Producer("example", "1"), .375))
    speech_map = replace(speech_map, regions=(replace(speech_map.regions[0], labels=labels),))
    result = projection(plan, speech_map, [start(interval), segment(interval, "First", start=None, end=None),
                                         segment(interval, "Second", start=None, end=None), end(interval)])
    directory = tmp_path / "bundle"
    with EvidenceWriter(directory, job_id=result.header.job_id, producer=Producer("example", "1")) as writer:
        writer.add_record(EvidenceRecord(plan.id, "chunk-plan", plan.producer, {}, Status(), (), {"plan": plan.to_dict()}))
        writer.add_record(EvidenceRecord(speech_map.id, "segmentation", speech_map.producer, {}, Status(), (),
                                        {"speech_map": speech_map.to_dict()}))
        ref = writer.add_record(EvidenceRecord(OpaqueId.mint(IdKind.RECORD), "inference", plan.producer, {}, Status()))
        result = select_layers(writer, result, text_ref=ref)
        writer.add_projection(result.header, result.records)
        manifest = writer.finish()
    return directory, result, manifest


def test_shared_label_sets_round_trip_and_export_without_utterance_copies(tmp_path):
    directory, original, manifest = attributed_bundle(tmp_path)
    body = read_bytes(directory / manifest.projections[0].path)
    header, *rows = map(json.loads, body.splitlines())
    utterances = [row for row in rows if row["kind"] == "utterance"]
    assert header["schema"] == "ai-transcribe-transcript/2"
    assert len({u["label_set"] for u in utterances}) == 1
    assert all(u["labels"] == [] and u["references"] == [] and u["reference_set"] for u in utterances)
    shared = EvidenceRecord.from_bytes(read_bytes(directory / header["options"]["region_attribution"]["path"]))
    assert len(shared.data["sets"]) == 1
    _, recovered = read_projection(directory, original.header.id)
    assert [u.labels for u in recovered if u.kind == "utterance"] == [u.labels for u in original.utterances]
    assert [u.references for u in recovered if u.kind == "utterance"] == [u.references for u in original.utterances]
    for format, name in (("md", "transcript.md"), ("segments-jsonl", "segments.jsonl")):
        output = tmp_path / name
        descriptor = convert(directory, projection=original.header.id, format=format, output=output)
        assert descriptor.converter.version == ("9" if format == "md" else "7")
        assert "unit_provenance" not in descriptor.converter.options
        units = unit_provenance(directory, descriptor)
        assert all("labels" not in u["region_labels"] and u["region_labels"]["label_set"]
                   for u in units.values())
        assert verify_conversion(directory, output) == ()
    exported = [json.loads(line) for line in read_bytes(tmp_path / "segments.jsonl").splitlines()]
    assert exported[0]["kind"] == "region-attribution"
    assert exported[0]["source"] == header["options"]["region_attribution"]
    assert all(row["labels"] == [] for row in exported[1:])


def test_attribution_tampering_is_rejected_even_with_updated_manifest_digest(tmp_path):
    directory, original, manifest = attributed_bundle(tmp_path)
    binding = original.header.options["region_attribution"]
    path = directory / binding["path"]
    data = json.loads(read_bytes(path))
    key = next(iter(data["data"]["sets"]))
    data["data"]["sets"][key]["indices"][0] = 1
    body = (json.dumps(data) + "\n").encode()
    path.write_bytes(body)
    from ai_transcribe.domain import Sha256
    manifest = replace(manifest, records=tuple(replace(a, sha256=Sha256.of(body), bytes=len(body))
                                              if a.path == binding["path"] else a for a in manifest.records))
    (directory / "manifest.json").write_bytes(manifest.to_bytes())
    assert verify_bundle(directory)


def test_compact_maps_preserve_options_producers_scores_and_legacy_reading():
    _, original = fixture([Classification.SPEECH])
    original = replace(original, options={"observations": [{"states": {"speech": "present"}, "score": i / 1000}
                                                           for i in range(3000)]})
    wire = original.to_dict()
    assert wire["encoding"] == "ai-transcribe-json/1"
    assert len(json.dumps(wire)) < len(json.dumps(unpack(wire))) / 3
    assert SpeechMap.from_dict(wire) == original
    assert SpeechMap.from_dict(unpack(wire)) == original
    damaged = {**wire, "sha256": "0" * 64}
    with pytest.raises(ValueError, match="digest"):
        SpeechMap.from_dict(damaged)


def test_compact_envelopes_reject_expansion_mismatch():
    value = {"values": ["example"] * 10000}
    wire = pack(value)
    assert unpack(wire) == value
    with pytest.raises(ValueError):
        unpack({**wire, "bytes": wire["bytes"] - 1})
    with pytest.raises(ValueError):
        unpack({**wire, "bytes": 65 * 1024 * 1024})


def test_shared_map_options_recover_the_original_logical_map(tmp_path):
    from ai_transcribe.attribution import read_map
    from ai_transcribe.domain import Reference
    _, source = fixture([Classification.SPEECH])
    source = replace(source, options={"active_labels": {str(source.regions[0].id): ["speech"]},
                                     "disagreements": []})
    selected = replace(source, id=OpaqueId.mint(IdKind.SEGMENTATION),
                       references=(Reference(f"records/{source.id}.json"),),
                       options={"source_segmentation_id": str(source.id),
                                "label_regions": [r.to_dict() for r in source.regions],
                                "active_labels": source.options["active_labels"], "disagreements": []})
    contents = {}
    for model in (source, selected):
        record = EvidenceRecord(model.id, "segmentation", model.producer, {}, Status(), model.references,
                                {"speech_map": model.to_dict()})
        contents[f"records/{model.id}.json"] = record.to_bytes()
    wire = selected.to_dict()
    assert "label_regions" not in wire["options"]
    assert read_map(f"records/{selected.id}.json", contents.__getitem__) == selected


@pytest.mark.parametrize("format,name", [("md", "transcript.md"), ("segments-jsonl", "segments.jsonl")])
def test_retained_version_five_conversion_verifies(tmp_path, format, name):
    from ai_transcribe.convert import _load, _render, descriptor_path
    directory, original, _ = attributed_bundle(tmp_path)
    source, header, rows = _load(directory, original.header.id)
    body, descriptor = _render(source, header, rows, format, name, version="5")
    output = tmp_path / name
    output.write_bytes(body)
    descriptor_path(output).write_bytes(descriptor.to_bytes())
    assert verify_conversion(directory, output) == ()
    if format == "md":
        assert read_bytes(output).decode("utf-8").count("*(lyrics)*") == 2



def force_compact_maps(monkeypatch):
    original = SpeechMap.to_dict
    monkeypatch.setattr(SpeechMap, "to_dict", lambda value: pack(unpack(original(value)), threshold=1))
