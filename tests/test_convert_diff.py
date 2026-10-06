from dataclasses import replace
from pathlib import Path
import json

import pytest

from ai_transcribe.evidence import read_bytes
from ai_transcribe.convert import convert, descriptor_path, verify_conversion
from ai_transcribe.domain import (ErrorCode, EvidenceRecord, IdKind, OpaqueId, Producer,
                                 ProviderFailure, Reference, Status, TranscriptHeader, TimingOrigin, Utterance)
from ai_transcribe.evidence import EvidenceWriter

PRODUCER = Producer("example-engine", "1")


def make_bundle(tmp_path, texts, *, incompatible=False, untimed=False):
    bundle = tmp_path / "bundle"
    job = OpaqueId.mint(IdKind.JOB)
    segmentation = OpaqueId.mint(IdKind.SEGMENTATION)
    plan = OpaqueId.mint(IdKind.PLAN)
    projections = []
    with EvidenceWriter(bundle, job_id=job, producer=PRODUCER) as writer:
        for identifier, kind in ((segmentation, "segmentation"), (plan, "chunk-plan")):
            writer.add_record(EvidenceRecord(identifier, kind, PRODUCER, {}, Status(), (), {}))
        refs = (Reference(f"records/{segmentation}.json"), Reference(f"records/{plan}.json"))
        for index, text in enumerate(texts):
            identifier = OpaqueId.mint(IdKind.PROJECTION)
            projections.append(identifier)
            header = TranscriptHeader(identifier, job, PRODUCER, refs, segmentation, plan,
                {"route": f"example:model-{index}", "source_plan_id": str(plan) if not incompatible or not index else "different-plan"})
            records = (Utterance(OpaqueId.mint(IdKind.RECORD), text, None if untimed else 90,
                None if untimed else 150, TimingOrigin.UNTIMED if untimed else TimingOrigin.CHUNK_ONLY, refs, ()),) if text else ()
            writer.add_projection(header, records)
        writer.finish()
    return bundle, projections


@pytest.mark.parametrize("left,right,expected", [
    ("The quick brown fox.", "the Quick brown fox!", "100.0% word agreement"),
    ("one two three four", "one two three five", "75.0% word agreement"),
    ("alpha beta gamma", "alpha gamma", "*(nothing)*"),
    ("", "inserted words", "n/a word agreement"),
    ("", "", "No divergence."),
    ("they can't agree", "they cant agree", "100.0% word agreement"),
])
def test_recorded_diff_is_deterministic_and_verified(tmp_path, left, right, expected):
    bundle, projections = make_bundle(tmp_path, (left, right))
    before = {p: read_bytes(p) for p in bundle.rglob("*") if p.is_file()}
    output = tmp_path / "transcript.diff.md"
    descriptor = convert(bundle, projection=projections[0], comparisons=(projections[1],), format="diff-md", output=output)
    assert expected in read_bytes(output).decode("utf-8")
    assert descriptor.comparisons[0].projection_id == projections[1]
    assert descriptor.converter.options["agreement_denominator"] == "reference-words"
    assert descriptor.output.role == "diff-md"
    assert descriptor.losses["coverage"] and descriptor.losses["review_flags"]
    assert all(read_bytes(output)[m.byte_start:m.byte_end].decode() for m in descriptor.mappings)
    assert verify_conversion(bundle, output) == ()
    assert convert(bundle, projection=projections[0], comparisons=(projections[1],), format="diff-md", output=output) == descriptor
    assert before == {p: read_bytes(p) for p in bundle.rglob("*") if p.is_file()}


def test_diff_keeps_readings_context_time_and_every_source_digest(tmp_path):
    bundle, projections = make_bundle(tmp_path, ("we used Example and Widget here", "we used samples and Widget here", "we used Example and widgets here"))
    output = tmp_path / "transcript.diff.md"
    descriptor = convert(bundle, projection=projections[0], comparisons=tuple(projections[1:]), format="diff-md", output=output)
    text = read_bytes(output).decode("utf-8")
    assert "### [00:01:30]" in text
    assert "Context: …we used ⟦…⟧ and Widget here…" in text
    assert "- example:model-0: Example" in text and "- example:model-1: samples" in text
    assert len(descriptor.comparisons) == 2
    assert all(source.manifest_sha256 == descriptor.source.manifest_sha256 for source in descriptor.comparisons)
    assert any(len(m.utterance_ids) == 2 for m in descriptor.mappings)
    output.write_text(text + "edited")
    assert verify_conversion(bundle, output)[0].code is ErrorCode.BUNDLE_INVALID


def test_diff_descriptor_cannot_substitute_comparison_digest(tmp_path):
    bundle, projections = make_bundle(tmp_path, ("alpha", "beta"))
    output = tmp_path / "transcript.diff.md"
    convert(bundle, projection=projections[0], comparisons=(projections[1],), format="diff-md", output=output)
    companion = descriptor_path(output)
    data = json.loads(read_bytes(companion))
    data["comparisons"][0]["projection"]["sha256"] = "0" * 64
    companion.write_text(json.dumps(data))
    assert verify_conversion(bundle, output)[0].code is ErrorCode.BUNDLE_INVALID


@pytest.mark.parametrize("selection", ["same", "duplicate", "absent", "incompatible"])
def test_diff_refuses_noncomparable_sources_before_publication(tmp_path, selection):
    bundle, projections = make_bundle(tmp_path, ("alpha", "beta"), incompatible=selection == "incompatible")
    comparisons = {"same": (projections[0],), "duplicate": (projections[1], projections[1]),
                   "absent": (), "incompatible": (projections[1],)}[selection]
    output = tmp_path / "missing" / "transcript.diff.md"
    with pytest.raises(ProviderFailure) as failure:
        convert(bundle, projection=projections[0], comparisons=comparisons, format="diff-md", output=output)
    assert failure.value.problem.code is ErrorCode.INVALID_REQUEST
    assert not output.parent.exists()


def test_untimed_comparison_never_fabricates_timestamp(tmp_path):
    bundle, projections = make_bundle(tmp_path, ("alpha", "beta"), untimed=True)
    output = tmp_path / "transcript.diff.md"
    convert(bundle, projection=projections[0], comparisons=(projections[1],), format="diff-md", output=output)
    assert "### [untimed]" in read_bytes(output).decode("utf-8")
    assert verify_conversion(bundle, output) == ()
