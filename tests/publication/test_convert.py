import json
import subprocess
import sys
import pytest
from ai_transcribe.evidence import read_bytes
from ai_transcribe.convert import (convert, descriptor_path,
                                  verify_conversion)
from ai_transcribe.evidence import verify_bundle
from support.convert import TIMED, OUTPUTS, rewrite_projection
from pathlib import Path
from ai_transcribe.domain import ErrorCode, Problem, ProviderFailure, TimingOrigin, json_bytes
from support.convert import UNTIMED, chunk_turns, snapshot


@pytest.mark.parametrize("format", OUTPUTS)
def test_cli_subprocess_acceptance(bundle, tmp_path, command_timeout, format):
    output = tmp_path / OUTPUTS[format]
    command = [sys.executable, "-m", "ai_transcribe", "convert", str(bundle), "--projection", TIMED,
               "--format", format, "--output", str(output)]
    process = subprocess.run([*command, "--json"], capture_output=True, timeout=command_timeout)
    assert process.returncode == 0, process.stderr.decode()
    assert process.stdout == read_bytes(descriptor_path(output))
    assert json.loads(process.stdout)["schema"] == "ai-transcribe-conversion/1"
    again = subprocess.run(command, capture_output=True, timeout=command_timeout)
    assert again.returncode == 0 and b"Wrote" in again.stdout
    assert verify_conversion(bundle, output) == ()


@pytest.mark.parametrize("format", ["md", "vtt", "srt"])
def test_long_human_transcript_has_compact_trimmed_utterances(bundle, tmp_path, format):
    count = 1579
    def long_transcript(rows):
        template = rows[1]
        rows[1:] = [{**template, "id": f"record-{index + 256:032x}", "text": " I'll wait… next. ",
                     "start": index * 5.7, "end": index * 5.7 + 1, "speaker": None, "words": []}
                    for index in range(count)]
    rewrite_projection(bundle, TIMED, long_transcript)
    output = tmp_path / OUTPUTS[format]
    descriptor = convert(bundle, projection=TIMED, format=format, output=output)
    body = read_bytes(output).decode("utf-8")
    assert len(descriptor.mappings) == count
    assert body.count("I'll wait… next.") == count
    assert "  I'll" not in body and "next. " not in body
    if format == "md":
        assert len(body.strip().split("\n\n")) == count + 1
        assert "### " not in body and "record-" not in body and "\\." not in body
    assert verify_conversion(bundle, output) == ()


@pytest.mark.parametrize("detector_failed", [False, True])
def test_markdown_notes_only_failed_detectors_across_completed_cores(tmp_path, detector_failed):
    from ai_transcribe.domain import Classification, EvidenceRecord, Processing, ResultKind, Status
    from ai_transcribe.evidence import EvidenceWriter
    from support.project import P, end, fixture, projection, segment, start

    classifications = [Classification.UNCLASSIFIED] * 151 + [
        Classification.UNKNOWN if detector_failed else Classification.UNCLASSIFIED]
    plan, speech_map = fixture(classifications)
    rows = [row for chunk in plan.chunks for row in (start(chunk), segment(chunk), end(chunk))]
    projected = projection(plan, speech_map, rows)
    directory = tmp_path / "completed-bundle"
    status = Status(Processing.SUCCEEDED, ResultKind.NONEMPTY)
    with EvidenceWriter(directory, job_id=projected.header.job_id, producer=P, status=status) as writer:
        writer.add_record(EvidenceRecord(speech_map.id, "segmentation", P, {}, status,
                                        data={"speech_map": speech_map.to_dict()}))
        writer.add_record(EvidenceRecord(plan.id, "chunk-plan", P, {}, status, data={"plan": plan.to_dict()}))
        writer.add_projection(projected.header, projected.records)
        writer.finish()
    assert verify_bundle(directory) == ()
    output = tmp_path / "transcript.md"
    convert(directory, projection=str(projected.header.id), format="md", output=output)
    body = read_bytes(output).decode("utf-8")
    assert len(projected.utterances) == body.count("Example") == 152
    assert len(projected.coverage) == body.count("*(coverage: classification unknown)*") == int(detector_failed)
    assert verify_conversion(directory, output) == ()


def declare_gap(bundle, role):
    manifest_path = bundle / "manifest.json"
    manifest = json.loads(read_bytes(manifest_path))
    record = next(row for row in manifest["records"] if row["role"] == role)
    manifest["records"].remove(record)
    manifest["gaps"].append({"path": record["path"], "problem": Problem.make(
        ErrorCode.STORAGE_FAILURE, "Artifact could not be published", field=record["path"]).to_dict()})
    manifest["status"]["reference_integrity"] = "missing"
    (bundle / record["path"]).unlink()
    manifest_path.write_bytes(json_bytes(manifest))
    assert verify_bundle(bundle) == ()


def test_cli_typed_invalid_argument_and_bundle_errors(bundle, tmp_path, command_timeout):
    command = [sys.executable, "-m", "ai_transcribe", "convert", str(bundle), "--json"]
    invalid = subprocess.run(command, capture_output=True, timeout=command_timeout)
    assert invalid.returncode == 2
    assert json.loads(invalid.stdout)["problems"][0]["code"] == "invalid-request"
    (bundle / "manifest.json").unlink()
    corrupt = subprocess.run([*command, "--projection", TIMED, "--format", "md",
                              "--output", str(tmp_path / "result.md")], capture_output=True, timeout=command_timeout)
    assert corrupt.returncode == 1
    assert json.loads(corrupt.stdout)["problems"][0]["code"] == "bundle-invalid"


@pytest.mark.parametrize("format", ["vtt", "srt"])
def test_cli_untimed_refusal_is_a_typed_problem(bundle, tmp_path, command_timeout, format):
    output = tmp_path / OUTPUTS[format]
    process = subprocess.run([sys.executable, "-m", "ai_transcribe", "convert", str(bundle),
        "--projection", UNTIMED, "--format", format, "--output", str(output), "--json"], capture_output=True,
        timeout=command_timeout)
    assert process.returncode == 2
    problem = json.loads(process.stdout)["problems"][0]
    assert problem["code"] == "invalid-request" and problem["field"] == "projection"
    assert problem["recovery"][0]["operation"] == "convert"
    assert not output.exists() and not descriptor_path(output).exists()


@pytest.mark.parametrize("output", [None, Path("."), Path(".."), Path("/"), "invalid\x00path"])
def test_invalid_output_paths_are_typed_requests(bundle, output):
    with pytest.raises(ProviderFailure) as failure:
        convert(bundle, projection=TIMED, format="md", output=output)
    assert failure.value.problem.code is ErrorCode.INVALID_REQUEST
    assert failure.value.problem.field == "output"


def test_cli_invalid_output_path_is_a_typed_problem(bundle, command_timeout):
    process = subprocess.run([sys.executable, "-m", "ai_transcribe", "convert", str(bundle),
        "--projection", TIMED, "--format", "md", "--output", ".", "--json"], capture_output=True,
        timeout=command_timeout)
    assert process.returncode == 2
    assert json.loads(process.stdout)["problems"][0]["field"] == "output"


@pytest.mark.parametrize("format", OUTPUTS)
def test_human_text_trimming_is_a_recorded_normalization(bundle, tmp_path, format):
    text = " \t\n  I'll wait…  \r\n\t "
    rewrite_projection(bundle, TIMED, lambda rows: rows[1].update(text=text, speaker=None))
    before = snapshot(bundle)
    output = tmp_path / OUTPUTS[format]
    descriptor = convert(bundle, projection=TIMED, format=format, output=output)
    mapping = descriptor.mappings[0]
    rendered = read_bytes(output)[mapping.byte_start:mapping.byte_end].decode()
    if format == "segments-jsonl":
        assert json.loads(rendered)["text"] == text
        assert not descriptor.normalizations
    else:
        assert "trim-utterance-outer-whitespace" in descriptor.normalizations
        assert descriptor.converter.options["utterance_outer_whitespace"] == "trim"
        assert rendered.endswith("I'll wait…") if format == "md" else rendered.endswith("I'll wait…\n\n")
        assert "  I'll" not in rendered
        assert not any("outer" in loss for losses in descriptor.losses.values() for loss in losses)
    assert mapping.timing_origins == {str(mapping.utterance_ids[0]): TimingOrigin.ENGINE}
    assert verify_conversion(bundle, output) == () and snapshot(bundle) == before


@pytest.mark.parametrize("text,expected", [
    ("so... I'll wait! {x} (y) [z] #tag A > B - snake_case C:\\path", "so... I'll wait! {x} (y) [z] #tag A > B - snake_case C:\\path"),
    ("# Heading\n> Quote\n- item\n+ item\n1. item\n2) item", "\\# Heading \\> Quote \\- item \\+ item 1\\. item 2\\) item"),
    ("`code` **bold** _emphasis_ [link](https://example.invalid)", "\\`code\\` \\*\\*bold\\*\\* \\_emphasis\\_ [link\\](https://example.invalid)"),
    ("[nested [label] text](https://example.invalid)", "[nested [label] text\\](https://example.invalid)"),
    ("<b>literal</b> &copy; x < y", "\\<b>literal\\</b> &amp;copy; x < y"),
    ("\\*literal\\*", "\\\\\\*literal\\\\\\*"),
])
def test_markdown_escapes_syntax_without_backslashes_on_plain_punctuation(bundle, tmp_path, text, expected):
    rewrite_projection(bundle, TIMED, lambda rows: rows[1].update(text=text, speaker=None))
    output = tmp_path / "transcript.md"
    descriptor = convert(bundle, projection=TIMED, format="md", output=output)
    mapping = descriptor.mappings[0]
    assert read_bytes(output)[mapping.byte_start:mapping.byte_end].decode() == "**[00:00:00]** " + expected


@pytest.mark.parametrize("empty_indices", [(0,), (1,), (2,), (0, 1, 2)])
def test_empty_chunk_turn_keeps_header_attribution(bundle, tmp_path, empty_indices):
    def empty(rows):
        chunk_turns(rows)
        third = {**rows[3], "id": "record-0000000000000000000000000000000d", "text": "Third turn", "speaker": "C"}
        rows.insert(4, third)
        rows[0]["options"]["source_units"][third["id"]] = {"window": "chunk-1"}
        for index in empty_indices:
            rows[2 + index].update(text="", speaker=None)
        rows[:] = [r for r in rows if r.get("reason") != "marker-phrase: specific text"]
    rewrite_projection(bundle, TIMED, empty)
    before = snapshot(bundle)
    output = tmp_path / "transcript.md"
    descriptor = convert(bundle, projection=TIMED, format="md", output=output)
    body = read_bytes(output)
    assert body.count(b"**[00:00:02]**") == 1
    block = next(p for p in body.split(b"\n\n") if b"**[00:00:02]**" in p)
    assert [line.strip() for line in block.splitlines()[1:]] == [
        text for index, text in enumerate((b"A: First turn", b"B: Second turn", b"C: Third turn"))
        if index not in empty_indices]
    header = next(m for m in descriptor.mappings if b"chunk-only" in body[m.byte_start:m.byte_end])
    assert len(header.utterance_ids) == len(header.record_ids) == 3
    assert set(header.timing_origins.values()) == {TimingOrigin.CHUNK_ONLY}
    assert all(body[m.byte_start:m.byte_end].strip() for m in descriptor.mappings)
    assert all(left.byte_end <= right.byte_start for left, right in zip(descriptor.mappings, descriptor.mappings[1:]))
    assert verify_conversion(bundle, output) == () and snapshot(bundle) == before


@pytest.mark.parametrize("role", ["segmentation", "chunk-plan"])
def test_region_evidence_gap_leaves_singing_coverage_unknown(bundle, tmp_path, role):
    """A region record declared as a manifest gap leaves singing coverage unknown: every format, legacy converter
    and projection read proceeds, and version 9 omits lyrics instead of refusing or falling back to labels."""
    from ai_transcribe.convert import _load, _render, read_projection
    rewrite_projection(bundle, TIMED, chunk_turns)
    declare_gap(bundle, role)
    for format in OUTPUTS:
        output = tmp_path / OUTPUTS[format]
        convert(bundle, projection=TIMED, format=format, output=output)
        assert b"lyrics" not in read_bytes(output)
        assert verify_conversion(bundle, output) == ()
    source, header, rows = _load(bundle, TIMED)
    legacy = tmp_path / "legacy.md"
    body, descriptor = _render(source, header, rows, "md", legacy.name, version="8")
    assert "≈ (chunk-only) *(lyrics)*".encode() in body
    legacy.write_bytes(body)
    descriptor_path(legacy).write_bytes(descriptor.to_bytes())
    assert verify_conversion(bundle, legacy) == ()
    assert read_projection(bundle, TIMED)[1] == rows
