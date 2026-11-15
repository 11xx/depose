import json
import subprocess
import sys
import pytest
from ai_transcribe.evidence import read_bytes
from ai_transcribe.convert import (convert, descriptor_path,
                                  verify_conversion)
from ai_transcribe.evidence import verify_bundle
from support.convert import TIMED, OUTPUTS, rewrite_projection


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
