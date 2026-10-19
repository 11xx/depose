import json
import shutil
import socket
import subprocess
import sys
from decimal import localcontext
from pathlib import Path

import pytest

from ai_transcribe.evidence import read_bytes
from ai_transcribe.convert import (ConversionDescriptor, convert, descriptor_path,
                                  UntimedProjectionError, UnrepresentableTimingError, verify_conversion)
from ai_transcribe.domain import ErrorCode, EvidenceManifest, Problem, ProviderFailure, Sha256, TimingOrigin, json_bytes
from ai_transcribe.evidence import verify_bundle

FIXTURE = Path(__file__).parent / "fixtures" / "conversion"
TIMED = "projection-00000000000000000000000000000004"
UNTIMED = "projection-00000000000000000000000000000005"
SYNTHESIZED = "projection-00000000000000000000000000000006"
OUTPUTS = {"md": "transcript.md", "vtt": "transcript.vtt", "srt": "transcript.srt",
           "segments-jsonl": "segments.jsonl"}
NON_TIMED = ("md", "segments-jsonl")


@pytest.fixture
def bundle(tmp_path):
    directory = tmp_path / "bundle"
    shutil.copytree(FIXTURE / "bundle", directory)
    assert verify_bundle(directory) == ()
    return directory


def snapshot(directory):
    return {str(path.relative_to(directory)): path.read_bytes()
            for path in directory.rglob("*") if path.is_file()}


@pytest.mark.parametrize("format", OUTPUTS)
def test_golden_bytes_descriptors_determinism_and_immutable_bundle(bundle, tmp_path, format):
    before = snapshot(bundle)
    output = tmp_path / OUTPUTS[format]
    descriptor = convert(bundle, projection=TIMED, format=format, output=output)
    expected = read_bytes(FIXTURE / output.name)
    assert read_bytes(output) == expected
    assert read_bytes(descriptor_path(output)) == read_bytes(descriptor_path(FIXTURE / output.name))
    assert descriptor == ConversionDescriptor.from_bytes(read_bytes(descriptor_path(output)))
    assert descriptor.source.manifest_sha256 == Sha256.of(before["manifest.json"])
    assert descriptor.source.projection.sha256 == Sha256.of(before[f"projections/{TIMED}.jsonl"])
    assert descriptor.output.sha256 == Sha256.of(expected)
    assert descriptor.output.bytes == len(expected)
    assert b"\r" not in expected and expected.endswith(b"\n")
    assert verify_conversion(bundle, output) == ()
    companion = read_bytes(descriptor_path(output))
    assert convert(bundle, projection=TIMED, format=format, output=output) == descriptor
    assert read_bytes(output) == expected and read_bytes(descriptor_path(output)) == companion
    elsewhere = tmp_path / "elsewhere" / output.name
    convert(bundle, projection=TIMED, format=format, output=elsewhere)
    assert read_bytes(elsewhere) == expected and read_bytes(descriptor_path(elsewhere)) == companion
    assert snapshot(bundle) == before


@pytest.mark.parametrize("format,version", [(format, version) for format in OUTPUTS for version in (2, 3, 4)] + [("md", 7), ("md", 8)])
def test_retained_conversions_remain_verifiable(bundle, tmp_path, format, version):
    legacy = FIXTURE.with_name(f"conversion-v{version}")
    output = tmp_path / OUTPUTS[format]
    output.write_bytes(read_bytes(legacy / output.name))
    descriptor_path(output).write_bytes(read_bytes(descriptor_path(legacy / output.name)))
    assert verify_conversion(bundle, output) == ()


def test_utf8_mappings_and_actual_loss_inventory(bundle, tmp_path):
    for format, name in OUTPUTS.items():
        output = tmp_path / name
        descriptor = convert(bundle, projection=TIMED, format=format, output=output)
        body = read_bytes(output)
        utterance_mappings = [m for m in descriptor.mappings if m.utterance_ids]
        assert {str(m.utterance_ids[0]) for m in utterance_mappings} == {
            "record-0000000000000000000000000000000a", "record-0000000000000000000000000000000b"}
        assert all(body[m.byte_start:m.byte_end].decode("utf-8") for m in descriptor.mappings)
        assert all(left.byte_end <= right.byte_start for left, right in zip(descriptor.mappings, descriptor.mappings[1:]))
        assert "café" in body[utterance_mappings[0].byte_start:utterance_mappings[0].byte_end].decode()
        if format == "segments-jsonl":
            rows = [json.loads(line) for line in body.splitlines()]
            assert rows[0]["words"][1]["timing_origin"] == "aligned"
            assert rows[0]["labels"][0]["detector"]["package"] == "example-engine"
            assert rows[1]["review_flags"][0]["reason"].startswith("marker-phrase")
            assert not descriptor.losses["words"] and not descriptor.losses["review_flags"]
            assert descriptor.losses["coverage"]
        elif format == "md":
            assert "*(coverage: failed)*" in body.decode() and "*(review: marker phrase)*" in body.decode()
            assert descriptor.losses["words"] and descriptor.losses["attribution"]
        elif format == "vtt":
            assert body.startswith(b"WEBVTT\n\n")
            assert b"NOTE coverage\n" in body and b"NOTE review-flag\n" in body
            assert not descriptor.losses["review_flags"] and not descriptor.losses["coverage"]
        else:
            assert body.startswith(b"1\n00:00:00,125 --> 00:00:01,875\n")
            assert b"NOTE" not in body
            assert descriptor.losses["review_flags"] and descriptor.losses["coverage"]


@pytest.mark.parametrize("format", NON_TIMED)
def test_untimed_non_timed_formats_preserve_null_timing(bundle, tmp_path, format):
    output = tmp_path / OUTPUTS[format]
    convert(bundle, projection=UNTIMED, format=format, output=output)
    if format == "md":
        assert "**[untimed]**" in read_bytes(output).decode("utf-8")
    else:
        assert all(row["start"] is None and row["end"] is None and row["timing_origin"] == "untimed"
                   for row in map(json.loads, read_bytes(output).splitlines()))
    assert verify_conversion(bundle, output) == ()


def test_closure_is_verified_before_projection_selection_or_render(bundle, tmp_path, monkeypatch):
    manifest = EvidenceManifest.from_bytes(read_bytes(bundle / "manifest.json"))
    (bundle / manifest.files[0].path).write_bytes(b"corrupt unrelated evidence")
    monkeypatch.setattr("ai_transcribe.convert._md", lambda *args: pytest.fail("rendered invalid closure"))
    output = tmp_path / "absent" / "transcript.md"
    with pytest.raises(ProviderFailure) as failure:
        convert(bundle, projection="invalid", format="md", output=output)
    assert failure.value.problem.code is ErrorCode.BUNDLE_INVALID
    assert not output.parent.exists()


@pytest.mark.parametrize("projection,format", [("invalid", "md"),
    ("record-00000000000000000000000000000004", "md"),
    ("projection-000000000000000000000000000000ff", "md"), (TIMED, "pdf")])
def test_invalid_requests_are_typed_and_create_no_output(bundle, tmp_path, projection, format):
    output = tmp_path / "absent" / "result"
    with pytest.raises(ProviderFailure) as failure:
        convert(bundle, projection=projection, format=format, output=output)
    assert failure.value.problem.code is ErrorCode.INVALID_REQUEST
    assert failure.value.problem.recovery[0].operation == "convert"
    assert not output.parent.exists()


@pytest.mark.parametrize("location", ["transcript.md", "projections/transcript.md", "files/transcript.md"])
def test_output_inside_bundle_is_refused_without_mutation(bundle, location):
    before = snapshot(bundle)
    with pytest.raises(ProviderFailure) as failure:
        convert(bundle, projection=TIMED, format="md", output=bundle / location)
    assert failure.value.problem.field == "output"
    assert snapshot(bundle) == before


def test_bundle_alias_and_output_alias_are_never_followed(bundle, tmp_path):
    alias = tmp_path / "alias"
    alias.symlink_to(bundle, target_is_directory=True)
    output = tmp_path / "transcript.md"
    with pytest.raises(ProviderFailure):
        convert(alias, projection=TIMED, format="md", output=output)
    assert not output.exists()
    with pytest.raises(ProviderFailure):
        convert(bundle, projection=TIMED, format="md", output=alias / "transcript.md")
    assert verify_bundle(bundle) == ()


@pytest.mark.parametrize("member", ["output", "descriptor"])
def test_conflicting_output_pair_is_refused_before_publication(bundle, tmp_path, member):
    output = tmp_path / "transcript.md"
    conflicting = output if member == "output" else descriptor_path(output)
    conflicting.write_bytes(b"existing bytes")
    with pytest.raises(ProviderFailure) as failure:
        convert(bundle, projection=TIMED, format="md", output=output)
    assert failure.value.problem.code is ErrorCode.PUBLICATION_CONFLICT
    assert read_bytes(conflicting) == b"existing bytes"
    assert not (descriptor_path(output) if member == "output" else output).exists()
    assert not list(tmp_path.glob("*.partial"))


@pytest.mark.parametrize("mutation", ["bytes", "source", "digest", "mapping", "loss", "converter", "missing", "schema",
                                     "normalization", "timing-origin"])
def test_descriptor_verification_rejects_tampering(bundle, tmp_path, mutation):
    output = tmp_path / "transcript.md"
    convert(bundle, projection=TIMED, format="md", output=output)
    companion = descriptor_path(output)
    value = json.loads(read_bytes(companion))
    if mutation == "bytes":
        output.write_bytes(b"altered output\n")
        value["output"].update(sha256=str(Sha256.of(read_bytes(output))), bytes=len(read_bytes(output)))
    elif mutation == "source":
        value["source"]["manifest_sha256"] = "0" * 64
    elif mutation == "digest":
        value["output"]["sha256"] = "0" * 64
    elif mutation == "mapping":
        value["mappings"][0]["byte_end"] += 1
    elif mutation == "loss":
        value["losses"]["words"] = []
    elif mutation == "converter":
        value["converter"]["version"] = "unknown"
    elif mutation == "schema":
        value["schema"] = "ai-transcribe-conversion/99"
    elif mutation == "normalization":
        value["normalizations"] = []
    elif mutation == "timing-origin":
        key = next(iter(value["mappings"][0]["timing_origins"]))
        value["mappings"][0]["timing_origins"][key] = "untimed"
    if mutation == "missing":
        companion.unlink()
    else:
        companion.write_text(json.dumps(value))
    assert verify_conversion(bundle, output)


def test_conversion_requires_no_inference_credentials_network_or_subprocess(bundle, tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("conversion reached an external operation")
    monkeypatch.setattr(socket, "socket", forbidden)
    monkeypatch.setattr(subprocess, "Popen", forbidden)
    monkeypatch.setattr("ai_transcribe.auth.try_resolve_api_key", forbidden)
    monkeypatch.setattr("ai_transcribe.surface.provide", forbidden)
    convert(bundle, projection=TIMED, format="md", output=tmp_path / "transcript.md")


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


def rewrite_projection(bundle, projection, transform):
    path = bundle / f"projections/{projection}.jsonl"
    rows = list(map(json.loads, read_bytes(path).splitlines()))
    transform(rows)
    body = b"".join(json_bytes(row) for row in rows)
    path.write_bytes(body)
    manifest_path = bundle / "manifest.json"
    manifest = json.loads(read_bytes(manifest_path))
    artifact = next(row for row in manifest["projections"] if row["path"] == f"projections/{projection}.jsonl")
    artifact.update(sha256=str(Sha256.of(body)), bytes=len(body))
    manifest_path.write_bytes(json_bytes(manifest))
    assert verify_bundle(bundle) == ()


@pytest.mark.parametrize("format", ["vtt", "srt"])
def test_untimed_refusal_and_explicit_synthesized_projection(bundle, tmp_path, format):
    output = tmp_path / OUTPUTS[format]
    before = snapshot(bundle)
    with pytest.raises(UntimedProjectionError) as failure:
        convert(bundle, projection=UNTIMED, format=format, output=output)
    assert failure.value.problem.code is ErrorCode.INVALID_REQUEST
    assert failure.value.problem.field == "projection"
    assert failure.value.problem.recovery[0].arguments["requires"] == "recorded-timed-projection"
    assert not output.exists() and not descriptor_path(output).exists()
    convert(bundle, projection=SYNTHESIZED, format=format, output=output)
    assert verify_conversion(bundle, output) == ()
    assert snapshot(bundle) == before


@pytest.mark.parametrize("format", ["vtt", "srt"])
def test_mixed_timed_and_untimed_rows_are_refused(bundle, tmp_path, format):
    def mixed(rows):
        rows[2].update(start=None, end=None, timing_origin="untimed")
    rewrite_projection(bundle, TIMED, mixed)
    with pytest.raises(UntimedProjectionError):
        convert(bundle, projection=TIMED, format=format, output=tmp_path / OUTPUTS[format])


@pytest.mark.parametrize("format", ["vtt", "srt"])
@pytest.mark.parametrize("start,end", [(-.0001, 1), (-1, 1), (1, 1), (.0001, .0002)])
def test_unrepresentable_intervals_are_refused_without_output(bundle, tmp_path, format, start, end):
    rewrite_projection(bundle, TIMED, lambda rows: rows[1].update(start=start, end=end))
    output = tmp_path / OUTPUTS[format]
    with pytest.raises(UnrepresentableTimingError) as failure:
        convert(bundle, projection=TIMED, format=format, output=output)
    assert failure.value.problem.code is ErrorCode.INVALID_REQUEST
    assert not output.exists() and not descriptor_path(output).exists()


@pytest.mark.parametrize("format", ["vtt", "srt"])
def test_decreasing_cue_starts_are_refused(bundle, tmp_path, format):
    rewrite_projection(bundle, TIMED, lambda rows: rows.__setitem__(slice(1, 3), rows[1:3][::-1]))
    with pytest.raises(UnrepresentableTimingError):
        convert(bundle, projection=TIMED, format=format, output=tmp_path / OUTPUTS[format])


@pytest.mark.parametrize("format,separator", [("vtt", "."), ("srt", ",")])
def test_millisecond_rounding_hour_boundaries_and_overlapping_cues(bundle, tmp_path, format, separator):
    def intervals(rows):
        rows[1].update(start=3599.9995, end=3601.0005)
        rows[2].update(start=3600.5005, end=3602)
    rewrite_projection(bundle, TIMED, intervals)
    output = tmp_path / OUTPUTS[format]
    convert(bundle, projection=TIMED, format=format, output=output)
    body = read_bytes(output).decode("utf-8")
    assert f"01:00:00{separator}000 --> 01:00:01{separator}001" in body
    assert f"01:00:00{separator}501 --> 01:00:02{separator}000" in body
    assert verify_conversion(bundle, output) == ()


def test_webvtt_notes_retain_exact_flags_and_coverage_without_block_injection(bundle, tmp_path):
    output = tmp_path / "transcript.vtt"
    convert(bundle, projection=TIMED, format="vtt", output=output)
    body = read_bytes(output).decode("utf-8")
    blocks = body.strip().split("\n\n")
    notes = [block.split("\n", 1)[1] for block in blocks if block.startswith("NOTE ")]
    notes = [note for note in notes if not note.startswith("Timing includes chunk-only")]
    assert len(notes) == 6
    assert all("-->" not in note for note in notes)
    source = list(map(json.loads, read_bytes(bundle / f"projections/{TIMED}.jsonl").splitlines()))
    assert list(map(json.loads, notes)) == [row for row in source if row["kind"] in ("coverage", "review-flag")]
    assert len([block for block in blocks if block.startswith("record-")]) == 2
    assert "&amp; &lt;world&gt;" in body and "<v Speaker A>" in body
    assert "Thanks for watching!" in body


@pytest.mark.parametrize("format", ["vtt", "srt"])
def test_cue_payload_markup_and_speaker_block_injection_are_escaped(bundle, tmp_path, format):
    def text(rows):
        rows[1].update(text='<i>Literal & text</i> -->\r\n\r\nNOTE\n00:00:05.000 --> 00:00:06.000',
                       speaker='A >\r\n\r\nB & <C>')
    rewrite_projection(bundle, TIMED, text)
    output = tmp_path / OUTPUTS[format]
    convert(bundle, projection=TIMED, format=format, output=output)
    body = read_bytes(output).decode("utf-8")
    assert "&lt;i&gt;Literal &amp; text&lt;/i&gt; --&gt;" in body
    assert "A &gt; B &amp; &lt;C&gt;" in body
    assert "\n\nNOTE\n" not in body
    assert verify_conversion(bundle, output) == ()


@pytest.mark.parametrize("format", OUTPUTS)
def test_successful_empty_projection_has_deterministic_conversion(bundle, tmp_path, format):
    rewrite_projection(bundle, TIMED, lambda rows: rows.__setitem__(slice(1, None), []))
    output = tmp_path / OUTPUTS[format]
    descriptor = convert(bundle, projection=TIMED, format=format, output=output)
    assert not descriptor.mappings
    assert verify_conversion(bundle, output) == ()
    if format == "vtt":
        assert read_bytes(output) == b"WEBVTT\n\n"
    elif format != "md":
        assert read_bytes(output) == b""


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


def test_timestamp_rounding_is_independent_of_callers_decimal_context(bundle, tmp_path):
    with localcontext() as context:
        context.prec = 1
        context.rounding = "ROUND_DOWN"
        for format in ("md", "vtt", "srt"):
            output = tmp_path / OUTPUTS[format]
            convert(bundle, projection=TIMED, format=format, output=output)
            assert read_bytes(output) == read_bytes(FIXTURE / output.name)
            assert read_bytes(descriptor_path(output)) == read_bytes(descriptor_path(FIXTURE / output.name))


def test_interrupted_pair_is_detectable_and_completes_on_rerun(bundle, tmp_path, monkeypatch):
    from ai_transcribe import _durability as disk

    output = tmp_path / "transcript.md"
    original = disk.publish_chunks
    calls = []
    def interrupted(*args):
        calls.append(1)
        if len(calls) == 2:
            raise OSError("example interrupted descriptor publication")
        return original(*args)
    with monkeypatch.context() as patch:
        patch.setattr(disk, "publish_chunks", interrupted)
        with pytest.raises(ProviderFailure) as failure:
            convert(bundle, projection=TIMED, format="md", output=output)
    assert failure.value.problem.code is ErrorCode.STORAGE_FAILURE
    assert read_bytes(output) == read_bytes(FIXTURE / output.name)
    assert not descriptor_path(output).exists()
    assert verify_conversion(bundle, output)
    convert(bundle, projection=TIMED, format="md", output=output)
    assert verify_conversion(bundle, output) == ()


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


def test_compact_markdown_preserves_plain_punctuation_and_maps_inline_notes(bundle, tmp_path):
    output = tmp_path / "transcript.md"
    descriptor = convert(bundle, projection=TIMED, format="md", output=output)
    body = read_bytes(output).decode("utf-8")
    assert "**[00:00:00]** Speaker A: Hello, café & \\<world>! Second line." in body
    assert "**[00:00:02]** ≈ (chunk-only) Thanks for watching! *(review: marker phrase)*" in body
    assert "record-" not in body and "Timing origin:" not in body and "### " not in body
    assert "example-engine" not in body
    assert "\\!" not in body and "\\." not in body
    assert "not selected" not in body and "transcribed empty" not in body
    assert "*(coverage: classification unknown)*" in body
    assert all("\n" not in paragraph for paragraph in body.strip().split("\n\n"))
    for mapping in descriptor.mappings:
        if mapping.utterance_ids:
            assert set(mapping.timing_origins) == {str(identifier) for identifier in mapping.utterance_ids}
    review = next(mapping for mapping in descriptor.mappings
                  if str(mapping.record_ids[0]) == "record-0000000000000000000000000000001e")
    assert read_bytes(output)[review.byte_start:review.byte_end] == b" *(review: marker phrase)*"
    assert review.timing_origins == {str(review.utterance_ids[0]): TimingOrigin.CHUNK_ONLY}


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


@pytest.mark.parametrize("origin,marker", [("engine", ""), ("aligned", "(aligned) "),
    ("interpolated", "≈ "), ("chunk-only", "≈ (chunk-only) ")])
def test_markdown_marks_only_non_engine_timing_inline(bundle, tmp_path, origin, marker):
    rewrite_projection(bundle, TIMED, lambda rows: rows[1].update(timing_origin=origin, speaker=None))
    output = tmp_path / "transcript.md"
    descriptor = convert(bundle, projection=TIMED, format="md", output=output)
    assert read_bytes(output).decode("utf-8").startswith("# Transcript\n\n**[00:00:00]** " + marker + "Hello,")
    assert descriptor.mappings[0].timing_origins == {"record-0000000000000000000000000000000a": TimingOrigin(origin)}


def test_markdown_coverage_notes_are_placed_at_source_intervals(bundle, tmp_path):
    def gap(rows):
        rows[5].update(start=1, end=2)
    rewrite_projection(bundle, TIMED, gap)
    output = tmp_path / "transcript.md"
    descriptor = convert(bundle, projection=TIMED, format="md", output=output)
    body = read_bytes(output).decode("utf-8")
    assert body.index("Hello,") < body.index("**[00:00:01–00:00:02]** *(coverage: failed)*") < body.index("Thanks for watching!")
    note = next(mapping for mapping in descriptor.mappings
                if str(mapping.record_ids[0]) == "record-00000000000000000000000000000016")
    assert not note.utterance_ids and not note.timing_origins


@pytest.mark.parametrize("start,end,interval", [
    (60.125, 60.25, "00:01:00.125–00:01:00.250"),
    (60.0001, 60.0002, "00:01:00.0001–00:01:00.0002"),
    (59.9998, 59.9999, "00:00:59.9998–00:00:59.9999"),
    (-1.75, -1.25, "-00:00:01.750–-00:00:01.250"),
    (-.25, .25, "-00:00:00.250–00:00:00.250"),
])
def test_markdown_nonzero_coverage_range_has_distinct_endpoints(bundle, tmp_path, start, end, interval):
    def gap(rows):
        next(r for r in rows if r.get("state") == "failed").update(start=start, end=end)
    rewrite_projection(bundle, TIMED, gap)
    before = snapshot(bundle)
    output = tmp_path / "transcript.md"
    descriptor = convert(bundle, projection=TIMED, format="md", output=output)
    body = read_bytes(output)
    assert f"**[{interval}]** *(coverage: failed)*".encode() in body
    assert descriptor.converter.version == "9"
    assert descriptor.converter.options["coverage_timestamp_precision"] == "adaptive-fractional-seconds"
    assert any(body[m.byte_start:m.byte_end].startswith(f"**[{interval}]**".encode())
               and not m.utterance_ids for m in descriptor.mappings)
    assert verify_conversion(bundle, output) == () and snapshot(bundle) == before


def test_retained_whole_second_coverage_range_remains_verifiable(bundle, tmp_path):
    from ai_transcribe.convert import _load, _render

    def gap(rows):
        next(r for r in rows if r.get("state") == "failed").update(start=60.125, end=60.25)
    rewrite_projection(bundle, TIMED, gap)
    source, header, rows = _load(bundle, TIMED)
    output = tmp_path / "transcript.md"
    body, descriptor = _render(source, header, rows, "md", output.name, version="7")
    assert b"**[00:01:00\xe2\x80\x9300:01:00]**" in body
    output.write_bytes(body)
    descriptor_path(output).write_bytes(descriptor.to_bytes())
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
    from test_project import P, end, fixture, projection, segment, start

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


def chunk_turns(rows):
    first = rows[2]
    first.update(text="First turn", speaker="A",
                 labels=[{**rows[1]["labels"][0], "label": "singing"}])
    second = {**first, "id": "record-0000000000000000000000000000000c", "text": "Second turn", "speaker": "B"}
    rows.insert(3, second)
    template = next(r for r in rows if r["kind"] == "review-flag")
    template.update(utterance_id=second["id"], reason="marker-phrase: specific text")
    rows.extend({**template, "id": f"record-{index:032x}", "utterance_id": u["id"],
                 "reason": "region-conflict: speech; observations disagree"}
                for index, u in enumerate((first, second), 64))
    rows[0]["options"]["source_units"] = {u["id"]: {"window": "chunk-1"} for u in (first, second)}


def test_chunk_turn_header_labels_reviews_and_exact_mappings(bundle, tmp_path):
    rewrite_projection(bundle, TIMED, chunk_turns)
    before = snapshot(bundle)
    output = tmp_path / "transcript.md"
    descriptor = convert(bundle, projection=TIMED, format="md", output=output)
    assert read_bytes(output) == read_bytes(FIXTURE / "chunk-turns.md")
    assert descriptor.converter.version == "9"
    mappings = descriptor.mappings
    header = next(m for m in mappings if len(m.utterance_ids) == 2 and b"chunk-only" in
                  read_bytes(output)[m.byte_start:m.byte_end])
    assert len(header.record_ids) == 2
    shared = next(m for m in mappings if b"region conflict" in read_bytes(output)[m.byte_start:m.byte_end])
    assert len(shared.record_ids) == len(shared.utterance_ids) == 2
    assert set(shared.timing_origins.values()) == {TimingOrigin.CHUNK_ONLY}
    assert verify_conversion(bundle, output) == () and snapshot(bundle) == before


@pytest.mark.parametrize("format,separator", [("vtt", "."), ("srt", ",")])
def test_chunk_turn_subtitles_share_exact_interval(bundle, tmp_path, format, separator):
    rewrite_projection(bundle, TIMED, chunk_turns)
    output = tmp_path / OUTPUTS[format]
    convert(bundle, projection=TIMED, format=format, output=output)
    body = read_bytes(output).decode("utf-8")
    assert body.count(f"00:00:02{separator}000 --> 00:00:03{separator}250") == 2
    assert body.count("First turn") == body.count("Second turn") == 1
    assert verify_conversion(bundle, output) == ()


@pytest.mark.parametrize("separation", ["window", "interval", "timing-origin"])
def test_chunk_turn_grouping_requires_same_window_interval_and_origin(bundle, tmp_path, separation):
    def separate(rows):
        chunk_turns(rows)
        if separation == "window":
            rows[0]["options"]["source_units"][rows[3]["id"]]["window"] = "chunk-2"
        elif separation == "interval":
            rows[3]["end"] += 1
        else:
            rows[3]["timing_origin"] = "engine"
    rewrite_projection(bundle, TIMED, separate)
    output = tmp_path / "transcript.md"
    convert(bundle, projection=TIMED, format="md", output=output)
    assert read_bytes(output).decode("utf-8").count("**[00:00:02]**") == 2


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


@pytest.mark.parametrize("content", ["speaker", "review"])
def test_chunk_turn_without_text_retains_speaker_or_review(bundle, tmp_path, content):
    def empty(rows):
        chunk_turns(rows)
        rows[3].update(text="", speaker="B" if content == "speaker" else None)
        if content == "speaker":
            rows[:] = [r for r in rows if r.get("reason") != "marker-phrase: specific text"]
    rewrite_projection(bundle, TIMED, empty)
    output = tmp_path / "transcript.md"
    descriptor = convert(bundle, projection=TIMED, format="md", output=output)
    body = read_bytes(output)
    text = b"B: " if content == "speaker" else b" *(review: marker phrase)*"
    assert b"\n" + text + b"\n" in body
    mapping = next(m for m in descriptor.mappings if body[m.byte_start:m.byte_end] == text)
    assert tuple(map(str, mapping.utterance_ids)) == ("record-0000000000000000000000000000000c",)
    assert verify_conversion(bundle, output) == ()


def test_retained_empty_chunk_turn_conversion_remains_verifiable(bundle, tmp_path):
    from ai_transcribe.convert import _load, _render
    def empty(rows):
        chunk_turns(rows)
        rows[2].update(text="", speaker=None)
    rewrite_projection(bundle, TIMED, empty)
    source, header, rows = _load(bundle, TIMED)
    output = tmp_path / "transcript.md"
    body, descriptor = _render(source, header, rows, "md", output.name, version="6")
    assert b"  \n  \n" in body
    output.write_bytes(body)
    descriptor_path(output).write_bytes(descriptor.to_bytes())
    assert verify_conversion(bundle, output) == ()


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
