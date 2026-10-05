import json
import subprocess
from pathlib import Path

import pytest

from ai_transcribe.acquire import SuppliedProvenance, acquire_local, acquire_url
from ai_transcribe.domain import (ErrorCode, EvidenceRecord, IdKind, OpaqueId,
                                 Producer, ProviderFailure, Sha256)
from ai_transcribe.evidence import EvidenceWriter, verify_bundle

PRODUCER = Producer("example-caller", "1")
URL = "https://www.youtube.com/watch?v=dQw4w9WgXcQ"


def audio_format(identifier, codec, *, language="en", original=True):
    return {"format_id": identifier, "acodec": codec, "vcodec": "none", "language": language,
            "format_note": "original" if original else "dubbed",
            "language_preference": 10 if original else -1}


class FakeTools:
    def __init__(self, formats=None, codec="opus", duration=121.25):
        self.formats = formats if formats is not None else [audio_format("251", "opus")]
        self.codec = codec
        self.duration = duration
        self.argv = []
        self.download_bytes = b"native downloaded audio\x00\xff"
        self.actual_info = None
        self.failed_tool = None
        self.actual_override = {}

    def __call__(self, argv):
        self.argv.append(list(argv))
        if argv[0] == self.failed_tool:
            raise subprocess.CalledProcessError(1, argv, stderr=b"fixture failure")
        output = b""
        if argv[1] in ("--version", "-version"):
            output = f"{argv[0]} fixture version 1\nconfiguration: fixture\n".encode()
        elif argv[0] == "yt-dlp" and "--dump-single-json" in argv:
            output = json.dumps({"id": "public-example", "formats": self.formats}).encode()
        elif argv[0] == "yt-dlp":
            identifier = argv[argv.index("-f") + 1]
            selected = next(fmt for fmt in self.formats if fmt["format_id"] == identifier)
            path = Path(argv[argv.index("-o") + 1].replace("%(ext)s", "webm" if selected["acodec"] == "opus" else "m4a"))
            path.write_bytes(self.download_bytes)
            self.actual_info = (json.dumps({**selected, **self.actual_override, "title": "Public example"},
                                          indent=3) + " \n").encode()
            path.with_suffix(".info.json").write_bytes(self.actual_info)
            self.codec = selected["acodec"]
            output = (str(path) + "\n").encode()
        elif argv[0] == "ffprobe":
            output = json.dumps({"format": {"format_name": "matroska,webm", "duration": str(self.duration)},
                                 "streams": [{"index": 0, "codec_type": "audio", "codec_name": self.codec,
                                              "sample_rate": "48000", "channels": 2}]}).encode()
        else:
            raise AssertionError(argv)
        return subprocess.CompletedProcess(argv, 0, output, b"")


@pytest.fixture
def writer(tmp_path):
    with EvidenceWriter(tmp_path / "bundle", job_id=OpaqueId.mint(IdKind.JOB), producer=PRODUCER) as value:
        yield value


def read_record(writer, reference):
    return EvidenceRecord.from_bytes((writer.directory / reference.path).read_bytes())


def test_local_observation_and_supplied_provenance_are_separate(tmp_path, writer):
    source = tmp_path / "sample.webm"
    body = b"whole file including container bytes\x00\xff"
    source.write_bytes(body)
    info = b'{ "format_id" : "251", "title": "Public example" }\n\n'
    tools = FakeTools()
    acquired = acquire_local(source, writer, provenance=SuppliedProvenance(info, "fixture-dlp", "251"), runner=tools)
    assert acquired.facts.content.sha256 == Sha256.of(body)
    assert acquired.facts.content.bytes == len(body)
    assert acquired.facts.codec == "opus"
    assert acquired.source is None
    assert (writer.directory / acquired.info_json.path).read_bytes() == info
    evidence = read_record(writer, acquired.record)
    assert evidence.data["provenance"]["assertion"] == "supplier-asserted"
    assert evidence.data["provenance"]["yt_dlp_version"] == "fixture-dlp"
    assert evidence.data["observation"]["probe"]["package"] == "ffprobe"
    assert evidence.data["observation"]["probe_argv"] == tools.argv[-1]
    writer.finish()
    assert verify_bundle(writer.directory) == ()


@pytest.mark.parametrize("native", [True, False])
def test_url_download_keeps_actual_bytes_and_prefers_native_opus(tmp_path, writer, native):
    formats = [audio_format("140", "aac")]
    if native:
        formats.insert(0, audio_format("251", "opus"))
    formats.append(audio_format("251-es", "opus", language="es", original=False))
    tools = FakeTools(formats)
    acquired = acquire_url(URL, writer, work_directory=tmp_path, runner=tools)
    assert acquired.format_id == ("251" if native else "140")
    assert acquired.path.read_bytes() == tools.download_bytes
    assert (writer.directory / acquired.info_json.path).read_bytes() == tools.actual_info
    evidence = read_record(writer, acquired.record)
    assert evidence.data["format_id"] == acquired.format_id
    assert evidence.data["yt_dlp"]["package"] == "yt-dlp"
    assert evidence.data["ffmpeg"]["package"] == "ffmpeg"
    argv = evidence.options["download_argv"]
    assert argv in tools.argv
    assert "-x" not in argv
    assert argv[argv.index("--fixup") + 1] == "never"
    assert "--ignore-config" in argv
    assert not list(tmp_path.glob("acquire-*"))
    writer.finish()
    assert verify_bundle(writer.directory) == ()


def test_local_source_can_be_retained_verbatim(tmp_path, writer):
    source = tmp_path / "sample.odd-extension"
    source.write_bytes(b"original source")
    acquired = acquire_local(source, writer, retain_source=True, runner=FakeTools())
    assert acquired.path.read_bytes() == source.read_bytes()
    assert acquired.source.path.endswith(".bin")
    writer.finish()
    assert verify_bundle(writer.directory) == ()


def test_original_language_marker_without_note_is_honored(tmp_path, writer):
    original = audio_format("140", "aac")
    original["format_note"] = "medium"
    tools = FakeTools([original, audio_format("251-es", "opus", language="es", original=False)])
    assert acquire_url(URL, writer, work_directory=tmp_path, runner=tools).format_id == "140"


@pytest.mark.parametrize("case", ["dub-only", "video-only", "ambiguous", "changed-format", "missing-source",
                                  "bad-duration", "tool-failure", "invalid-provenance"])
def test_acquisition_refusals_are_typed(tmp_path, writer, case):
    tools = FakeTools()
    source = tmp_path / "source.webm"
    source.write_bytes(b"source")
    if case == "dub-only":
        tools.formats = [audio_format("251", "opus", original=False)]
    elif case == "video-only":
        tools.formats[0]["vcodec"] = "vp9"
    elif case == "ambiguous":
        tools.formats = [audio_format("a", "opus"), audio_format("b", "opus", language="es")]
        for fmt in tools.formats:
            fmt.pop("format_note")
            fmt.pop("language_preference")
    elif case == "changed-format":
        tools.actual_override = {"format_id": "dub"}
    elif case == "missing-source":
        source.unlink()
    elif case == "bad-duration":
        tools.duration = "NaN"
    elif case == "tool-failure":
        tools.failed_tool = "ffprobe"
    with pytest.raises(ProviderFailure) as exc:
        if case in ("dub-only", "video-only", "ambiguous", "changed-format"):
            acquire_url(URL, writer, work_directory=tmp_path, runner=tools)
        else:
            provenance = SuppliedProvenance(b'{} {}') if case == "invalid-provenance" else None
            acquire_local(source, writer, provenance=provenance, runner=tools)
    assert exc.value.problem.code is ErrorCode.INVALID_REQUEST
    assert exc.value.problem.field
    assert exc.value.problem.recovery
