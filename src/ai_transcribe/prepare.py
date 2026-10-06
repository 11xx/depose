"""Prepared Opus and reference PCM with explicit source clocks and retention."""
from __future__ import annotations

import re
import shutil
import tempfile
import wave
from dataclasses import dataclass, field
from pathlib import Path

from .acquire import AcquiredMedia, _extension, probe_media
from .domain import (EvidenceRecord, IdKind, OpaqueId, Processing, Producer,
                     Reference, SampleClock, Status, json_bytes)
from .evidence import EvidenceWriter
from .stage_tools import (ByteObservation, Runner, identity, import_file, invalid,
                          observe, published, record, run, subprocess_runner)

PRODUCER = Producer("ai-transcribe.prepare", "1")
SAMPLE_RATE = 16000
_FRAME = re.compile(r"Parsed_ashowinfo[^\n]*? n:(\d+) pts:(-?\d+) pts_time:\S+[^\n]*?"
                    r"rate:(\d+) nb_samples:(\d+)")


@dataclass(frozen=True)
class PreparedAudio:
    path: Path
    content: ByteObservation
    samples: int
    sample_rate: int
    clock: SampleClock
    record: Reference
    pcm: Reference | None
    retained_audio: Reference | None
    retained_record: Reference
    retained_content: ByteObservation
    _temporary: Path | None = field(default=None, repr=False, compare=False)

    @property
    def duration(self) -> float:
        return self.samples / self.sample_rate

    def close(self):
        if self._temporary is not None:
            shutil.rmtree(self._temporary, ignore_errors=True)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def _decode_reports(stderr: bytes) -> tuple[SampleClock, int, list[str], dict]:
    text = stderr.decode("utf-8", errors="replace")
    frames = [tuple(map(int, match)) for match in _FRAME.findall(text)]
    if not frames:
        raise invalid("clock", "ffmpeg did not report decoded audio timestamps")
    first_pts, sample_rate = frames[0][1:3]
    samples = 0
    runs = []
    for index, (number, pts, rate, count) in enumerate(frames):
        if (number != index or rate != sample_rate or rate <= 0 or count <= 0
                or abs(pts - first_pts - samples) > 1):
            raise invalid("clock", "Decoded audio requires a continuous sample clock")
        correction = pts - first_pts - samples
        if runs and runs[-1][1:] == [count, correction]:
            runs[-1][0] += 1
        else:
            runs.append([1, count, correction])
        samples += count
    reports = list(dict.fromkeys(line for line in text.splitlines()
               if re.search(r"\b(?:skip|discard|padding|priming|delay)\b", line, re.I)
               and not line.startswith("Reading option")))
    evidence = {"schema": "ai-transcribe-ffmpeg-clock/1", "first_pts": first_pts,
                "sample_rate": sample_rate, "frames": len(frames), "samples": samples,
                "frame_runs": runs, "padding_priming_reports": reports}
    return SampleClock(first_pts / sample_rate, 1 / sample_rate), samples, reports, evidence


def _wav_samples(path: Path) -> int:
    try:
        with wave.open(str(path), "rb") as reader:
            if (reader.getcomptype() != "NONE" or reader.getnchannels() != 1
                    or reader.getsampwidth() != 2 or reader.getframerate() != SAMPLE_RATE):
                raise ValueError("incorrect reference format")
            samples, remaining = reader.getnframes(), reader.getnframes()
            while remaining:
                count = min(remaining, SAMPLE_RATE * 60)
                if len(reader.readframes(count)) != count * 2:
                    raise ValueError("truncated reference audio")
                remaining -= count
            if samples <= 0:
                raise ValueError("empty reference audio")
            return samples
    except (OSError, ValueError, EOFError, wave.Error) as exc:
        raise invalid("reference_pcm", "Reference audio must be complete 16-bit mono PCM WAV at 16000 Hz") from exc


def _ffmpeg(source: Path, output: Path, filters: str, codec_args: list[str]) -> list[str]:
    return ["ffmpeg", "-hide_banner", "-loglevel", "debug", "-nostdin", "-n", "-copyts",
            "-i", str(source), "-map", "0:a:0", "-vn", "-sn", "-dn", "-map_metadata", "-1",
            "-af", filters, *codec_args, str(output)]


def prepare_audio(acquired: AcquiredMedia, writer: EvidenceWriter, *, work_directory: Path,
                  retain_pcm: bool = False, retain_audio: bool = False, opus_kbps: int = 64,
                  runner: Runner = subprocess_runner) -> PreparedAudio:
    if type(opus_kbps) is not int or not 1 <= opus_kbps <= 64:
        raise invalid("opus_kbps", "Retained Opus bitrate must be an integer from 1 to 64 kbps")
    if observe(acquired.path) != acquired.facts.content:
        raise invalid("source", "Acquired media digest differs before preparation")
    ffmpeg = identity(runner, "ffmpeg")
    temporary = None
    try:
        temporary = Path(tempfile.mkdtemp(prefix="prepare-", dir=work_directory)).absolute()
        source_offset = 0.0
        audio_only = all(stream.get("codec_type") == "audio" for stream in acquired.facts.streams)
        if acquired.facts.codec == "opus" and audio_only:
            retained = acquired.source or (import_file(writer, acquired.path, acquired.facts.content,
                                                       extension=_extension(acquired.path),
                                                       role="retained-audio") if retain_audio else None)
            retained_path = writer.directory.absolute() / retained.path if retained else acquired.path
            retained_content = acquired.facts.content
            retained_record = record(writer, EvidenceRecord(OpaqueId.mint(IdKind.RECORD), "retained-audio",
                PRODUCER, {"policy": "native-opus", "verbatim": True}, Status(Processing.SUCCEEDED),
                tuple(ref for ref in (acquired.record, retained) if ref), {"content": retained_content.to_dict(), "derived": False}))
        elif acquired.facts.codec == "opus":
            output = temporary / "retained.mka"
            argv = ["ffmpeg", "-hide_banner", "-loglevel", "warning", "-nostdin", "-n", "-copyts",
                    "-i", str(acquired.path), "-map", "0:a:0", "-vn", "-sn", "-dn", "-map_metadata", "-1",
                    "-bitexact", "-fflags", "+bitexact", "-c:a", "copy", "-avoid_negative_ts", "disabled", str(output)]
            result = run(runner, argv)
            log = published(writer.add_bytes(result.stderr, extension="txt", role="ffmpeg-remux-log"), "ffmpeg")
            facts = probe_media(output, writer, runner=runner)
            if facts.codec != "opus" or any(stream.get("codec_type") != "audio" for stream in facts.streams):
                raise invalid("retained_audio", "ffmpeg must remux audio-only Opus")
            retained_content = facts.content
            retained = import_file(writer, output, retained_content, extension="mka", role="retained-audio") if retain_audio else None
            retained_path = writer.directory.absolute() / retained.path if retained else output
            retained_record = record(writer, EvidenceRecord(OpaqueId.mint(IdKind.RECORD), "retained-audio",
                ffmpeg, {"policy": "opus-remux", "argv": argv, "audio_codec": "copy",
                         "timestamp_policy": "preserve-source"}, Status(Processing.SUCCEEDED),
                tuple(ref for ref in (acquired.record, retained, log, facts.probe_output) if ref),
                {"derived": True, "input": acquired.facts.content.to_dict(), "output": retained_content.to_dict(),
                 "source_format_id": acquired.format_id, "source_container": acquired.facts.container}))
            if retained:
                output.unlink()
        else:
            output = temporary / "retained.opus"
            filters = "aresample=48000,ashowinfo,asetpts=PTS-STARTPTS"
            argv = _ffmpeg(acquired.path, output, filters, ["-bitexact", "-flags:a", "+bitexact", "-c:a", "libopus", "-b:a", f"{opus_kbps}k"])
            result = run(runner, argv)
            source_clock, _, reports, diagnostics = _decode_reports(result.stderr)
            source_offset = source_clock.offset
            log = published(writer.add_bytes(json_bytes(diagnostics), extension="json", role="ffmpeg-transcode-log"), "ffmpeg")
            facts = probe_media(output, writer, runner=runner)
            if facts.codec != "opus" or any(stream.get("codec_type") == "video" for stream in facts.streams):
                raise invalid("retained_audio", "ffmpeg must produce audio-only Opus")
            retained_content = facts.content
            retained = import_file(writer, output, retained_content, extension="opus", role="retained-audio") if retain_audio else None
            retained_path = writer.directory.absolute() / retained.path if retained else output
            retained_record = record(writer, EvidenceRecord(OpaqueId.mint(IdKind.RECORD), "retained-audio",
                ffmpeg, {"policy": "opus-transcode", "opus_kbps": opus_kbps, "argv": argv, "filters": filters},
                Status(Processing.SUCCEEDED), tuple(ref for ref in (acquired.record, retained, log, facts.probe_output) if ref),
                {"derived": True, "input": acquired.facts.content.to_dict(), "output": retained_content.to_dict(),
                 "source_format_id": acquired.format_id, "source_container": acquired.facts.container,
                 "source_clock": source_clock.to_dict(), "padding_priming_reports": reports}))
            if retained:
                output.unlink()
        path = temporary / "reference.wav"
        filters = "aformat=sample_fmts=s16:channel_layouts=mono,aresample=16000,ashowinfo,asetpts=PTS-STARTPTS"
        argv = _ffmpeg(retained_path, path, filters, ["-c:a", "pcm_s16le", "-ar", "16000", "-ac", "1"])
        result = run(runner, argv)
        decoded_clock, reported_samples, reports, diagnostics = _decode_reports(result.stderr)
        clock = SampleClock(source_offset + decoded_clock.offset, decoded_clock.rate)
        samples = _wav_samples(path)
        if reported_samples != samples or clock.rate != 1 / SAMPLE_RATE:
            raise invalid("clock", "Decoded timestamps and reference WAV samples disagree")
        content = observe(path)
        pcm = import_file(writer, path, content, extension="wav", role="reference-pcm") if retain_pcm else None
        log = published(writer.add_bytes(json_bytes(diagnostics), extension="json", role="ffmpeg-reference-log"), "ffmpeg")
        reference = record(writer, EvidenceRecord(OpaqueId.mint(IdKind.RECORD), "preparation", ffmpeg,
            {"retain_pcm": retain_pcm, "retain_source": retain_audio, "argv": argv, "filters": filters}, Status(Processing.SUCCEEDED),
            tuple(ref for ref in (acquired.record, retained_record, retained, log, pcm) if ref),
            {"derived": True, "input": retained_content.to_dict(), "output": content.to_dict(),
             "sample_rate": SAMPLE_RATE, "channels": 1, "bits_per_sample": 16, "samples": samples,
             "clock": clock.to_dict(), "clock_basis": "source-audio-presentation-timestamps",
             "retained_audio_offset": decoded_clock.offset, "source_offset": source_offset,
             "padding_priming_reports": reports, "pcm": pcm.to_dict() if pcm else None}))
        if observe(acquired.path) != acquired.facts.content or observe(retained_path) != retained_content:
            raise invalid("source", "Media changed during preparation")
        if pcm is not None:
            shutil.rmtree(temporary)
            temporary = None
            path = writer.directory.absolute() / pcm.path
        return PreparedAudio(path, content, samples, SAMPLE_RATE, clock, reference, pcm, retained,
                             retained_record, retained_content, temporary)
    except OSError as exc:
        if temporary is not None:
            shutil.rmtree(temporary, ignore_errors=True)
        raise invalid("prepare", "Preparation requires readable media and a writable work directory") from exc
    except BaseException:
        if temporary is not None:
            shutil.rmtree(temporary, ignore_errors=True)
        raise
