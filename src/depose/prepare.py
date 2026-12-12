"""Prepared Opus and reference PCM with explicit source clocks and retention."""
from __future__ import annotations

import math
import re
import shutil
import tempfile
import wave
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any

from .pipeline.effects import publish_bytes, publish_file, record_to
from .acquire import AcquiredMedia, _extension, probe_media_stage
from .domain import (EvidenceRecord, IdKind, OpaqueId, Processing, Producer,
                     Reference, SampleClock, Status, json_bytes)
from .stage_tools import (ByteObservation, Runner, identity, invalid,
                          observe, run, subprocess_runner)

PRODUCER = Producer("ai-transcribe.prepare", "1")
SAMPLE_RATE = 16000
# Browser capture stamps packets milliseconds off their sample count: Chromium
# MediaRecorder fed through Web Audio sits up to 5 ms off its 60 ms packet grid.
JITTER_SECONDS = 0.02
# A hole longer than this is a damaged recording, not a capture start-up delay.
MAX_GAP_SECONDS = 10
_FRAME = re.compile(r"Parsed_ashowinfo[^\n]*? n:(\d+) pts:(-?\d+) pts_time:\S+[^\n]*?"
                    r"rate:(\d+) nb_samples:(\d+)")
_COMPENSATION = re.compile(r"\[SWR @ [^\]\n]*\] (?:adding (\d+) audio samples of silence|discarding (\d+) audio samples)")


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

    retained_observation: EvidenceRecord | None = None
    retained_probe: dict | None = None
    retained_probe_ref: Reference | None = None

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


def clock_tolerance(stream: dict[str, Any], sample_rate: int) -> int:
    """Samples a decoded frame may deviate from its timestamp before it is a gap or overlap.

    The larger of the stream's timestamp resolution and the capture jitter
    allowance, at least one sample.
    """
    try:
        resolution = math.ceil(max(Fraction(stream["time_base"]), 0) * sample_rate)
    except (KeyError, TypeError, ValueError, ZeroDivisionError):
        resolution = 1
    return max(1, resolution, round(JITTER_SECONDS * sample_rate))


def clock_filters(sample_rate: int, tolerance: int) -> str:
    """Resample, report source frames, then place audio at its timestamps.

    The second `aresample` fills a forward gap with silence and trims a backward
    overlap once the deviation exceeds the tolerance; smaller deviations pass.
    """
    threshold = f"{(tolerance + 0.5) / sample_rate:.9g}"
    return (f"aresample={sample_rate},ashowinfo,aresample=async=1:min_comp={threshold}:min_hard_comp={threshold},"
            "asetpts=PTS-STARTPTS")


def _decode_reports(stderr: bytes, tolerance: int = 1,
                    max_gap_seconds: float = MAX_GAP_SECONDS) -> tuple[SampleClock, int, list[str], dict]:
    text = stderr.decode("utf-8", errors="replace")
    frames, applied = [], {}
    for line in text.splitlines():
        if match := _FRAME.search(line):
            frames.append(tuple(map(int, match.groups())))
        elif match := _COMPENSATION.search(line):
            added, dropped = match.groups()
            index = len(frames) - 1
            applied[index] = applied.get(index, 0) + (int(added) if added else -int(dropped))
    if not frames:
        raise invalid("clock", "ffmpeg did not report decoded audio timestamps")
    first_pts, sample_rate = frames[0][1:3]
    max_gap = math.floor(max_gap_seconds * sample_rate) if sample_rate > 0 else 0
    source = position = pending = 0
    runs, corrections = [], []

    def emit(count):
        nonlocal position, pending
        dropped = min(pending, count)
        pending -= dropped
        position += count - dropped

    for index, (number, pts, rate, count) in enumerate(frames):
        if number != index or rate != sample_rate or rate <= 0 or count <= 0:
            raise invalid("clock", "Decoded audio requires a continuous sample clock")
        landing = position - pending
        deviation = pts - first_pts - landing
        if abs(deviation) > tolerance:
            if abs(deviation) > max_gap:
                raise invalid("clock", f"Decoded audio timestamps jump {deviation / rate:+.3f} s, "
                                       f"beyond the {max_gap_seconds:g} s gap and overlap bound")
            corrections.append({"kind": "gap" if deviation > 0 else "overlap", "frame": index,
                                "position": position, "samples": abs(deviation)})
            if deviation > 0:
                emit(deviation)
            else:
                pending -= deviation
        correction = pts - first_pts - source
        if runs and runs[-1][1:] == [count, correction]:
            runs[-1][0] += 1
        else:
            runs.append([1, count, correction])
        source += count
        emit(count)
    if applied != {c["frame"]: c["samples"] if c["kind"] == "gap" else -c["samples"] for c in corrections}:
        raise invalid("clock", "ffmpeg timeline corrections disagree with the decoded audio timestamps")
    reports = list(dict.fromkeys(line for line in text.splitlines()
               if re.search(r"\b(?:skip|discard|padding|priming|delay)\b", line, re.I)
               and not line.startswith("Reading option")))
    gaps = [c["samples"] for c in corrections if c["kind"] == "gap"]
    overlaps = [c["samples"] for c in corrections if c["kind"] == "overlap"]
    evidence = {"schema": "ai-transcribe-ffmpeg-clock/2", "first_pts": first_pts,
                "sample_rate": sample_rate, "tolerance_samples": tolerance, "max_gap_samples": max_gap,
                "frames": len(frames), "source_samples": source, "samples": position,
                "frame_runs": runs, "corrections": corrections,
                "gaps_filled": {"count": len(gaps), "samples": sum(gaps)},
                "overlaps_trimmed": {"count": len(overlaps), "samples": sum(overlaps)},
                "padding_priming_reports": reports}
    return SampleClock(first_pts / sample_rate, 1 / sample_rate), position, reports, evidence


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
            "-protocol_whitelist", "file", "-i", str(source), "-map", "0:a:0", "-vn", "-sn", "-dn", "-map_metadata", "-1",
            "-af", filters, *codec_args, str(output)]


def prepare_audio_stage(acquired: AcquiredMedia, *, work_directory: Path,
                  retain_pcm: bool = False, retain_audio: bool = False, opus_kbps: int = 64, direct_pcm: bool = False,
                  runner: Runner = subprocess_runner):
    if type(opus_kbps) is not int or not 1 <= opus_kbps <= 64:
        raise invalid("opus_kbps", "Retained Opus bitrate must be an integer from 1 to 64 kbps")
    if observe(acquired.path) != acquired.facts.content:
        raise invalid("source", "Acquired media digest differs before preparation")
    ffmpeg = identity(runner, "ffmpeg")
    temporary = None
    try:
        temporary = Path(tempfile.mkdtemp(prefix="prepare-", dir=work_directory)).absolute()
        source_offset = 0.0
        retained_probe, retained_probe_ref = acquired.probe, acquired.facts.probe_output
        audio_only = all(stream.get("codec_type") == "audio" for stream in acquired.facts.streams)
        native_opus = acquired.facts.codec == "opus" and audio_only
        if native_opus or (direct_pcm and not retain_audio):
            saved = None
            if retain_audio and acquired.source is None:
                saved = yield from publish_file(acquired.path, extension=_extension(acquired.path),
                                                role="retained-audio", expected=acquired.facts.content)
            retained = saved.reference if saved else acquired.source
            retained_path = saved.path if saved else acquired.path
            retained_content = acquired.facts.content
            retained_stream = acquired.facts.audio_stream
            retained_observation = EvidenceRecord(OpaqueId.mint(IdKind.RECORD), "retained-audio",
                PRODUCER, {"policy": "native-opus" if native_opus else "native-source", "verbatim": True}, Status(Processing.SUCCEEDED),
                tuple(ref for ref in (acquired.record, retained) if ref), {"content": retained_content.to_dict(), "derived": False})
            yield from record_to(retained_observation)
        elif acquired.facts.codec == "opus":
            output = temporary / "retained.mka"
            argv = ["ffmpeg", "-hide_banner", "-loglevel", "warning", "-nostdin", "-n", "-copyts",
                    "-protocol_whitelist", "file", "-i", str(acquired.path), "-map", "0:a:0", "-vn", "-sn", "-dn", "-map_metadata", "-1",
                    "-bitexact", "-fflags", "+bitexact", "-c:a", "copy", "-avoid_negative_ts", "disabled", str(output)]
            result = run(runner, argv)
            log = (yield from publish_bytes(result.stderr, extension="txt", role="ffmpeg-remux-log", field="ffmpeg"))
            facts, retained_probe = yield from probe_media_stage(output, runner=runner)
            retained_probe_ref = facts.probe_output
            if facts.codec != "opus" or any(stream.get("codec_type") != "audio" for stream in facts.streams):
                raise invalid("retained_audio", "ffmpeg must remux audio-only Opus")
            retained_content = facts.content
            retained_stream = facts.audio_stream
            saved = (yield from publish_file(output, extension="mka", role="retained-audio", expected=retained_content)) if retain_audio else None
            retained = saved.reference if saved else None
            retained_path = saved.path if saved else output
            retained_observation = EvidenceRecord(OpaqueId.mint(IdKind.RECORD), "retained-audio",
                ffmpeg, {"policy": "opus-remux", "argv": argv, "audio_codec": "copy",
                         "timestamp_policy": "preserve-source"}, Status(Processing.SUCCEEDED),
                tuple(ref for ref in (acquired.record, retained, log, facts.probe_output) if ref),
                {"derived": True, "input": acquired.facts.content.to_dict(), "output": retained_content.to_dict(),
                 "source_format_id": acquired.format_id, "source_container": acquired.facts.container})
            yield from record_to(retained_observation)
            if retained_path != output:
                output.unlink()
        else:
            output = temporary / "retained.opus"
            tolerance = clock_tolerance(acquired.facts.audio_stream, 48000)
            filters = clock_filters(48000, tolerance)
            argv = _ffmpeg(acquired.path, output, filters, ["-bitexact", "-flags:a", "+bitexact", "-c:a", "libopus", "-b:a", f"{opus_kbps}k"])
            result = run(runner, argv)
            source_clock, _, reports, diagnostics = _decode_reports(result.stderr, tolerance)
            source_offset = source_clock.offset
            log = (yield from publish_bytes(json_bytes(diagnostics), extension="json", role="ffmpeg-transcode-log", field="ffmpeg"))
            facts, retained_probe = yield from probe_media_stage(output, runner=runner)
            retained_probe_ref = facts.probe_output
            if facts.codec != "opus" or any(stream.get("codec_type") == "video" for stream in facts.streams):
                raise invalid("retained_audio", "ffmpeg must produce audio-only Opus")
            retained_content = facts.content
            retained_stream = facts.audio_stream
            saved = (yield from publish_file(output, extension="opus", role="retained-audio", expected=retained_content)) if retain_audio else None
            retained = saved.reference if saved else None
            retained_path = saved.path if saved else output
            retained_observation = EvidenceRecord(OpaqueId.mint(IdKind.RECORD), "retained-audio",
                ffmpeg, {"policy": "opus-transcode", "opus_kbps": opus_kbps, "argv": argv, "filters": filters},
                Status(Processing.SUCCEEDED), tuple(ref for ref in (acquired.record, retained, log, facts.probe_output) if ref),
                {"derived": True, "input": acquired.facts.content.to_dict(), "output": retained_content.to_dict(),
                 "source_format_id": acquired.format_id, "source_container": acquired.facts.container,
                 "source_clock": source_clock.to_dict(), "padding_priming_reports": reports})
            yield from record_to(retained_observation)
            if retained_path != output:
                output.unlink()
        retained_record = Reference(f"records/{retained_observation.id}.json")
        path = temporary / "reference.wav"
        tolerance = clock_tolerance(retained_stream, SAMPLE_RATE)
        filters = "aformat=sample_fmts=s16:channel_layouts=mono," + clock_filters(SAMPLE_RATE, tolerance)
        argv = _ffmpeg(retained_path, path, filters, ["-c:a", "pcm_s16le", "-ar", "16000", "-ac", "1"])
        result = run(runner, argv)
        decoded_clock, reported_samples, reports, diagnostics = _decode_reports(result.stderr, tolerance)
        clock = SampleClock(source_offset + decoded_clock.offset, decoded_clock.rate)
        samples = _wav_samples(path)
        if reported_samples != samples or clock.rate != 1 / SAMPLE_RATE:
            raise invalid("clock", "Decoded timestamps and reference WAV samples disagree")
        content = observe(path)
        saved_pcm = (yield from publish_file(path, extension="wav", role="reference-pcm", expected=content)) if retain_pcm else None
        pcm = saved_pcm.reference if saved_pcm else None
        log = (yield from publish_bytes(json_bytes(diagnostics), extension="json", role="ffmpeg-reference-log", field="ffmpeg"))
        reference = yield from record_to(EvidenceRecord(OpaqueId.mint(IdKind.RECORD), "preparation", ffmpeg,
            {"retain_pcm": retain_pcm, "retain_source": retain_audio, "argv": argv, "filters": filters}, Status(Processing.SUCCEEDED),
            tuple(ref for ref in (acquired.record, retained_record, retained, log, pcm) if ref),
            {"derived": True, "input": retained_content.to_dict(), "output": content.to_dict(),
             "sample_rate": SAMPLE_RATE, "channels": 1, "bits_per_sample": 16, "samples": samples,
             "clock": clock.to_dict(), "clock_basis": "source-audio-presentation-timestamps",
             "retained_audio_offset": decoded_clock.offset, "source_offset": source_offset,
             "padding_priming_reports": reports, "pcm": pcm.to_dict() if pcm else None}))
        if observe(acquired.path) != acquired.facts.content or observe(retained_path) != retained_content:
            raise invalid("source", "Media changed during preparation")
        if saved_pcm is not None and saved_pcm.path != path:
            shutil.rmtree(temporary)
            temporary = None
            path = saved_pcm.path
        return PreparedAudio(path, content, samples, SAMPLE_RATE, clock, reference, pcm, retained,
                             retained_record, retained_content, temporary, retained_observation, retained_probe, retained_probe_ref)
    except OSError as exc:
        if temporary is not None:
            shutil.rmtree(temporary, ignore_errors=True)
        raise invalid("prepare", "Preparation requires readable media and a writable work directory") from exc
    except BaseException:
        if temporary is not None:
            shutil.rmtree(temporary, ignore_errors=True)
        raise


def prepare_audio(acquired, writer, **options):
    from .pipeline.retention import retain
    return retain(writer, prepare_audio_stage(acquired, **options))
