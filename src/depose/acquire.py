"""Whole-file local observations and native audio URL acquisition."""
from __future__ import annotations

import math
import re
import shutil
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from .pipeline.effects import publish_bytes, publish_file, record_to
from .domain import (EvidenceRecord, IdKind, OpaqueId, Producer, Processing,
                     Reference, Status, Wire, absent_when_none)
from .custody import subject
from .stage_tools import (ByteObservation, Runner, identity, invalid,
                          json_object, observe, run, subprocess_runner)

PRODUCER = Producer("ai-transcribe.acquire", "1")


@dataclass(frozen=True)
class MediaFacts(Wire):
    content: ByteObservation
    duration: float
    container: str
    audio_stream: dict[str, Any]
    streams: tuple[dict[str, Any], ...]
    probe: Producer
    probe_argv: tuple[str, ...]
    probe_output: Reference | None
    duration_source: str = "format"
    duration_packets: dict[str, Any] | None = None
    major_brand: str | None = absent_when_none()

    @property
    def codec(self) -> str:
        return self.audio_stream["codec_name"]


@dataclass(frozen=True)
class SuppliedProvenance:
    info_json: bytes
    yt_dlp_version: str | None = None
    format_id: str | None = None


@dataclass(frozen=True)
class AcquiredMedia:
    id: OpaqueId
    path: Path
    facts: MediaFacts
    record: Reference
    source: Reference | None
    info_json: Reference | None
    format_id: str | None
    observation: EvidenceRecord
    source_metadata: dict
    probe: dict


def _positive_seconds(value: Any) -> float | None:
    try:
        seconds = float(value)
    except (TypeError, ValueError):
        return None
    return seconds if math.isfinite(seconds) and seconds > 0 else None


def _packet_duration(runner: Runner, path: Path, audio: dict[str, Any]) -> tuple[float, dict[str, Any]]:
    """Span of the audio stream's packets: the latest packet end minus the earliest packet start."""
    argv = ["ffprobe", "-v", "error", "-select_streams", str(int(audio["index"])),
            "-show_entries", "packet=pts,duration", "-of", "csv=p=0", str(path)]
    lines = run(runner, argv).stdout.decode("utf-8").split()
    starts, ends = [], []
    for line in lines:
        pts, duration = line.split(",")
        if pts != "N/A":
            starts.append(int(pts))
            ends.append(int(pts) + (int(duration) if duration != "N/A" else 0))
    if not starts:
        raise ValueError("no timed packets")
    time_base = Fraction(audio["time_base"])
    first, end = min(starts), max(ends)
    return float((end - first) * time_base), {"argv": argv, "time_base": str(time_base), "packets": len(lines),
                                               "first_pts": first, "end_pts": end}


def probe_media_stage(path: Path, *, runner: Runner = subprocess_runner):
    """Observe container, streams and duration without decoding.

    Duration comes from the container, else the audio stream, else the audio
    packet timestamps, as in browser MediaRecorder WebM without a Duration
    element; `duration_source` names which one.
    """
    content = observe(path)
    producer = identity(runner, "ffprobe")
    argv = ["ffprobe", "-v", "error", "-show_format", "-show_streams", "-of", "json", str(path)]
    output = run(runner, argv).stdout
    value = json_object(output, "ffprobe")
    try:
        streams = tuple(value["streams"])
        if any(not isinstance(stream, dict) for stream in streams):
            raise ValueError("invalid streams")
        audio = next(stream for stream in streams if stream["codec_type"] == "audio")
        container = value["format"]["format_name"]
        if not container or not audio.get("codec_name"):
            raise ValueError("missing media facts")
        packets = None
        for source, seconds in (("format", value["format"].get("duration")), ("stream", audio.get("duration"))):
            duration = _positive_seconds(seconds)
            if duration is not None:
                break
        else:
            source = "packets"
            duration, packets = _packet_duration(runner, path, audio)
            if _positive_seconds(duration) is None:
                raise ValueError("packets span no time")
    except (KeyError, TypeError, ValueError, ZeroDivisionError, StopIteration, UnicodeError) as exc:
        raise invalid("ffprobe", "Media requires an audio stream, container and positive finite duration") from exc
    if observe(path) != content:
        raise invalid("source", "Media changed during probing")
    reference = (yield from publish_bytes(output, extension="json", role="ffprobe-observation", field="ffprobe"))
    tags = value["format"].get("tags")
    brand = tags.get("major_brand") if isinstance(tags, dict) else None
    return MediaFacts(content, duration, container, audio, streams, producer, tuple(argv), reference, source, packets,
                      major_brand=brand if isinstance(brand, str) and len(brand) == 4 else None), value


def _extension(path: Path) -> str:
    extension = path.suffix.lower().lstrip(".")
    return extension if re.fullmatch(r"[a-z0-9]{1,12}", extension) else "bin"


def acquire_local_stage(path: Path, *, provenance: SuppliedProvenance | None = None,
                  retain_source: bool = False, runner: Runner = subprocess_runner,
                  pcm_facts: MediaFacts | None = None) -> AcquiredMedia:
    path = Path(path).absolute()
    if pcm_facts is None:
        facts, probe = yield from probe_media_stage(path, runner=runner)
    else:
        if observe(path) != pcm_facts.content:
            raise invalid("source", "Recording differs from the validated PCM upload")
        facts, probe = pcm_facts, {}
    source = None
    if retain_source:
        saved = yield from publish_file(path, extension=_extension(path), role="acquired-media", expected=facts.content)
        source = saved.reference
    info = None
    supplied = None
    metadata = {}
    if provenance is not None:
        metadata = json_object(provenance.info_json, "info_json")
        info = (yield from publish_bytes(provenance.info_json, extension="json", role="supplier-info-json", field="info_json"))
        supplied = {"assertion": "supplier-asserted", "info_json": info.to_dict(),
                    "yt_dlp_version": provenance.yt_dlp_version, "format_id": provenance.format_id}
    identifier = OpaqueId.mint(IdKind.ACQUISITION)
    observation = EvidenceRecord(identifier, "acquisition", PRODUCER,
        {"source_type": "local", "local_path": str(path), "retain_source": retain_source}, Status(Processing.SUCCEEDED),
        tuple(item for item in (facts.probe_output, source, info) if item is not None),
        {"observation": facts.to_dict(), "captured_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
         "custody_subject": subject(facts.content), "provenance": supplied})
    reference = yield from record_to(observation)
    return AcquiredMedia(identifier, saved.path if source else path, facts, reference, source, info,
                         provenance.format_id if provenance else None, observation, metadata, probe)


def _original(fmt: dict) -> bool:
    return (fmt.get("language_preference") == 10
            or bool(re.search(r"\boriginal\b", str(fmt.get("format_note", "")), re.I)))


def _dub(fmt: dict) -> bool:
    return bool(re.search(r"\b(?:dubbed|dub|auto-dubbed|audio description)\b",
                          str(fmt.get("format_note", "")), re.I))


def select_audio(metadata: dict) -> dict:
    formats = metadata.get("formats", [])
    if not isinstance(formats, list) or any(not isinstance(fmt, dict) for fmt in formats):
        raise invalid("formats", "Expected a list of media formats")
    audio = [fmt for fmt in formats if fmt.get("vcodec") == "none"
             and fmt.get("acodec") not in (None, "none") and not fmt.get("has_drm") and not _dub(fmt)]
    originals = [fmt for fmt in formats if _original(fmt)]
    if originals:
        languages = {fmt.get("language") for fmt in originals if fmt.get("language")}
        audio = [fmt for fmt in audio if _original(fmt) or fmt.get("language") in languages]
    elif metadata.get("original_language") or metadata.get("language"):
        language = metadata.get("original_language") or metadata["language"]
        audio = [fmt for fmt in audio if fmt.get("language") in (None, language)]
    elif len({fmt.get("language") for fmt in audio if fmt.get("language")}) > 1:
        raise invalid("formats", "Multiple audio languages require an original-language marker")
    opus = [fmt for fmt in audio if fmt.get("acodec", "").lower() == "opus"]
    candidates = opus or audio
    if not candidates:
        raise invalid("formats", "No eligible original audio-only format is offered")
    selected = candidates[-1]  # yt-dlp orders formats from worst to best.
    if not isinstance(selected.get("format_id"), str) or not re.fullmatch(r"[\w.-]+", selected["format_id"]):
        raise invalid("format_id", "Selected audio requires an unambiguous format ID")
    return selected


def acquire_url_stage(url: str, *, work_directory: Path,
                runner: Runner = subprocess_runner, cookies_from_browser: str | None = None, retain_source: bool = False,
                preserve_on_failure: bool = False) -> AcquiredMedia:
    parsed = urlparse(url)
    if parsed.scheme not in ("https", "http") or not parsed.netloc:
        raise invalid("source", "URL acquisition requires an HTTP or HTTPS URL")
    downloader, ffmpeg = identity(runner, "yt-dlp"), identity(runner, "ffmpeg")
    cookie_args = ["--cookies-from-browser", cookies_from_browser] if cookies_from_browser else []
    metadata_argv = ["yt-dlp", "--ignore-config", "--no-playlist", "--dump-single-json", *cookie_args, "--", url]
    metadata_bytes = run(runner, metadata_argv).stdout
    selected = select_audio(json_object(metadata_bytes, "metadata"))
    format_id = selected["format_id"]
    directory = Path(tempfile.mkdtemp(prefix="acquire-", dir=work_directory)).absolute()
    keep_download = False
    try:
        argv = ["yt-dlp", "--ignore-config", "--no-playlist", "--no-simulate", "--no-overwrites",
                "--fixup", "never", "--write-info-json", "--no-clean-info-json", "-f", format_id,
                "-o", str(directory / "source.%(ext)s"), "--print", "after_move:filepath", *cookie_args, "--", url]
        result = run(runner, argv)
        paths = result.stdout.decode("utf-8").splitlines()
        if len(paths) != 1:
            raise invalid("download", "Acquisition must produce exactly one audio file")
        path = Path(paths[0]).absolute()
        if path.parent != directory or path.is_symlink() or not path.name.startswith("source."):
            raise invalid("download", "Downloader output must be a contained audio file")
        info_path = directory / "source.info.json"
        if info_path.is_symlink():
            raise invalid("info_json", "Downloader info JSON must be a regular file")
        info_bytes = info_path.read_bytes()
        actual = json_object(info_bytes, "info_json")
        if (actual.get("format_id") != format_id or actual.get("vcodec") != "none"
                or actual.get("acodec") != selected["acodec"] or _dub(actual)
                or (selected.get("language") and actual.get("language") != selected["language"])):
            raise invalid("download", "Actual download does not match the selected audio format")
        facts, probe = yield from probe_media_stage(path, runner=runner)
        if any(stream.get("codec_type") == "video" for stream in facts.streams):
            raise invalid("download", "Downloaded media must be audio-only")
        saved = (yield from publish_file(path, extension=_extension(path), role="acquired-media", expected=facts.content)) if retain_source else None
        source = saved.reference if saved else None
        info = (yield from publish_bytes(info_bytes, extension="json", role="download-info-json", field="info_json"))
        selection = (yield from publish_bytes(metadata_bytes, extension="json", role="format-selection-info", field="metadata"))
        identifier = OpaqueId.mint(IdKind.ACQUISITION)
        observation = EvidenceRecord(identifier, "acquisition", PRODUCER,
            {"source_type": "url", "url": url, "metadata_argv": metadata_argv, "download_argv": argv,
             "format_policy": "original-audio-native-opus-else-best", "retain_source": retain_source},
            Status(Processing.SUCCEEDED), tuple(ref for ref in (facts.probe_output, source, info, selection) if ref),
            {"observation": facts.to_dict(), "captured_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
             "custody_subject": subject(facts.content), "selected_format": selected,
             "format_id": format_id, "canonical_url": actual.get("webpage_url") or url,
             "yt_dlp": downloader.to_dict(), "ffmpeg": ffmpeg.to_dict(),
             "info_json": info.to_dict(), "selection_info": selection.to_dict()})
        reference = yield from record_to(observation)
        keep_download = saved is None or saved.path == path
        return AcquiredMedia(identifier, saved.path if saved else path, facts, reference, source, info,
                             format_id, observation, actual, probe)
    except (OSError, UnicodeError) as exc:
        raise invalid("download", "Downloader did not produce readable audio and info JSON") from exc
    finally:
        if not keep_download and not preserve_on_failure:
            shutil.rmtree(directory)


def acquire_local(path, writer, **options):
    from .pipeline.retention import retain
    return retain(writer, acquire_local_stage(path, **options))


def acquire_url(url, writer, **options):
    from .pipeline.retention import retain
    return retain(writer, acquire_url_stage(url, **options))
