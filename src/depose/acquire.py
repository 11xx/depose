"""Whole-file local observations and native audio URL acquisition."""
from __future__ import annotations

import ctypes
import fcntl
import math
import os
import re
import shutil
import stat
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import copy_context
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from .pipeline.effects import publish_bytes, publish_file, record_to
from .domain import (EvidenceRecord, IdKind, OpaqueId, Producer, Processing,
                     ProviderFailure, Reference, Sha256, Status, Wire, absent_when_none)
from .custody import subject
from .ogg_serial import _CRC
from .stage_tools import (ByteObservation, Runner, execute_tool, identity, invalid,
                          json_object, observe, run, subprocess_runner)
from .yt_dlp import format_tool_failure, maybe_update_on_failure

PRODUCER = Producer("ai-transcribe.acquire", "1")
_CHECKED_COPY_LIMIT = 512 * 1024
# Linux UAPI values for Python builds without the memfd bindings.
_MEMFD_FLAGS = 0x0001 | 0x0002  # MFD_CLOEXEC | MFD_ALLOW_SEALING
_F_ADD_SEALS = 1033
_IMMUTABLE_SEALS = 0x000F  # F_SEAL_SEAL | F_SEAL_SHRINK | F_SEAL_GROW | F_SEAL_WRITE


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
    argv = ["ffprobe", "-v", "error", "-protocol_whitelist", "file", "-select_streams", str(int(audio["index"])),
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


_DISALLOWED_FORMATS = frozenset({
    "hls", "applehttp", "dash", "concat", "sdp", "rtsp", "rtp", "rtmp", "rtmps", "rtmpt", "rtmpte", "rtmpts",
})


def _probe(path, content, runner, *, program_version=False):
    argv = ["ffprobe", "-v", "error", "-protocol_whitelist", "file",
            "-show_format", "-show_streams", "-of", "json", str(path)]
    if program_version:
        argv.insert(3, "-show_program_version")
        try:
            output = run(runner, argv).stdout
        except ProviderFailure:
            return _probe(path, content, runner)
    else:
        producer = identity(runner, "ffprobe")
        output = run(runner, argv).stdout
    value = json_object(output, "ffprobe")
    if program_version:
        program = value.get("program_version")
        version = program.get("version") if isinstance(program, dict) else None
        producer = Producer("ffprobe", version) if isinstance(version, str) and version else identity(runner, "ffprobe")
    try:
        streams = tuple(value["streams"])
        if any(not isinstance(stream, dict) for stream in streams):
            raise ValueError("invalid streams")
        audio = next(stream for stream in streams if stream["codec_type"] == "audio")
        container = value["format"]["format_name"]
        if not container or not audio.get("codec_name"):
            raise ValueError("missing media facts")
        if {part.strip().lower() for part in str(container).split(",") if part.strip()} & _DISALLOWED_FORMATS:
            raise ValueError("disallowed external-reference format")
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
    tags = value["format"].get("tags")
    brand = tags.get("major_brand") if isinstance(tags, dict) else None
    facts = MediaFacts(content, duration, container, audio, streams, producer, tuple(argv), None, source, packets,
                       major_brand=brand if isinstance(brand, str) and len(brand) == 4 else None)
    return facts, value, output


def _validate_ogg(data):
    """Check page framing and checksums, including the end of each logical stream."""
    offset, sequences = 0, {}
    while offset < len(data):
        header = data[offset:offset + 27]
        if len(header) != 27 or header[:5] != b"OggS\0":
            break
        flags = header[5]
        serial = header[14:18]
        sequence = int.from_bytes(header[18:22], "little")
        if flags & ~7 or sequence != sequences.get(serial, 0) or bool(flags & 2) != (sequence == 0):
            break
        table_end = offset + 27 + header[26]
        end = table_end + sum(data[offset + 27:table_end])
        if end > len(data):
            break
        crc = 0
        for byte in header[:22] + b"\0" * 4 + data[offset + 26:end]:
            crc = ((crc << 8) & 0xFFFFFFFF) ^ _CRC[(crc >> 24) ^ byte]
        if crc != int.from_bytes(header[22:26], "little"):
            break
        sequences[serial] = None if flags & 4 else sequence + 1
        offset = end
    if offset != len(data) or any(next_page is not None for next_page in sequences.values()):
        raise invalid("source", "The recording contains incomplete or damaged Ogg pages")


@contextmanager
def _sealed_copy(data):
    """Give both tools a seekable view of the same bytes for their entire run."""
    fd = None
    try:
        try:
            fd = _memfd()
            if os.write(fd, data) != len(data):
                raise OSError("incomplete media snapshot")
            fcntl.fcntl(fd, _F_ADD_SEALS, _IMMUTABLE_SEALS)
            path = Path(f"/proc/{os.getpid()}/fd/{fd}")
            if not path.is_file():
                path = None
        except (AttributeError, OSError):
            path = None
        yield path
    finally:
        if fd is not None:
            os.close(fd)


def _memfd():
    if hasattr(os, "memfd_create"):
        return os.memfd_create("depose-opus", _MEMFD_FLAGS)
    create = ctypes.CDLL(None, use_errno=True).memfd_create
    create.argtypes = (ctypes.c_char_p, ctypes.c_uint)
    fd = create(b"depose-opus", _MEMFD_FLAGS)
    if fd < 0:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error))
    return fd


def _checked_probe(path, content, runner, check_audio):
    if content.bytes <= _CHECKED_COPY_LIMIT:
        try:
            descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
            with os.fdopen(descriptor, "rb") as media:
                if not stat.S_ISREG(os.fstat(media.fileno()).st_mode):
                    raise ValueError("expected regular media")
                data = media.read(_CHECKED_COPY_LIMIT + 1)
            if len(data) != content.bytes or Sha256.of(data) != content.sha256:
                raise ValueError("media changed during snapshot")
        except (OSError, ValueError) as exc:
            raise invalid("source", "Media must be an unchanged regular file") from exc
        if data.startswith(b"OggS"):
            _validate_ogg(data)
            with _sealed_copy(data) as snapshot:
                if snapshot is not None:
                    with ThreadPoolExecutor(max_workers=1) as pool:
                        peak = pool.submit(copy_context().run, check_audio, snapshot, runner)
                        probe = _probe(snapshot, content, runner, program_version=True)
                        peak.result()
                    return probe
    probe = _probe(path, content, runner)
    check_audio(path, runner)
    return probe


def probe_media_stage(path: Path, *, runner: Runner = subprocess_runner, check_audio=None):
    """Observe container, streams and duration, with an optional private audio check.

    Duration comes from the container, else the audio stream, else the audio
    packet timestamps, as in browser MediaRecorder WebM without a Duration
    element; `duration_source` names which one.
    """
    content = observe(path)
    facts, value, output = (_checked_probe(path, content, runner, check_audio) if check_audio
                            else _probe(path, content, runner))
    if observe(path) != content:
        raise invalid("source", "Media changed during probing")
    reference = (yield from publish_bytes(output, extension="json", role="ffprobe-observation", field="ffprobe"))
    return replace(facts, probe_output=reference), value


def _extension(path: Path) -> str:
    extension = path.suffix.lower().lstrip(".")
    return extension if re.fullmatch(r"[a-z0-9]{1,12}", extension) else "bin"


def acquire_local_stage(path: Path, *, provenance: SuppliedProvenance | None = None,
                  retain_source: bool = False, runner: Runner = subprocess_runner,
                  pcm_facts: MediaFacts | None = None, check_audio=None) -> AcquiredMedia:
    path = Path(path).absolute()
    if pcm_facts is None:
        facts, probe = yield from probe_media_stage(path, runner=runner, check_audio=check_audio)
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
                preserve_on_failure: bool = False, prefetched_metadata=None) -> AcquiredMedia:
    parsed = urlparse(url)
    if parsed.scheme not in ("https", "http") or not parsed.netloc:
        raise invalid("source", "URL acquisition requires an HTTP or HTTPS URL")
    cookie_args = ["--cookies-from-browser", cookies_from_browser] if cookies_from_browser else []
    metadata_argv = ["yt-dlp", "--ignore-config", "--no-playlist", "--dump-single-json", *cookie_args, "--", url]
    ffmpeg = None
    prefetched = prefetched_metadata
    while True:
        downloader = identity(runner, "yt-dlp")
        if ffmpeg is None:
            ffmpeg = identity(runner, "ffmpeg")
        if (prefetched is not None and prefetched.url == url
                and prefetched.cookies_from_browser == cookies_from_browser
                and list(prefetched.argv) == metadata_argv):
            metadata_bytes = prefetched.raw
        else:
            try:
                metadata_bytes = execute_tool(runner, metadata_argv).stdout
            except (OSError, subprocess.SubprocessError, ValueError) as exc:
                updated, note, observed = maybe_update_on_failure(runner, exc, version=downloader.version)
                if updated:
                    prefetched = None
                    continue
                detail = format_tool_failure(runner, exc, version=observed or downloader.version, update_note=note)
                raise invalid("tools", f"{metadata_argv[0]} could not complete the media operation{detail}") from exc
        selected = select_audio(json_object(metadata_bytes, "metadata"))
        format_id = selected["format_id"]
        directory = Path(tempfile.mkdtemp(prefix="acquire-", dir=work_directory)).absolute()
        keep_download = False
        retrying = False
        try:
            argv = ["yt-dlp", "--ignore-config", "--no-playlist", "--no-simulate", "--no-overwrites",
                    "--fixup", "never", "--write-info-json", "--no-clean-info-json", "-f", format_id,
                    "-o", str(directory / "source.%(ext)s"), "--print", "after_move:filepath", *cookie_args, "--", url]
            try:
                result = execute_tool(runner, argv)
            except (OSError, subprocess.SubprocessError, ValueError) as exc:
                updated, note, observed = maybe_update_on_failure(runner, exc, version=downloader.version)
                if updated:
                    prefetched = None
                    retrying = True
                    continue
                detail = format_tool_failure(runner, exc, version=observed or downloader.version, update_note=note)
                raise invalid("tools", f"{argv[0]} could not complete the media operation{detail}") from exc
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
            if retrying or (not keep_download and not preserve_on_failure):
                shutil.rmtree(directory)


def acquire_hold_stage(root: Path | str, subject_text: str, *, expected_archive_id: str | None = None,
                       retain_source: bool = False, runner: Runner = subprocess_runner,
                       custodian_runner=None, check_audio=None,
                       work_directory: Path | None = None, hold_pin=None) -> AcquiredMedia:
    from .mediahold import resolve_hold_subject, validate_probed_hold_media

    resolved = resolve_hold_subject(root, subject_text, expected_archive_id=expected_archive_id,
                                    invoke=custodian_runner, runner=runner,
                                    stage_dir=work_directory, pin=hold_pin)
    media_path = resolved.media_path
    facts, probe = yield from probe_media_stage(media_path, runner=runner, check_audio=check_audio)
    if facts.content != resolved.content:
        raise invalid("source.hold", "source.hold: held media changed during probing")
    validate_probed_hold_media(resolved, probe)
    source = None
    saved = None
    if retain_source:
        saved = yield from publish_file(media_path, extension=_extension(media_path),
                                        role="acquired-media", expected=facts.content)
        source = saved.reference
    info = None
    supplied = None
    metadata = dict(resolved.directory_metadata)
    if resolved.supplier_info_bytes is not None:
        metadata = json_object(resolved.supplier_info_bytes, "info_json")
        info = (yield from publish_bytes(resolved.supplier_info_bytes, extension="json",
                                         role="supplier-info-json", field="info_json"))
        supplied = {
            "assertion": "supplier-asserted",
            "info_json": info.to_dict(),
            "yt_dlp_version": resolved.yt_dlp_version,
            "format_id": resolved.format_id,
            **({"selection_artifact": resolved.selection_artifact} if resolved.selection_artifact else {}),
        }
    hold_source = {
        "custodian": "mediahold",
        "archive_id": resolved.archive_id,
        "root": str(resolved.root),
        "subject": resolved.subject,
        "acquisition_id": resolved.acquisition_id,
        "artifact_id": resolved.artifact_id,
        "role": resolved.role,
        "format_id": resolved.format_id,
        "sha256": str(resolved.content.sha256),
        "size": resolved.content.bytes,
        "locator": resolved.locator,
        "holding": resolved.holding,
        "captured_at": resolved.captured_at,
        "canonical_url": resolved.canonical_url,
        **({"selection_artifact": resolved.selection_artifact} if resolved.selection_artifact else {}),
    }
    identifier = OpaqueId.mint(IdKind.ACQUISITION)
    observation = EvidenceRecord(
        identifier, "acquisition", PRODUCER,
        {"source_type": "hold", "hold_root": str(resolved.root), "archive_id": resolved.archive_id,
         "subject": resolved.subject_text, "acquisition_id": resolved.acquisition_id,
         "artifact_id": resolved.artifact_id, "locator": resolved.locator, "retain_source": retain_source},
        Status(Processing.SUCCEEDED),
        tuple(item for item in (facts.probe_output, source, info) if item is not None),
        {"observation": facts.to_dict(),
         "captured_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
         "custody_subject": subject(facts.content),
         "hold_source": hold_source,
         "canonical_url": resolved.canonical_url,
         "format_id": resolved.format_id,
         "provenance": supplied},
    )
    reference = yield from record_to(observation)
    return AcquiredMedia(identifier, saved.path if saved else media_path, facts, reference, source, info,
                         resolved.format_id, observation, metadata, probe)


def acquire_local(path, writer, **options):
    from .pipeline.retention import retain
    return retain(writer, acquire_local_stage(path, **options))


def acquire_hold(root, subject_text, writer, **options):
    from .mediahold import hold_stage_directory
    from .pipeline.retention import retain
    if options.get("work_directory") is not None:
        return retain(writer, acquire_hold_stage(root, subject_text, **options))
    with hold_stage_directory() as stage_dir:
        return retain(writer, acquire_hold_stage(root, subject_text, work_directory=stage_dir, **options))


def acquire_url(url, writer, **options):
    from .pipeline.retention import retain
    return retain(writer, acquire_url_stage(url, **options))
