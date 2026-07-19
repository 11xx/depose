from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlparse


class MediaError(RuntimeError):
    pass


MEDIA_EXTENSIONS = {
    ".aac",
    ".aiff",
    ".alac",
    ".flac",
    ".m4a",
    ".mkv",
    ".mov",
    ".mp3",
    ".mp4",
    ".mpeg",
    ".mpga",
    ".ogg",
    ".opus",
    ".wav",
    ".webm",
}


def require_command(command: str) -> None:
    if shutil.which(command) is None:
        raise MediaError(f"Required command not found on PATH: {command}")


def fetch_metadata(url: str, yt_dlp_args: list[str] | None = None) -> dict[str, Any]:
    require_command("yt-dlp")
    cmd = [
        "yt-dlp",
        "--dump-single-json",
        "--no-playlist",
        "--no-warnings",
        *(yt_dlp_args or []),
        url,
    ]
    result = _run(cmd)
    try:
        return json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        raise MediaError("yt-dlp did not return valid JSON metadata") from exc


def output_directory(base_dir: Path, metadata: dict[str, Any]) -> Path:
    domain = _domain(metadata)
    uploader = _first_text(metadata, "uploader", "channel", "uploader_id") or "unknown-uploader"
    upload_date = _upload_date(metadata)
    media_id = str(
        metadata.get("id")
        or _hash_url(str(metadata.get("webpage_url") or metadata.get("local_media_path") or ""))
    )
    title = str(metadata.get("title") or metadata.get("fulltitle") or media_id)
    name = (
        f"{_safe_name(uploader, limit=40)} __ "
        f"{_safe_name(upload_date)} __ "
        f"{_safe_name(title, limit=150)} [{_safe_name(media_id, limit=45)}]"
    )
    return base_dir.expanduser() / _safe_name(domain.lower()) / name


def is_local_source(source: str) -> bool:
    path = _local_path(source)
    return path.exists()


def resolve_local_source(
    source: str,
    info_json_path: Path | None = None,
) -> tuple[Path, dict[str, Any]]:
    source_path = _local_path(source)
    if not source_path.exists():
        raise MediaError(f"Local input does not exist: {source_path}")

    explicit_info = info_json_path.expanduser() if info_json_path else None
    if explicit_info and not explicit_info.exists():
        raise MediaError(f"Info JSON does not exist: {explicit_info}")

    if _is_info_json(source_path):
        info_path = explicit_info or source_path
        media_path = _find_media_for_info_json(info_path)
    else:
        media_path = source_path
        info_path = explicit_info or _find_info_json(media_path)

    metadata: dict[str, Any] = {}
    if info_path:
        try:
            metadata = json.loads(info_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise MediaError(f"Invalid info JSON: {info_path}") from exc

    stat = media_path.stat()
    metadata.setdefault("id", _hash_url(str(media_path.resolve())))
    metadata.setdefault("title", _title_from_local_media(media_path))
    metadata.setdefault("extractor", "local")
    metadata.setdefault("extractor_key", "Local")
    metadata.setdefault("local_media_path", str(media_path))
    metadata.setdefault("source_type", "local")
    metadata.setdefault("timestamp", stat.st_mtime)
    duration = _probe_duration(media_path)
    if duration is not None:
        metadata.setdefault("duration", duration)
    if info_path:
        metadata.setdefault("info_json_path", str(info_path))
    return media_path, metadata


def download_audio(
    url: str,
    work_dir: Path,
    force: bool,
    yt_dlp_args: list[str] | None = None,
) -> Path:
    require_command("yt-dlp")
    work_dir.mkdir(parents=True, exist_ok=True)

    existing = sorted(work_dir.glob("source.*"))
    if existing and not force:
        return existing[0]
    for path in existing:
        path.unlink()

    template = str(work_dir / "source.%(ext)s")
    # -x without --audio-format keeps the native audio codec (no re-encode);
    # transcoding, when needed at all, happens once in make_chunks.
    cmd = [
        "yt-dlp",
        "--no-playlist",
        "--no-warnings",
        "-f",
        "ba/b",
        "-x",
        "-o",
        template,
        "--print",
        "after_move:filepath",
        *(yt_dlp_args or []),
        url,
    ]
    result = _run(cmd)
    paths = [Path(line.strip()) for line in result.stdout.splitlines() if line.strip()]
    paths = [path for path in paths if path.exists()]
    if paths:
        return paths[-1]

    existing = sorted(work_dir.glob("source.*"))
    if existing:
        return existing[0]
    raise MediaError("yt-dlp completed but no audio file was produced")


# Providers cap per-request audio input size (observed: MAI-Transcribe rejects
# 20-minute native-bitrate chunks). Stream-copied chunks keep the source
# bitrate, so the segment length shrinks as needed to stay under this budget
# instead of transcoding to a lower bitrate.
MAX_COPY_CHUNK_BYTES = 10 * 1024 * 1024
MIN_CHUNK_SECONDS = 60

# Audio codecs the backends' routers accept (OpenAI: flac/m4a/mp3/ogg/webm/...;
# OpenRouter router: wav/mp3/flac/m4a/ogg/webm/aac), mapped to the chunk file
# extension and ffmpeg segment format that carries them without re-encoding.
# NOTE: OpenRouter's router accepting a container does not guarantee every model
# behind it does — an Azure-backed model rejects m4a with a 422. That mismatch
# is recovered per-chunk by transcode_chunk_to_safe rather than pruned here, so
# the transcode-free fast path still applies to providers that do accept it.
COPY_CHUNK_FORMATS: dict[str, tuple[str, str]] = {
    "opus": ("ogg", "ogg"),
    "vorbis": ("ogg", "ogg"),
    "aac": ("m4a", "mp4"),
    "mp3": ("mp3", "mp3"),
    "flac": ("flac", "flac"),
}


# Universal re-encode target: mono 16 kHz Opus in an Ogg container. Every
# backend and every provider behind them accepts it, so it doubles as both the
# fallback for unknown source codecs and the recovery format when a provider
# rejects a stream-copied container it nominally supports (see transcode_chunk_to_safe).
SAFE_CHUNK_EXTENSION = "ogg"
SAFE_CHUNK_CODEC_ARGS = ["-ac", "1", "-ar", "16000", "-c:a", "libopus", "-b:a", "32k"]
# Marker in a re-encoded chunk's filename so a single retry never loops.
REENCODED_MARKER = ".reencoded"


def chunk_codec_args(audio_path: Path) -> tuple[str, str, list[str]]:
    """Return (extension, segment_format, codec ffmpeg args) for chunking.

    Stream-copies whenever the source audio codec is accepted by the
    transcription backends; otherwise transcodes once to mono 16 kHz Opus.
    """
    codec = _probe_audio_codec(audio_path)
    copy_format = COPY_CHUNK_FORMATS.get(codec or "")
    if copy_format:
        extension, segment_format = copy_format
        return extension, segment_format, ["-c:a", "copy"]
    return SAFE_CHUNK_EXTENSION, SAFE_CHUNK_EXTENSION, list(SAFE_CHUNK_CODEC_ARGS)


def is_reencoded_chunk(chunk_path: Path) -> bool:
    return REENCODED_MARKER in chunk_path.suffixes


def transcode_chunk_to_safe(chunk_path: Path) -> Path:
    """Re-encode a single chunk to the universal Opus/Ogg format, beside it.

    Used to recover when a provider rejects a stream-copied chunk (HTTP 422)
    even though OpenRouter's router accepts that container. Returns the new
    chunk path; the ``.reencoded`` marker in the name stops a second retry.
    """
    require_command("ffmpeg")
    dest = chunk_path.with_suffix(f"{REENCODED_MARKER}.{SAFE_CHUNK_EXTENSION}")
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(chunk_path),
        "-vn",
        *SAFE_CHUNK_CODEC_ARGS,
        str(dest),
    ]
    _run(cmd)
    if not dest.exists():
        raise MediaError(f"ffmpeg completed but produced no re-encoded chunk: {dest}")
    return dest


def effective_copy_chunk_seconds(size_bytes: int, duration: float | None, requested_seconds: int) -> int:
    if not duration or duration <= 0 or size_bytes <= 0:
        return requested_seconds
    bytes_per_second = size_bytes / duration
    max_seconds = int(MAX_COPY_CHUNK_BYTES / bytes_per_second)
    if max_seconds >= requested_seconds:
        return requested_seconds
    return max(MIN_CHUNK_SECONDS, max_seconds)


def make_chunks(
    audio_path: Path,
    chunks_dir: Path,
    chunk_seconds: int,
    force: bool,
) -> tuple[list[Path], int]:
    require_command("ffmpeg")
    chunks_dir.mkdir(parents=True, exist_ok=True)

    extension, segment_format, codec_args = chunk_codec_args(audio_path)
    if codec_args == ["-c:a", "copy"]:
        chunk_seconds = effective_copy_chunk_seconds(
            audio_path.stat().st_size,
            _probe_duration(audio_path),
            chunk_seconds,
        )

    existing = sorted(chunks_dir.glob("chunk_*.*"))
    if existing and not force:
        return existing, chunk_seconds
    for path in existing:
        path.unlink()

    output_pattern = str(chunks_dir / f"chunk_%04d.{extension}")
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(audio_path),
        "-vn",
        *codec_args,
        "-f",
        "segment",
        "-segment_format",
        segment_format,
        "-segment_time",
        str(chunk_seconds),
        "-reset_timestamps",
        "1",
        output_pattern,
    ]
    _run(cmd)
    chunks = sorted(chunks_dir.glob(f"chunk_*.{extension}"))
    if not chunks:
        raise MediaError("ffmpeg completed but no chunks were produced")
    return chunks, chunk_seconds


def _run(cmd: list[str]) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(
            cmd,
            check=True,
            capture_output=True,
            text=True,
        )
    except subprocess.CalledProcessError as exc:
        stderr = (exc.stderr or "").strip()
        stdout = (exc.stdout or "").strip()
        detail = stderr or stdout or str(exc)
        raise MediaError(f"Command failed: {cmd[0]}: {detail}") from exc


def _probe_audio_codec(media_path: Path) -> str | None:
    if shutil.which("ffprobe") is None:
        return None
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "a:0",
        "-show_entries",
        "stream=codec_name",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(media_path),
    ]
    try:
        result = subprocess.run(cmd, check=True, capture_output=True, text=True)
    except subprocess.CalledProcessError:
        return None
    codec = result.stdout.strip().splitlines()
    return codec[0].strip().lower() if codec else None


def _probe_duration(media_path: Path) -> float | None:
    if shutil.which("ffprobe") is None:
        return None
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(media_path),
    ]
    try:
        result = subprocess.run(cmd, check=True, capture_output=True, text=True)
    except subprocess.CalledProcessError:
        return None
    try:
        duration = float(result.stdout.strip())
    except ValueError:
        return None
    return duration if duration > 0 else None


def _safe_name(value: str, limit: int = 150) -> str:
    value = re.sub(r"[\\/:*?\"<>|]+", " ", value)
    value = re.sub(r"\s+", " ", value).strip()
    return value[:limit] or "untitled"


def _hash_url(url: str) -> str:
    return hashlib.sha256(url.encode("utf-8")).hexdigest()[:12]


def _domain(metadata: dict[str, Any]) -> str:
    explicit = metadata.get("webpage_url_domain") or metadata.get("domain")
    if explicit:
        return str(explicit)
    for key in ("webpage_url", "original_url", "url"):
        value = metadata.get(key)
        if not value:
            continue
        parsed = urlparse(str(value))
        if parsed.netloc:
            return parsed.netloc.removeprefix("www.")
    return str(metadata.get("extractor_key") or metadata.get("extractor") or "local").lower()


def _first_text(metadata: dict[str, Any], *keys: str) -> str | None:
    for key in keys:
        value = metadata.get(key)
        if value:
            return str(value)
    return None


def _upload_date(metadata: dict[str, Any]) -> str:
    raw = metadata.get("upload_date")
    if raw:
        value = str(raw)
        if re.fullmatch(r"\d{8}", value):
            return f"{value[0:4]}-{value[4:6]}-{value[6:8]}"
        return value
    timestamp = metadata.get("timestamp")
    if isinstance(timestamp, int | float):
        return datetime.fromtimestamp(timestamp, UTC).strftime("%Y-%m-%d")
    return "unknown-date"


def _local_path(source: str) -> Path:
    if source.startswith("file://"):
        parsed = urlparse(source)
        return Path(parsed.path).expanduser()
    return Path(source).expanduser()


def _is_info_json(path: Path) -> bool:
    return path.name.endswith(".info.json")


def _find_info_json(media_path: Path) -> Path | None:
    candidates = [
        media_path.with_suffix(".info.json"),
        media_path.parent / f"{media_path.stem}.info.json",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def _find_media_for_info_json(info_path: Path) -> Path:
    base_name = info_path.name.removesuffix(".info.json")
    prefix = f"{base_name}."
    matches = [
        path
        for path in info_path.parent.iterdir()
        if path.is_file()
        and path.name.startswith(prefix)
        and path.suffix.lower() in MEDIA_EXTENSIONS
    ]
    if not matches:
        raise MediaError(f"Could not find a media file beside {info_path}")
    return sorted(matches)[0]


def _title_from_local_media(media_path: Path) -> str:
    stem = media_path.stem
    return re.sub(r"\s+\[[^\]]+\]$", "", stem).strip() or stem
