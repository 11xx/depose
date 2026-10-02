from __future__ import annotations

import fcntl
import hashlib
import json
import re
import shutil
import subprocess
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlparse
from uuid import uuid4

from .presets import MediaPolicy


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
    yt_dlp_args: list[str] | None = None,
) -> Path:
    require_command("yt-dlp")
    work_dir.mkdir(parents=True, exist_ok=True)
    with media_cache_lock(work_dir, purpose="download"):
        return _download_audio_locked(url, work_dir, yt_dlp_args)


def _download_audio_locked(
    url: str,
    work_dir: Path,
    yt_dlp_args: list[str] | None,
) -> Path:
    source_files = sorted(work_dir.glob("source.*"))
    cached = _complete_source_files(work_dir)
    if cached:
        return cached[0]
    for path in source_files:
        if path.is_file():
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
    paths = [path for path in paths if _is_complete_source_file(path)]
    if paths:
        return paths[-1]

    cached = _complete_source_files(work_dir)
    if cached:
        return cached[0]
    raise MediaError("yt-dlp completed but no complete audio file was produced")


def _complete_source_files(work_dir: Path) -> list[Path]:
    return sorted(path for path in work_dir.glob("source.*") if _is_complete_source_file(path))


def _is_complete_source_file(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in MEDIA_EXTENSIONS


@contextmanager
def media_cache_lock(work_dir: Path, *, purpose: str):
    lock_path = work_dir.parent / f".{work_dir.name.lstrip('.')}.{purpose}.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+b") as lock_file:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


MIN_CHUNK_SECONDS = 60

# ffmpeg segment/container pairs for audio codecs that can be copied without
# re-encoding. Model policies decide which of these formats are valid for a
# particular route or a shared fallback set.
COPY_CHUNK_FORMATS: dict[str, tuple[str, str]] = {
    "opus": ("ogg", "ogg"),
    "vorbis": ("ogg", "ogg"),
    "aac": ("m4a", "mp4"),
    "mp3": ("mp3", "mp3"),
    "flac": ("flac", "flac"),
    "pcm_s16le": ("wav", "wav"),
}
# Marker in a re-encoded chunk's filename so a single retry never loops.
REENCODED_MARKER = ".reencoded"
CHUNK_MANIFEST = "manifest.json"


def chunk_codec_args(audio_path: Path, policy: MediaPolicy) -> tuple[str, str, list[str]]:
    """Return a route-compatible ffmpeg segment policy for an input file."""
    codec = _probe_audio_codec(audio_path)
    copy_format = COPY_CHUNK_FORMATS.get(codec or "") if codec in policy.copy_codecs else None
    if copy_format:
        extension, segment_format = copy_format
        return extension, segment_format, ["-c:a", "copy"]
    return policy.safe_extension, policy.safe_segment_format, list(policy.safe_codec_args)


def is_reencoded_chunk(chunk_path: Path) -> bool:
    return REENCODED_MARKER in chunk_path.suffixes


def adapt_chunk_to_policy(chunk_path: Path, policy: MediaPolicy) -> Path:
    """Return the chunk itself when the route accepts its codec and size, else a cached adaptation."""
    if _probe_audio_codec(chunk_path) in policy.copy_codecs and chunk_path.stat().st_size <= policy.max_chunk_bytes:
        return chunk_path
    dest = chunk_path.with_suffix(f".adapted-{policy.safe_codec}.{policy.safe_extension}")
    return _transcode_cached(chunk_path, dest, policy)


def transcode_chunk_to_safe(chunk_path: Path, policy: MediaPolicy) -> Path:
    """Re-encode one rejected chunk once to the selected route's safe encoding."""
    dest = chunk_path.with_suffix(f"{REENCODED_MARKER}.{policy.safe_extension}")
    return _transcode_cached(chunk_path, dest, policy)


def _transcode_cached(chunk_path: Path, dest: Path, policy: MediaPolicy) -> Path:
    require_command("ffmpeg")
    if _cached_transcode_is_valid(chunk_path, dest, policy):
        return dest

    dest.unlink(missing_ok=True)
    temp_dest = dest.with_name(f".{dest.name}.{uuid4().hex}.tmp{dest.suffix}")
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(chunk_path),
        "-vn",
        *policy.safe_codec_args,
        str(temp_dest),
    ]
    try:
        _run(cmd)
        if not _cached_transcode_is_valid(chunk_path, temp_dest, policy):
            raise MediaError(f"ffmpeg produced an invalid re-encoded chunk: {dest}")
        temp_dest.replace(dest)
    finally:
        temp_dest.unlink(missing_ok=True)
    return dest


def _cached_transcode_is_valid(chunk_path: Path, dest: Path, policy: MediaPolicy) -> bool:
    if not dest.is_file() or dest.stat().st_mtime_ns < chunk_path.stat().st_mtime_ns:
        return False
    if _probe_audio_codec(dest) != policy.safe_codec:
        return False
    source_duration = _probe_duration(chunk_path)
    dest_duration = _probe_duration(dest)
    if not source_duration or not dest_duration:
        return False
    # Codec frame rounding is milliseconds, not proportional to chunk length.
    # A percentage tolerance would accept seconds of missing audio on long chunks.
    return abs(source_duration - dest_duration) <= 0.1


def effective_chunk_seconds(
    size_bytes: int,
    duration: float | None,
    requested_seconds: int,
    max_chunk_bytes: int,
) -> int:
    if not duration or duration <= 0 or size_bytes <= 0:
        return requested_seconds
    bytes_per_second = size_bytes / duration
    max_seconds = int(max_chunk_bytes / bytes_per_second)
    if max_seconds >= requested_seconds:
        return requested_seconds
    return max(MIN_CHUNK_SECONDS, max_seconds)


def make_chunks(
    audio_path: Path,
    chunks_dir: Path,
    chunk_seconds: int,
    policy: MediaPolicy,
) -> tuple[list[Path], int]:
    require_command("ffmpeg")
    chunks_dir.parent.mkdir(parents=True, exist_ok=True)
    with media_cache_lock(chunks_dir.parent, purpose="chunks"):
        return _make_chunks_locked(audio_path, chunks_dir, chunk_seconds, policy)


def _make_chunks_locked(
    audio_path: Path,
    chunks_dir: Path,
    chunk_seconds: int,
    policy: MediaPolicy,
) -> tuple[list[Path], int]:
    chunks_dir.mkdir(parents=True, exist_ok=True)
    requested_chunk_seconds = chunk_seconds
    extension, segment_format, codec_args = chunk_codec_args(audio_path, policy)
    duration = _probe_duration(audio_path)
    if codec_args == ["-c:a", "copy"]:
        chunk_bytes = _copied_audio_bytes(audio_path, duration)
        copy_seconds = effective_chunk_seconds(chunk_bytes, duration, chunk_seconds, policy.max_chunk_bytes)
        if duration and chunk_bytes / duration * copy_seconds > policy.max_chunk_bytes:
            # Even the shortest allowed chunk of this source overflows the cap.
            extension, segment_format = policy.safe_extension, policy.safe_segment_format
            codec_args = list(policy.safe_codec_args)
    if codec_args != ["-c:a", "copy"]:
        chunk_bytes = int(policy.safe_bytes_per_second * (duration or 0))
    chunk_seconds = effective_chunk_seconds(chunk_bytes, duration, chunk_seconds, policy.max_chunk_bytes)

    manifest = _chunk_manifest(audio_path, requested_chunk_seconds, chunk_seconds, policy)
    existing = _canonical_chunks(chunks_dir)
    if existing and _chunk_cache_matches(existing, _read_chunk_manifest(chunks_dir), manifest):
        return existing, chunk_seconds
    if any(chunks_dir.iterdir()):
        shutil.rmtree(chunks_dir)
        chunks_dir.mkdir(parents=True)

    # The segment muxer reads the whole path as a printf template, so a literal
    # "%" in an uploader or title directory must be doubled.
    output_pattern = str(chunks_dir).replace("%", "%%") + f"/chunk_%04d.{extension}"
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
    chunks = _canonical_chunks(chunks_dir)
    if not chunks:
        raise MediaError("ffmpeg completed but no chunks were produced")
    if segment_format == "ogg":
        for chunk in chunks:
            _remux_in_place(chunk)
    manifest["chunks"] = _chunk_inventory(chunks)
    (chunks_dir / CHUNK_MANIFEST).write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return chunks, chunk_seconds


def _remux_in_place(chunk: Path) -> None:
    """Rewrite a segment-muxed Ogg chunk through the plain Ogg muxer.

    Segment-muxed Ogg/Opus starts at the codec pre-skip instead of zero, and
    DeepInfra's Voxtral routes reject it as malformed audio.
    """
    temp = chunk.with_name(f".{chunk.name}.{uuid4().hex}.tmp{chunk.suffix}")
    try:
        _run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(chunk), "-c", "copy", str(temp)])
        temp.replace(chunk)
    finally:
        temp.unlink(missing_ok=True)


def _canonical_chunks(chunks_dir: Path) -> list[Path]:
    indexed: list[tuple[int, Path]] = []
    for path in chunks_dir.iterdir():
        match = re.fullmatch(r"chunk_(\d{4,})\.[^.]+", path.name)
        if path.is_file() and match:
            indexed.append((int(match.group(1)), path))
    return [path for _, path in sorted(indexed, key=lambda item: (item[0], item[1].name))]


def _chunk_manifest(
    audio_path: Path,
    requested_chunk_seconds: int,
    effective_chunk_seconds: int,
    policy: MediaPolicy,
) -> dict[str, Any]:
    stat = audio_path.stat()
    return {
        "source": {
            "path": str(audio_path.resolve()),
            "size": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
        },
        "requested_chunk_seconds": requested_chunk_seconds,
        "effective_chunk_seconds": effective_chunk_seconds,
        "policy": {
            "copy_codecs": sorted(policy.copy_codecs),
            "max_chunk_bytes": policy.max_chunk_bytes,
            "safe_codec": policy.safe_codec,
            "safe_extension": policy.safe_extension,
            "safe_segment_format": policy.safe_segment_format,
            "safe_codec_args": list(policy.safe_codec_args),
        },
    }


def _read_chunk_manifest(chunks_dir: Path) -> dict[str, Any] | None:
    try:
        return json.loads((chunks_dir / CHUNK_MANIFEST).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _chunk_cache_matches(
    chunks: list[Path],
    stored_manifest: dict[str, Any] | None,
    expected_manifest: dict[str, Any],
) -> bool:
    if not stored_manifest:
        return False
    if any(stored_manifest.get(key) != value for key, value in expected_manifest.items()):
        return False
    return stored_manifest.get("chunks") == _chunk_inventory(chunks)


def _chunk_inventory(chunks: list[Path]) -> list[dict[str, Any]]:
    inventory = []
    for path in chunks:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
        inventory.append(
            {
                "name": path.name,
                "size": path.stat().st_size,
                "sha256": digest.hexdigest(),
            }
        )
    return inventory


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


def _probe_audio_stream(media_path: Path, entry: str) -> str | None:
    if shutil.which("ffprobe") is None:
        return None
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "a:0",
        "-show_entries",
        f"stream={entry}",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(media_path),
    ]
    try:
        result = subprocess.run(cmd, check=True, capture_output=True, text=True)
    except subprocess.CalledProcessError:
        return None
    lines = result.stdout.strip().splitlines()
    return lines[0].strip() if lines else None


def _probe_audio_codec(media_path: Path) -> str | None:
    codec = _probe_audio_stream(media_path, "codec_name")
    return codec.lower() if codec else None


def _copied_audio_bytes(media_path: Path, duration: float | None) -> int:
    """Bytes a stream copy of the audio track carries, for the chunk size budget.

    A video container's size counts the picture too, so the audio stream's own
    bitrate is used when ffprobe reports one; the whole file size is the
    conservative fallback.
    """
    bit_rate = _probe_audio_stream(media_path, "bit_rate")
    if duration and bit_rate and bit_rate.isdigit() and int(bit_rate) > 0:
        return int(int(bit_rate) * duration / 8)
    return media_path.stat().st_size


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
