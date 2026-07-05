from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any


class MediaError(RuntimeError):
    pass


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
    source = metadata.get("extractor_key") or metadata.get("extractor") or "media"
    media_id = str(metadata.get("id") or _hash_url(str(metadata.get("webpage_url", ""))))
    title = str(metadata.get("title") or media_id)
    name = f"{_safe_name(title)} [{_safe_name(media_id)}]"
    return base_dir.expanduser() / _safe_name(source.lower()) / name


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
    cmd = [
        "yt-dlp",
        "--no-playlist",
        "--no-warnings",
        "-f",
        "ba/bestaudio",
        "-x",
        "--audio-format",
        "m4a",
        "--audio-quality",
        "0",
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


def make_chunks(
    audio_path: Path,
    chunks_dir: Path,
    chunk_seconds: int,
    force: bool,
) -> list[Path]:
    require_command("ffmpeg")
    chunks_dir.mkdir(parents=True, exist_ok=True)

    existing = sorted(chunks_dir.glob("chunk_*.mp3"))
    if existing and not force:
        return existing
    for path in existing:
        path.unlink()

    output_pattern = str(chunks_dir / "chunk_%04d.mp3")
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(audio_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-b:a",
        "64k",
        "-f",
        "segment",
        "-segment_time",
        str(chunk_seconds),
        "-reset_timestamps",
        "1",
        output_pattern,
    ]
    _run(cmd)
    chunks = sorted(chunks_dir.glob("chunk_*.mp3"))
    if not chunks:
        raise MediaError("ffmpeg completed but no chunks were produced")
    return chunks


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


def _safe_name(value: str) -> str:
    value = re.sub(r"[\\/:*?\"<>|]+", " ", value)
    value = re.sub(r"\s+", " ", value).strip()
    return value[:150] or "untitled"


def _hash_url(url: str) -> str:
    return hashlib.sha256(url.encode("utf-8")).hexdigest()[:12]

