"""Source discovery and stable per-video output identities."""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

from .xdg import migration_path
from .stage_tools import invalid, json_object
from .yt_dlp import run_with_update

MEDIA_EXTENSIONS = {".aac", ".aiff", ".alac", ".flac", ".m4a", ".mkv", ".mov", ".mp3",
                    ".mp4", ".mpeg", ".mpga", ".ogg", ".opus", ".wav", ".webm"}


@dataclass(frozen=True)
class PrefetchedMetadata:
    """Raw yt-dlp metadata JSON captured during URL inspection for reuse in acquisition."""
    url: str
    cookies_from_browser: str | None
    argv: tuple[str, ...]
    raw: bytes


def inspect_source_with_metadata(source, info_json, runner, *, cookies_from_browser=None):
    """Inspect a source and also return raw yt-dlp metadata bytes for URL sources."""
    parsed = urlparse(source)
    if parsed.scheme in ("http", "https"):
        if info_json:
            raise invalid("--info-json", "Supplier info JSON requires local media")
        cookies = ["--cookies-from-browser", cookies_from_browser] if cookies_from_browser else []
        argv = ["yt-dlp", "--ignore-config", "--no-playlist", "--dump-single-json", *cookies, "--", source]
        raw = run_with_update(runner, argv).stdout
        metadata = json_object(raw, "metadata")
        metadata.setdefault("webpage_url", source)
        return source, None, metadata, PrefetchedMetadata(source, cookies_from_browser, tuple(argv), raw)
    path = Path(unquote(parsed.path) if parsed.scheme == "file" else source).expanduser().absolute()
    if not path.is_file():
        raise invalid("source", "Local media or info JSON must be a regular file")
    info = Path(info_json).expanduser().absolute() if info_json else (
        path if path.name.endswith(".info.json") else path.with_suffix(".info.json"))
    if info_json and not info.is_file():
        raise invalid("--info-json", "Supplier info JSON must be a regular file")
    info = info if info.is_file() else None
    metadata = json_object(info.read_bytes(), "info_json") if info else {}
    if path.name.endswith(".info.json"):
        prefix = info.name.removesuffix(".info.json") + "."
        matches = sorted(p for p in info.parent.iterdir() if p.is_file()
                         and p.name.startswith(prefix) and p.suffix.lower() in MEDIA_EXTENSIONS)
        if not matches:
            raise invalid("source", "Info JSON requires a media file beside it")
        path = matches[0]
    path = migration_path(path, historical=True)
    if info is not None:
        info = migration_path(info, historical=True)
    metadata.setdefault("id", _local_source_id(path))
    metadata.setdefault("title", re.sub(r"\s+\[[^\]]+\]$", "", path.stem).strip() or path.stem)
    metadata.setdefault("extractor", "local")
    metadata.setdefault("local_media_path", str(path))
    metadata.setdefault("timestamp", path.stat().st_mtime)
    return str(path), str(info) if info else None, metadata, None


def inspect_source(source, info_json, runner, *, cookies_from_browser=None):
    resolved, info, metadata, _ = inspect_source_with_metadata(
        source, info_json, runner, cookies_from_browser=cookies_from_browser
    )
    return resolved, info, metadata



def offline_source_id(source, info_json=None):
    """Read a source identity without acquiring or probing media."""
    parsed = urlparse(source)
    if parsed.scheme in ("http", "https"):
        host = (parsed.hostname or "").removeprefix("www.")
        parts = unquote(parsed.path).strip("/").split("/")
        identifier = None
        if host == "youtu.be" and len(parts) == 1:
            identifier = parts[0]
        elif host == "youtube.com" or host.endswith(".youtube.com"):
            if parts == ["watch"]:
                values = parse_qs(parsed.query).get("v", ())
                identifier = values[0] if len(values) == 1 else None
            elif len(parts) == 2 and parts[0] in ("shorts", "live", "embed", "v"):
                identifier = parts[1]
        return _safe_name(identifier, limit=45) if identifier else None
    path = Path(unquote(parsed.path) if parsed.scheme == "file" else source).expanduser().absolute()
    info = Path(info_json).expanduser() if info_json else (
        path if path.name.endswith(".info.json") else path.with_suffix(".info.json"))
    if info_json or info.is_file():
        metadata = json_object(info.read_bytes(), "info_json")
        if metadata.get("id"):
            return _safe_name(str(metadata["id"]), limit=45)
    if path.name.endswith(".info.json"):
        _, _, metadata = inspect_source(source, info_json, None)
        return _safe_name(str(metadata["id"]), limit=45)
    return _local_source_id(path)


def _local_source_id(path: Path) -> str:
    return _hash_url(str(migration_path(path.resolve(), historical=True)))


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


def _safe_name(value: str, limit: int = 150) -> str:
    value = re.sub(r"[\\/:*?\"<>|]+", " ", value)
    value = re.sub(r"\s+", " ", value).strip()
    return value[:limit] if value and value not in (".", "..") else "untitled"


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
