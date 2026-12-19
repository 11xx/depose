"""Expose dictation takes as `.ogg` voice notes and convert them on request."""
from __future__ import annotations

import errno
import os
import stat
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from . import xdg
from .intake_store import TAKE_ID
from .private_state import private_directory

# Linking cannot cross filesystems, may be refused by the filesystem or its
# protected-hardlinks policy, and stops at the inode's link limit.
_COPY_ON = frozenset((errno.EXDEV, errno.EPERM, errno.EMLINK))
_BLOCK = 1024 * 1024

# Every format is mono; WAV matches the 16 kHz PCM speech engines expect.
FORMATS = {
    "wav": ("-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", "-f", "wav"),
    "mp3": ("-ar", "48000", "-ac", "1", "-c:a", "libmp3lame", "-b:a", "64k", "-f", "mp3"),
    "flac": ("-ar", "48000", "-ac", "1", "-c:a", "flac", "-f", "flac"),
}


def default_root() -> Path:
    return xdg.root("STATE") / "voice-notes"


def note_name(take_id: str) -> str:
    """Local recording time and the take's random suffix, always with an `.ogg` extension."""
    if not isinstance(take_id, str) or not TAKE_ID.fullmatch(take_id):
        raise ValueError("invalid take ID")
    instant, suffix = take_id.split("-")
    moment = datetime.strptime(instant, "%Y%m%dT%H%M%S%fZ").replace(tzinfo=timezone.utc).astimezone()
    return f"{moment:%Y-%m-%dT%H-%M-%S}-{suffix}.ogg"


def _same_bytes(first: Path, second: Path) -> bool:
    with first.open("rb") as left, second.open("rb") as right:
        while True:
            a, b = left.read(_BLOCK), right.read(_BLOCK)
            if a != b:
                return False
            if not a:
                return True


def _copy(source: Path, directory: int, name: str):
    temporary = f".{name}.{os.urandom(8).hex()}.partial"
    descriptor = os.open(temporary, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_CLOEXEC, 0o600,
                         dir_fd=directory)
    try:
        with os.fdopen(descriptor, "wb") as target, source.open("rb") as origin:
            while block := origin.read(_BLOCK):
                target.write(block)
            target.flush()
            os.fsync(target.fileno())
        os.replace(temporary, name, src_dir_fd=directory, dst_dir_fd=directory)
    finally:
        try:
            os.unlink(temporary, dir_fd=directory)
        except FileNotFoundError:
            pass


def export(take_audio: Path, take_id: str, *, root: Path | None = None) -> Path:
    """Link a take's audio into the private voice-note directory and return the note.

    The note shares the take's inode, or is a 0600 copy when the filesystem refuses the
    link. Exporting again returns the existing note when it is the same inode or holds
    identical bytes; a different file under that name is refused.
    """
    take_audio = Path(take_audio)
    name = note_name(take_id)
    try:
        info = take_audio.lstat()
    except FileNotFoundError:
        raise ValueError(f"Take {take_id} has no audio") from None
    if not stat.S_ISREG(info.st_mode) or not info.st_size:
        raise ValueError(f"Take {take_id} has no audio")
    root = Path(root) if root is not None else default_root()
    note = root / name
    with private_directory(root, create=True) as directory:
        try:
            existing = os.stat(name, dir_fd=directory, follow_symlinks=False)
        except FileNotFoundError:
            existing = None
        if existing is not None:
            if (existing.st_dev, existing.st_ino) == (info.st_dev, info.st_ino):
                return note
            if stat.S_ISREG(existing.st_mode) and _same_bytes(take_audio, note):
                return note
            raise FileExistsError(errno.EEXIST, "A different voice note already has this name", str(note))
        try:
            os.link(take_audio, name, dst_dir_fd=directory, follow_symlinks=False)
        except OSError as exc:
            if exc.errno not in _COPY_ON:
                raise
            _copy(take_audio, directory, name)
        os.fsync(directory)
    return note


def convert(source: Path, fmt: str, destination_dir: Path) -> Path:
    """Transcode a voice note with FFmpeg into `destination_dir`, keeping its stem."""
    if fmt not in FORMATS:
        raise ValueError(f"Choose one of {', '.join(sorted(FORMATS))}")
    source = Path(source)
    destination_dir = Path(destination_dir)
    destination_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    destination = destination_dir / f"{source.stem}.{fmt}"
    descriptor, temporary = tempfile.mkstemp(prefix=f".{source.stem}.", suffix=".partial",
                                             dir=destination_dir)
    os.close(descriptor)
    try:
        # Only the file protocol is reachable, so conversion never opens a network stream.
        subprocess.run(["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error",
                        "-protocol_whitelist", "file", "-i", str(source.absolute()),
                        "-map", "0:a:0", "-vn", *FORMATS[fmt], "-y", temporary],
                       stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                       check=True, timeout=600)
        os.replace(temporary, destination)
    except subprocess.CalledProcessError as exc:
        detail = exc.stderr.decode("utf-8", "replace").strip().splitlines()
        raise RuntimeError(f"FFmpeg could not convert {source.name} to {fmt}"
                           + (f": {detail[-1]}" if detail else "")) from exc
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"FFmpeg did not finish converting {source.name} to {fmt}") from exc
    finally:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
    return destination
