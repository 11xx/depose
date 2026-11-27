"""Logical-byte reads and atomic zstd storage for retained evidence."""
from __future__ import annotations

import io
import logging
import os
import secrets
import struct
from collections.abc import Iterable
from contextlib import contextmanager
from pathlib import Path

import zstandard as zstd

from . import _durability as disk
from .settings import resolve_strict

LEVEL = 11
MANIFEST_MAX_BYTES = 64 * 1024 * 1024
_TAG = b"ai-transcribe-zstd/1"
PREFIX = b"\x50\x2a\x4d\x18" + struct.pack("<I", len(_TAG)) + _TAG
MEDIA = {".aac", ".aiff", ".alac", ".caf", ".flac", ".m4a", ".mka", ".mkv",
         ".mov", ".mp3", ".mp4", ".oga", ".ogg", ".opus", ".wav", ".webm"}


def logical_chunks(source, *, limit: int | None = None) -> Iterable[bytes]:
    prefix = source.read(len(PREFIX))
    decoder = zstd.ZstdDecompressor().decompressobj() if prefix == PREFIX else None
    length = 0
    blocks = iter(lambda: source.read(64 * 1024), b"")
    try:
        if decoder is None:
            length = len(prefix)
            if limit is not None and length > limit:
                raise OSError("Artifact exceeds logical byte limit")
            yield prefix
        for block in blocks:
            if decoder is not None:
                if decoder.eof:
                    raise OSError("Trailing compressed artifact bytes")
                block = decoder.decompress(block)
                if decoder.unused_data:
                    raise OSError("Trailing compressed artifact bytes")
            length += len(block)
            if limit is not None and length > limit:
                raise OSError("Artifact exceeds logical byte limit")
            yield block
        if decoder is not None and not decoder.eof:
            raise OSError("Truncated compressed artifact")
    except zstd.ZstdError as exc:
        raise OSError("Invalid compressed artifact") from exc


class _LogicalStream(io.RawIOBase):
    def __init__(self, chunks):
        self.chunks = iter(chunks)
        self.pending = memoryview(b"")

    def readable(self):
        return True

    def readinto(self, buffer):
        while not self.pending:
            try:
                self.pending = memoryview(next(self.chunks))
            except StopIteration:
                return 0
        length = min(len(buffer), len(self.pending))
        buffer[:length] = self.pending[:length]
        self.pending = self.pending[length:]
        return length


@contextmanager
def open_reader(path: Path, *, limit: int | None = None):
    path = Path(path).absolute()
    parent = disk.open_directory(resolve_strict(path.parent))
    try:
        with os.fdopen(disk.open_regular(parent, path.name), "rb") as source:
            with io.BufferedReader(_LogicalStream(logical_chunks(source, limit=limit))) as reader:
                yield reader
    finally:
        os.close(parent)


def read_regular(parent: int, name: str, *, limit: int | None = None) -> bytes:
    with os.fdopen(disk.open_regular(parent, name), "rb") as source:
        return b"".join(logical_chunks(source, limit=limit))


def read_manifest(parent: int) -> bytes:
    with os.fdopen(disk.open_regular(parent, "manifest.json"), "rb") as source:
        prefix = source.read(len(PREFIX))
        if prefix == PREFIX:
            frame = source.read(MANIFEST_MAX_BYTES + 1024 * 1024 + 1)
            if len(frame) > MANIFEST_MAX_BYTES + 1024 * 1024:
                raise OSError("Manifest exceeds stored size limit")
            try:
                parameters = zstd.get_frame_parameters(frame)
                if parameters.window_size > MANIFEST_MAX_BYTES:
                    raise OSError("Manifest exceeds decompression window limit")
                if parameters.content_size != zstd.CONTENTSIZE_UNKNOWN and parameters.content_size > MANIFEST_MAX_BYTES:
                    raise OSError("Manifest exceeds logical size limit")
                data = zstd.ZstdDecompressor().decompress(
                    frame, max_output_size=MANIFEST_MAX_BYTES, allow_extra_data=False)
            except zstd.ZstdError as exc:
                raise OSError("Invalid or oversized compressed manifest") from exc
        else:
            data = prefix + source.read(max(0, MANIFEST_MAX_BYTES + 1 - len(prefix)))
        if len(data) > MANIFEST_MAX_BYTES:
            raise OSError("Manifest exceeds logical size limit")
        return data


def open_bundle(directory: Path) -> int:
    directory = Path(directory).absolute()
    parent = disk.open_directory(resolve_strict(directory.parent))
    try:
        return os.open(directory.name, disk._DIRECTORY_FLAGS, dir_fd=parent)
    finally:
        os.close(parent)


def read_bytes(path: Path) -> bytes:
    path = Path(path).absolute()
    parent = disk.open_directory(resolve_strict(path.parent))
    try:
        return read_manifest(parent) if path.name == "manifest.json" else read_regular(parent, path.name)
    finally:
        os.close(parent)


def compress_member(staging: int, folder: int, name: str) -> bool:
    """Replace a member only when a checksummed frame saves at least five percent."""
    with os.fdopen(disk.open_regular(folder, name), "rb") as source:
        before = os.fstat(source.fileno())
        if source.read(len(PREFIX)) == PREFIX:
            return False
        source.seek(0)
        encoder = zstd.ZstdCompressor(level=LEVEL, write_checksum=True).compressobj(size=before.st_size)
        def chunks():
            yield PREFIX
            for block in iter(lambda: source.read(1024 * 1024), b""):
                yield encoder.compress(block)
            yield encoder.flush()
        temporary, _, length = disk.publish_chunks(staging, staging,
            lambda digest: f".archive-{secrets.token_hex(16)}.partial", chunks())
    staged = True
    try:
        after = os.stat(name, dir_fd=folder, follow_symlinks=False)
        def stamp(value):
            return (value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns, value.st_ctime_ns)
        if stamp(before) != stamp(after):
            raise OSError("Artifact changed during compression")
        if length > before.st_size * .95:
            os.unlink(temporary, dir_fd=staging)
            staged = False
            return False
        os.replace(temporary, name, src_dir_fd=staging, dst_dir_fd=folder)
        staged = False
        os.fsync(folder)
        os.fsync(staging)
        return True
    finally:
        if staged:
            os.unlink(temporary, dir_fd=staging)
        os.fsync(staging)


def compress_bundle(directory: Path) -> None:
    """Compress a published, verified closure while holding its publication lock."""
    import fcntl
    from .domain import EvidenceManifest

    directory = Path(directory).absolute()
    parent = disk.open_directory(resolve_strict(directory.parent))
    try:
        root = os.open(directory.name, disk._DIRECTORY_FLAGS, dir_fd=parent)
        try:
            fcntl.flock(root, fcntl.LOCK_EX | fcntl.LOCK_NB)
            manifest = EvidenceManifest.from_bytes(read_manifest(root))
            compress_closure(parent, root, manifest)
            try:
                os.unlink(directory.name + ".compression.json", dir_fd=parent)
            except FileNotFoundError:
                pass
            else:
                os.fsync(parent)
        finally:
            os.close(root)
    finally:
        os.close(parent)


def compress_closure(parent: int, root: int, manifest) -> None:
    from .domain import ProviderFailure
    from .evidence import _verify

    problems = _verify(root, manifest, require_manifest=True)
    if problems:
        raise ProviderFailure(problems[0])
    for folder in ("files", "records", "projections"):
        descriptor = os.open(folder, disk._DIRECTORY_FLAGS, dir_fd=root)
        try:
            for artifact in getattr(manifest, folder):
                if folder != "files" or Path(artifact.path).suffix not in MEDIA:
                    compress_member(parent, descriptor, Path(artifact.path).name)
        finally:
            os.close(descriptor)
    compress_member(parent, root, "manifest.json")
    problems = _verify(root, manifest, require_manifest=True)
    if problems:
        raise ProviderFailure(problems[0])


def record_compression_failure(parent: int, name: str, manifest, error: Exception) -> None:
    from .domain import Sha256, json_bytes

    logger = logging.getLogger(__name__)
    logger.warning("Bundle compression deferred: %s", error)
    data = {"schema": "ai-transcribe-compression/1", "event": "compression-deferred",
            "bundle_id": str(manifest.id), "manifest_sha256": str(Sha256.of(manifest.to_bytes())),
            "detail": str(error)}
    try:
        disk.publish_chunks(parent, parent, lambda digest: name + ".compression.json", (json_bytes(data),))
    except Exception as exc:
        logger.warning("Compression diagnostic could not be stored: %s", exc)
