"""Descriptor-relative filesystem operations with durability barriers."""
from __future__ import annotations

import hashlib
import os
import secrets
import stat
from collections.abc import Callable, Iterable
from pathlib import Path

from .xdg import migration_path
from .domain import ErrorCode, Problem, ProviderFailure, Sha256

_DIRECTORY_FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC


class SourceFailure(Exception):
    """Failure obtaining or validating artifact bytes before publication."""


def _source_chunks(chunks):
    try:
        for chunk in chunks:
            if not isinstance(chunk, bytes):
                raise TypeError("artifact chunks must be bytes")
            yield chunk
    except ProviderFailure:
        raise
    except Exception as exc:
        raise SourceFailure from exc


def open_directory(path: Path, *, create: bool = False) -> int:
    path = Path(os.path.abspath(path))
    try:
        return _open_directory(path, create)
    except NotADirectoryError:
        migrated = migration_path(path)
        if migrated == path:
            raise
    return _open_directory(migrated, create)


def _open_directory(path: Path, create: bool) -> int:
    descriptor = os.open(path.anchor, _DIRECTORY_FLAGS)
    try:
        for part in path.parts[1:]:
            if create:
                try:
                    os.mkdir(part, mode=0o700, dir_fd=descriptor)
                except FileExistsError:
                    pass
                else:
                    os.fsync(descriptor)
            child = os.open(part, _DIRECTORY_FLAGS, dir_fd=descriptor)
            os.close(descriptor)
            descriptor = child
        return descriptor
    except BaseException:
        os.close(descriptor)
        raise


def child_directory(parent: int, name: str) -> int:
    try:
        os.mkdir(name, mode=0o700, dir_fd=parent)
    except FileExistsError:
        pass
    else:
        os.fsync(parent)
    return os.open(name, _DIRECTORY_FLAGS, dir_fd=parent)


def open_regular(parent: int, name: str) -> int:
    descriptor = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC,
                         dir_fd=parent)
    if not stat.S_ISREG(os.fstat(descriptor).st_mode):
        os.close(descriptor)
        raise OSError("expected regular file")
    return descriptor


def read_regular(parent: int, name: str) -> bytes:
    with os.fdopen(open_regular(parent, name), "rb") as source:
        return source.read()


def replace_bytes_at(root: int, name: str, body: bytes):
    """Atomically replace a regular file with durable bytes in the open directory."""
    temporary = f".ai-transcribe-{secrets.token_hex(16)}.partial"
    descriptor = None
    try:
        try:
            os.close(open_regular(root, name))
        except FileNotFoundError:
            pass
        descriptor = os.open(temporary, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600, dir_fd=root)
        with os.fdopen(descriptor, "wb") as handle:
            descriptor = None
            handle.write(body)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, name, src_dir_fd=root, dst_dir_fd=root)
        os.fsync(root)
    finally:
        if descriptor is not None:
            os.close(descriptor)
        try:
            os.unlink(temporary, dir_fd=root)
        except FileNotFoundError:
            pass


def _same_bytes(first: int, second: int) -> bool:
    os.lseek(first, 0, os.SEEK_SET)
    while True:
        left, right = os.read(first, 1024 * 1024), os.read(second, 1024 * 1024)
        if left != right:
            return False
        if not left:
            return True


def publish_chunks(staging: int, destination: int, name: Callable[[Sha256], str],
                   chunks: Iterable[bytes]) -> tuple[str, Sha256, int]:
    """Stage complete bytes outside the closure and link without replacement."""
    temporary = f".ai-transcribe-{secrets.token_hex(16)}.partial"
    descriptor = os.open(temporary, os.O_RDWR | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                         0o600, dir_fd=staging)
    linked = False
    staged = True
    target = None
    try:
        digest, length = hashlib.sha256(), 0
        for chunk in _source_chunks(chunks):
            digest.update(chunk)
            length += len(chunk)
            remaining = memoryview(chunk)
            while remaining:
                written = os.write(descriptor, remaining)
                if written <= 0:
                    raise OSError("write made no progress")
                remaining = remaining[written:]
        os.fsync(descriptor)
        sha256 = Sha256.parse(digest.hexdigest())
        target = name(sha256)
        try:
            os.link(temporary, target, src_dir_fd=staging, dst_dir_fd=destination,
                    follow_symlinks=False)
            linked = True
        except FileExistsError:
            try:
                existing = open_regular(destination, target)
            except OSError as exc:
                raise _conflict(target) from exc
            try:
                if not _same_bytes(descriptor, existing):
                    raise _conflict(target)
                os.fsync(existing)
            finally:
                os.close(existing)
        os.fsync(destination)
        os.unlink(temporary, dir_fd=staging)
        staged = False
        os.fsync(staging)
        return target, sha256, length
    except BaseException:
        if linked:
            os.unlink(target, dir_fd=destination)
            os.fsync(destination)
        raise
    finally:
        os.close(descriptor)
        if staged:
            os.unlink(temporary, dir_fd=staging)
            os.fsync(staging)


def _conflict(name: str) -> ProviderFailure:
    return ProviderFailure(Problem.make(
        ErrorCode.PUBLICATION_CONFLICT, "Existing artifact has conflicting bytes or type",
        field=name, arguments={"path": name},
    ))
