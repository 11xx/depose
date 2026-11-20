"""Private recovery recordings and a content-free daily exposure counter."""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
import stat
from contextlib import contextmanager
from datetime import datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path
from uuid import uuid4

from . import _durability
from .domain import ErrorCode, Problem, ProviderFailure
from .pipeline import usage

_ID = re.compile(r"[0-9a-f]{32}")
_MAX_METADATA = 16384
MAX_AUDIO = 16 * 1024 * 1024


def _private(fd, *, directory=False):
    info = os.fstat(fd)
    kind = stat.S_ISDIR if directory else stat.S_ISREG
    if (not kind(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077
            or not directory and info.st_nlink != 1):
        raise OSError("Unsafe dictation state")


@contextmanager
def _directory(path, *, create=False):
    fd = _durability.open_directory(path, create=create)
    try:
        _private(fd, directory=True)
        yield fd
    finally:
        os.close(fd)


def _amount(value):
    if type(value) not in (int, float, str, Decimal):
        raise ValueError("Missing cost")
    amount = Decimal(str(value))
    if not amount.is_finite() or amount < 0:
        raise ValueError("Invalid cost")
    return amount


def _recorded_exposure(day, state):
    total = Decimal(0)
    with usage.read_ledger(enriched=False, path=state) as lines:
        for line in lines:
            row = json.loads(line, parse_float=Decimal)
            if not line.endswith(b"\n"):
                raise ValueError("Incomplete usage receipt")
            stamp = datetime.fromisoformat(row["time"])
            if (stamp.astimezone().date().isoformat() != day or row.get("surface") in usage.EXPOSURE_SURFACES
                    or row.get("reused") is True or row.get("cloud_posts") == 0):
                continue
            values = [row[k] for k in ("estimated_usd", "reported_usd") if row.get(k) is not None]
            total += max(_amount(value) for value in values)
    return total


class DailyExposure:
    def __init__(self, ceiling):
        self.ceiling = _amount(ceiling)

    def reserve(self, estimate):
        state = usage._directory()
        day = datetime.now().date().isoformat()
        estimate = _amount(estimate)
        self._adjust(state, day, estimate, admit=True)
        held = estimate

        def settle(actual, *, unsent=False):
            nonlocal held
            if actual is None:
                return
            amount = Decimal(0) if unsent else max(held, _amount(actual))
            if amount != held:
                self._adjust(state, day, amount - held, admit=False)
                held = amount

        return settle

    def _adjust(self, state, day, change, *, admit):
        try:
            with _directory(state / "dictation-exposure", create=True) as fd:
                fcntl.flock(fd, fcntl.LOCK_EX)
                try:
                    with os.fdopen(_durability.open_regular(fd, day), "rb") as handle:
                        _private(handle.fileno())
                        total = _amount(handle.read(256).decode("ascii"))
                except FileNotFoundError:
                    total = Decimal(0)
                updated = total + change
                if updated < 0:
                    raise ValueError("Negative exposure")
                if admit and updated + _recorded_exposure(day, state) > self.ceiling:
                    raise ProviderFailure(Problem.make(ErrorCode.COST_CEILING_EXCEEDED, "Local daily ceiling reached"))
                _durability.replace_bytes_at(fd, day, str(updated).encode("ascii"))
        except (OSError, ValueError, KeyError, TypeError, OverflowError, InvalidOperation, RecursionError) as exc:
            raise ProviderFailure(Problem.make(ErrorCode.COST_UNVERIFIABLE, "Local daily exposure is unavailable")) from exc


class Recording:
    def __init__(self, directory, identifier, stream):
        self.directory, self.identifier, self.stream = directory, identifier, stream

    def mark_exposed(self):
        if os.pwrite(self.stream.fileno(), b"1", 0) != 1:
            raise OSError("Failed to mark possible cloud exposure")
        os.fsync(self.stream.fileno())

    def read(self):
        flag = self.stream.read(1)
        metadata = json.loads(self.stream.readline(_MAX_METADATA))
        audio = self.stream.read(MAX_AUDIO + 1)
        if (flag not in (b"0", b"1") or not 0 < len(audio) <= MAX_AUDIO
                or hashlib.sha256(audio).hexdigest() != metadata["sha256"]):
            raise OSError("Invalid recovery recording")
        return metadata["form"], audio, flag == b"1"

    def delivered(self):
        current = os.stat(self.identifier, dir_fd=self.directory, follow_symlinks=False)
        opened = os.fstat(self.stream.fileno())
        if (current.st_dev, current.st_ino) != (opened.st_dev, opened.st_ino):
            raise OSError("Recovery recording changed during replay")
        os.unlink(self.identifier, dir_fd=self.directory)
        os.fsync(self.directory)


class Recovery:
    def __init__(self, path: Path | None = None):
        self.path = path if path is not None else usage._directory() / "dictation-recovery"

    @contextmanager
    def publish(self, form, audio):
        metadata = json.dumps({"form": form, "sha256": hashlib.sha256(audio).hexdigest()}).encode("ascii")
        if len(metadata) >= _MAX_METADATA - 1:
            raise ValueError("Recovery form is too large")
        identifier = uuid4().hex
        temporary = "." + identifier
        with _directory(self.path, create=True) as directory:
            fcntl.flock(directory, fcntl.LOCK_EX)
            self._discard_partial(directory)
            flags = os.O_RDWR | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC
            fd = os.open(temporary, flags, 0o600, dir_fd=directory)
            with os.fdopen(fd, "r+b") as stream:
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX)
                    stream.write(b"0" + metadata + b"\n")
                    stream.write(audio)
                    stream.flush()
                    os.fsync(fd)
                    os.link(temporary, identifier, src_dir_fd=directory, dst_dir_fd=directory,
                            follow_symlinks=False)
                    os.unlink(temporary, dir_fd=directory)
                    os.fsync(directory)
                finally:
                    fcntl.flock(directory, fcntl.LOCK_UN)
                yield Recording(directory, identifier, stream)

    @staticmethod
    def _discard_partial(directory):
        changed = False
        for name in os.listdir(directory):
            if name.startswith(".") and _ID.fullmatch(name[1:]):
                os.unlink(name, dir_fd=directory)
                changed = True
        if changed:
            os.fsync(directory)

    def list(self):
        try:
            with _directory(self.path) as directory:
                fcntl.flock(directory, fcntl.LOCK_EX)
                self._discard_partial(directory)
                return sorted(name for name in os.listdir(directory) if _ID.fullmatch(name))
        except FileNotFoundError:
            return []

    @contextmanager
    def open(self, identifier):
        if not _ID.fullmatch(identifier):
            raise ValueError("Invalid recovery identifier")
        with _directory(self.path) as directory:
            fd = os.open(identifier, os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC, dir_fd=directory)
            with os.fdopen(fd, "r+b") as stream:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                _private(fd)
                yield Recording(directory, identifier, stream)
