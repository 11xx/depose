"""Stream the default Pulse microphone into a private mono Ogg Opus file.

Capture requires Linux, parec and FFmpeg with libopus. The input is mono
48 kHz signed 16-bit little-endian PCM. Tests can replace _source_command to
exercise the same pipeline with a synthetic PCM producer on stdout.
"""

from __future__ import annotations

import fcntl
import os
import select
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from array import array
from collections.abc import Callable
from pathlib import Path

from ._durability import open_directory, open_regular
from .ogg_serial import _CRC

_START_SECONDS = 3
_STOP_SECONDS = 3
_TERMINATE_SECONDS = 0.25
_POLL_SECONDS = 0.02
_BLOCK = 4096
_RATE = 48000
_BITRATE = 24000

# Linux ties the death signal to the launching thread. The capture thread owns
# both children and stays alive until they have been reaped.
_EXEC_WITH_PARENT = """
import ctypes, os, signal, sys
if ctypes.CDLL(None).prctl(1, signal.SIGKILL, 0, 0, 0) != 0:
    sys.exit("cannot arm capture worker parent-death signal")
if os.getppid() != int(sys.argv[1]):
    sys.exit("capture worker lost its parent")
os.execv(sys.argv[2], sys.argv[2:])
"""


class CaptureError(RuntimeError):
    """Capture could not produce a complete recording. Keep its file for recovery."""


def _source_command() -> list[str]:
    return [
        "parec", "--raw", "--device=@DEFAULT_SOURCE@", "--format=s16le",
        f"--rate={_RATE}", "--channels=1", "--latency-msec=40",
    ]


def _encoder_command() -> list[str]:
    return [
        "ffmpeg", "-nostdin", "-loglevel", "error", "-xerror",
        "-f", "s16le", "-ar", str(_RATE), "-ac", "1",
        "-probesize", "32", "-analyzeduration", "1", "-i", "pipe:0",
        "-c:a", "libopus", "-application", "voip", "-b:a", str(_BITRATE),
        "-compression_level", "5", "-frame_duration", "20", "-page_duration", "100000",
        "-flush_packets", "1", "-f", "ogg", "pipe:1",
    ]


def _spawn(command: list[str], *, stdin, stdout) -> subprocess.Popen:
    executable = shutil.which(command[0])
    if executable is None:
        raise CaptureError(f"Capture requires {command[0]}")
    return subprocess.Popen(
        [sys.executable, "-I", "-c", _EXEC_WITH_PARENT, str(os.getpid()),
         executable, *command[1:]],
        stdin=stdin, stdout=stdout, stderr=subprocess.DEVNULL,
    )


def _kill_and_reap(process: subprocess.Popen) -> None:
    if process.poll() is None:
        process.kill()
        process.wait(timeout=_TERMINATE_SECONDS)


class Capture:
    """One recording. Call start() once, then finish() to obtain its Path.

    The parent must exist and the destination must be absent. An optional
    on_level(float) runs on a separate thread with coalesced peaks in [0, 1].
    A slow callback can miss updates. It should return promptly and must not
    depend on receiving every peak or a final reset.
    """

    def __init__(self, path: Path, on_level: Callable[[float], None] | None = None,
                 on_error: Callable[[], None] | None = None):
        self.path = path
        self._on_level = on_level
        self._on_error = on_error
        self._stop = threading.Event()
        self._ready = threading.Event()
        self._error: Exception | None = None
        self._thread: threading.Thread | None = None
        self._level_changed = threading.Event()
        self._level = 0.0

    def start(self) -> None:
        """Create the private file and wait for the first complete microphone sample."""
        if self._thread is not None:
            raise CaptureError("Capture has already been started")
        self._thread = threading.Thread(target=self._record, name="depose-capture", daemon=True)
        self._thread.start()
        if not self._ready.wait(_START_SECONDS):
            self._stop.set()
            self._join()
            raise CaptureError("Timed out waiting for microphone samples")
        self._check_error()

    def finish(self) -> Path:
        """Stop accepting microphone input, drain the pipe, finalize and sync Opus."""
        if self._thread is None:
            raise CaptureError("Capture has not been started")
        self._stop.set()
        self._join()
        self._check_error()
        return self.path

    def _join(self) -> None:
        self._thread.join(_STOP_SECONDS + 2 * _TERMINATE_SECONDS + 2 * _POLL_SECONDS)
        if self._thread.is_alive():
            raise CaptureError("Timed out cleaning up capture workers")

    def _check_error(self) -> None:
        if isinstance(self._error, CaptureError):
            raise self._error
        if self._error is not None:
            raise CaptureError(f"Capture failed: {self._error}") from self._error

    def _deliver_levels(self) -> None:
        while not self._stop.is_set():
            self._level_changed.wait()
            self._level_changed.clear()
            if self._stop.is_set():
                return
            try:
                self._on_level(self._level)
            except Exception:
                return

    def _record(self) -> None:
        try:
            parent = open_directory(self.path.parent)
            try:
                self._record_at(parent)
            finally:
                os.close(parent)
        except Exception as exc:
            self._error = exc
        finally:
            self._stop.set()
            self._level_changed.set()
            self._ready.set()
        if self._error is not None and self._on_error is not None:
            self._on_error()

    def _record_at(self, parent: int) -> None:
        # Hold the lease on the inode through finalization, including when the
        # encoder still has its copy of stdout after the service dies.
        fd = os.open(self.path.name, os.O_CREAT | os.O_EXCL | os.O_WRONLY,
                     0o600, dir_fd=parent)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            try:
                self._run_workers(fd)
                if not os.fstat(fd).st_size:
                    raise CaptureError("Opus encoder produced no recording")
            finally:
                os.fsync(fd)
                os.fsync(parent)
        finally:
            os.close(fd)

    def _run_workers(self, fd: int) -> None:
        encoder = _spawn(_encoder_command(), stdin=subprocess.PIPE, stdout=fd)
        try:
            source = _spawn(_source_command(), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE)
            try:
                if self._on_level is not None:
                    threading.Thread(target=self._deliver_levels, name="depose-capture-level",
                                     daemon=True).start()
                self._pump(source, encoder)
            finally:
                source.stdout.close()
                _kill_and_reap(source)
        finally:
            encoder.stdin.close()
            _kill_and_reap(encoder)

    def _pump(self, source: subprocess.Popen, encoder: subprocess.Popen) -> None:
        reader, writer = source.stdout.fileno(), encoder.stdin.fileno()
        os.set_blocking(reader, False)
        os.set_blocking(writer, False)
        pending = b""
        trailing = b""
        saw_sample = False
        eof = False
        deadline = None
        stop_at = None
        source_error = None
        while not (eof and not pending):
            if encoder.poll() is not None:
                raise CaptureError(f"Opus encoder exited during recording ({encoder.returncode})")
            now = time.monotonic()
            if deadline is None and self._stop.is_set():
                deadline = now + _STOP_SECONDS
                if source.poll() is None:
                    source.terminate()
                    stop_at = now + _TERMINATE_SECONDS
                else:
                    source_error = "Microphone stopped before capture was finished"
            if deadline is not None and now >= deadline:
                raise CaptureError("Timed out draining microphone samples")
            if stop_at is not None and now >= stop_at and source.poll() is None:
                source.kill()
                stop_at = None
                source_error = "Microphone did not stop on termination"

            readable, writable, _ = select.select(
                [] if eof or pending else [reader], [writer] if pending else [], [], _POLL_SECONDS,
            )
            if writable:
                pending = pending[os.write(writer, pending):]
            if readable:
                block = os.read(reader, _BLOCK)
                if not block:
                    eof = True
                    if deadline is None:
                        deadline = time.monotonic() + _STOP_SECONDS
                        source_error = "Microphone stopped before capture was finished"
                    continue
                block = trailing + block
                end = len(block) & ~1
                pending, trailing = block[:end], block[end:]
                if pending:
                    saw_sample = True
                    self._ready.set()
                    if self._on_level is not None:
                        samples = array("h", pending)
                        if sys.byteorder != "little":
                            samples.byteswap()
                        self._level = max(max(samples), -min(samples)) / 32768
                        self._level_changed.set()

        encoder.stdin.close()
        try:
            if encoder.wait(timeout=max(0, deadline - time.monotonic())):
                raise CaptureError(f"Opus encoder failed to finalize ({encoder.returncode})")
            status = source.wait(timeout=max(0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired as exc:
            raise CaptureError("Timed out finalizing microphone capture") from exc
        if not saw_sample:
            raise CaptureError("Microphone returned no samples")
        if trailing:
            raise CaptureError("Microphone returned a partial PCM sample")
        if source_error or status not in (0, -signal.SIGTERM):
            raise CaptureError(source_error or f"Microphone failed ({status})")


def _ogg_checksum(page: bytearray) -> bytes:
    page[22:26] = b"\0" * 4
    crc = 0
    for byte in page:
        crc = ((crc << 8) & 0xFFFFFFFF) ^ _CRC[(crc >> 24) ^ byte]
    return crc.to_bytes(4, "little")


def _audio_prefix(source) -> tuple[int, bytearray] | None:
    """Find the final complete audio page of a contiguous capture stream."""
    serial = None
    sequence = 0
    granule = 0
    pre_skip = 0
    last = None
    while header := source.read(27):
        offset = source.tell() - len(header)
        if len(header) != 27 or header[:5] != b"OggS\0":
            break
        flags = header[5]
        if flags not in (0, 4, 2) or (flags == 2) != (sequence == 0):
            break
        if int.from_bytes(header[18:22], "little") != sequence:
            break
        if sequence == 0:
            serial = header[14:18]
        if header[14:18] != serial:
            break
        laces = source.read(header[26])
        body = source.read(sum(laces))
        if len(laces) != header[26] or len(body) != sum(laces) or not laces or laces[-1] == 255:
            break
        page = bytearray(header + laces + body)
        if _ogg_checksum(page) != header[22:26]:
            break
        page[22:26] = header[22:26]
        position = int.from_bytes(header[6:14], "little", signed=True)
        if sequence == 0:
            if laces != b"\x13" or body[:10] != b"OpusHead\x01\x01" or body[18] != 0 or position != 0:
                break
            pre_skip = int.from_bytes(body[10:12], "little")
        elif sequence == 1:
            if not body.startswith(b"OpusTags") or position != 0 or flags:
                break
        else:
            if position <= max(granule, pre_skip):
                break
            granule = position
            last = offset, page
            if flags == 4:
                break
        sequence += 1
    return last


def salvage(path: Path) -> Path | None:
    """Return playable audio from an inactive capture, or None without audio.

    A complete stream returns path. For damage or interruption, publish a
    separate .recovered.ogg file from the contiguous valid pages. The original
    is retained. A live writer or conflicting recovery raises CaptureError.
    """
    parent = open_directory(path.parent)
    try:
        with os.fdopen(open_regular(parent, path.name), "rb") as source:
            try:
                fcntl.flock(source, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise CaptureError("Capture is still open for recording") from exc
            last = _audio_prefix(source)
            if last is None:
                return None
            offset, page = last
            if page[5] == 4 and offset + len(page) == os.fstat(source.fileno()).st_size:
                os.fsync(source.fileno())
                return path
            page[5] |= 4
            page[22:26] = _ogg_checksum(page)
            return _publish_recovery(path, parent, source, offset, page)
    finally:
        os.close(parent)


def _publish_recovery(path, parent, source, offset, page) -> Path:
    destination = path.with_name(path.name + ".recovered.ogg")
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".capture-", suffix=".partial") as output:
        source.seek(0)
        remaining = offset
        while remaining:
            block = source.read(min(remaining, 65536))
            if not block:
                raise CaptureError("Capture changed while recovering audio")
            output.write(block)
            remaining -= len(block)
        output.write(page)
        output.flush()
        os.fsync(output.fileno())
        try:
            os.link(Path(output.name).name, destination.name, src_dir_fd=parent, dst_dir_fd=parent)
        except FileExistsError:
            try:
                existing_fd = open_regular(parent, destination.name)
            except OSError as exc:
                raise CaptureError("Cannot open the existing recovered capture") from exc
            with os.fdopen(existing_fd, "rb") as existing:
                output.seek(0)
                while True:
                    block = output.read(65536)
                    if block != existing.read(65536):
                        raise CaptureError("A different recovered capture already exists") from None
                    if not block:
                        break
        os.fsync(parent)
    return destination
