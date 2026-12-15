"""Stream the default Pulse microphone into a private mono Ogg Opus file.

Capture requires Linux, parec and FFmpeg with libopus. The input is mono
48 kHz signed 16-bit little-endian PCM. Tests can replace _source_command to
exercise the same pipeline with a synthetic PCM producer on stdout.
"""

from __future__ import annotations

import fcntl
import hashlib
import os
import select
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
from array import array
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from ._durability import open_directory, open_regular
from .domain import Sha256
from .ogg_serial import _CRC

_START_SECONDS = 3
_STOP_SECONDS = 3
_TERMINATE_SECONDS = 0.25
_POLL_SECONDS = 0.01
_BLOCK = 4096
_RATE = 48000
_LEVEL_WINDOW_SAMPLES = _RATE // 25  # 40 ms meter window independent of capture fragment size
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


@dataclass(frozen=True)
class SealedPeak:
    """The maximum PCM sample magnitude bound to a completed Opus stream."""

    peak: int
    sha256: str

    def wire(self):
        return {"peak": self.peak, "sha256": self.sha256}

    @classmethod
    def parse(cls, data):
        if not isinstance(data, dict) or data.keys() != {"peak", "sha256"}:
            raise ValueError("invalid sealed capture peak")
        if type(data["peak"]) is not int or not 0 <= data["peak"] <= 32768:
            raise ValueError("invalid sealed capture peak")
        return cls(data["peak"], str(Sha256.parse(data["sha256"])))


class CaptureError(RuntimeError):
    """Capture could not produce a complete recording. Keep its file for recovery.

    The code is a content-free classification suitable for take metadata.
    """

    def __init__(self, message: str, *, code: str = "capture-failed"):
        super().__init__(message)
        self.code = code


def _source_command(device: str | None = None) -> list[str]:
    target = "@DEFAULT_SOURCE@" if device is None else device
    return [
        "parec", "--raw", f"--device={target}", "--format=s16le",
        f"--rate={_RATE}", "--channels=1", "--latency-msec=10", "--process-time-msec=5",
    ]


def _encoder_command() -> list[str]:
    return [
        "ffmpeg", "-nostdin", "-loglevel", "error", "-xerror", "-filter_threads", "1",
        "-f", "s16le", "-ar", str(_RATE), "-ac", "1",
        "-probesize", "32", "-analyzeduration", "1", "-i", "pipe:0",
        "-c:a", "libopus", "-application", "voip", "-b:a", str(_BITRATE),
        "-compression_level", "5", "-frame_duration", "20", "-page_duration", "100000",
        "-flush_packets", "1", "-f", "ogg", "pipe:1",
    ]


_PDEATH_HELPER: Path | None = None
_PDEATH_CHECKED = False


def _pdeath_exec_binary() -> Path | None:
    global _PDEATH_HELPER, _PDEATH_CHECKED
    if _PDEATH_CHECKED and (_PDEATH_HELPER is None or _PDEATH_HELPER.is_file()):
        return _PDEATH_HELPER
    from .intake_pill import ensure_pdeath_exec

    _PDEATH_HELPER = ensure_pdeath_exec()
    _PDEATH_CHECKED = True
    return _PDEATH_HELPER


def _spawn(command: list[str], *, stdin, stdout) -> subprocess.Popen:
    executable = shutil.which(command[0])
    if executable is None:
        raise CaptureError(f"Capture requires {command[0]}", code="capture-worker-unavailable")
    helper = _pdeath_exec_binary()
    argv = (
        [str(helper), str(os.getpid()), executable, *command[1:]]
        if helper is not None
        else [sys.executable, "-I", "-S", "-c", _EXEC_WITH_PARENT, str(os.getpid()),
              executable, *command[1:]]
    )
    try:
        return subprocess.Popen(argv, stdin=stdin, stdout=stdout, stderr=subprocess.DEVNULL)
    except OSError as exc:
        raise CaptureError(f"Cannot launch {command[0]}", code="capture-worker-unavailable") from exc


_DEFAULT_SOURCE_COMMAND = _source_command
_DEFAULT_SPAWN = _spawn


class _PulseStream:
    """Process-like handle over a single stream from the warm libpulse helper."""

    def __init__(self, client: AudioClient, read_fd: int):
        self._client = client
        self.stdout = os.fdopen(read_fd, "rb", buffering=0)
        self._stop_sent = False
        self._returncode: int | None = None

    def poll(self) -> int | None:
        return self._returncode

    def terminate(self) -> None:
        if self._returncode is not None or self._stop_sent:
            return
        self._stop_sent = True
        if not self._client._send_command(b"stop"):
            self._returncode = 1

    def kill(self) -> None:
        if self._returncode is not None:
            return
        if not self._stop_sent:
            self._stop_sent = True
            if not self._client._send_command(b"abort"):
                self._returncode = 1
        else:
            # A stop command is already in flight; drain or reset in wait().
            self._client._reset_on_abort()
            self._returncode = -signal.SIGKILL

    def wait(self, timeout: float | None = None) -> int:
        if self._returncode is not None:
            return self._returncode
        if not self._stop_sent:
            self._stop_sent = True
            if not self._client._send_command(b"stop"):
                self._returncode = 1
                return 1
        reply = self._client._recv_reply(timeout=_TERMINATE_SECONDS if timeout is None else timeout)
        if reply is None:
            self._client.close()
            raise subprocess.TimeoutExpired("depose-intake-audio", timeout or _TERMINATE_SECONDS)
        self._returncode = 0 if reply == b"0" else 1
        return self._returncode


class AudioClient:
    """Warm idle PipeWire/PulseAudio helper with zero open streams between takes."""

    def __init__(self):
        self._process: subprocess.Popen | None = None
        self._channel: socket.socket | None = None
        self._restart_after = 0.0
        self._lock = threading.Lock()

    def _ensure_unlocked(self) -> bool:
        if self._process is not None and self._process.poll() is None and self._channel is not None:
            return True
        self._close_unlocked()
        now = time.monotonic()
        if now < self._restart_after:
            return False
        self._restart_after = now + 2.0
        from .intake_pill import ensure_audio_helper

        helper = ensure_audio_helper()
        if helper is None:
            return False
        sender, reader = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        with reader:
            try:
                self._process = subprocess.Popen(
                    [str(helper), str(reader.fileno()), str(os.getpid())],
                    pass_fds=(reader.fileno(),),
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            except OSError:
                sender.close()
                return False
        self._channel = sender
        return True

    def warm(self) -> bool:
        with self._lock:
            return self._ensure_unlocked()

    def source_available(self, name: str) -> bool | None:
        with self._lock:
            if not self._ensure_unlocked() or self._channel is None:
                return None
            try:
                self._channel.settimeout(2.0)
                self._channel.sendall(f"check\n{name}".encode("utf-8"))
                reply = self._channel.recv(64)
            except OSError:
                self._close_unlocked()
                return None
            if reply == b"1":
                return True
            if reply == b"0":
                return False
            return None

    def open_stream(self, device: str | None) -> _PulseStream | None:
        with self._lock:
            if not self._ensure_unlocked() or self._channel is None:
                return None
            read_fd, write_fd = os.pipe2(os.O_CLOEXEC)
            try:
                payload = f"start\n{device or ''}".encode("utf-8")
                self._channel.settimeout(2.5)
                self._channel.sendmsg(
                    [payload],
                    [(socket.SOL_SOCKET, socket.SCM_RIGHTS, array("i", [write_fd]))],
                )
            except OSError:
                os.close(write_fd)
                os.close(read_fd)
                self._close_unlocked()
                return None
            os.close(write_fd)
            try:
                reply = self._channel.recv(64)
            except OSError:
                os.close(read_fd)
                self._close_unlocked()
                return None
            if reply != b"OK":
                os.close(read_fd)
                return None
            return _PulseStream(self, read_fd)

    def _send_command(self, payload: bytes) -> bool:
        with self._lock:
            if self._channel is None:
                return False
            try:
                self._channel.settimeout(1.0)
                self._channel.sendall(payload)
                return True
            except OSError:
                self._close_unlocked()
                return False

    def _recv_reply(self, *, timeout: float) -> bytes | None:
        with self._lock:
            if self._channel is None:
                return None
            try:
                self._channel.settimeout(timeout)
                reply = self._channel.recv(64)
                return reply if reply else None
            except TimeoutError:
                return None
            except OSError:
                self._close_unlocked()
                return None

    def _reset_on_abort(self) -> None:
        with self._lock:
            self._close_unlocked()

    def _close_unlocked(self) -> None:
        if self._channel is not None:
            try:
                self._channel.close()
            except OSError:
                pass
            self._channel = None
        if self._process is not None:
            if self._process.poll() is None:
                self._process.terminate()
                try:
                    self._process.wait(timeout=1)
                except subprocess.TimeoutExpired:
                    self._process.kill()
                    self._process.wait()
            self._process = None

    def close(self) -> None:
        with self._lock:
            self._close_unlocked()


def _kill_and_reap(process: subprocess.Popen) -> None:
    if process.poll() is None:
        process.kill()
        try:
            process.wait(timeout=_TERMINATE_SECONDS)
        except subprocess.TimeoutExpired as exc:
            raise CaptureError("Timed out reaping a capture worker",
                               code="capture-cleanup-timeout") from exc


class Capture:
    """One recording. Call start() once, then finish() to obtain its Path.

    The parent must exist and the destination must be absent. An optional
    on_level(float) runs on a separate thread with coalesced peaks in [0, 1].
    A slow callback can miss updates. It should return promptly and must not
    depend on receiving every peak or a final reset. An optional on_error()
    runs outside the capture thread after the file has been closed.
    """

    def __init__(self, path: Path, on_level: Callable[[float], None] | None = None,
                 on_error: Callable[[], None] | None = None, *, device: str | None = None,
                 audio_client: AudioClient | None = None):
        self.path = path
        self._device = device
        self._audio_client = audio_client
        self.on_pcm = None
        self._on_level = on_level
        self._on_error = on_error
        self._stop = threading.Event()
        self._ready = threading.Event()
        self._encoded = threading.Event()
        self.encoded_ns = None
        self.synced_ns = None
        self._startup_error: CaptureError | None = None
        self._error: Exception | None = None
        self._thread: threading.Thread | None = None
        self._level_changed = threading.Event()
        self._level = 0.0
        self._level_emitted = False
        self._window_samples = 0
        self._window_peak = 0
        self._peak = 0
        self._sealed_peak: SealedPeak | None = None

    def start(self) -> None:
        """Create the private file and wait for the first complete microphone sample."""
        if self._thread is not None:
            raise CaptureError("Capture has already been started")
        self._thread = threading.Thread(target=self._record, name="depose-capture", daemon=True)
        self._thread.start()
        if not self._ready.wait(_START_SECONDS):
            self._startup_error = CaptureError(
                "Timed out waiting for microphone samples", code="capture-start-timeout",
            )
            self._stop.set()
            self._thread.join()
        self._check_error()

    def request_stop(self) -> None:
        """Signal key release without waiting for encoding or disk synchronization."""
        self._stop.set()

    def finish(self) -> Path:
        """Stop accepting microphone input, drain the pipe, finalize and sync Opus."""
        if self._thread is None:
            raise CaptureError("Capture has not been started")
        self._stop.set()
        # Worker deadlines apply to the pipes and child processes. Storage must
        # finish sealing the file before the caller can use it.
        self._thread.join()
        self._check_error()
        return self.path

    def wait_encoded(self):
        """Allow local preparation of validated Opus. Only finish authorizes upload or delivery."""
        self._encoded.wait()
        if self._sealed_peak is not None:
            return self.path, self._sealed_peak
        return None

    @property
    def sealed_peak(self) -> SealedPeak | None:
        return self._sealed_peak

    def _check_error(self) -> None:
        if self._startup_error is not None:
            raise self._startup_error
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
        except OSError as exc:
            self._error = CaptureError(f"Capture storage failed: {exc}", code="capture-storage-failed")
        except Exception as exc:
            self._error = exc
        finally:
            self._stop.set()
            self._level_changed.set()
            self._ready.set()
            self._encoded.set()
        if self._error is not None and self._on_error is not None:
            threading.Thread(target=self._on_error, name="depose-capture-error", daemon=True).start()

    def _record_at(self, parent: int) -> None:
        # Hold the lease on the inode through finalization, including when the
        # encoder still has its copy of stdout after the service dies.
        fd = os.open(self.path.name, os.O_CREAT | os.O_EXCL | os.O_RDWR,
                     0o600, dir_fd=parent)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            try:
                self._run_workers(fd)
                with os.fdopen(os.dup(fd), "rb") as audio:
                    audio.seek(0)
                    self._sealed_peak = SealedPeak(self._peak, hashlib.file_digest(audio, "sha256").hexdigest())
                self.encoded_ns = time.monotonic_ns()
                self._encoded.set()
            finally:
                try:
                    os.fsync(fd)
                finally:
                    os.fsync(parent)
                self.synced_ns = time.monotonic_ns()
        finally:
            os.close(fd)

    def _run_workers(self, fd: int) -> None:
        source = None
        if (self._audio_client is not None
                and _source_command is _DEFAULT_SOURCE_COMMAND
                and _spawn is _DEFAULT_SPAWN):
            # Start PipeWire capture first so stream open overlaps FFmpeg startup.
            source = self._audio_client.open_stream(self._device)
        try:
            encoder = _spawn(_encoder_command(), stdin=subprocess.PIPE, stdout=fd)
        except BaseException:
            if source is not None:
                source.stdout.close()
                _kill_and_reap(source)
            raise
        try:
            if source is None:
                command = _source_command() if self._device is None else _source_command(self._device)
                source = _spawn(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE)
            try:
                if self._on_level is not None:
                    threading.Thread(target=self._deliver_levels, name="depose-capture-level",
                                     daemon=True).start()
                samples, source_error = self._pump(source, encoder, fd)
                encoder.stdin.close()
                _finalize_encoder(encoder, fd)
                if source_error is not None:
                    raise source_error
                if not _complete_output(fd, samples):
                    raise CaptureError("Opus output does not seal every PCM sample",
                                       code="capture-output-incomplete")
            finally:
                source.stdout.close()
                _kill_and_reap(source)
        finally:
            encoder.stdin.close()
            _kill_and_reap(encoder)

    def _pump(self, source: subprocess.Popen, encoder: subprocess.Popen,
              fd: int) -> tuple[int, CaptureError | None]:
        reader, writer = source.stdout.fileno(), encoder.stdin.fileno()
        os.set_blocking(reader, False)
        os.set_blocking(writer, False)
        pending = b""
        trailing = b""
        samples = 0
        stopping = False
        source_signalled = False
        forced_stop = False
        quiet_since = None
        source_budget = _STOP_SECONDS
        observed_at = time.monotonic()
        encoder_progress = _OutputProgress(fd)
        while True:
            if encoder.poll() is not None:
                raise CaptureError("Opus encoder exited during recording", code="capture-encoder-failed")
            if self._stop.is_set() and not stopping:
                stopping = True
                observed_at = time.monotonic()
                quiet_since = None
                if source.poll() is None:
                    source.terminate()
                    source_signalled = True

            if pending:
                _, writable, _ = select.select([], [writer], [], _POLL_SECONDS)
                if writable:
                    try:
                        pending = pending[os.write(writer, pending):]
                    except BrokenPipeError as exc:
                        raise CaptureError("Opus encoder closed its input",
                                           code="capture-encoder-failed") from exc
                    encoder_progress.reset()
                else:
                    if encoder_progress.expired():
                        raise CaptureError("Timed out feeding PCM to the Opus encoder",
                                           code="capture-encoder-drain-timeout")
                    observed_at = time.monotonic()
                continue

            readable, _, _ = select.select([reader], [], [], _POLL_SECONDS)
            now = time.monotonic()
            if readable:
                block = os.read(reader, _BLOCK)
                if not block:
                    break
                block = trailing + block
                end = len(block) & ~1
                pending, trailing = block[:end], block[end:]
                if pending:
                    samples += len(pending) // 2
                    if feed := self.on_pcm:
                        feed(pending)
                    self._ready.set()
                    self._measure_level(pending)
                quiet_since = None
            elif quiet_since is None:
                quiet_since = now

            if stopping:
                # Encoder backpressure and descheduling do not consume the
                # source's drain budget. A producer that keeps writing is bounded.
                source_budget -= min(now - observed_at, _POLL_SECONDS)
                observed_at = now
                quiet = quiet_since is not None and now - quiet_since >= _TERMINATE_SECONDS
                if quiet or source_budget <= 0:
                    if source.poll() is None and not forced_stop:
                        source.kill()
                        forced_stop = True
                        quiet_since = None
                        source_budget = _TERMINATE_SECONDS
                    elif not readable:
                        # Recheck readiness after polling the process. Its
                        # final close may have raced with the earlier wait.
                        if not select.select([reader], [], [], 0)[0]:
                            return samples, CaptureError("Timed out closing the microphone pipe",
                                                         code="capture-source-stop-timeout")
                    elif source_budget < -_TERMINATE_SECONDS:
                        return samples, CaptureError("Microphone pipe kept producing after shutdown",
                                                     code="capture-source-stop-timeout")

        try:
            status = source.wait(timeout=_TERMINATE_SECONDS)
        except subprocess.TimeoutExpired:
            return samples, CaptureError("Microphone did not exit after closing its pipe",
                                         code="capture-source-stop-timeout")
        if not samples:
            return samples, CaptureError("Microphone returned no samples", code="capture-no-samples")
        if trailing:
            return samples, CaptureError("Microphone returned a partial PCM sample",
                                         code="capture-partial-sample")
        if forced_stop:
            return samples, CaptureError("Microphone did not stop on termination",
                                         code="capture-source-stop-timeout")
        if not source_signalled or status not in (0, -signal.SIGTERM):
            return samples, CaptureError("Microphone stopped before capture was finished",
                                         code="capture-source-ended")
        return samples, None

    def _measure_level(self, pending: bytes) -> None:
        samples = array("h", pending)
        if sys.byteorder != "little":
            samples.byteswap()
        peak = max(max(samples), -min(samples))
        self._peak = max(self._peak, peak)
        if self._on_level is None:
            return
        if not self._level_emitted:
            self._level = peak / 32768
            self._level_emitted = True
            self._window_peak = 0
            self._window_samples = 0
            self._level_changed.set()
            return
        self._window_peak = max(self._window_peak, peak)
        self._window_samples += len(samples)
        if self._window_samples >= _LEVEL_WINDOW_SAMPLES:
            self._level = self._window_peak / 32768
            self._window_peak = 0
            self._window_samples = 0
            self._level_changed.set()


class _OutputProgress:
    """Bound consecutive idle waits while allowing the encoder to make progress."""

    def __init__(self, fd: int):
        self.fd = fd
        self.size = 0
        self.reset()

    def reset(self) -> None:
        self.idle_since = None

    def expired(self) -> bool:
        now = time.monotonic()
        if self.idle_since is None:
            self.size = os.fstat(self.fd).st_size
            self.idle_since = now
            return False
        if now - self.idle_since < _STOP_SECONDS:
            return False
        size = os.fstat(self.fd).st_size
        if size != self.size:
            self.size = size
            self.idle_since = now
            return False
        return True


def _finalize_encoder(encoder: subprocess.Popen, fd: int) -> None:
    progress = _OutputProgress(fd)
    while encoder.poll() is None:
        try:
            encoder.wait(timeout=_POLL_SECONDS)
        except subprocess.TimeoutExpired:
            if progress.expired() and encoder.poll() is None:
                raise CaptureError("Timed out finalizing the Opus encoder",
                                   code="capture-encoder-finalize-timeout") from None
    if encoder.returncode:
        raise CaptureError("Opus encoder failed to finalize", code="capture-encoder-failed")


def _complete_output(fd: int, samples: int) -> bool:
    # FFmpeg owns the stream. Check its Opus pre-skip and the final page's
    # CRC and granule without scanning the audio on the key-release path.
    head = os.pread(fd, 47, 0)
    if len(head) != 47 or head[:5] != b"OggS\0" or head[28:38] != b"OpusHead\x01\x01":
        return False
    pre_skip = int.from_bytes(head[38:40], "little")
    size = os.fstat(fd).st_size
    offset = max(0, size - (27 + 255 + 255 * 255))
    tail = os.pread(fd, size - offset, offset)
    end = len(tail)
    while (start := tail.rfind(b"OggS\0\x04", 0, end)) != -1:
        end = start
        page = bytearray(tail[start:])
        if len(page) < 27 or page[14:18] != head[14:18]:
            continue
        header_end = 27 + page[26]
        if header_end + sum(page[27:header_end]) != len(page):
            continue
        granule = int.from_bytes(page[6:14], "little")
        checksum = bytes(page[22:26])
        if granule == pre_skip + samples and _ogg_checksum(page) == checksum:
            return True
    return False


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
