import ctypes
import json
import os
import signal
import subprocess
import sys
import threading
import time

import pytest

from depose import intake_audio as audio

_SAMPLES = """
import math, os, struct, sys, time
tone = struct.pack("<4800h", *(int(16384 * math.sin(i * math.tau / 120)) for i in range(4800)))
"""


def _source(monkeypatch, code, *args):
    monkeypatch.setattr(audio, "_source_command",
                        lambda: [sys.executable, "-c", _SAMPLES + code, *map(str, args)])


def _wait(predicate, timeout=8):
    deadline = time.monotonic() + timeout
    while not predicate():
        assert time.monotonic() < deadline, "capture event timed out"
        time.sleep(0.01)


def _probe(path):
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", path],
        check=True, capture_output=True, timeout=8,
    )
    info = json.loads(probe.stdout)
    stream, = info["streams"]
    assert info["format"]["format_name"] == "ogg"
    assert stream["codec_name"] == "opus"
    assert stream["channels"] == 1
    return float(stream["duration"])


def _decode(path, destination=subprocess.PIPE):
    return subprocess.run(
        ["ffmpeg", "-v", "error", "-xerror", "-i", path, "-f", "s16le", "pipe:1"],
        stdout=destination, stderr=subprocess.PIPE, check=True, timeout=15,
    ).stdout


def _pages(data):
    start = 0
    while start < len(data):
        assert data[start:start + 4] == b"OggS"
        header_end = start + 27 + data[start + 26]
        end = header_end + sum(data[start + 27:header_end])
        yield start, end
        start = end


def test_one_sample_is_playable_and_peak_is_normalized(tmp_path, monkeypatch):
    # A sub-frame press keeps its sample. An unresponsive meter cannot hold key-up.
    sample = r"os.write(1, b'\x00\x80'); time.sleep(30)"
    _source(monkeypatch, sample)
    seen = threading.Event()
    release = threading.Event()
    levels = []

    def level(value):
        levels.append(value)
        seen.set()
        release.wait(8)

    path = tmp_path / "short.ogg"
    capture = audio.Capture(path, level)
    capture.start()
    try:
        assert seen.wait(5)
        assert levels == [1.0]
        assert capture.finish() == path
        _probe(path)
        assert len(_decode(path)) == 2
        assert audio.salvage(path) == path
        assert path.stat().st_mode & 0o777 == 0o600
    finally:
        release.set()
        capture.finish()


def test_stop_drains_tail_and_streams_before_key_up(tmp_path, monkeypatch):
    # The producer writes its last samples during termination. Closing FFmpeg
    # stdin when finish starts drops that burst.
    marker = tmp_path / "written"
    _source(monkeypatch, """
import signal
def finish(*_):
    for i in range(4):
        os.write(1, tone)
    sys.exit(0)
signal.signal(signal.SIGTERM, finish)
for i in range(20):
    os.write(1, tone)
open(sys.argv[1], "w").close()
time.sleep(30)
""", marker)
    path = tmp_path / "capture.ogg"
    capture = audio.Capture(path)
    capture.start()
    try:
        _wait(lambda: marker.exists() and path.stat().st_size > 512)
        with pytest.raises(audio.CaptureError, match="still open"):
            audio.salvage(path)
    finally:
        capture.finish()
    _probe(path)
    assert len(_decode(path)) == 24 * 9600


def test_capture_keeps_more_than_258_seconds(tmp_path, monkeypatch):
    # An upload window is not a local recording duration limit.
    marker = tmp_path / "written"
    _source(monkeypatch, """
for i in range(2591):
    os.write(1, tone)
open(sys.argv[1], "w").close()
time.sleep(30)
""", marker)
    path = tmp_path / "long.ogg"
    capture = audio.Capture(path)
    capture.start()
    try:
        _wait(marker.exists, timeout=20)
    finally:
        capture.finish()
    assert _probe(path) == pytest.approx(259.1065, abs=0.001)
    with (tmp_path / "long.pcm").open("wb") as pcm:
        _decode(path, pcm)
        assert pcm.tell() == 2591 * 9600


def test_interrupted_pages_are_recovered_without_touching_original(tmp_path):
    # A hard service death must end both workers. A damaged page cannot bridge
    # two otherwise valid parts of the recording.
    path = tmp_path / "crashed.ogg"
    pids_path = tmp_path / "workers"
    source_code = _SAMPLES + "for _ in range(30): os.write(1, tone)\ntime.sleep(30)"
    # Adopt and reap the workers even when testing a broken death policy.
    prctl = ctypes.CDLL(None, use_errno=True).prctl
    original = ctypes.c_int()
    assert prctl(37, ctypes.byref(original), 0, 0, 0) == 0
    assert prctl(36, 1, 0, 0, 0) == 0
    reaped = set()
    workers = []
    child = None
    try:
        with pids_path.open("wb") as reports:
            child = subprocess.Popen([sys.executable, "-c", f"""
import sys, time
from pathlib import Path
from depose import intake_audio as audio
audio._source_command = lambda: [sys.executable, "-c", {source_code!r}]
spawn = audio._spawn
def report(*args, **kwargs):
    process = spawn(*args, **kwargs)
    print(process.pid, flush=True)
    return process
audio._spawn = report
audio.Capture(Path(sys.argv[1])).start()
time.sleep(30)
""", path], stdout=reports)
        _wait(lambda: path.exists() and path.stat().st_size > 2000)
        workers = [int(pid) for pid in pids_path.read_bytes().splitlines()]
        assert len(workers) == 2
        child.kill()
        child.wait(timeout=3)
        for pid in workers:
            _wait(lambda: os.waitpid(pid, os.WNOHANG)[0] == pid, timeout=3)
            reaped.add(pid)
        interrupted = path.read_bytes()
        recovery = audio.salvage(path)
        assert recovery != path
        _probe(recovery)
        assert path.read_bytes() == interrupted
        assert audio.salvage(path) == recovery
        pages = list(_pages(interrupted))
        assert len(pages) >= 6
        assert all(interrupted[start + 5] != 4 for start, _ in pages)
        corrupt = tmp_path / "corrupt.ogg"
        start, end = pages[4]
        damaged = bytearray(interrupted)
        damaged[end - 1] ^= 1
        corrupt.write_bytes(damaged)
        truncated = tmp_path / "truncated.ogg"
        truncated.write_bytes(interrupted[:end - 1])
        assert audio.salvage(corrupt).read_bytes() == audio.salvage(truncated).read_bytes()
        recovered = _decode(audio.salvage(corrupt))
        assert recovered and _decode(audio.salvage(path)).startswith(recovered)
        assert corrupt.read_bytes() == damaged
        assert truncated.read_bytes() == interrupted[:end - 1]
        header = tmp_path / "header.ogg"
        header.write_bytes(interrupted[:pages[1][1]])
        assert audio.salvage(header) is None
    finally:
        try:
            if child is not None:
                if child.poll() is None:
                    child.kill()
                child.wait(timeout=3)
                workers = [int(pid) for pid in pids_path.read_bytes().splitlines()]
            for pid in set(workers) - reaped:
                try:
                    if not os.waitpid(pid, os.WNOHANG)[0]:
                        os.kill(pid, signal.SIGKILL)
                        _wait(lambda: os.waitpid(pid, os.WNOHANG)[0] == pid, timeout=3)
                except ChildProcessError:
                    pass
        finally:
            assert prctl(36, original.value, 0, 0, 0) == 0


def test_stalled_encoder_cleanup_is_bounded(tmp_path, monkeypatch):
    # A blocked encoder never lets finish report success or strand workers.
    workers = []
    spawn = audio._spawn

    def watch(*args, **kwargs):
        worker = spawn(*args, **kwargs)
        workers.append(worker)
        return worker

    monkeypatch.setattr(audio, "_spawn", watch)
    monkeypatch.setattr(audio, "_STOP_SECONDS", 0.3)
    _source(monkeypatch, "while True: os.write(1, tone)")
    path = tmp_path / "stalled.ogg"
    capture = audio.Capture(path)
    capture.start()
    try:
        _wait(lambda: path.stat().st_size > 512)
        os.kill(workers[0].pid, signal.SIGSTOP)
    finally:
        started = time.monotonic()
        with pytest.raises(audio.CaptureError, match="Timed out"):
            capture.finish()
    assert time.monotonic() - started < 1.5
    assert all(worker.returncode is not None for worker in workers)
    assert path.stat().st_size > 512


def test_capture_refuses_existing_path_and_reports_missing_samples(tmp_path, monkeypatch):
    existing = tmp_path / "existing.ogg"
    existing.write_bytes(b"previous recording")
    _source(monkeypatch, "sys.exit(11)")
    with pytest.raises(audio.CaptureError, match="File exists"):
        audio.Capture(existing).start()
    assert existing.read_bytes() == b"previous recording"
    path = tmp_path / "empty.ogg"
    capture = audio.Capture(path)
    with pytest.raises(audio.CaptureError, match="no samples"):
        capture.start()
    with pytest.raises(audio.CaptureError, match="no samples"):
        capture.finish()
    assert audio.salvage(path) is None


def test_microphone_failure_keeps_the_accepted_audio(tmp_path, monkeypatch):
    # An unexpected EOF after audible PCM is a failed capture with recoverable
    # audio. Its successful encoding does not turn source failure into success.
    _source(monkeypatch, "os.write(1, tone); time.sleep(0.2); sys.exit(11)")
    path = tmp_path / "failed.ogg"
    capture = audio.Capture(path)
    capture.start()
    _wait(lambda: not capture._thread.is_alive())
    with pytest.raises(audio.CaptureError, match="stopped before"):
        capture.finish()
    assert len(_decode(audio.salvage(path))) == 9600


def test_source_ignoring_stop_is_killed_after_bounded_grace(tmp_path, monkeypatch):
    _source(monkeypatch, """
import signal
signal.signal(signal.SIGTERM, signal.SIG_IGN)
os.write(1, tone)
time.sleep(30)
""")
    path = tmp_path / "resistant.ogg"
    capture = audio.Capture(path)
    capture.start()
    started = time.monotonic()
    with pytest.raises(audio.CaptureError, match="did not stop"):
        capture.finish()
    assert time.monotonic() - started < 1.5
    assert len(_decode(audio.salvage(path))) == 9600
