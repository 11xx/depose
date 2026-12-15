import ctypes
import fcntl
import hashlib
import json
import math
import os
import signal
import struct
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


def _tone_pcm():
    return struct.pack("<4800h", *(int(16384 * math.sin(i * math.tau / 120)) for i in range(4800)))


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
        stdin=subprocess.DEVNULL, check=True, capture_output=True, timeout=8,
    )
    info = json.loads(probe.stdout)
    stream, = info["streams"]
    assert info["format"]["format_name"] == "ogg"
    assert stream["codec_name"] == "opus"
    assert stream["channels"] == 1
    return float(stream["duration"])


def _decode(path, destination=subprocess.PIPE):
    return subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-xerror", "-i", path, "-f", "s16le", "pipe:1"],
        stdin=subprocess.DEVNULL, stdout=destination, stderr=subprocess.PIPE, check=True, timeout=15,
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
        assert capture.sealed_peak == audio.SealedPeak(32768, hashlib.sha256(path.read_bytes()).hexdigest())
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
    pcm = bytearray()
    capture.on_pcm = pcm.extend
    capture.start()
    try:
        _wait(lambda: marker.exists() and path.stat().st_size > 512)
        assert pcm.startswith(_tone_pcm())
        with pytest.raises(audio.CaptureError, match="still open"):
            audio.salvage(path)
    finally:
        capture.finish()
    _probe(path)
    assert pcm == _tone_pcm() * 24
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
    stopped = threading.Event()
    backpressured = threading.Event()
    select = audio.select.select

    def watch(*args, **kwargs):
        worker = spawn(*args, **kwargs)
        if worker.stdin is not None:
            fcntl.fcntl(worker.stdin, fcntl.F_SETPIPE_SZ, 4096)
        workers.append(worker)
        return worker

    def observe_backpressure(rlist, wlist, xlist, timeout=None):
        was_stopped = stopped.is_set()
        result = select(rlist, wlist, xlist, timeout)
        if was_stopped and wlist and not result[1]:
            backpressured.set()
        return result

    monkeypatch.setattr(audio, "_spawn", watch)
    monkeypatch.setattr(audio.select, "select", observe_backpressure)
    _source(monkeypatch, "while True: os.write(1, tone)")
    path = tmp_path / "stalled.ogg"
    capture = audio.Capture(path)
    capture.start()
    try:
        _wait(lambda: path.stat().st_size > 512 or not capture._thread.is_alive())
        assert capture._thread.is_alive(), f"capture ended during setup: {capture._error!r}"
        os.kill(workers[0].pid, signal.SIGSTOP)
        stopped.set()
        assert backpressured.wait(5)
        monkeypatch.setattr(audio, "_STOP_SECONDS", 0.3)
    except BaseException:
        monkeypatch.setattr(audio, "_STOP_SECONDS", 0.3)
        try:
            capture.finish()
        except audio.CaptureError:
            pass
        raise
    started = time.monotonic()
    with pytest.raises(audio.CaptureError, match="Timed out") as error:
        capture.finish()
    assert error.value.code == "capture-encoder-drain-timeout"
    assert time.monotonic() - started < 1.5
    assert len(workers) == 2 and all(worker.returncode is not None for worker in workers)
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
    with pytest.raises(audio.CaptureError, match="stopped before") as error:
        capture.finish()
    assert error.value.code == "capture-source-ended"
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
    with pytest.raises(audio.CaptureError, match="did not stop") as error:
        capture.finish()
    assert error.value.code == "capture-source-stop-timeout"
    assert time.monotonic() - started < 1.5
    assert len(_decode(audio.salvage(path))) == 9600


@pytest.mark.parametrize("bursts", [3, 184])
def test_stop_drains_pcm_after_scheduler_pause(tmp_path, monkeypatch, bursts):
    marker = tmp_path / "written"
    _source(monkeypatch, """
import signal
def finish(*_):
    os.write(1, b'\\x00\\x80')
    sys.exit(0)
signal.signal(signal.SIGTERM, finish)
for _ in range(int(sys.argv[2])):
    os.write(1, tone)
open(sys.argv[1], "w").close()
time.sleep(30)
""", marker, bursts)
    path = tmp_path / "capture.ogg"
    normal_stop = audio._STOP_SECONDS
    output_progress = audio._OutputProgress
    restored = False

    def restore_worker_budget(fd):
        nonlocal restored
        if not restored:
            restored = True
            monkeypatch.setattr(audio, "_STOP_SECONDS", normal_stop)
        return output_progress(fd)

    # Snapshot the short source stop budget at pump entry while keeping the
    # normal encoder idle budget during setup and finalization.
    monkeypatch.setattr(audio, "_STOP_SECONDS", 0.15)
    monkeypatch.setattr(audio, "_OutputProgress", restore_worker_budget)
    select = audio.select.select
    paused = threading.Event()
    resume = threading.Event()

    def pause_after_stop(rlist, wlist, xlist, timeout=None):
        if capture._stop.is_set() and rlist and not paused.is_set():
            paused.set()
            assert resume.wait(5)
        return select(rlist, wlist, xlist, timeout)

    monkeypatch.setattr(audio.select, "select", pause_after_stop)
    capture = audio.Capture(path)
    capture.start()
    try:
        _wait(lambda: (marker.exists() and path.stat().st_size > 128) or not capture._thread.is_alive())
        assert capture._thread.is_alive(), f"capture ended before pause: {capture._error!r}"
        capture.request_stop()
        assert paused.wait(5)
        # Exceed source_budget + _TERMINATE_SECONDS so charging the whole
        # pause to source_budget fails even if the source exits while paused.
        time.sleep(0.45)
    except BaseException:
        resume.set()
        try:
            capture.finish()
        except audio.CaptureError:
            pass
        raise
    finally:
        resume.set()
    assert capture.finish() == path
    assert len(_decode(path)) == bursts * 9600 + 2
    assert audio.salvage(path) == path


def test_finish_waits_for_durable_custody(tmp_path, monkeypatch):
    _source(monkeypatch, "os.write(1, tone); time.sleep(30)")
    syncing = threading.Event()
    release = threading.Event()
    finished = threading.Event()
    result = []
    fsync = os.fsync
    path = tmp_path / "capture.ogg"

    def stall(fd):
        if os.fstat(fd).st_ino == path.stat().st_ino:
            syncing.set()
            assert release.wait(5)
        fsync(fd)

    monkeypatch.setattr(audio.os, "fsync", stall)
    capture = audio.Capture(path)
    capture.start()

    def finish():
        try:
            result.append(capture.finish())
        except Exception as exc:
            result.append(exc)
        finally:
            finished.set()

    thread = threading.Thread(target=finish)
    try:
        capture.request_stop()
        assert syncing.wait(5)
        assert capture.wait_encoded()[0] == path
        monkeypatch.setattr(audio, "_STOP_SECONDS", 0.1)
        thread.start()
        with pytest.raises(audio.CaptureError, match="still open"):
            audio.salvage(path)
        assert not finished.wait(0.8)
    finally:
        release.set()
        if thread.ident is not None:
            thread.join(5)
        elif capture._thread is not None and capture._thread.is_alive():
            capture._thread.join(5)
    assert not thread.is_alive()
    assert result == [path]
    assert len(_decode(path)) == 9600


@pytest.mark.parametrize("truncation", ["eos", "pcm"])
def test_successful_encoder_exit_with_truncated_output_is_incomplete(tmp_path, monkeypatch, truncation):
    # A zero exit with either missing EOS or a valid EOS for too few samples
    # must fail. In both cases the audio that exists stays recoverable.
    command = audio._encoder_command()
    monkeypatch.setattr(audio, "_encoder_command", lambda: [sys.executable, "-c", """
import os, subprocess, sys
mode = sys.argv[1]
pcm = sys.stdin.buffer.read()
data = subprocess.check_output(sys.argv[2:], input=pcm[:-9600] if mode == "pcm" else pcm)
sys.stdout.buffer.write(data[:data.rindex(b'OggS')] if mode == "eos" else data)
""", truncation, *command])
    marker = tmp_path / "written"
    _source(monkeypatch, """
for _ in range(12):
    os.write(1, tone)
open(sys.argv[1], "w").close()
time.sleep(30)
""", marker)
    path = tmp_path / "capture.ogg"
    capture = audio.Capture(path)
    capture.start()
    _wait(marker.exists)
    with pytest.raises(audio.CaptureError) as error:
        capture.finish()
    assert error.value.code == "capture-output-incomplete"
    recovered = audio.salvage(path)
    assert recovered is not None
    assert (recovered == path) == (truncation == "pcm")
    assert 0 < len(_decode(recovered)) < 12 * 9600


def test_partial_sample_fails_but_preserves_complete_samples(tmp_path, monkeypatch):
    _source(monkeypatch, r"os.write(1, tone + b'\x00'); time.sleep(30)")
    path = tmp_path / "odd.ogg"
    capture = audio.Capture(path)
    capture.start()
    with pytest.raises(audio.CaptureError) as error:
        capture.finish()
    assert error.value.code == "capture-partial-sample"
    assert len(_decode(audio.salvage(path))) == 9600


def test_stalled_encoder_finalization_is_bounded(tmp_path, monkeypatch):
    workers = []
    spawn = audio._spawn
    finalizing = threading.Event()
    finalize = audio._finalize_encoder

    def watch(*args, **kwargs):
        worker = spawn(*args, **kwargs)
        workers.append(worker)
        return worker

    def observe_finalize(encoder, fd):
        finalizing.set()
        return finalize(encoder, fd)

    monkeypatch.setattr(audio, "_spawn", watch)
    monkeypatch.setattr(audio, "_finalize_encoder", observe_finalize)
    marker = tmp_path / "eof"
    monkeypatch.setattr(audio, "_encoder_command", lambda: [sys.executable, "-c", """
import pathlib, sys, time
sys.stdin.buffer.read()
pathlib.Path(sys.argv[1]).touch()
time.sleep(30)
""", str(marker)])
    _source(monkeypatch, "os.write(1, tone); time.sleep(30)")
    path = tmp_path / "stalled.ogg"
    capture = audio.Capture(path)
    capture.start()
    try:
        capture.request_stop()
        _wait(lambda: (marker.exists() and finalizing.is_set()) or not capture._thread.is_alive())
        assert capture._thread.is_alive(), f"capture ended before finalization stall: {capture._error!r}"
        monkeypatch.setattr(audio, "_STOP_SECONDS", 0.15)
    except BaseException:
        monkeypatch.setattr(audio, "_STOP_SECONDS", 0.15)
        try:
            capture.finish()
        except audio.CaptureError:
            pass
        raise
    started = time.monotonic()
    with pytest.raises(audio.CaptureError, match="Timed out") as error:
        capture.finish()
    assert error.value.code == "capture-encoder-finalize-timeout"
    assert marker.exists()
    assert time.monotonic() - started < 1.5
    assert len(workers) == 2 and all(worker.returncode is not None for worker in workers)


def test_error_callback_can_finish_capture(tmp_path, monkeypatch):
    _source(monkeypatch, "os.write(1, tone); time.sleep(0.2); sys.exit(11)")
    finished = threading.Event()
    errors = []

    def on_error():
        try:
            capture.finish()
        except Exception as error:
            errors.append(error)
        finally:
            finished.set()

    capture = audio.Capture(tmp_path / "capture.ogg", on_error=on_error)
    capture.start()
    assert finished.wait(5)
    assert len(errors) == 1
    assert isinstance(errors[0], audio.CaptureError)
    assert errors[0].code == "capture-source-ended"


def test_encoder_making_output_progress_can_take_longer_than_idle_budget(tmp_path, monkeypatch):
    staged = tmp_path / "staged.ogg"
    staged.write_bytes(subprocess.check_output(audio._encoder_command(), input=_tone_pcm(), timeout=8))
    go = tmp_path / "go"
    finalizing = threading.Event()
    finalize = audio._finalize_encoder
    expired = audio._OutputProgress.expired
    renewals = 0

    def observe_finalize(encoder, fd):
        finalizing.set()
        return finalize(encoder, fd)

    def count_renewals(progress):
        nonlocal renewals
        previous = progress.idle_since
        result = expired(progress)
        if previous is not None and not result and progress.idle_since != previous:
            renewals += 1
        return result

    monkeypatch.setattr(audio, "_finalize_encoder", observe_finalize)
    monkeypatch.setattr(audio._OutputProgress, "expired", count_renewals)
    # Stage a real Opus stream, then emit incremental chunks slower than one idle window.
    monkeypatch.setattr(audio, "_encoder_command", lambda: [sys.executable, "-c", """
import os, pathlib, sys, time
data = pathlib.Path(sys.argv[1]).read_bytes()
go = pathlib.Path(sys.argv[2])
step = max(1, len(data) // 20)
sys.stdin.buffer.read()
os.write(1, data[:step])
deadline = time.monotonic() + 5
while not go.exists():
    assert time.monotonic() < deadline
    time.sleep(0.01)
for offset in range(step, len(data), step):
    os.write(1, data[offset:offset + step])
    time.sleep(0.045)
""", str(staged), str(go)])
    _source(monkeypatch, "os.write(1, tone); time.sleep(30)")
    path = tmp_path / "capture.ogg"
    capture = audio.Capture(path)
    capture.start()
    try:
        capture.request_stop()
        _wait(lambda: (finalizing.is_set() and path.stat().st_size > 0) or not capture._thread.is_alive())
        assert capture._thread.is_alive(), f"capture ended before output progress phase: {capture._error!r}"
        monkeypatch.setattr(audio, "_STOP_SECONDS", 0.25)
        started = time.monotonic()
        go.touch()
    except BaseException:
        go.touch()
        monkeypatch.setattr(audio, "_STOP_SECONDS", 0.25)
        try:
            capture.finish()
        except audio.CaptureError:
            pass
        raise
    assert capture.finish() == path
    assert time.monotonic() - started > 0.25
    assert renewals >= 2
    assert len(_decode(path)) == 9600


def test_native_edge_pdeath_and_audio_helpers_build_strict_and_round_trip(tmp_path):
    import socket as sock_mod
    from depose import intake_pill

    edge = tmp_path / "depose-dictation-edge"
    pdeath = tmp_path / "depose-pdeath-exec"
    audio_helper = tmp_path / "depose-intake-audio"
    intake_pill.build_edge(edge, strict=True)
    intake_pill.build_pdeath_exec(pdeath, strict=True)
    intake_pill.build_audio_helper(audio_helper, strict=True)

    # Verify depose-pdeath-exec execs cleanly when parent PID matches and refuses mismatch.
    ran = subprocess.run([pdeath, str(os.getpid()), sys.executable, "-c", "print('ok')"],
                         capture_output=True, text=True, check=True)
    assert ran.stdout.strip() == "ok"
    mismatch = subprocess.run([pdeath, "1", sys.executable, "-c", "print('bad')"], capture_output=True)
    assert mismatch.returncode == 127

    # Verify depose-dictation-edge SEQPACKET protocol parity for start, stop, status, paste, and error.
    sock_path = tmp_path / "depose-intake.sock"
    received = []
    replies = [
        {"id": "take-1", "state": "recording"},
        {"id": "take-1", "state": "finishing"},
        {"state": "idle", "recording": None, "pending": []},
        {"id": "take-1", "state": "queued"},
        {"state": "queued"},
        {"error": "No transcript available to reinsert"},
    ]

    def serve(listener):
        with listener:
            for reply in replies:
                conn, _ = listener.accept()
                with conn:
                    received.append(json.loads(conn.recv(4096)))
                    conn.sendall(json.dumps(reply).encode())

    listener = sock_mod.socket(sock_mod.AF_UNIX, sock_mod.SOCK_SEQPACKET)
    listener.bind(str(sock_path))
    listener.listen(8)
    thread = threading.Thread(target=serve, args=(listener,), daemon=True)
    thread.start()
    env = {**os.environ, "XDG_RUNTIME_DIR": str(tmp_path)}
    try:
        for action, expected in (
            ("start", replies[0]),
            ("stop", replies[1]),
            ("status", replies[2]),
            ("paste", replies[3]),
            ("recover", replies[4]),
        ):
            res = subprocess.run([edge, action], env=env, capture_output=True, text=True, check=True)
            assert json.loads(res.stdout) == expected
        err = subprocess.run([edge, "paste"], env=env, capture_output=True, text=True)
        assert err.returncode == 1
        assert "No transcript available to reinsert" in err.stderr
    finally:
        thread.join(timeout=5)

    assert received[0]["action"] == "start" and type(received[0]["edge_tick"]) is int and received[0]["edge_tick"] >= 0
    assert received[1]["action"] == "stop" and type(received[1]["edge_tick"]) is int and received[1]["edge_tick"] >= 0
    assert received[2] == {"action": "status"}
    assert received[3] == {"action": "paste"}
    assert received[4] == {"action": "recover"}
    assert received[5] == {"action": "paste"}

