"""Per-chunk progress for local routes, followed from the worker's own output while it runs."""
import io
import json
import re
import sys
import time

from depose import cli, surface
from depose.adapters import local as adapter
from depose.domain import Processing
from depose.evidence import read_bytes
from support.everyday import run_with
from support.media_stages import FakeTools
from support.provider_list import install_assets
from support.provider_surface import fake_worker


class TerminalStream(io.StringIO):
    def isatty(self):
        return True


_ANSI_ESC = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_SPINNER_FRAMES = ("◐ ", "◓ ", "◑ ", "◒ ", "- ", "\\ ", "| ", "/ ")
TORN = b'{"schema":"ai-transcribe-worker-output/1","record":"tr'


def _plain_frames(text: str) -> list[str]:
    return [cleaned for raw in text.splitlines() if (cleaned := _ANSI_ESC.sub("", raw))]


def _is_progress_frame(line: str) -> bool:
    return line.startswith(_SPINNER_FRAMES)


def paced_worker(scratch, *, startup=0.0, pause=0.0, reached=None):
    """Flush fake_worker's rows one by one, each chunk-start split across two writes, ending in a torn record.

    `reached(n, total)` runs once chunk n's start row is complete and before the worker writes anything else.
    """
    def worker(request_path, output_path, **options):
        time.sleep(startup)
        complete = scratch / output_path.name
        code = fake_worker(request_path, complete, **options)
        total = len(json.loads(read_bytes(request_path))["chunks"])
        started = 0
        with output_path.open("xb") as stream:
            for line in read_bytes(complete).splitlines(keepends=True):
                if json.loads(line)["record"] != "chunk-start":
                    stream.write(line)
                    stream.flush()
                    continue
                stream.write(line[:len(line) // 2])
                stream.flush()
                time.sleep(pause)
                stream.write(line[len(line) // 2:])
                stream.flush()
                started += 1
                if reached:
                    reached(started, total)
                time.sleep(pause)
            stream.write(TORN)
        return code
    return worker


def transcribe(context, root, monkeypatch, worker, stream):
    request, policy, store = context
    tools = FakeTools(duration=5)
    with monkeypatch.context() as patched:
        run_with(patched, store=store, policy=policy, runner=tools, worker=worker)
        patched.setattr(sys, "stderr", stream)
        code = cli.main([request["source.location"], "--output-dir", str(root), "--backend", "local", "--chunk-seconds", "2"])
    return code, stream.getvalue().splitlines()


def test_terminal_shows_each_local_chunk_while_the_worker_runs(context, tmp_path, monkeypatch):
    """A terminal sees chunk n/N and route progress as the worker starts each local chunk, not silence until it exits."""
    install_assets(context[1], tmp_path, profile="cpu")
    monkeypatch.setenv("COLUMNS", "160")
    stream, shown, totals = TerminalStream(), [], []

    def reached(n, total):
        totals.append(total)
        if shown and shown[-1] is None:
            return shown.append(None)
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            line = next((frame for frame in _plain_frames(stream.getvalue())
                         if _is_progress_frame(frame) and f"{n}/{total} chunks" in frame), None)
            if line:
                return shown.append(line)
            time.sleep(.01)
        shown.append(None)

    worker = paced_worker(tmp_path, pause=.25, reached=reached)
    code, raw_lines = transcribe(context, tmp_path / "output", monkeypatch, worker, stream)
    assert code == 0
    assert not any("\u2800" <= ch <= "\u28ff" for ch in stream.getvalue())
    frames = _plain_frames(stream.getvalue())
    progress_frames = [line for line in frames if _is_progress_frame(line)]
    transcribe_frame = next(line for line in progress_frames if "transcribe " in line and "chunks" not in line)
    route = transcribe_frame.split(" · ")[-1].split(" | ")[-1]
    assert totals[0] > 1 and all(line is not None and route in line for line in shown)
    assert len(shown) == totals[0]
    start = progress_frames.index(transcribe_frame) + 1
    for n, frame in enumerate(progress_frames[start:start + totals[0]], 1):
        assert f"{n}/{totals[0]} chunks" in frame and route in frame


def test_redirected_stderr_carries_no_local_chunk_progress(context, tmp_path, monkeypatch):
    """Local chunk progress is terminal-only: a redirected stderr gets no spinner or chunk progress."""
    install_assets(context[1], tmp_path, profile="cpu")
    code, lines = transcribe(context, tmp_path / "output", monkeypatch, paced_worker(tmp_path, pause=.15), io.StringIO())
    assert code == 0
    assert not [line for line in lines if _is_progress_frame(line) or "chunks" in line]


def test_following_leaves_the_parsed_worker_output_unchanged(context, tmp_path, monkeypatch):
    """Following only reads: the rows parsed after the worker exits are the same with progress on and off."""
    request, policy, store = context
    install_assets(policy, tmp_path, profile="cpu")
    parsed, original = [], adapter.read_worker_output
    monkeypatch.setattr(adapter, "read_worker_output", lambda path: parsed.append(original(path)) or parsed[-1])
    chunks, statuses = [], []
    for name, progress in (("following", lambda phase, **detail: chunks.append(detail.get("chunk"))), ("plain", None)):
        result = surface.provide(request.with_values({"output.bundle_dir": str(tmp_path / name), "audio.chunk_seconds": 2, "routing.prefer": "local"}),
                                 store=store, policy=policy, runner=FakeTools(duration=5), progress=progress,
                                 worker=paced_worker(tmp_path, startup=.3, pause=.15))
        statuses.append(result.status.processing)
    following, plain = parsed
    assert following == plain
    assert statuses == [Processing.SUCCEEDED] * 2 and [n for n in chunks if n] == [1, 2]
    assert any(row["record"] == "chunk-start" for row in plain) and plain[-1]["record"] == "terminal"
