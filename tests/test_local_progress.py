"""Per-chunk progress for local routes, followed from the worker's own output while it runs."""
import io
import json
import sys
import time
from dataclasses import replace

from ai_transcribe import cli, everyday, surface
from ai_transcribe.domain import Processing
from ai_transcribe.evidence import read_bytes
from support.media_stages import FakeTools
from support.provider_list import install_assets
from support.provider_surface import fake_worker


class TerminalStream(io.StringIO):
    def isatty(self):
        return True


PROGRESS = ("Phase:", "Chunk ")
TORN = b'{"schema":"ai-transcribe-worker-output/1","record":"tr'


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
        patched.setattr(cli, "run_everyday", lambda args: everyday.run(args, store=store, policy=policy,
                                                                        runner=tools, worker=worker))
        patched.setattr(sys, "stderr", stream)
        code = cli.main([request.source, "--output-dir", str(root), "--backend", "local", "--chunk-seconds", "2"])
    return code, stream.getvalue().splitlines()


def test_terminal_shows_each_local_chunk_while_the_worker_runs(context, tmp_path, monkeypatch):
    """A terminal sees `Chunk n/N: route` as the worker starts each local chunk, not silence until it exits."""
    install_assets(context[1], tmp_path, profile="cpu")
    stream, shown, totals = TerminalStream(), [], []

    def reached(n, total):
        totals.append(total)
        if shown and shown[-1] is None:
            return shown.append(None)
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            line = next((line for line in stream.getvalue().splitlines() if line.startswith(f"Chunk {n}/{total}: ")), None)
            if line:
                return shown.append(line)
            time.sleep(.01)
        shown.append(None)

    worker = paced_worker(tmp_path, pause=.25, reached=reached)
    code, lines = transcribe(context, tmp_path / "output", monkeypatch, worker, stream)
    assert code == 0
    route = next(line.removeprefix("Phase: transcribe ") for line in lines if line.startswith("Phase: transcribe "))
    expected = [f"Chunk {n}/{totals[0]}: {route}" for n in range(1, totals[0] + 1)]
    assert totals[0] > 1 and shown == expected
    progress = [line for line in lines if line.startswith(PROGRESS)]
    start = progress.index(f"Phase: transcribe {route}") + 1
    assert progress[start:start + len(expected)] == expected


def test_redirected_stderr_carries_no_local_chunk_progress(context, tmp_path, monkeypatch):
    """Local chunk progress is terminal-only: a redirected stderr gets no `Chunk` or `Phase` line."""
    install_assets(context[1], tmp_path, profile="cpu")
    code, lines = transcribe(context, tmp_path / "output", monkeypatch, paced_worker(tmp_path, pause=.15), io.StringIO())
    assert code == 0
    assert not [line for line in lines if line.startswith(PROGRESS)]


def test_following_leaves_the_parsed_worker_output_unchanged(context, tmp_path, monkeypatch):
    """Following only reads: the rows parsed after the worker exits are the same with progress on and off."""
    request, policy, store = context
    install_assets(policy, tmp_path, profile="cpu")
    parsed, original = [], surface.read_worker_output
    monkeypatch.setattr(surface, "read_worker_output", lambda path: parsed.append(original(path)) or parsed[-1])
    chunks, statuses = [], []
    for name, progress in (("following", lambda phase, **detail: chunks.append(detail.get("chunk"))), ("plain", None)):
        result = surface.provide(replace(request, bundle_dir=str(tmp_path / name), region_seconds=2, prefer="local"),
                                 store=store, policy=policy, runner=FakeTools(duration=5), progress=progress,
                                 worker=paced_worker(tmp_path, startup=.3, pause=.15))
        statuses.append(result.status.processing)
    following, plain = parsed
    assert following == plain
    assert statuses == [Processing.SUCCEEDED] * 2 and [n for n in chunks if n] == [1, 2]
    assert any(row["record"] == "chunk-start" for row in plain) and plain[-1]["record"] == "terminal"
