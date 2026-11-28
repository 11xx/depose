import io
import re

import pytest

from depose import cli, engine
from depose.progress import Progress
from depose.result import Result

_ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def _strip_ansi(text: str) -> str:
    return _ANSI.sub("", text)


def _has_braille(text: str) -> bool:
    return any("\u2800" <= ch <= "\u28ff" for ch in text)


class Terminal(io.StringIO):
    def isatty(self):
        return True


@pytest.mark.parametrize("tty", [False, True])
@pytest.mark.parametrize(("end", "code"), [("success", 0), ("failure", 1), ("interrupt", 130)])
def test_run_clears_chunk_line_before_fallback_and_result(monkeypatch, capsys, tty, end, code):
    stream = Terminal() if tty else io.StringIO()
    monkeypatch.setattr("sys.stderr", stream)

    def execute(request, *, progress, **options):
        progress("transcribe", route="long-route")
        progress("chunk", route="long-route", chunk=10, chunks=11)
        progress("chunk", route="long-route", chunk=9, chunks=11)
        progress("fallback", previous="long-route", route="short", reason="rate-limit")
        progress("chunk", route="short", chunk=1, chunks=1)
        if end == "interrupt":
            raise KeyboardInterrupt
        return Result("run", "succeeded" if end == "success" else "failed", text="example" if end == "success" else None)

    monkeypatch.setattr(engine, "execute", execute)
    monkeypatch.setattr(engine, "result", lambda operation, outcome: outcome)
    assert cli.main(["run", "./example.wav"]) == code
    stderr = stream.getvalue()
    assert not _has_braille(stderr)
    assert "Fallback: long-route -> short (rate-limit)\n" in stderr
    assert stderr.endswith(f"Status: {dict(success='succeeded', failure='failed', interrupt='cancelled')[end]}\n")
    if tty:
        plain = _strip_ansi(stderr)
        assert "10/11 chunks" in plain and "long-route" in plain
        assert "9/11 chunks" in plain
        assert "\r\x1b[KFallback:" in stderr
        assert "1/1 chunks" in plain and "short" in plain
        assert "\r\x1b[KStatus:" in stderr
    else:
        assert "\r" not in stderr and "\x1b[" not in stderr and "chunks" not in stderr
    assert capsys.readouterr().out == ("example\n" if end == "success" else "")


def test_progress_respects_no_color_ascii_and_truncation(monkeypatch):
    stream = Terminal()
    monkeypatch.setenv("NO_COLOR", "1")
    monkeypatch.setenv("PYTHONIOENCODING", "ascii")
    monkeypatch.setenv("COLUMNS", "42")
    progress = Progress(stream)
    progress("file", index=3, total=7, bytes_done=1024 * 1024 * 500, bytes_total=1024 * 1024 * 1024, item="model.bin")
    progress.finish()
    raw = stream.getvalue()
    assert not _has_braille(raw)
    assert "\x1b[36m" not in raw and "\x1b[2m" not in raw
    frame = raw.split("\r")[1].removesuffix("\x1b[K")
    assert frame.isascii()
    assert len(frame) <= 41
    assert frame.endswith("...")
    assert raw.endswith("\r\x1b[K")


def test_progress_real_pty_ticks_and_clears_without_braille(monkeypatch):
    import os
    import pty
    import select
    import time

    master_fd, slave_fd = pty.openpty()
    try:
        monkeypatch.delenv("NO_COLOR", raising=False)
        monkeypatch.setenv("TERM", "xterm-256color")
        monkeypatch.setattr("depose.progress._TICK_SECONDS", 0.02)
        with os.fdopen(slave_fd, "w", encoding="utf-8", buffering=1) as slave:
            progress = Progress(slave)
            progress("prepare")
            time.sleep(0.06)
            progress("chunk", route="openrouter:microsoft/mai-transcribe-2", chunk=2, chunks=4)
            time.sleep(0.05)
            progress.finish()
        chunks = []
        while True:
            ready, _, _ = select.select([master_fd], [], [], 0.05)
            if not ready:
                break
            try:
                data = os.read(master_fd, 4096)
            except OSError:
                break
            if not data:
                break
            chunks.append(data)
        output = b"".join(chunks).decode("utf-8", errors="replace")
        assert not _has_braille(output)
        assert "prepare" in output
        assert "2/4 chunks" in output
        assert output.endswith("\r\x1b[K")
    finally:
        os.close(master_fd)

