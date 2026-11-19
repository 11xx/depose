import io

import pytest

from ai_transcribe import cli, engine
from ai_transcribe.result import Result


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
    assert "Fallback: long-route -> short (rate-limit)\n" in stderr
    assert stderr.endswith(f"Status: {dict(success='succeeded', failure='failed', interrupt='cancelled')[end]}\n")
    if tty:
        assert "\rChunk 10/11: long-route\rChunk 9/11: long-route \nFallback:" in stderr
        assert "\rChunk 1/1: short\nStatus:" in stderr
    else:
        assert "\r" not in stderr and "Chunk " not in stderr
    assert capsys.readouterr().out == ("example\n" if end == "success" else "")
