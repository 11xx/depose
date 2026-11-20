"""The command line: one dispatcher over the commands."""
from __future__ import annotations

import sys


COMMANDS = ("run", "plan", "evidence", "model", "setup", "key", "dictionary", "usage", "dictation", "serve", "replay", "local")


def bare(argv, *, stdin=None, audio=None, **seams) -> int:
    """Transcribe a bare source through the run command."""
    from .commands import run_command

    return run_command(argv or ["--help"], stdin=stdin, audio=audio, prog="depose", **seams)


def main(argv: list[str] | None = None) -> int:
    try:
        return _dispatch(sys.argv[1:] if argv is None else argv)
    except SystemExit as exc:
        return exc.code


def _dispatch(argv) -> int:
    if len(argv) == 2 and argv[0] == "dictation" and argv[1] in ("start", "stop", "status"):
        from .intake_client import edge
        return edge(argv[1])
    from . import keys
    keys.adopt_environment()
    command = argv[0] if argv else None
    if command == "dictation":
        from .intake_cli import main as dictation_main
        return dictation_main(argv[1:])
    if command == "model":
        from .model_cli import main as model_main
        return model_main(argv[1:])
    if command == "dictionary":
        from .dictionary_cli import main as dictionary_main
        return dictionary_main(argv[1:])
    if command == "key":
        return keys.main(argv[1:])
    if command in ("run", "plan", "setup"):
        from . import commands
        return {"run": commands.run_command, "plan": commands.plan_command, "setup": commands.setup_command}[command](argv[1:])
    if command in ("serve", "replay"):
        from . import dictation
        return {"serve": dictation.serve_main, "replay": dictation.replay_main}[command](argv[1:])
    if command == "usage":
        from .usage_report import main as usage_main
        return usage_main(argv[1:])
    if command == "evidence":
        from .evidence_cli import main as evidence_main
        return evidence_main(argv[1:])
    if command == "local":
        from .local.cli import main as local_main
        return local_main(argv[1:])
    return bare(argv)
