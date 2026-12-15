"""The command line: one dispatcher over the commands."""
from __future__ import annotations

import os
import sys


COMMANDS = ("run", "batch", "plan", "evidence", "model", "setup", "key", "dictionary", "usage", "doctor", "dictation", "serve", "replay", "local")


CONFIG_HELP = "--config PATH selects a TOML config file for this invocation, overriding DEPOSE_CONFIG."


def options(argv):
    """The arguments before the end-of-options marker."""
    return argv[:argv.index("--")] if "--" in argv else argv


def _same_config_path(first, second) -> bool:
    from .settings import normalize_path, resolve_strict

    try:
        first_norm = normalize_path(first)
        second_norm = normalize_path(second)
    except (OSError, RuntimeError):
        return first.absolute() == second.absolute()
    if first_norm == second_norm:
        return True
    try:
        return resolve_strict(first_norm) == resolve_strict(second_norm)
    except (OSError, RuntimeError):
        return False


def _config_args(argv):
    """Extract the shared option without consuming arguments after '--'."""
    from pathlib import Path
    path = None
    remaining = []
    problem = None
    flags = options(argv)
    words = iter(flags)
    word = next(words, None)
    while word is not None:
        option, equals, value = word.partition("=")
        if option != "--config":
            remaining.append(word)
            word = next(words, None)
            continue
        word = next(words, None)
        if not equals and word is not None and (word == "-" or not word.startswith("-")):
            value, word = word, next(words, None)
        if not value:
            problem = problem or "--config requires a nonempty path"
            continue
        try:
            candidate = Path(value).expanduser()
        except RuntimeError:
            problem = problem or "--config could not expand the home directory"
            continue
        if path is not None:
            if not _same_config_path(path, candidate):
                problem = problem or "Repeated --config options select different paths"
        else:
            path = candidate
    remaining.extend(argv[len(flags):])
    return remaining, path, problem


def _config_failure(argv, exc):
    from .commands import emit, emit_envelope
    from .domain import Processing, ProviderEnvelope, Status
    from .result import call_failure

    command, *args = argv
    as_json = "--json" in options(args)
    if command == "setup" and args[:1] in (["show"], ["list"], ["policy"]):
        command = f"setup {args[0]}"
    elif command == "model" and args[:1] == ["list"]:
        command = "model list"
        if as_json:
            return emit_envelope(ProviderEnvelope(command, status=Status(Processing.FAILED),
                                                 problems=(exc.problem,)), True)
    elif command == "evidence" and args[:1] in (["correct"], ["enrich"]):
        return emit_envelope(ProviderEnvelope(args[0], status=Status(Processing.FAILED),
                                             problems=(exc.problem,)), as_json)
    return emit(call_failure(command, exc), as_json)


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
    if list(argv) == ["dictation", "start", "--fast"]:
        from .intake_client import edge
        return edge("start-fast")
    if len(argv) == 2 and argv[0] == "dictation" and argv[1] in ("start", "stop", "cancel", "status", "paste", "dictionary", "collect", "recover"):
        from .intake_client import edge
        return edge(argv[1])
    from contextlib import nullcontext
    from . import keys
    keys.adopt_environment()
    from . import settings
    from .domain import ProviderFailure
    from .request import refusal

    argv, path, problem = _config_args(argv)
    command = argv[0] if argv and argv[0] in COMMANDS else None
    invocation = argv if command else ["run", *argv]
    if problem:
        return _config_failure(invocation, refusal("config", problem))
    with settings.use_config(path) if path is not None else nullcontext():
        if ((path is not None or os.environ.get("DEPOSE_CONFIG"))
                and (not argv or command not in (None, "run", "plan", "setup"))
                and not {"-h", "--help"}.intersection(options(argv))):
            try:
                settings.read()
            except ProviderFailure as exc:
                return _config_failure(invocation, exc)
        return _run(command, argv)


def _run(command, argv):
    from . import keys

    if command == "dictation":
        from .intake_cli import main as dictation_main
        return dictation_main(argv[1:])
    if command == "batch":
        from .batch import main as batch_main
        return batch_main(argv[1:])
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
    if command == "doctor":
        from .doctor import main as doctor_main
        return doctor_main(argv[1:])
    if command == "evidence":
        from .evidence_cli import main as evidence_main
        return evidence_main(argv[1:])
    if command == "local":
        from .local.cli import main as local_main
        return local_main(argv[1:])
    return bare(argv)
