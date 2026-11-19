"""The command line: one dispatcher over the commands."""
from __future__ import annotations

import sys

from . import keys


COMMANDS = ("run", "plan", "evidence", "model", "setup", "key", "dictionary", "usage", "serve", "replay", "local")


def bare(argv, *, stdin=None, audio=None, **seams) -> int:
    """Transcribe a bare source through the run command."""
    from . import commands

    if "--list-presets" in argv:
        from .catalog.presets import format_presets
        print(format_presets())
        return 0
    if "--render-only" in argv:
        from .convert_cli import main as export_main
        return export_main([word for word in argv if word != "--render-only"], prog="ai-transcribe evidence export")
    return commands.run_command(argv or ["--help"], stdin=stdin, audio=audio, prog="ai-transcribe", **seams)


def main(argv: list[str] | None = None) -> int:
    try:
        return _dispatch(sys.argv[1:] if argv is None else argv)
    except SystemExit as exc:
        return exc.code


def _dispatch(argv) -> int:
    keys.adopt_environment()
    command = argv[0] if argv else None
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
    if command == "settings":
        from .commands import settings_command
        return settings_command(argv[1:])
    if command == "features":
        from .features_cli import main as features_main
        return features_main(argv[1:])
    if command == "custody":
        from .custody import main as custody_main
        return custody_main(argv[1:])
    if command == "evidence":
        from .evidence_cli import main as evidence_main
        return evidence_main(argv[1:])
    if command == "reconcile":
        from .generation_reconcile import main as reconcile_main
        return reconcile_main(argv[1:])
    if command == "convert":
        from .convert_cli import main as convert_main
        return convert_main(argv[1:])
    if command in ("local", "models"):
        from .local.cli import main as local_main
        return local_main(argv)
    if command in ("provide", "provider", "jobs", "enrich", "correct"):
        from .provider_cli import main as provider_main
        return provider_main(argv)
    return bare(argv)
