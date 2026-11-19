"""The command line: one dispatcher over the commands."""
from __future__ import annotations

import sys

from . import keys


def bare(argv, *, stdin=None, audio=None, **seams) -> int:
    """`ai-transcribe SOURCE`: `run` with the `cli` setup, printing the transcript's path, the routes and the cost.

    With `--json` it prints the result document, as `run` does.
    """
    from . import commands, engine, everyday, setups
    from .catalog.presets import format_presets
    from .request import RETENTION, flag_values
    from .result import envelope_exit_code

    if "--json" in argv:
        return commands.run_command(argv, stdin=stdin, audio=audio, surface="bare", **seams)
    parser = commands.request_parser("ai-transcribe", "Transcribe a URL or local media into retained evidence and readable exports.")
    parser.epilog = ("Commands: run, plan, serve, replay, usage, setup, key, evidence, dictionary, provide, enrich, correct, reconcile, "
                     "jobs status, provider list, convert, custody, features, settings, local, model, models.")
    parser.add_argument("--render-only", action="store_true",
                        help="Export an existing source, directory or bundle without network or inference")
    parser.add_argument("--list-presets", action="store_true", help="Print the catalog's presets and use cases")
    code = []

    def action():
        arguments = commands.parse(parser, argv)
        if arguments.list_presets:
            print(format_presets())
            code.append(0)
        elif arguments.render_only:
            flags = flag_values(arguments)
            code.append(everyday.render_only(flags.get("source.location"), info_json=flags.get("source.info_json"),
                                             output_dir=flags.get("output.dir") or everyday.transcripts_directory(),
                                             promote=flags.get("output.primary", False)))
        else:
            request = commands.call_request(arguments, default_setup=setups.DEFAULT, stdin=stdin)
            outcome = engine.execute(request, audio=audio, surface="bare",
                                     progress=everyday._progress if sys.stderr.isatty() else None, **seams)
            if request[RETENTION] == "evidence":
                everyday.report(outcome)
                code.append(envelope_exit_code(outcome.envelope))
            else:
                code.append(commands.emit(engine.result("run", outcome), False))
        return None

    result = commands.respond("run", action)
    if code:
        return code[0]
    for problem in result.problems:
        print(f"ai-transcribe: {problem.code.value}: {problem.message}", file=sys.stderr)
    return result.exit_code


def main(argv: list[str] | None = None) -> int:
    keys.adopt_environment()
    argv = sys.argv[1:] if argv is None else argv
    command = argv[0] if argv else None
    if command == "model":
        from .catalog.refresh import main as model_main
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
