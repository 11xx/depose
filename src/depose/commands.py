"""`run`, `plan` and `setup`: one parser, one request, one result."""
from __future__ import annotations

import argparse
import json
import re
import signal
import sys
import threading
from contextlib import contextmanager
from pathlib import Path

from . import setups
from .cli import CONFIG_HELP, options
from .domain import ProviderEnvelope, ProviderFailure, Sha256, json_bytes
from .pipeline.scratch import scoped, spooled_source
from .request import SCHEMA, TABLE, Request, add_flags, assignments, flag_values, flatten, refusal, unknown_key
from .result import Result, call_failure, render
from .settings import config_path, shown_name
from .stage_tools import invalid

# What a call says beside the request's own fields.
CALL_OPTIONS = ("--setup", "--request", "--set", "--json")
_SOURCE_FIELDS = tuple(key for key in TABLE if key.startswith("source."))
_SOURCE_FLAGS = frozenset(
    TABLE[key].flag for key in _SOURCE_FIELDS if TABLE[key].flag and TABLE[key].flag.startswith("--")
)
SETUP_VERBS = (
    ("list [--json]", "Name every setup a call can use: the built-in ones, then the settings file's own."),
    ("show [NAME] [--json]", "Print a setup, or the effective settings when NAME is omitted."),
    ("policy [NAME] [--json]", "Print the source-independent policy digest (depose-policy/1)."),
)


class Parser(argparse.ArgumentParser):
    """A parser whose every refusal is a named problem."""

    def __init__(self, *args, **kwargs):
        epilog = kwargs.pop("epilog", None)
        super().__init__(*args, allow_abbrev=False, epilog=f"{epilog} {CONFIG_HELP}" if epilog else CONFIG_HELP, **kwargs)

    def error(self, message):
        if message.startswith("unrecognized arguments:"):
            message = "Unsupported arguments; see this command's --help"
        message = re.sub(r"(invalid choice|invalid [^:]+ value): .+?(?= \(choose from|$)",
                         r"\1", message)
        raise invalid("arguments", message)


def request_parser(prog: str, description: str) -> Parser:
    """A parser for a command that takes a request: the table's flags and the call options."""
    parser = Parser(prog=prog, description=description)
    add_flags(parser)
    parser.add_argument("--setup", metavar="NAME", help="Named setup the call's fields are laid over")
    parser.add_argument("--request", metavar="FILE|-", help="Request document, as JSON; `-` reads it from standard input")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                        help="Set one request field by its key; repeat for more")
    parser.add_argument("--json", action="store_true", help="Print the result document instead of the text")
    return parser


def _check_hold_operands(parser: Parser, argv) -> None:
    """Prevent argparse `nargs=2` from swallowing a following flag when `--hold` is missing an operand."""
    actions = parser._option_string_actions
    index = 0
    total = len(argv)
    while index < total:
        token = argv[index]
        if token == "--":
            break
        if token == "--hold":
            for offset in (1, 2):
                if index + offset >= total:
                    raise invalid("arguments", "argument --hold: expected 2 arguments")
                operand = argv[index + offset]
                if operand == "--" or operand.partition("=")[0] in actions or (operand.startswith("--") and "/" not in operand):
                    raise invalid("arguments", "argument --hold: expected 2 arguments")
            index += 3
            continue
        if token.startswith("--"):
            opt, eq, _ = token.partition("=")
            action = actions.get(opt)
            index += 1
            if action is None or eq or action.nargs == 0:
                continue
            if action.nargs == "?":
                if index < total and not argv[index].startswith("-"):
                    index += 1
                continue
            count = action.nargs if isinstance(action.nargs, int) else 1
            index += count
            continue
        index += 1


def parse(parser: Parser, argv) -> argparse.Namespace:
    """Parse a command line; a flag the parser lacks is refused by name."""
    _check_hold_operands(parser, argv)
    arguments, unknown = parser.parse_known_args(argv)
    for word in unknown:
        if word.startswith("-"):
            flag = word.split("=", 1)[0]
            raise unknown_key(flag if shown_name(flag.lstrip("-")) == flag.lstrip("-") else "(name withheld)", "command line")
        raise invalid("arguments", "the command line names more than one source")
    return arguments


def _request_document(source: str | None, *, stdin=None, conflict: bool = False) -> dict:
    if source is None:
        return {}
    if source == "-":
        if conflict:
            raise _stdin_conflict()
        text = (stdin or sys.stdin).read()
    else:
        try:
            text = Path(source).expanduser().read_text("utf-8")
        except (OSError, UnicodeError) as exc:
            raise refusal("--request", f"--request: {getattr(exc, 'strerror', None) or type(exc).__name__}") from None
    try:
        return flatten(json.loads(text), "request document")
    except ValueError:
        raise refusal("--request", "--request: the document does not parse as JSON") from None


def _merged_call(document: dict, flags: dict, overrides: dict) -> dict:
    call = {**document, **flags, **overrides}
    if "layers" in call:
        call["layers"] = tuple({name: spec for layer in (document, flags, overrides)
                                for name, spec in layer.get("layers", ())}.items())
    return call


def call_request(arguments: argparse.Namespace, *, default_setup: str, stdin=None) -> Request:
    """The request a command line resolves to: its document, then its flags, then `--set`, over the setup."""
    flags = flag_values(arguments)
    overrides = assignments(arguments.set)
    document = _request_document(arguments.request, stdin=stdin,
                                 conflict={**flags, **overrides}.get("source.location") == "-")
    request = setups.resolve(setup=arguments.setup or default_setup, call=_merged_call(document, flags, overrides))
    if arguments.request == "-" and request["source.location"] == "-":
        raise _stdin_conflict()
    return request


def _stdin_conflict():
    return refusal("--request", "--request -: standard input cannot carry both the request and the audio")


@contextmanager
def interruptible():
    """SIGTERM ends a command as an interrupt does. Signals reach the main thread, so only it installs the handler."""
    def interrupt(signum, frame):
        raise KeyboardInterrupt
    if threading.current_thread() is not threading.main_thread():
        yield
        return
    previous = signal.signal(signal.SIGTERM, interrupt)
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, previous)


def respond(operation: str, action) -> Result:
    """Run `action` for its result; whatever refuses or fails it becomes a result with a named problem."""
    try:
        with interruptible():
            return action()
    except (ProviderFailure, ValueError, TypeError, OSError, KeyboardInterrupt) as exc:
        return call_failure(operation, exc)


def emit(result: Result, as_json: bool) -> int:
    """Print a result as its document or as what a person reads of it, and return its exit code."""
    if as_json:
        print(result.to_bytes().decode(), end="")
    else:
        text, account = render(result)
        print(text, end="", flush=True)
        print(account, end="", file=sys.stderr)
    return result.exit_code


def emit_envelope(result: ProviderEnvelope, as_json: bool) -> int:
    from .result import envelope_exit_code, status_word

    if as_json:
        print(result.to_bytes().decode(), end="")
    else:
        for problem in result.problems:
            print(f"depose: {problem.code.value}: {problem.message}", file=sys.stderr)
        if path := (result.data or {}).get("bundle_dir"):
            print(path)
        print(f"{result.operation}: {status_word(result.status, result.problems)}", file=sys.stderr)
    return envelope_exit_code(result)


def warn_explicit_language_hints(request):
    from .catalog import presets
    from .surface import named_route, route_selector
    engine, model, _ = named_route(request)
    selectors = [(engine, model)] if engine else []
    selectors.extend(route_selector(spec)[:2] for spec in request["routing.also"])
    for engine, model in dict.fromkeys(selectors):
        candidate = presets.builtin_candidate(model)
        if (candidate and candidate.backend == engine and candidate.auto_requires_language_hint
                and not any(hint.strip() for hint in request["hints.languages"])):
            print(f"{engine}:{model}: language-hint-required: unhinted output may translate the speech", file=sys.stderr)


def parse_run_request(argv, *, prog="depose run", stdin=None):
    parser = request_parser(prog, "Transcribe a source. For quick offline text, run depose model install fast "
                            "once, then use --setup fast. Use depose batch for several files.")
    if prog == "depose":
        from .cli import COMMANDS
        parser.epilog = "Commands: " + ", ".join(COMMANDS) + ". Use COMMAND --help for details. " + CONFIG_HELP
    arguments = parse(parser, argv)
    if prog == "depose":
        parsed_flags = flag_values(arguments)
        source = parsed_flags.get("source.location")
        if (source and parsed_flags.get("source.hold") is None and source != "-"
                and not any(mark in source for mark in ("/", ".")) and not Path(source).exists()):
            raise invalid("arguments", "Unknown command or source; use --help or qualify a local path with ./")
    return call_request(arguments, default_setup=setups.DEFAULT, stdin=stdin)


def _stdin_consumed(argv, request, *, stdin=None, audio=None) -> bool:
    if stdin is not None or audio is not None or request["source.location"] == "-":
        return True
    flags = options(argv)
    for index, token in enumerate(flags):
        if token == "--request=-":
            return True
        if token == "--request" and index + 1 < len(flags) and flags[index + 1] == "-":
            return True
    return False


def run_command(argv, *, stdin=None, audio=None, prog="depose run", **seams) -> int:
    """Read a request, execute it, and render its result."""
    from .progress import Progress

    as_json = "--json" in options(argv)
    progress = None if as_json else Progress(sys.stderr)

    def action():
        from . import engine, settings, yt_dlp
        request = parse_run_request(argv, prog=prog, stdin=stdin)
        policy = yt_dlp.effective_policy(settings.read().yt_dlp)
        if not as_json:
            warn_explicit_language_hints(request)
        allow_prompt = not as_json and not request["routing.offline"] and not _stdin_consumed(
            argv, request, stdin=stdin, audio=audio
        )
        with yt_dlp.command_scope(
            policy=policy,
            allow_prompt=allow_prompt,
            emit_stderr=not as_json,
            offline=request["routing.offline"],
            progress=progress,
        ):
            return engine.result("run", engine.execute(request, audio=audio, progress=progress, **seams))

    try:
        result = respond("run", action)
    finally:
        if progress is not None:
            progress.finish()
    return emit(result, as_json)


def _plan_flag_values(arguments: argparse.Namespace) -> tuple[dict, ProviderFailure | None]:
    values = {}
    source_failure = None
    for key, raw in vars(arguments).items():
        if key not in TABLE:
            continue
        field = TABLE[key]
        try:
            if field.kind == "readings":
                values[key] = field.parse(raw)
            elif field.kind == "hold" and isinstance(raw, list) and len(raw) == 2:
                values[key] = field.accept({"root": raw[0], "subject": raw[1]})
            else:
                values[key] = field.accept(raw)
        except ProviderFailure as exc:
            if key in _SOURCE_FIELDS:
                if source_failure is None:
                    source_failure = exc
            else:
                raise
    return values, source_failure


def _plan_assignments(items, where="--set") -> tuple[dict, ProviderFailure | None]:
    from .request import _shown

    values = {}
    source_failure = None
    for item in items:
        key, equals, text = item.partition("=")
        if not equals:
            raise refusal(where, f"{where}: expected KEY=VALUE")
        if key not in TABLE:
            raise unknown_key(_shown(key), where)
        try:
            values[key] = TABLE[key].parse(text)
        except ProviderFailure as exc:
            if key in _SOURCE_FIELDS:
                if source_failure is None:
                    source_failure = exc
            else:
                raise
    return values, source_failure


def _plan_request_document(source: str | None, *, stdin=None, conflict: bool = False) -> tuple[dict, ProviderFailure | None]:
    if source is None:
        return {}, None
    if source == "-":
        if conflict:
            raise _stdin_conflict()
        text = (stdin or sys.stdin).read()
    else:
        try:
            text = Path(source).expanduser().read_text("utf-8")
        except (OSError, UnicodeError) as exc:
            raise refusal("--request", f"--request: {getattr(exc, 'strerror', None) or type(exc).__name__}") from None
    try:
        parsed = json.loads(text)
    except ValueError:
        raise refusal("--request", "--request: the document does not parse as JSON") from None
    if not isinstance(parsed, dict):
        raise refusal("request document", "request document: expected a table of request keys")
    non_source_doc = {key: value for key, value in parsed.items() if key != "source"}
    values = flatten(non_source_doc, "request document")
    source_failure = None
    if "source" in parsed:
        try:
            values.update(flatten({"source": parsed["source"]}, "request document"))
        except ProviderFailure as exc:
            if exc.problem.field == "source" or exc.problem.field in _SOURCE_FIELDS:
                source_failure = exc
            else:
                raise
    return values, source_failure


def _is_source_parse_failure(exc: ProviderFailure) -> bool:
    if exc.problem.field != "arguments":
        return False
    message = exc.problem.message
    if message == "the command line names more than one source":
        return True
    return any(f"argument {flag}:" in message for flag in _SOURCE_FLAGS)


def _strip_source_argv(argv, parser: Parser) -> list[str]:
    actions = parser._option_string_actions
    kept: list[str] = []
    index = 0
    total = len(argv)
    while index < total:
        token = argv[index]
        if token == "--":
            break
        if token.startswith("--"):
            opt, eq, val = token.partition("=")
            if opt in _SOURCE_FLAGS:
                index += 1
                if not eq:
                    action = actions.get(opt)
                    limit = action.nargs if isinstance(action.nargs, int) else 1 if action else 1
                    consumed = 0
                    while index < total and consumed < limit and not argv[index].startswith("--") and argv[index] != "-h":
                        index += 1
                        consumed += 1
                continue
            if opt == "--set":
                if eq:
                    key, has_eq, _ = val.partition("=")
                    if not (has_eq and key in _SOURCE_FIELDS):
                        kept.append(token)
                    index += 1
                else:
                    if index + 1 < total:
                        nxt = argv[index + 1]
                        key, has_eq, _ = nxt.partition("=")
                        if not (has_eq and key in _SOURCE_FIELDS):
                            kept.extend((token, nxt))
                        index += 2
                    else:
                        kept.append(token)
                        index += 1
                continue
            action = actions.get(opt)
            if action is None:
                kept.append(token)
                index += 1
                continue
            kept.append(token)
            index += 1
            if eq or action.nargs == 0:
                continue
            if action.nargs == "?":
                if index < total and not argv[index].startswith("-"):
                    kept.append(argv[index])
                    index += 1
                continue
            count = action.nargs if isinstance(action.nargs, int) else 1
            for _ in range(count):
                if index < total:
                    kept.append(argv[index])
                    index += 1
            continue
        if token == "-h" or (token.startswith("-") and token != "-"):
            kept.append(token)
        index += 1
    return kept


def _resolve_plan_call(arguments: argparse.Namespace, *, default_setup: str, stdin=None):
    """Resolve a plan call, preserving a source-independent policy request when only source checks refuse."""
    from . import settings

    flags, flag_source_error = _plan_flag_values(arguments)
    overrides, set_source_error = _plan_assignments(arguments.set)
    document, doc_source_error = _plan_request_document(
        arguments.request, stdin=stdin,
        conflict={**flags, **overrides}.get("source.location") == "-",
    )
    selected_setup = arguments.setup or default_setup
    call = _merged_call(document, flags, overrides)
    loaded = settings.read()
    source_failure = flag_source_error or set_source_error or doc_source_error
    if source_failure is not None:
        try:
            policy_request = setups.resolve(
                setup=selected_setup,
                call={**call, **{key: None for key in _SOURCE_FIELDS}},
                settings=loaded,
                resolve_dictionary=False,
            )
        except ProviderFailure:
            raise source_failure from None
        return None, policy_request, source_failure
    try:
        request = setups.resolve(setup=selected_setup, call=call, settings=loaded)
    except ProviderFailure as exc:
        if exc.problem.field == "dictionary":
            raise
        try:
            policy_request = setups.resolve(
                setup=selected_setup,
                call={**call, **{key: None for key in _SOURCE_FIELDS}},
                settings=loaded,
                resolve_dictionary=False,
            )
        except ProviderFailure:
            raise exc from None
        return None, policy_request, exc
    if arguments.request == "-" and request["source.location"] == "-":
        return None, request, _stdin_conflict()
    return request, request, None


def plan_command(argv, *, stdin=None, audio=None, **seams) -> int:
    """`depose plan [SOURCE|-]`: the routes, passes and estimated cost of the request, with nothing dispatched."""
    def action():
        from dataclasses import replace

        parser = request_parser("depose plan", "Plan a request and dispatch nothing.")
        try:
            arguments = parse(parser, argv)
        except ProviderFailure as exc:
            if _is_source_parse_failure(exc):
                try:
                    stripped = _strip_source_argv(argv, parser)
                    policy_args = parse(parser, stripped)
                    _, policy_request, _ = _resolve_plan_call(policy_args, default_setup=setups.DEFAULT, stdin=stdin)
                except ProviderFailure:
                    raise exc from None
                return replace(call_failure("plan", exc), policy_sha256=setups.policy_digest(policy_request))
            raise
        from . import engine, settings, yt_dlp
        request, policy_request, failure = _resolve_plan_call(arguments, default_setup=setups.DEFAULT, stdin=stdin)
        if failure is not None:
            return replace(call_failure("plan", failure), policy_sha256=setups.policy_digest(policy_request))
        as_json = "--json" in options(argv)
        policy = yt_dlp.effective_policy(settings.read().yt_dlp)
        allow_prompt = not as_json and not request["routing.offline"] and not _stdin_consumed(
            argv, request, stdin=stdin, audio=audio
        )
        try:
            with (
                scoped(request),
                spooled_source(request, audio) as source,
                yt_dlp.command_scope(
                    policy=policy,
                    allow_prompt=allow_prompt,
                    emit_stderr=not as_json,
                    offline=request["routing.offline"],
                ),
            ):
                result = engine.plan(source, **seams)
        except (ProviderFailure, ValueError, TypeError, OSError) as exc:
            return replace(call_failure("plan", exc), policy_sha256=setups.policy_digest(request))
        if request["source.location"] == "-":
            result = replace(result, request_sha256=request.digest())
        return result
    return emit(respond("plan", action), "--json" in options(argv))


def setup_help() -> str:
    width = max(len(verb) for verb, _ in SETUP_VERBS)
    return "\n".join(["usage: depose setup VERB ...", "",
                      *(f"  {verb.ljust(width)}  {line}" for verb, line in SETUP_VERBS), "",
                      "A setup is a named set of request fields. `run` and `plan` take one with --setup NAME;",
                      "the config file's [setups.NAME] is laid over the built-in setup of that name.", CONFIG_HELP])


def setup_command(argv, *, stdin=None) -> int:
    """`depose setup`: the group's help when bare, else `list`, `show [NAME]`, or `policy [NAME]`."""
    if not argv or argv[0] in ("-h", "--help"):
        print(setup_help())
        return 0
    as_json = "--json" in options(argv)
    verb = argv[0]
    operation = f"setup {verb}" if verb in ("list", "show", "policy") else "setup"
    inspect_fields = {key for key in TABLE if key in ("output.retention", "layers", "readings")
                      or key.startswith(("routing.", "cloud.", "local.", "regions.",
                                         "features.", "hints.", "audio."))}

    def action():
        parser = Parser(prog="depose setup")
        subcommands = parser.add_subparsers(dest="verb", required=True)
        listing = subcommands.add_parser("list")
        listing.add_argument("--json", action="store_true")
        show = subcommands.add_parser("show")
        show.add_argument("name", nargs="?")
        show.add_argument("--json", action="store_true")
        show.add_argument("--request", metavar="FILE|-",
                          help="Request document, as JSON; `-` reads it from standard input")
        show.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
        add_flags(show, only=inspect_fields)
        policy_cmd = subcommands.add_parser("policy")
        policy_cmd.add_argument("name", nargs="?")
        policy_cmd.add_argument("--setup", metavar="NAME", help="Named setup to inspect (defaults to cli)")
        policy_cmd.add_argument("--json", action="store_true")
        policy_cmd.add_argument("--request", metavar="FILE|-",
                                help="Request document, as JSON; `-` reads it from standard input")
        policy_cmd.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
        add_flags(policy_cmd, only=inspect_fields)
        args = parser.parse_args(argv)
        if args.verb == "list":
            names = setups.names()
            print(json.dumps({"setups": [{"name": name, "built_in": name in setups.BUILT_IN} for name in names]},
                             sort_keys=True) if args.json else "\n".join(names))
            return 0
        flags = flag_values(args)
        overrides = assignments(args.set)
        document = _request_document(args.request, stdin=stdin)
        if args.verb == "policy":
            if args.name is not None and args.setup is not None and args.name != args.setup:
                raise invalid("setup", "Specify the setup either positionally or with --setup, not two different setups")
            selected_setup = args.name or args.setup or setups.DEFAULT
            request = setups.resolve(setup=selected_setup, call=_merged_call(document, flags, overrides),
                                     resolve_dictionary=False)
            policy_doc = setups.policy_document(request)
            policy_hash = Sha256.of(json_bytes(policy_doc))
            if args.json:
                payload = {
                    "schema": setups.POLICY_SCHEMA,
                    "setup": selected_setup,
                    "policy_sha256": str(policy_hash),
                    "policy": policy_doc,
                }
                print(json.dumps(payload, sort_keys=True, ensure_ascii=False))
            else:
                print(policy_hash)
            return 0
        request = setups.resolve(setup=args.name, call=_merged_call(document, flags, overrides),
                                 resolve_dictionary=False)
        if args.json:
            payload = {"schema": SCHEMA, "request": request.document()}
            if args.name is None:
                payload["file"] = str(config_path()[0])
            print(json.dumps(payload, sort_keys=True, ensure_ascii=False))
        else:
            if args.name is None:
                print(f"# Config file: {config_path()[0]}")
            print(request_text(request))
        return 0

    result = respond(operation, action)
    return result if isinstance(result, int) else emit(result, as_json)


def request_text(request: Request) -> str:
    """A request as a person reads it: one `key = value` line per field, as a settings file would write it."""
    def shown(key, value):
        if key == "source.hold" and value is not None:
            root, subject_text, archive_id = value
            return json.dumps({"root": root, "subject": subject_text,
                               **({"archive_id": archive_id} if archive_id is not None else {})},
                              ensure_ascii=False)
        if isinstance(value, tuple):
            return "[" + ", ".join(json.dumps(item, ensure_ascii=False) for item in value) + "]"
        return "unset" if value is None else json.dumps(value, ensure_ascii=False)
    width = max(len(key) for key in TABLE)
    return "\n".join([f"# {SCHEMA}", *(f"{key.ljust(width)} = {shown(key, value)}" for key, value in request.items()
                                      if key != "layers"),
                      *(f"layers.{name} = {shown('layers', mode + '@' + pin if pin else mode)}"
                        for name, (mode, pin) in request["layers"])])
