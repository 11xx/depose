"""`run`, `plan` and `setup`: one parser, one request, one result."""
from __future__ import annotations

import argparse
import json
import signal
import sys
import threading
from contextlib import contextmanager
from pathlib import Path

from . import setups
from .domain import ErrorCode, Problem, Processing, ProviderEnvelope, ProviderFailure, Status
from .pipeline.scratch import scoped, spooled_source
from .request import SCHEMA, TABLE, Request, add_flags, assignments, flag_values, flatten, refusal, unknown_key
from .result import Result, refused, render
from .settings import settings_path, shown_name
from .stage_tools import invalid

# What a call says beside the request's own fields.
CALL_OPTIONS = ("--setup", "--request", "--set", "--json")
SETUP_VERBS = (
    ("list [--json]", "Name every setup a call can use: the built-in ones, then the settings file's own."),
    ("show NAME [--json]", "Print the whole request the setup resolves to."),
)


class Parser(argparse.ArgumentParser):
    """A parser whose every refusal is a named problem."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, allow_abbrev=False, **kwargs)

    def error(self, message):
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


def parse(parser: Parser, argv) -> argparse.Namespace:
    """Parse a command line; a flag the parser lacks is refused by name."""
    arguments, unknown = parser.parse_known_args(argv)
    for word in unknown:
        if word.startswith("-"):
            flag = word.split("=", 1)[0]
            raise unknown_key(flag if shown_name(flag.lstrip("-")) == flag.lstrip("-") else "(name withheld)", "command line")
        raise invalid("arguments", "the command line names more than one source")
    return arguments


def call_request(arguments: argparse.Namespace, *, default_setup: str, stdin=None) -> Request:
    """The request a command line resolves to: its document, then its flags, then `--set`, over the setup."""
    flags = flag_values(arguments)
    overrides = assignments(arguments.set)
    document = {}
    if arguments.request is not None:
        if arguments.request == "-":
            if {**flags, **overrides}.get("source.location") == "-":
                raise _stdin_conflict()
            text = (stdin or sys.stdin).read()
        else:
            try:
                text = Path(arguments.request).expanduser().read_text("utf-8")
            except (OSError, UnicodeError) as exc:
                raise refusal("--request", f"--request: {getattr(exc, 'strerror', None) or type(exc).__name__}") from None
        try:
            document = flatten(json.loads(text), "request document")
        except ValueError:
            raise refusal("--request", "--request: the document does not parse as JSON") from None
    call = {**document, **flags, **overrides}
    if "layers" in call:
        call["layers"] = tuple({name: spec for layer in (document, flags, overrides)
                                for name, spec in layer.get("layers", ())}.items())
    request = setups.resolve(setup=arguments.setup or default_setup, call=call)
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
    except ProviderFailure as exc:
        return refused(operation, exc.problem)
    except (ValueError, TypeError) as exc:
        return refused(operation, Problem.make(ErrorCode.INVALID_REQUEST, str(exc), arguments={"operation": operation}))
    except OSError as exc:
        return refused(operation, Problem.make(ErrorCode.STORAGE_FAILURE, exc.strerror or type(exc).__name__,
                                               arguments={"operation": "store open"}))
    except KeyboardInterrupt:
        return Result(operation, "cancelled")


def emit(result: Result, as_json: bool) -> int:
    """Print a result as its document or as what a person reads of it, and return its exit code."""
    if as_json:
        print(result.to_bytes().decode(), end="")
    else:
        text, account = render(result)
        print(text, end="", flush=True)
        print(account, end="", file=sys.stderr)
    return result.exit_code


def run_command(argv, *, stdin=None, audio=None, surface="run", **seams) -> int:
    """`ai-transcribe run [SOURCE|-]`: run the request and return the result document."""
    def action():
        arguments = parse(request_parser("ai-transcribe run", "Transcribe a source as the request says."), argv)
        from . import engine
        request = call_request(arguments, default_setup=setups.DEFAULT, stdin=stdin)
        return engine.result("run", engine.execute(request, audio=audio, surface=surface, **seams))
    return emit(respond("run", action), "--json" in argv)


def plan_command(argv, *, stdin=None, audio=None, **seams) -> int:
    """`ai-transcribe plan [SOURCE|-]`: the routes, passes and estimated cost of the request, with nothing dispatched."""
    def action():
        arguments = parse(request_parser("ai-transcribe plan", "Plan a request and dispatch nothing."), argv)
        from . import engine
        request = call_request(arguments, default_setup=setups.DEFAULT, stdin=stdin)
        with scoped(request), spooled_source(request, audio) as source:
            result = engine.plan(source, **seams)
        if request["source.location"] == "-":
            from dataclasses import replace
            result = replace(result, request_sha256=request.digest())
        return result
    return emit(respond("plan", action), "--json" in argv)


def setup_help() -> str:
    width = max(len(verb) for verb, _ in SETUP_VERBS)
    return "\n".join(["usage: ai-transcribe setup VERB ...", "",
                      *(f"  {verb.ljust(width)}  {line}" for verb, line in SETUP_VERBS), "",
                      "A setup is a named set of request fields. `run` and `plan` take one with --setup NAME;",
                      "the settings file's [setups.NAME] is laid over the built-in setup of that name."])


def setup_command(argv) -> int:
    """`ai-transcribe setup`: the group's help when bare, else `list` or `show NAME`."""
    if not argv or argv[0] in ("-h", "--help"):
        print(setup_help())
        return 0
    verb, words = argv[0], [word for word in argv[1:] if word != "--json"]
    as_json = "--json" in argv
    operation = f"setup {verb}" if verb in ("list", "show") else "setup"
    printed = []

    def action():
        if verb == "list" and not words:
            names = setups.names()
            printed.append(json.dumps({"setups": [{"name": name, "built_in": name in setups.BUILT_IN} for name in names]},
                                      sort_keys=True) if as_json else "\n".join(names))
        elif verb == "show" and len(words) == 1 and not words[0].startswith("-"):
            request = setups.resolve(setup=words[0])
            printed.append(json.dumps({"schema": SCHEMA, "request": request.document()}, sort_keys=True, ensure_ascii=False) if as_json
                           else request_text(request))
        elif verb in ("list", "show"):
            raise invalid("arguments", f"usage: ai-transcribe setup {dict(SETUP_VERBS_BY_NAME)[verb]}")
        else:
            # The word is not repeated: it is whatever was typed in a verb's place.
            raise invalid("arguments", "unknown setup verb; `ai-transcribe setup` lists the verbs")
        return Result(operation, "succeeded")

    result = respond(operation, action)
    if printed:
        print(printed[0])
        return 0
    return emit(result, as_json)


SETUP_VERBS_BY_NAME = tuple((verb.split()[0], verb) for verb, _ in SETUP_VERBS)


def settings_command(argv) -> int:
    """Inspect the effective request built from the settings file without selecting a setup."""
    parser = Parser(prog="ai-transcribe settings", description=settings_command.__doc__)
    add_flags(parser, only={key for key in TABLE if key == "output.retention"
                           or key.startswith(("routing.", "cloud.", "local.", "regions."))})
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("--json", action="store_true", help="Print the settings envelope")
    try:
        args = parse(parser, argv)
        request = setups.resolve(call={**flag_values(args), **assignments(args.set)})
    except ProviderFailure as exc:
        result = refused("settings", exc.problem)
        envelope = ProviderEnvelope("settings", status=Status(Processing.FAILED), problems=result.problems)
        code = result.exit_code
    else:
        envelope = ProviderEnvelope("settings", status=Status(Processing.SUCCEEDED),
                                    data={"file": str(settings_path()), **request.stored()})
        code = 0
    print(envelope.to_bytes().decode(), end="")
    return code


def request_text(request: Request) -> str:
    """A request as a person reads it: one `key = value` line per field, as a settings file would write it."""
    def shown(value):
        if isinstance(value, tuple):
            return "[" + ", ".join(json.dumps(item, ensure_ascii=False) for item in value) + "]"
        return "unset" if value is None else json.dumps(value, ensure_ascii=False)
    width = max(len(key) for key in TABLE)
    return "\n".join([f"# {SCHEMA}", *(f"{key.ljust(width)} = {shown(value)}" for key, value in request.items()
                                      if key != "layers"),
                      *(f"layers.{name} = {shown(mode + '@' + pin if pin else mode)}"
                        for name, (mode, pin) in request["layers"])])
