"""One key resolver: where a backend's key comes from, whether one is configured, and the key.

Sources, first configured wins:

1. what the `keys` table of settings.toml names for the backend, a lookup command or a
   Secret Service entry;
2. the Secret Service item `service ai-transcribe provider BACKEND`;
3. the environment variable `AI_TRANSCRIBE_<BACKEND>_API_KEY`, for one-off use.

`source` answers whether a key is configured without decrypting anything or starting a process
that could prompt; `resolve` returns the key. Both walk the same candidates, so a plan and a
dispatch agree. A store is asked without a terminal and under a timeout.
"""
from __future__ import annotations

import json
import math
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from .domain import ErrorCode, Problem, ProviderFailure
from .settings import settings_path

SERVICE = "ai-transcribe"
TIMEOUT_SECONDS = 5.0
TIMEOUT_MAX_SECONDS = 60.0
SCHEMA = "ai-transcribe-keys/1"
# A store child gets no terminal and no display to raise a passphrase prompt on.
PROMPT_VARIABLES = ("GPG_TTY", "DISPLAY", "WAYLAND_DISPLAY", "SSH_ASKPASS", "SUDO_ASKPASS")


@dataclass(frozen=True)
class Backend:
    name: str
    check: object = field(repr=False, compare=False)

    @property
    def variable(self) -> str:
        return f"AI_TRANSCRIBE_{self.name.upper()}_API_KEY"

    @property
    def attributes(self) -> tuple[tuple[str, str], ...]:
        return (("service", SERVICE), ("provider", self.name))


@dataclass(frozen=True)
class Source:
    """Where a key comes from; printable, and never holds the key."""
    kind: str  # command, secret-service or environment
    detail: str
    origin: str  # settings, default or environment
    argv: tuple[str, ...] = field(default=(), repr=False, compare=False)
    certain: bool = field(default=True, compare=False)

    def to_dict(self) -> dict:
        return {"kind": self.kind, "detail": self.detail, "origin": self.origin}


@dataclass(frozen=True)
class Key:
    value: str = field(repr=False)
    source: Source


@dataclass(frozen=True)
class Named:
    """What settings name for one backend: a lookup command or a Secret Service entry."""
    command: tuple[str, ...] | None = None
    set_command: tuple[str, ...] | None = None
    secret_service: tuple[tuple[str, str], ...] | None = None


@dataclass(frozen=True)
class Table:
    timeout_seconds: float = TIMEOUT_SECONDS
    named: dict = field(default_factory=dict)


class KeyUnavailable(ProviderFailure):
    """No key for a backend: none configured, or its store did not give one."""

    def __init__(self, backend: str, reason: str, message: str, source: Source | None = None):
        self.backend, self.reason, self.source = backend, reason, source
        arguments = {"backend": backend, "reason": reason}
        if source is not None:
            arguments["source"] = source.to_dict()
        super().__init__(Problem.make(ErrorCode.CREDENTIAL_UNAVAILABLE, message, arguments=arguments))


# --- settings: the `keys` table -------------------------------------------------------------

_KEY_PREFIX = re.compile(r"sk[-_][A-Za-z0-9_-]{16,}|xi-[A-Za-z0-9_-]{16,}")
_KEY_TOKEN = re.compile(r"[A-Za-z0-9_+=-]{32,}")
NO_KEY_HERE = "a settings file never holds a key; name a command or a Secret Service entry, then run `ai-transcribe keys set`"


def looks_like_key(text: str) -> bool:
    if _KEY_PREFIX.fullmatch(text):
        return True
    return bool(_KEY_TOKEN.fullmatch(text)) and any(c.isdigit() for c in text) and any(c.isalpha() for c in text)


def _name(text) -> str:
    """A table key fit to print: a pasted key can sit on either side of an equals sign."""
    return text if isinstance(text, str) and not looks_like_key(text) and len(text) <= 40 else "(withheld)"


def _argv(where: str, value) -> tuple[str, ...]:
    if isinstance(value, str):
        raise ValueError(f"{where}: expected a list of arguments, not one string")
    if not isinstance(value, list) or not value or any(not isinstance(item, str) or not item for item in value):
        raise ValueError(f"{where}: expected a non-empty list of non-empty strings")
    if any(looks_like_key(item) for item in value):
        raise ValueError(f"{where}: an argument looks like a key; {NO_KEY_HERE}")
    return tuple(value)


def parse_table(value) -> Table:
    """Validate the `keys` table. No message repeats a value that could be a key."""
    if not isinstance(value, dict):
        raise ValueError(f"keys: expected a table; {NO_KEY_HERE}")
    timeout, named = TIMEOUT_SECONDS, {}
    for name, fields in value.items():
        where = f"keys.{_name(name)}"
        if name == "timeout_seconds":
            if type(fields) not in (int, float) or not math.isfinite(fields) or not 0 < fields <= TIMEOUT_MAX_SECONDS:
                raise ValueError(f"{where}: expected seconds above 0 and at most {TIMEOUT_MAX_SECONDS:g}")
            timeout = float(fields)
            continue
        if name not in BACKENDS:
            raise ValueError(f"{where}: unknown backend; expected one of {', '.join(BACKENDS)}")
        if not isinstance(fields, dict):
            raise ValueError(f"{where}: {NO_KEY_HERE}")
        for key, item in fields.items():
            if key not in ("command", "set_command", "secret_service"):
                raise ValueError(f"{where}.{_name(key)}: unknown key; {NO_KEY_HERE}")
        command = _argv(f"{where}.command", fields["command"]) if "command" in fields else None
        set_command = _argv(f"{where}.set_command", fields["set_command"]) if "set_command" in fields else None
        entry = None
        if "secret_service" in fields:
            attributes = fields["secret_service"]
            if (not isinstance(attributes, dict) or not attributes
                    or any(not isinstance(item, str) or not item for item in attributes.values())):
                raise ValueError(f"{where}.secret_service: expected a table of attribute names to non-empty strings")
            if any(looks_like_key(text) for pair in attributes.items() for text in pair):
                raise ValueError(f"{where}.secret_service: an attribute looks like a key; {NO_KEY_HERE}")
            entry = tuple(sorted(attributes.items()))
        if (command is None) == (entry is None):
            raise ValueError(f"{where}: name exactly one of command and secret_service")
        if set_command is not None and command is None:
            raise ValueError(f"{where}.set_command: only a command source takes one; a Secret Service entry is written directly")
        named[name] = Named(command, set_command, entry)
    return Table(timeout, named)


def read_table(path: Path | None = None) -> Table:
    path = path or settings_path()
    try:
        with path.open("rb") as stream:
            value = tomllib.load(stream)
    except FileNotFoundError:
        return Table()
    except tomllib.TOMLDecodeError as exc:
        # The decoder's message is withheld: it describes text that may be a key.
        place = re.search(r"at line \d+, column \d+", str(exc))
        raise ValueError(f"{path}: settings: invalid TOML{' ' + place.group() if place else ''}") from None
    except OSError as exc:
        raise ValueError(f"{path}: settings: {exc.strerror or type(exc).__name__}") from None
    try:
        return parse_table(value.get("keys", {}))
    except ValueError as exc:
        raise ValueError(f"{path}: {exc}") from None


# --- the one-off environment variable -------------------------------------------------------

_ONE_OFF: dict[str, str] = {}


def adopt_environment() -> None:
    """Take each backend's one-off variable out of the process environment.

    The key stays in this process's memory, so no child started afterwards inherits it.
    """
    for backend in BACKENDS.values():
        value = os.environ.pop(backend.variable, None)
        if value is not None:
            _ONE_OFF.pop(backend.name, None)
            if value.strip():
                _ONE_OFF[backend.name] = value.strip()


def forget_environment() -> None:
    _ONE_OFF.clear()


# --- asking a store --------------------------------------------------------------------------

class _Timeout(Exception):
    pass


def _tool(name: str) -> str | None:
    return shutil.which(name)


def _ask(argv, timeout: float, *, send: str | None = None) -> tuple[int, str]:
    """Run a store command with no terminal, no prompt and a deadline; its whole process group dies at the deadline."""
    adopt_environment()
    environment = {name: value for name, value in os.environ.items() if name not in PROMPT_VARIABLES}
    process = subprocess.Popen(list(argv), stdin=subprocess.DEVNULL if send is None else subprocess.PIPE,
                               stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, start_new_session=True,
                               env=environment)
    try:
        output, _ = process.communicate(None if send is None else send.encode(), timeout=timeout)
    except subprocess.TimeoutExpired:
        raise _Timeout from None
    finally:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
        process.wait()
        for stream in (process.stdin, process.stdout):
            if stream is not None:
                stream.close()
    return process.returncode, output.decode("utf-8", "replace")


def _first_line(output: str) -> str:
    return output.strip().split("\n", 1)[0].strip()


def _detail(attributes) -> str:
    return " ".join(f"{name}={value}" for name, value in attributes)


def _lookup_argv(attributes) -> tuple[str, ...]:
    return ("secret-tool", "lookup", *(text for pair in attributes for text in pair))


def _default_item(backend: Backend, timeout: float) -> str:
    """present, absent or unknown, from a search that reads no secret and unlocks nothing."""
    if _tool("secret-tool") is None:
        return "absent"
    gdbus = _tool("gdbus")
    if gdbus is None:
        return "unknown"
    wanted = "{" + ", ".join(f"'{name}': '{value}'" for name, value in backend.attributes) + "}"
    try:
        status, output = _ask((gdbus, "call", "--session", "--timeout", str(max(1, math.ceil(timeout))),
                               "--dest", "org.freedesktop.secrets", "--object-path", "/org/freedesktop/secrets",
                               "--method", "org.freedesktop.Secret.Service.SearchItems", wanted), timeout)
    except _Timeout:
        return "unknown"
    except OSError:
        return "unknown"
    if status != 0:
        return "absent"  # no reachable Secret Service: a lookup over the same bus finds nothing either
    return "present" if "'/" in output else "absent"


def _candidates(backend: Backend, table: Table):
    """Every source that could yield the backend's key, in order. A certain source is final."""
    named = table.named.get(backend.name)
    if named is not None:
        if named.command is not None:
            yield Source("command", shlex.join(named.command), "settings", named.command)
        else:
            yield Source("secret-service", _detail(named.secret_service), "settings",
                         _lookup_argv(named.secret_service))
        return
    state = _default_item(backend, table.timeout_seconds)
    if state != "absent":
        yield Source("secret-service", _detail(backend.attributes), "default", _lookup_argv(backend.attributes),
                     certain=state == "present")
        if state == "present":
            return
    adopt_environment()
    if backend.name in _ONE_OFF:
        yield Source("environment", backend.variable, "environment")


def _backend(name: str) -> Backend:
    try:
        return BACKENDS[name]
    except KeyError:
        raise ValueError(f"unknown key backend; expected one of {', '.join(BACKENDS)}") from None


def source(backend: str, *, table: Table | None = None) -> Source | None:
    """The source a key for the backend would come from, or None when none is configured."""
    return next(_candidates(_backend(backend), table or read_table()), None)


def configured(backend: str, *, table: Table | None = None) -> bool:
    return source(backend, table=table) is not None


def _read(backend: Backend, where: Source, timeout: float) -> str:
    if where.kind == "environment":
        return _ONE_OFF[backend.name]
    try:
        status, output = _ask(where.argv, timeout)
    except _Timeout:
        raise KeyUnavailable(backend.name, "store-timeout",
            f"The key store for {backend.name} did not answer within {timeout:g} seconds and may be locked "
            f"({where.kind}: {where.detail}); unlock it and retry", where) from None
    except OSError:
        raise KeyUnavailable(backend.name, "store-missing",
            f"The key store for {backend.name} could not be started ({where.kind}: {where.detail})", where) from None
    if status != 0:
        raise KeyUnavailable(backend.name, "store-refused",
            f"The key store for {backend.name} refused the lookup with status {status} and may be locked or hold "
            f"no such entry ({where.kind}: {where.detail})", where)
    value = _first_line(output)
    if not value:
        raise KeyUnavailable(backend.name, "store-empty",
            f"The key store for {backend.name} answered with no key ({where.kind}: {where.detail})", where)
    return value


def resolve(backend: str, *, table: Table | None = None) -> Key:
    """The backend's key from its first configured source, or KeyUnavailable."""
    spec, table = _backend(backend), table or read_table()
    for where in _candidates(spec, table):
        try:
            return Key(_read(spec, where, table.timeout_seconds), where)
        except KeyUnavailable as exc:
            if where.certain or exc.reason == "store-timeout":
                raise
    raise KeyUnavailable(spec.name, "absent",
        f"No key is configured for {spec.name}; run `ai-transcribe keys set {spec.name}`")


# --- writing a key ---------------------------------------------------------------------------

def destination(backend: str, *, table: Table | None = None) -> Source:
    """Where `keys set` writes the backend's key: the store settings name, else the default item."""
    spec, table = _backend(backend), table or read_table()
    named = table.named.get(spec.name)
    if named is not None and named.command is not None:
        if named.set_command is None:
            raise KeyUnavailable(spec.name, "store-read-only",
                f"Settings name a lookup command for {spec.name} but no set_command to write its key with")
        return Source("command", shlex.join(named.set_command), "settings", named.set_command)
    attributes = named.secret_service if named is not None else spec.attributes
    return Source("secret-service", _detail(attributes), "settings" if named is not None else "default",
                  ("secret-tool", "store", "--label", f"ai-transcribe {spec.name} key",
                   *(text for pair in attributes for text in pair)))


def store(backend: str, value: str, *, table: Table | None = None) -> Source:
    """Write the key to the backend's store on the store command's standard input."""
    spec, table = _backend(backend), table or read_table()
    where = destination(spec.name, table=table)
    # A command reads one line; secret-tool keeps every byte it is sent, a newline included.
    send = value + "\n" if where.kind == "command" else value
    try:
        status, _ = _ask(where.argv, table.timeout_seconds, send=send)
    except _Timeout:
        raise KeyUnavailable(spec.name, "store-timeout",
            f"The key store for {spec.name} did not answer within {table.timeout_seconds:g} seconds and may be "
            f"locked ({where.kind}: {where.detail}); unlock it and retry", where) from None
    except OSError:
        raise KeyUnavailable(spec.name, "store-missing",
            f"The key store for {spec.name} could not be started ({where.kind}: {where.detail})", where) from None
    if status != 0:
        raise KeyUnavailable(spec.name, "store-refused",
            f"The key store for {spec.name} refused the key with status {status} and may be locked "
            f"({where.kind}: {where.detail})", where)
    return where


# --- the live check --------------------------------------------------------------------------

def _number(value):
    return value if type(value) in (int, float) and math.isfinite(value) else None


def _get(client, url, headers):
    response = client.get(url, headers={"Accept-Encoding": "identity", **headers})
    try:
        body = json.loads(response.content)
    except ValueError:
        body = None
    return response.status_code, body if isinstance(body, dict) else {}


def _check_openai(client, key: str) -> dict:
    status, _ = _get(client, "https://api.openai.com/v1/models", {"Authorization": f"Bearer {key}"})
    return {"accepted": True if status == 200 else False if status == 401 else None, "status": status, "credit": None}


def _check_openrouter(client, key: str) -> dict:
    status, body = _get(client, "https://openrouter.ai/api/v1/key", {"Authorization": f"Bearer {key}"})
    data = body.get("data") if isinstance(body.get("data"), dict) else {}
    credit = None
    if status == 200:
        credit = {"unit": "usd", "remaining": _number(data.get("limit_remaining")),
                  "limit": _number(data.get("limit")), "used": _number(data.get("usage"))}
    return {"accepted": True if status == 200 else False if status in (401, 403) else None, "status": status,
            "credit": credit}


def _check_elevenlabs(client, key: str) -> dict:
    status, body = _get(client, "https://api.elevenlabs.io/v1/user/subscription", {"xi-api-key": key})
    credit, accepted = None, True if status == 200 else None
    if status == 200:
        used, limit = _number(body.get("character_count")), _number(body.get("character_limit"))
        credit = {"unit": "credits", "remaining": limit - used if used is not None and limit is not None else None,
                  "limit": limit, "used": used}
    elif status == 401:
        detail = body.get("detail") if isinstance(body.get("detail"), dict) else {}
        # A key restricted to speech to text is valid and may not read the subscription.
        accepted = True if detail.get("status") == "missing_permissions" else False
    return {"accepted": accepted, "status": status, "credit": credit}


BACKENDS: dict[str, Backend] = {
    "openai": Backend("openai", _check_openai),
    "openrouter": Backend("openrouter", _check_openrouter),
    "elevenlabs": Backend("elevenlabs", _check_elevenlabs),
}


def live(backend: str, key: Key, *, transport=None) -> dict:
    """Ask the provider whether it accepts the key, and for the remaining credit where it reports one."""
    import httpx
    try:
        with httpx.Client(timeout=httpx.Timeout(10), follow_redirects=False, transport=transport) as client:
            return _backend(backend).check(client, key.value)
    except httpx.HTTPError as exc:
        return {"accepted": None, "status": None, "credit": None, "error": type(exc).__name__}


# --- the `keys` command ----------------------------------------------------------------------

def report(*, check: bool = False, transport=None) -> dict:
    table = read_table()
    rows = []
    for name in BACKENDS:
        row = {"backend": name, "source": None, "resolves": False, "reason": None, "problem": None, "live": None}
        try:
            key = resolve(name, table=table)
        except KeyUnavailable as exc:
            where = exc.source or source(name, table=table)
            row.update(source=where.to_dict() if where else None, reason=exc.reason, problem=exc.problem.to_dict())
        else:
            row.update(source=key.source.to_dict(), resolves=True)
            if check:
                row["live"] = live(name, key, transport=transport)
        rows.append(row)
    return {"schema": SCHEMA, "timeout_seconds": table.timeout_seconds, "checked": check, "backends": rows}


def _credit(live_result) -> str:
    credit = (live_result or {}).get("credit")
    if not credit:
        return "-"
    if credit["remaining"] is None:
        return "no limit" if credit["limit"] is None else "-"
    return f"${credit['remaining']:.2f}" if credit["unit"] == "usd" else f"{credit['remaining']:g} {credit['unit']}"


def _table_text(document: dict) -> str:
    header = ["BACKEND", "SOURCE", "RESOLVES"] + (["ACCEPTED", "CREDIT"] if document["checked"] else [])
    lines = [header]
    for row in document["backends"]:
        where = row["source"]
        cells = [row["backend"], f"{where['kind']}: {where['detail']}" if where else "none",
                 "yes" if row["resolves"] else "no"]
        if document["checked"]:
            result = row["live"]
            accepted = "-" if result is None else {True: "yes", False: "no", None: "unknown"}[result["accepted"]]
            if result is not None and result["accepted"] is not True:
                accepted += f" ({result.get('error') or 'status ' + str(result['status'])})"
            cells += [accepted, _credit(result)]
        lines.append(cells)
    widths = [max(len(line[index]) for line in lines) for index in range(len(header))]
    text = ["  ".join(cell.ljust(width) for cell, width in zip(line, widths)).rstrip() for line in lines]
    text += [f"{row['backend']}: {row['problem']['message']}" for row in document["backends"]
             if row["problem"] and row["reason"] != "absent"]
    return "\n".join(text)


def _read_key(backend: str, stdin) -> str:
    if stdin.isatty():
        import getpass
        return getpass.getpass(f"Key for {backend}: ").strip()
    lines = stdin.read().strip().splitlines()
    if len(lines) > 1:
        raise ValueError("keys set reads one key on one line")
    return lines[0].strip() if lines else ""


def _set(arguments, stdin) -> int:
    # Parsed by hand: a parser's own error would repeat a key passed as an argument.
    if len(arguments) != 1 or arguments[0] not in BACKENDS:
        raise ValueError(f"keys set takes one backend ({', '.join(BACKENDS)}) and nothing else; "
                         "a key is read from a hidden prompt or standard input, never from an argument")
    backend = arguments[0]
    table = read_table()
    where = destination(backend, table=table)
    value = _read_key(backend, stdin)
    if not value or any(character.isspace() for character in value):
        raise ValueError("keys set read no key, or one containing whitespace")
    store(backend, value, table=table)
    found = resolve(backend, table=table)
    if found.value != value:
        raise KeyUnavailable(backend, "store-mismatch",
            f"The store took the key for {backend}, but resolution reads a different one from "
            f"{found.source.kind}: {found.source.detail}; check the keys table in settings", found.source)
    print(f"{backend}: stored ({where.kind}: {where.detail}); resolves from {found.source.kind}: {found.source.detail}")
    return 0


USAGE = """usage: ai-transcribe keys [--check] [--json]
       ai-transcribe keys set BACKEND

keys lists each backend's key source and whether it resolves; --check also asks each
provider whether it accepts the key, and --json prints one document.
keys set reads a key from a hidden prompt, or one line of standard input, and writes
it to the backend's store. A key is never an argument."""


def main(argv, *, transport=None, stdin=None) -> int:
    """`ai-transcribe keys`: list each backend's key source, or `keys set BACKEND`."""
    adopt_environment()
    try:
        if argv and argv[0] == "set":
            return _set(argv[1:], stdin if stdin is not None else sys.stdin)
        options = set(argv)
        if options & {"-h", "--help"}:
            print(USAGE)
            return 0
        if options - {"--json", "--check"} or len(options) != len(argv):
            raise ValueError(USAGE)
        document = report(check="--check" in options, transport=transport)
        if "--json" in options:
            print(json.dumps(document, ensure_ascii=False, sort_keys=True))
        else:
            print(_table_text(document))
        return 0
    except KeyUnavailable as exc:
        print(f"ai-transcribe: {exc.problem.code.value}: {exc.problem.message}", file=sys.stderr)
        return 1
    except ValueError as exc:
        print(f"ai-transcribe: invalid-request: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130
