"""One key resolver: where a backend's key is kept, whether one is configured, and the key.

A key lives in a store. The registry, a file this module owns under the data home, records
which store holds each backend's key and never holds a key itself. Sources, first configured
wins:

1. the store the registry records for the backend: `pass:ENTRY`, `secret-service`, `file`
   or `command`;
2. the Secret Service item `service ai-transcribe provider BACKEND`;
3. the one-off `DEPOSE_<BACKEND>_API_KEY` variable, with `AI_TRANSCRIBE_<BACKEND>_API_KEY`
   as its fallback spelling.

`source` answers whether a key is configured without decrypting anything or starting a process
that could prompt; `resolve` returns the key. Both walk the same candidates, so a plan and a
dispatch agree. A store is asked without a terminal and under a timeout.
"""
from __future__ import annotations

import json
import math
import os
import re
import secrets
import shutil
import signal
import stat
import subprocess
import sys
import tomllib
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

from .local import key_variables
from .domain import ErrorCode, Problem, ProviderFailure

SERVICE = "ai-transcribe"
TIMEOUT_SECONDS = 5.0
TIMEOUT_MAX_SECONDS = 60.0
UNLOCK_TIMEOUT_SECONDS = 120.0
SCHEMA = "ai-transcribe-keys/1"
STORES = "pass:ENTRY, secret-service, file, command ARGV..."
UNENCRYPTED = "unencrypted on this disk"
# A store child gets no terminal and no display to raise a passphrase prompt on.
PROMPT_VARIABLES = ("GPG_TTY", "DISPLAY", "WAYLAND_DISPLAY", "SSH_ASKPASS", "SUDO_ASKPASS")
# Store tools are found through `_tool`, never through the child's own PATH search.
STORE_TOOLS = ("pass", "secret-tool")
_STDERR_MAX_BYTES = 4096
_PASS_LOCKED_MARKERS = (
    "operation cancelled",
    "no pinentry",
    "pinentry",
    "inappropriate ioctl for device",
    "bad passphrase",
    "timeout",
)
_PASS_NO_KEY_MARKER = "no secret key"
_PASS_MISSING_MARKER = "is not in the password store"


@dataclass(frozen=True)
class Backend:
    name: str
    check: object = field(repr=False, compare=False)

    @property
    def variable(self) -> str:
        return key_variables.variable(self.name)

    @property
    def attributes(self) -> tuple[str, ...]:
        return ("service", SERVICE, "provider", self.name)


@dataclass(frozen=True)
class Store:
    """A place a key is kept, as the registry records it and the command line names it."""
    kind: str  # pass, secret-service, file or command
    entry: str | None = None
    # Arguments are kept for the lookup and never shown: only the program's name is.
    command: tuple[str, ...] = field(default=(), repr=False)

    @property
    def spec(self) -> str:
        return f"pass:{self.entry}" if self.kind == "pass" else self.kind


@dataclass(frozen=True)
class Source:
    """Where a key comes from; printable, and never holds the key."""
    kind: str  # pass, secret-service, file, command or environment
    detail: str
    origin: str  # registry, default or environment
    certain: bool = field(default=True, compare=False)

    def to_dict(self) -> dict:
        return {"kind": self.kind, "detail": self.detail, "origin": self.origin, "encrypted": self.kind != "file"}

    def __str__(self) -> str:
        text = {"pass": f"pass:{self.detail}", "command": f"command: {self.detail}",
                "environment": f"environment: {self.detail}", "file": f"file ({UNENCRYPTED})"}.get(self.kind, self.kind)
        return f"{text} (default)" if self.origin == "default" else text


@dataclass(frozen=True)
class Key:
    value: str = field(repr=False)
    source: Source


@dataclass(frozen=True)
class Registry:
    timeout_seconds: float = TIMEOUT_SECONDS
    stores: dict = field(default_factory=dict)


class KeyUnavailable(ProviderFailure):
    """No key for a backend: none configured, or its store did not give one."""

    def __init__(self, backend: str, reason: str, message: str, source: Source | None = None):
        self.backend, self.reason, self.source = backend, reason, source
        arguments = {"backend": backend, "reason": reason}
        if source is not None:
            arguments["source"] = source.to_dict()
        super().__init__(Problem.make(ErrorCode.CREDENTIAL_UNAVAILABLE, message, arguments=arguments))


# --- the registry ---------------------------------------------------------------------------

_KEY_PREFIX = re.compile(r"sk[-_][A-Za-z0-9_-]{16,}|xi-[A-Za-z0-9_-]{16,}")
_KEY_TOKEN = re.compile(r"[A-Za-z0-9_+=-]{32,}")
NOT_A_KEY = "this names where a key is kept and is never the key; give the key to `depose key set`"


def looks_like_key(text: str) -> bool:
    """Whether anything key-shaped sits anywhere in the text: a known key prefix, or a long mixed token."""
    if _KEY_PREFIX.search(text):
        return True
    return any(any(c.isdigit() for c in token) and any(c.isalpha() for c in token) for token in _KEY_TOKEN.findall(text))


def data_directory() -> Path:
    from .xdg import root

    return root("DATA")


def registry_path() -> Path:
    return data_directory() / "keys.toml"


def key_file(backend: str) -> Path:
    return data_directory() / "keys" / _backend(backend).name


def parse_store(spec, command=()) -> Store:
    """A store from its name. No message repeats the name: a key pasted in its place must not be echoed."""
    if not isinstance(spec, str):
        raise ValueError(f"expected a store: {STORES}")
    if looks_like_key(spec):
        raise ValueError(f"the store name holds something that looks like a key; {NOT_A_KEY}")
    if spec != "command" and command:
        raise ValueError("only the command store takes further arguments")
    if spec in ("secret-service", "file"):
        return Store(spec)
    if spec == "command":
        if (not isinstance(command, (list, tuple)) or not command
                or any(not isinstance(item, str) or not item for item in command)):
            raise ValueError("the command store takes the command that prints the key, as separate arguments")
        if any(looks_like_key(item) for item in command):
            raise ValueError(f"a command argument holds something that looks like a key; {NOT_A_KEY}")
        return Store("command", command=tuple(command))
    if spec.startswith("pass:"):
        entry = spec[len("pass:"):]
        if not entry or entry.startswith("-") or any(c.isspace() or not c.isprintable() for c in entry):
            raise ValueError("pass:ENTRY takes the entry's name in the password store")
        if any(component in ("", ".", "..") for component in entry.split("/")):
            raise ValueError("pass:ENTRY takes a relative name inside the password store: no leading or doubled "
                             "slash, and no `.` or `..` component")
        return Store("pass", entry=entry)
    raise ValueError(f"unknown store; expected one of {STORES}")


def _timeout(value) -> float:
    if type(value) not in (int, float) or not math.isfinite(value) or not 0 < value <= TIMEOUT_MAX_SECONDS:
        raise ValueError(f"timeout_seconds: expected seconds above 0 and at most {TIMEOUT_MAX_SECONDS:g}")
    return float(value)


def parse_registry(value) -> Registry:
    if not isinstance(value, dict) or set(value) - {"timeout_seconds", "stores"}:
        raise ValueError("unknown entry")
    stores = value.get("stores", {})
    if not isinstance(stores, dict) or set(stores) - BACKENDS.keys():
        raise ValueError("stores: unknown backend")
    recorded = {}
    for backend, fields in stores.items():
        if not isinstance(fields, dict) or set(fields) - {"store", "command"} or "store" not in fields:
            raise ValueError(f"stores.{backend}: expected a store and, for a command store, its command")
        try:
            recorded[backend] = parse_store(fields["store"], fields.get("command", ()))
        except ValueError as exc:
            raise ValueError(f"stores.{backend}: {exc}") from None
    return Registry(_timeout(value.get("timeout_seconds", TIMEOUT_SECONDS)), recorded)


# --- private files --------------------------------------------------------------------------

PRIVATE_BYTES = 64 * 1024
_DIRECTORY = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC


def _verified(descriptor: int, shown: Path) -> int:
    """The directory descriptor, once it is the user's own with mode 0700; it is tightened when looser."""
    try:
        status = os.fstat(descriptor)
        if status.st_uid != os.geteuid():
            raise ValueError(f"{shown}: the directory belongs to another user")
        if stat.S_IMODE(status.st_mode) != 0o700:
            os.fchmod(descriptor, 0o700)
    except OSError:
        os.close(descriptor)
        raise ValueError(f"{shown}: the directory cannot be made private (mode 0700)") from None
    except ValueError:
        os.close(descriptor)
        raise
    return descriptor


@contextmanager
def _private_directory(*, key_files: bool, create: bool):
    """A descriptor for the data directory, or its `keys` directory: verified, never reached through a link.

    Yields None when the directory does not exist and is not to be created.
    """
    home = data_directory()
    opened = []
    try:
        try:
            if create:
                home.parent.mkdir(parents=True, exist_ok=True)
                try:
                    os.mkdir(home, 0o700)
                except FileExistsError:
                    pass
            opened.append(_verified(os.open(home, _DIRECTORY), home))
            if key_files:
                if create:
                    try:
                        os.mkdir("keys", 0o700, dir_fd=opened[0])
                    except FileExistsError:
                        pass
                opened.append(_verified(os.open("keys", _DIRECTORY, dir_fd=opened[0]), home / "keys"))
        except FileNotFoundError:
            yield None
            return
        except OSError:
            raise ValueError(f"{home / 'keys' if opened else home}: not a real directory; a link is refused") from None
        yield opened[-1]
    finally:
        for descriptor in opened:
            os.close(descriptor)


def _read_private(directory: int, name: str, shown: Path, *, private: bool, content: bool = True) -> bytes | None:
    """A small regular file's bytes, or None when it is absent.

    The open neither follows a link nor waits, so a link, a FIFO or a device is refused at once.
    """
    try:
        descriptor = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC, dir_fd=directory)
    except FileNotFoundError:
        return None
    except OSError:
        raise ValueError(f"{shown}: not a regular file; a link is refused") from None
    try:
        status = os.fstat(descriptor)
        if not stat.S_ISREG(status.st_mode) or status.st_uid != os.geteuid():
            raise ValueError(f"{shown}: not a regular file of this user")
        if private and stat.S_IMODE(status.st_mode) & 0o077:
            raise ValueError(f"{shown}: readable by other users; it must have mode 0600")
        if status.st_size > PRIVATE_BYTES:
            raise ValueError(f"{shown}: larger than {PRIVATE_BYTES} bytes")
        if not content:
            return b""
        blocks = []
        while block := os.read(descriptor, PRIVATE_BYTES + 1 - sum(map(len, blocks))):
            blocks.append(block)
        if sum(map(len, blocks)) > PRIVATE_BYTES:
            raise ValueError(f"{shown}: larger than {PRIVATE_BYTES} bytes")
        return b"".join(blocks)
    except OSError as exc:
        raise ValueError(f"{shown}: {exc.strerror or type(exc).__name__}") from None
    finally:
        os.close(descriptor)


def _write_private(directory: int, name: str, shown: Path, content: bytes) -> None:
    """Replace a regular file atomically, through a scratch file that is private from the moment it exists."""
    try:
        if not stat.S_ISREG(os.stat(name, dir_fd=directory, follow_symlinks=False).st_mode):
            raise ValueError(f"{shown}: exists and is not a regular file")
    except FileNotFoundError:
        pass
    scratch = f".{name}.{secrets.token_hex(16)}"
    descriptor = os.open(scratch, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600,
                         dir_fd=directory)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            os.fchmod(stream.fileno(), 0o600)
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.rename(scratch, name, src_dir_fd=directory, dst_dir_fd=directory)
        os.fsync(directory)
    except BaseException:
        try:
            os.unlink(scratch, dir_fd=directory)
        except OSError:
            pass
        raise


def read_registry(*, verify: bool = True) -> Registry:
    """The registry. With `verify`, a `file` record whose key file is not a private regular file is refused.

    The verbs that repair a record read without it.
    """
    path = registry_path()
    try:
        with _private_directory(key_files=False, create=False) as directory:
            content = None if directory is None else _read_private(directory, path.name, path, private=False)
        registry = Registry() if content is None else parse_registry(tomllib.loads(content.decode("utf-8")))
        for backend, kept in registry.stores.items() if verify else ():
            if kept.kind == "file":
                try:
                    _file_key(BACKENDS[backend], _recorded(kept), content=False)
                except KeyUnavailable as exc:
                    if exc.reason != "store-empty":
                        raise ValueError(f"stores.{backend}: {exc.problem.message}; `depose key forget "
                                         f"{backend}` removes the record") from None
        return registry
    except (tomllib.TOMLDecodeError, UnicodeError) as exc:
        from .settings import parse_position
        raise ValueError(f"{path}: the file does not parse as TOML{parse_position(exc)}; "
                         "the `depose key` verbs write this file") from None
    except ValueError as exc:
        prefix = "" if str(exc).startswith(str(path.parent)) else f"{path}: "
        raise ValueError(f"{prefix}{exc}; the `depose key` verbs write this file") from None


def write_registry(registry: Registry) -> None:
    lines = ["# Written by the `depose key` verbs. Records where each key is kept; it never holds a key.",
             f"timeout_seconds = {registry.timeout_seconds!r}"]
    for backend in BACKENDS:
        kept = registry.stores.get(backend)
        if kept is not None:
            lines += ["", f"[stores.{backend}]", f"store = {json.dumps(kept.spec)}"]
            if kept.kind == "command":
                lines.append("command = [" + ", ".join(json.dumps(item) for item in kept.command) + "]")
    content = "\n".join(lines) + "\n"
    parse_registry(tomllib.loads(content))
    path = registry_path()
    with _private_directory(key_files=False, create=True) as directory:
        _write_private(directory, path.name, path, content.encode())


def _file_key(backend: Backend, where: Source, *, content: bool = True) -> str:
    """The file store's key, or with `content` off only the proof that a private regular file holds one."""
    path = key_file(backend.name)
    try:
        with _private_directory(key_files=True, create=False) as directory:
            found = None if directory is None else _read_private(directory, path.name, path, private=True, content=content)
        text = None if found is None else found.decode("utf-8")
    except (ValueError, UnicodeError) as exc:
        reason = str(exc) if isinstance(exc, ValueError) and not isinstance(exc, UnicodeError) else f"{path}: not text"
        raise KeyUnavailable(backend.name, "store-refused",
            f"The key file for {backend.name} is refused: {reason}", where) from None
    if text is None:
        raise KeyUnavailable(backend.name, "store-empty",
            f"The key file for {backend.name} is missing; run `depose key set {backend.name} --store file`", where)
    return text


# --- the one-off environment variable -------------------------------------------------------

_ONE_OFF: dict[str, str] = {}


def adopt_environment() -> None:
    """Take each backend's one-off variable out of the process environment.

    The key stays in this process's memory, so no child started afterwards inherits it.
    """
    adopt_one_off(key_variables.remove())


def adopt_one_off(values):
    """Adopt credentials received from this process's environment or its private launcher."""
    for backend, value in values.items():
        _ONE_OFF.pop(backend, None)
        if value.strip():
            _ONE_OFF[backend] = value.strip()


def dictation_worker_credentials():
    """Credentials passed only on the inference worker's private socket."""
    return _ONE_OFF.copy()


def forget_environment() -> None:
    _ONE_OFF.clear()


# --- asking a store --------------------------------------------------------------------------

class _Timeout(Exception):
    pass


def _tool(name: str) -> str | None:
    return shutil.which(name)


def _ask(argv, timeout: float, *, send: str | None = None, capture_stderr: bool = False,
         extra_env: dict[str, str] | None = None, allow_prompt: bool = False):
    """Run a store command under a deadline; non-prompting lookups get no terminal, no display and their own group."""
    from .pipeline.scratch import child_environment
    adopt_environment()
    argv = list(argv)
    if argv[0] in STORE_TOOLS:
        found = _tool(argv[0])
        if found is None:
            raise FileNotFoundError(argv[0])
        argv[0] = found
    if allow_prompt:
        environment = dict(os.environ)
    else:
        environment = {name: value for name, value in os.environ.items() if name not in PROMPT_VARIABLES}
    if extra_env:
        environment.update(extra_env)
    use_tty = allow_prompt and send is None and sys.stdin.isatty()
    stdin_target = None if use_tty else (subprocess.DEVNULL if send is None else subprocess.PIPE)
    stderr_target = subprocess.PIPE if capture_stderr else subprocess.DEVNULL
    new_session = not use_tty
    process = subprocess.Popen(argv, stdin=stdin_target, stdout=subprocess.PIPE, stderr=stderr_target,
                               start_new_session=new_session, env=child_environment(environment))
    try:
        output, err = process.communicate(None if send is None else send.encode(), timeout=timeout)
    except subprocess.TimeoutExpired:
        raise _Timeout from None
    finally:
        try:
            if new_session:
                os.killpg(process.pid, signal.SIGKILL)
            else:
                process.kill()
        except (ProcessLookupError, PermissionError):
            pass
        process.wait()
        for stream in (process.stdin, process.stdout, process.stderr):
            if stream is not None:
                stream.close()
    stdout_text = output.decode("utf-8", "replace")
    if capture_stderr:
        stderr_text = (err or b"")[:_STDERR_MAX_BYTES].decode("utf-8", "replace")
        return process.returncode, stdout_text, stderr_text
    return process.returncode, stdout_text


def _first_line(output: str) -> str:
    return output.strip().split("\n", 1)[0].strip()


def _pass_noninteractive_env() -> dict[str, str] | None:
    existing = os.environ.get("PASSWORD_STORE_GPG_OPTS", "")
    if "--pinentry-mode" in existing:
        return None
    opts = f"{existing} --pinentry-mode cancel".strip()
    return {"PASSWORD_STORE_GPG_OPTS": opts}


def _search_output(backend: Backend, timeout: float) -> str | None:
    if _tool("secret-tool") is None:
        return None
    gdbus = _tool("gdbus")
    if gdbus is None:
        return None
    names = backend.attributes
    wanted = "{" + ", ".join(f"'{name}': '{value}'" for name, value in zip(names[::2], names[1::2])) + "}"
    try:
        status, output = _ask((gdbus, "call", "--session", "--timeout", str(max(1, math.ceil(timeout))),
                               "--dest", "org.freedesktop.secrets", "--object-path", "/org/freedesktop/secrets",
                               "--method", "org.freedesktop.Secret.Service.SearchItems", wanted), timeout)
    except (_Timeout, OSError):
        return None
    return output if status == 0 else None


def _secret_service_locked(backend: Backend, timeout: float) -> bool:
    """Whether the matching Secret Service item or default collection reports itself locked."""
    gdbus = _tool("gdbus")
    if gdbus is None:
        return False
    found = _search_output(backend, timeout)
    if found is not None:
        # SearchItems returns (unlocked_paths, locked_paths); a path in the second list means the item is locked.
        _, _, locked_tail = found.partition("],")
        if "'/" in locked_tail:
            return True
    try:
        status, output = _ask((gdbus, "call", "--session", "--timeout", str(max(1, math.ceil(timeout))),
                               "--dest", "org.freedesktop.secrets",
                               "--object-path", "/org/freedesktop/secrets/aliases/default",
                               "--method", "org.freedesktop.DBus.Properties.Get",
                               "org.freedesktop.Secret.Collection", "Locked"), timeout)
    except (_Timeout, OSError):
        return False
    return status == 0 and "true" in output.lower()


def _search(backend: Backend, timeout: float) -> str:
    """Whether the default Secret Service item exists: present, absent, unknown, or unreachable without secret-tool.

    The search reads no secret and unlocks nothing. Only a search that ran and found nothing means absent.
    """
    if _tool("secret-tool") is None:
        return "unreachable"
    if _tool("gdbus") is None:
        return "unknown"
    output = _search_output(backend, timeout)
    if output is None:
        return "unknown"  # a search that failed proves nothing about the item
    return "present" if "'/" in output else "absent"


def _recorded(kept: Store) -> Source:
    detail = {"pass": kept.entry, "command": Path(kept.command[0]).name if kept.command else "",
              "file": UNENCRYPTED}.get(kept.kind, "")
    return Source(kept.kind, detail or f"service={SERVICE}", "registry")


def _candidates(backend: Backend, registry: Registry):
    """Every source that could yield the backend's key, in order. A certain source is final."""
    kept = registry.stores.get(backend.name)
    if kept is not None:
        yield _recorded(kept), kept
        return
    state = _search(backend, registry.timeout_seconds)
    if state in ("present", "unknown"):
        yield Source("secret-service", f"service={SERVICE}", "default", certain=state == "present"), Store("secret-service")
        if state == "present":
            return
    adopt_environment()
    if backend.name in _ONE_OFF:
        yield Source("environment", backend.variable, "environment"), None


def _backend(name: str) -> Backend:
    try:
        return BACKENDS[name]
    except (KeyError, TypeError):
        raise ValueError(f"unknown key backend; expected one of {', '.join(BACKENDS)}") from None


def source(backend: str, *, registry: Registry | None = None) -> Source | None:
    """The source a key for the backend would come from, or None when none is recorded or set."""
    found = next(_candidates(_backend(backend), registry or read_registry()), None)
    return found[0] if found else None


def _absent(backend: Backend) -> KeyUnavailable:
    return KeyUnavailable(backend.name, "absent",
        f"No key is configured for {backend.name}; run `depose key set {backend.name}`, or "
        f"`depose key use {backend.name} STORE` for a key a store already holds")


def _missing(backend: Backend, where: Source) -> KeyUnavailable:
    return KeyUnavailable(backend.name, "store-missing",
        f"The key store for {backend.name} could not be started ({where})", where)


def _askable(backend: Backend, where: Source, kept: Store | None) -> None:
    """Raise what a lookup would raise when the store cannot even be asked; read no key and start no process."""
    if kept is None:
        return
    if kept.kind == "file":
        _file_key(backend, where, content=False)
    elif kept.kind == "command":
        if shutil.which(kept.command[0]) is None:
            raise _missing(backend, where)
    elif _tool({"pass": "pass", "secret-service": "secret-tool"}[kept.kind]) is None:
        raise _missing(backend, where)


def check(backend: str, *, registry: Registry | None = None) -> Source:
    """The source a key would come from, when its store can be asked; else the problem dispatch would raise.

    Planning asks this. It reads no key and starts no process that could prompt.
    """
    spec = _backend(backend)
    for where, kept in _candidates(spec, registry or read_registry()):
        _askable(spec, where, kept)
        return where
    raise _absent(spec)


def configured(backend: str, *, registry: Registry | None = None) -> bool:
    try:
        check(backend, registry=registry)
    except KeyUnavailable:
        return False
    return True


def _locked(backend: Backend, where: Source) -> KeyUnavailable:
    if where.kind == "pass":
        message = (f"pass uses GPG to decrypt your saved {backend.name} key. "
                   f"Run `depose key unlock {backend.name}` and enter your GPG passphrase when prompted.")
    else:
        message = f"The key store for {backend.name} is locked ({where}). Run `depose key unlock {backend.name}`."
    return KeyUnavailable(backend.name, "store-locked", message, where)


def _classify_refusal(backend: Backend, where: Source, store_kind: str | None, status: int, stderr: str,
                      timeout: float, *, verb: str) -> KeyUnavailable:
    # Diagnostic stderr is matched in memory only and never copied into errors or logs.
    if verb == "lookup":
        lower = stderr.lower()
        if store_kind == "pass":
            if _PASS_NO_KEY_MARKER not in lower and any(marker in lower for marker in _PASS_LOCKED_MARKERS):
                return _locked(backend, where)
            if _PASS_MISSING_MARKER in lower:
                return KeyUnavailable(backend.name, "store-empty",
                    f"No entry exists in pass for {backend.name} ({where}); "
                    f"run `depose key set {backend.name} --store {where}`", where)
        elif store_kind == "secret-service" and _secret_service_locked(backend, min(timeout, TIMEOUT_SECONDS)):
            return _locked(backend, where)
    return KeyUnavailable(backend.name, "store-refused",
        f"The key store for {backend.name} refused the {verb} with status {status} and may be locked"
        f"{' or hold no such entry' if verb == 'lookup' else ''} ({where})", where)


def _run(backend: Backend, where: Source, argv, timeout: float, *, send: str | None = None,
         store_kind: str | None = None, allow_prompt: bool = False) -> str:
    verb = "lookup" if send is None else "key"
    extra_env = _pass_noninteractive_env() if (store_kind == "pass" and send is None and not allow_prompt) else None
    try:
        status, output, stderr = _ask(argv, timeout, send=send, capture_stderr=True,
                                      extra_env=extra_env, allow_prompt=allow_prompt)
    except _Timeout:
        if verb == "lookup" and store_kind == "secret-service" and _secret_service_locked(backend, min(timeout, TIMEOUT_SECONDS)):
            raise _locked(backend, where) from None
        raise KeyUnavailable(backend.name, "store-timeout",
            f"The key store for {backend.name} did not answer within {timeout:g} seconds and may be locked "
            f"({where}); run `depose key unlock {backend.name}` and retry", where) from None
    except OSError:
        raise _missing(backend, where) from None
    if status != 0:
        raise _classify_refusal(backend, where, store_kind, status, stderr, timeout, verb=verb)
    return output


def _read(backend: Backend, where: Source, kept: Store | None, timeout: float, *, allow_prompt: bool = False) -> str:
    if kept is None:
        return _ONE_OFF[backend.name]
    if kept.kind == "file":
        output = _file_key(backend, where)
    else:
        argv = {"pass": ("pass", "show", kept.entry), "command": kept.command,
                "secret-service": ("secret-tool", "lookup", *backend.attributes)}[kept.kind]
        output = _run(backend, where, argv, timeout, store_kind=kept.kind, allow_prompt=allow_prompt)
    value = _first_line(output)
    if not value:
        raise KeyUnavailable(backend.name, "store-empty",
            f"The key store for {backend.name} answered with no key ({where})", where)
    return value


def resolve(backend: str, *, registry: Registry | None = None) -> Key:
    """The backend's key from its first configured source, or KeyUnavailable."""
    spec, registry = _backend(backend), registry or read_registry()
    for where, kept in _candidates(spec, registry):
        try:
            return Key(_read(spec, where, kept, registry.timeout_seconds), where)
        except KeyUnavailable as exc:
            if where.certain or exc.reason in ("store-timeout", "store-locked"):
                raise
    raise _absent(spec)


def unlock(backend: str, *, registry: Registry | None = None, timeout: float = UNLOCK_TIMEOUT_SECONDS) -> Source:
    """Interactively unlock a backend's key store, verify a key resolves, and discard the secret."""
    spec, registry = _backend(backend), registry or read_registry()
    deadline = max(timeout, registry.timeout_seconds)
    for where, kept in _candidates(spec, registry):
        try:
            _read(spec, where, kept, deadline if kept is not None else registry.timeout_seconds, allow_prompt=True)
            return where
        except KeyUnavailable as exc:
            if where.certain or exc.reason in ("store-timeout", "store-locked"):
                raise
    raise _absent(spec)


# --- writing a key ---------------------------------------------------------------------------

def _write(backend: Backend, kept: Store, value: str, timeout: float) -> None:
    where = _recorded(kept)
    if kept.kind == "file":
        path = key_file(backend.name)
        with _private_directory(key_files=True, create=True) as directory:
            _write_private(directory, path.name, path, (value + "\n").encode())
    elif kept.kind == "pass":
        _run(backend, where, ("pass", "insert", "--echo", "--force", kept.entry), timeout, send=value + "\n")
    else:
        # secret-tool keeps every byte it is sent, a newline included.
        _run(backend, where, ("secret-tool", "store", "--label", f"ai-transcribe {backend.name} key",
                              *backend.attributes), timeout, send=value)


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


BACKENDS: dict[str, Backend] = {name: Backend(name, check) for name, check in zip(
    key_variables.BACKENDS, (_check_openai, _check_openrouter, _check_elevenlabs), strict=True)}


def live(backend: str, key: Key, *, transport=None) -> dict:
    """Ask the provider whether it accepts the key, and for the remaining credit where it reports one."""
    import httpx
    try:
        with httpx.Client(timeout=httpx.Timeout(10), follow_redirects=False, transport=transport) as client:
            return _backend(backend).check(client, key.value)
    except httpx.HTTPError as exc:
        return {"accepted": None, "status": None, "credit": None, "error": type(exc).__name__}


# --- the `key` command group ----------------------------------------------------------------------

def report(*, check: bool = False, transport=None) -> dict:
    registry = read_registry()
    rows = []
    for name in BACKENDS:
        kept = registry.stores.get(name)
        row = {"backend": name, "store": kept.spec if kept else None, "source": None, "resolves": False,
               "reason": None, "problem": None, "live": None}
        try:
            key = resolve(name, registry=registry)
        except KeyUnavailable as exc:
            where = exc.source or source(name, registry=registry)
            row.update(source=where.to_dict() if where else None, shown=str(where) if where else "none",
                       reason=exc.reason, problem=exc.problem.to_dict())
        else:
            row.update(source=key.source.to_dict(), shown=str(key.source), resolves=True)
            if check:
                row["live"] = live(name, key, transport=transport)
        rows.append(row)
    return {"schema": SCHEMA, "registry": str(registry_path()), "timeout_seconds": registry.timeout_seconds,
            "checked": check, "backends": rows}


def _credit(live_result) -> str:
    credit = (live_result or {}).get("credit")
    if not credit:
        return "-"
    if credit["remaining"] is None:
        return "no limit" if credit["limit"] is None else "-"
    return f"${credit['remaining']:.2f}" if credit["unit"] == "usd" else f"{credit['remaining']:g} {credit['unit']}"


def _table_text(document: dict) -> str:
    header = ["BACKEND", "STORE", "RESOLVES"] + (["ACCEPTED", "CREDIT"] if document["checked"] else [])
    lines = [header]
    for row in document["backends"]:
        status = "yes" if row["resolves"] else "no"
        if row["reason"] == "store-locked":
            status = "GPG locked" if row["source"]["kind"] == "pass" else "locked"
        elif row["reason"] == "store-timeout":
            status = "timed out"
        cells = [row["backend"], row["shown"], status]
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
        raise ValueError("key set reads one key on one line")
    return lines[0].strip() if lines else ""


# Arguments are parsed by hand and never repeated: a parser's own error would echo a key passed as one.

def _one_backend(arguments, usage: str) -> str:
    if not arguments or arguments[0] not in BACKENDS:
        raise ValueError(f"{usage}; BACKEND is one of {', '.join(BACKENDS)}")
    return arguments[0]


def _record(registry: Registry, backend: str, kept: Store | None) -> None:
    stores = {name: value for name, value in registry.stores.items() if name != backend}
    if kept is not None:
        stores[backend] = kept
    write_registry(Registry(registry.timeout_seconds, stores))


def _set(arguments, stdin) -> int:
    usage = ("usage: depose key set BACKEND [--store STORE]; the key is read from a hidden prompt or "
             "standard input, never from an argument")
    backend = _one_backend(arguments, usage)
    if len(arguments) not in (1, 3) or len(arguments) == 3 and arguments[1] != "--store":
        raise ValueError(usage)
    spec, registry = BACKENDS[backend], read_registry(verify=False)
    kept = registry.stores.get(backend)
    if len(arguments) == 3:
        kept = Store("command") if arguments[2] == "command" else parse_store(arguments[2])
    if kept is not None and kept.kind == "command":
        raise ValueError("key set cannot write to a command store: a command only prints a key, and nothing says "
                         "how to give it one. Put the key in its store yourself, or choose pass:ENTRY, "
                         "secret-service or file")
    if kept is None:
        if _search(spec, registry.timeout_seconds) not in ("present", "absent"):
            raise ValueError(f"no store is recorded for {backend} and no Secret Service answers; choose one with "
                             f"--store: pass:ENTRY, secret-service, or file (which keeps the key {UNENCRYPTED})")
        kept = Store("secret-service")
    value = _read_key(backend, stdin)
    if not value or any(character.isspace() for character in value):
        raise ValueError("key set read no key, or one containing whitespace")
    where = _recorded(kept)
    _write(spec, kept, value, registry.timeout_seconds)
    if _read(spec, where, kept, registry.timeout_seconds) != value:
        raise KeyUnavailable(backend, "store-mismatch",
            f"The store took the key for {backend} but gives back a different one ({where})", where)
    _record(registry, backend, kept)
    print(f"{backend}: stored in {where}")
    if kept.kind == "file":
        print(f"{backend}: the key is {UNENCRYPTED}, in {key_file(backend)}")
    return 0


def _use(arguments) -> int:
    usage = f"usage: depose key use BACKEND STORE; STORE is one of {STORES}"
    backend = _one_backend(arguments, usage)
    if len(arguments) < 2:
        raise ValueError(usage)
    command = arguments[2:]
    kept = parse_store(arguments[1], command[1:] if command[:1] == ["--"] else command)
    if kept.kind == "file":
        raise ValueError("key use cannot record the file store: it holds only a key that `key set` wrote. Pipe an "
                         f"existing key file into `depose key set {backend} --store file`")
    _record(read_registry(verify=False), backend, kept)
    print(f"{backend}: recorded {_recorded(kept)}; no key was read")
    return 0


def _forget(arguments) -> int:
    backend = _one_backend(arguments, "usage: depose key forget BACKEND")
    if len(arguments) != 1:
        raise ValueError("usage: depose key forget BACKEND")
    registry = read_registry(verify=False)
    kept = registry.stores.get(backend)
    if kept is None:
        print(f"{backend}: no store is recorded")
        return 0
    outcome = "the key itself is untouched: nothing is deleted from pass, the Secret Service or a command's store"
    if kept.kind == "file":
        # Only a private regular file in the verified directory is the tool's to delete.
        path = key_file(backend)
        try:
            with _private_directory(key_files=True, create=False) as directory:
                found = directory is not None and _read_private(directory, path.name, path, private=True,
                                                                content=False) is not None
                if found:
                    os.unlink(path.name, dir_fd=directory)
            outcome = "its key file is deleted" if found else "it had no key file"
        except ValueError as exc:
            outcome = f"its key file fails the checks and is left in place ({exc})"
    _record(registry, backend, None)
    print(f"{backend}: forgot {_recorded(kept)}; {outcome}")
    return 0


def _set_timeout(arguments) -> int:
    try:
        seconds = _timeout(float(arguments[0])) if len(arguments) == 1 else None
    except ValueError:
        seconds = None
    if seconds is None:
        raise ValueError(f"usage: depose key timeout SECONDS; above 0 and at most {TIMEOUT_MAX_SECONDS:g}")
    write_registry(Registry(seconds, read_registry(verify=False).stores))
    print(f"a key store is given {seconds:g} seconds to answer")
    return 0


def _unlock_one(backend: str, registry: Registry) -> str:
    try:
        found = resolve(backend, registry=registry)
        return f"{backend}: already unlocked ({found.source})"
    except KeyUnavailable as exc:
        if exc.reason not in ("store-locked", "store-timeout", "store-refused") or exc.source is None:
            raise
        if exc.source.kind not in ("pass", "secret-service", "command"):
            raise
    where = unlock(backend, registry=registry)
    return f"{backend}: unlocked ({where})"


def _unlock(arguments) -> int:
    usage = "usage: depose key unlock [BACKEND]"
    if len(arguments) > 1:
        raise ValueError(usage)
    registry = read_registry()
    if len(arguments) == 1:
        backend = _one_backend(arguments, usage)
        print(_unlock_one(backend, registry))
        return 0
    targets = [name for name in BACKENDS if source(name, registry=registry) is not None]
    if not targets:
        print("no key stores are configured")
        return 0
    failed = False
    for name in targets:
        try:
            print(_unlock_one(name, registry))
        except KeyUnavailable as exc:
            print(f"depose: {exc.problem.code.value}: {exc.problem.message}", file=sys.stderr)
            failed = True
    return 1 if failed else 0


VERBS = (
    ("list [--check] [--json]", "List each backend's store and whether its key resolves; --check also asks each provider."),
    ("unlock [BACKEND]", "Interactively unlock a locked key store without printing any key."),
    ("set BACKEND [--store STORE]", "Take a key from a hidden prompt or standard input and put it in a store."),
    ("use BACKEND STORE", "Point at a key a store already holds; nothing is read or asked for."),
    ("forget BACKEND", "Remove the record, and the key itself only when the store is file."),
    ("timeout SECONDS", "Set how long a store may take to answer."),
)


def help_text() -> str:
    from .cli import CONFIG_HELP

    width = max(len(verb) for verb, _ in VERBS)
    return "\n".join([
        "usage: depose key VERB ...", "",
        *(f"  {verb.ljust(width)}  {line}" for verb, line in VERBS), "",
        f"BACKEND  {', '.join(BACKENDS)}",
        f"STORE    {STORES}", "",
        f"The file store keeps the key {UNENCRYPTED} and is written only by set.",
        "A command store is read-only; its arguments are recorded in the registry and must not carry a secret.",
        "A key is never an argument, and no verb prints one.",
        f"Stores are recorded in {registry_path()}, which never holds a key.", CONFIG_HELP])


def _list(arguments, transport) -> int:
    options = set(arguments)
    if options - {"--json", "--check"} or len(options) != len(arguments):
        raise ValueError("usage: depose key list [--check] [--json]")
    document = report(check="--check" in options, transport=transport)
    if "--json" in options:
        for row in document["backends"]:
            del row["shown"]
        print(json.dumps(document, ensure_ascii=False, sort_keys=True))
    else:
        print(_table_text(document))
    return 0


def main(argv, *, transport=None, stdin=None) -> int:
    """`depose key`: the group's help when bare, else list, unlock, set, use, forget or timeout."""
    adopt_environment()
    try:
        if not argv or argv[0] in ("-h", "--help"):
            print(help_text())
            return 0
        verb, arguments = argv[0], list(argv[1:])
        if verb == "list":
            return _list(arguments, transport)
        if verb == "unlock":
            return _unlock(arguments)
        if verb == "set":
            return _set(arguments, stdin if stdin is not None else sys.stdin)
        if verb in ("use", "forget", "timeout"):
            return {"use": _use, "forget": _forget, "timeout": _set_timeout}[verb](arguments)
        # The word is not repeated: it may be a key typed in a verb's place.
        raise ValueError("unknown key verb; `depose key` lists the verbs")
    except KeyUnavailable as exc:
        print(f"depose: {exc.problem.code.value}: {exc.problem.message}", file=sys.stderr)
        return 1
    except ValueError as exc:
        print(f"depose: invalid-request: {exc}", file=sys.stderr)
        return 2
    except OSError as exc:
        print(f"depose: storage-failure: {exc.strerror or type(exc).__name__}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
