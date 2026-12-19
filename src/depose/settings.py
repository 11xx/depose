"""The settings file: request fields the user sets for every call, and named setups."""
from __future__ import annotations

import errno
import math
import os
import re
import stat
import tomllib
from collections.abc import Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path

_CONFIG_OVERRIDE: ContextVar[Path | None] = ContextVar("depose_config", default=None)
_PLAIN_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_-]{0,31}")
CONFIG_RELATIVE_PATHS = ("output.dir", "state.jobs_dir")


def resolve_strict(path: Path) -> Path:
    """Resolve an existing path using kernel lookup semantics."""
    absolute = path.absolute()
    os.stat(absolute)
    return absolute.resolve(strict=True)


def normalize_path(path: Path) -> Path:
    """Make a path absolute while preserving kernel symlink traversal across `..`."""
    absolute = path.absolute()
    parts = absolute.parts
    if ".." not in parts:
        return absolute
    current = Path(parts[0])
    for part in parts[1:]:
        if part == "..":
            st = os.stat(current)
            if not stat.S_ISDIR(st.st_mode):
                raise NotADirectoryError(errno.ENOTDIR, os.strerror(errno.ENOTDIR), str(current))
            os.stat(os.path.join(os.fspath(current), ".."))
            current = current.resolve(strict=True).parent
        else:
            current = current / part
    return current


def resolve_existing_prefix(path: Path) -> Path:
    """Resolve the existing traversable prefix strictly while keeping a nonexistent tail."""
    normalized = normalize_path(path)
    parts = normalized.parts
    current = Path(parts[0])
    for index, part in enumerate(parts[1:], 1):
        candidate = current / part
        try:
            st = os.lstat(candidate)
        except FileNotFoundError:
            return current.joinpath(*parts[index:])
        if stat.S_ISLNK(st.st_mode):
            current = resolve_strict(candidate)
        else:
            current = candidate
    return current


def normalize_user_path(raw: Path | str, *, field: str) -> Path:
    """Expand `~` and absolutize a path while preserving symlink semantics."""
    from .request import refusal

    try:
        return normalize_path(Path(raw).expanduser())
    except RuntimeError:
        raise refusal(field, f"{field}: could not resolve path") from None
    except OSError as exc:
        raise refusal(field, f"{field}: {exc.strerror or type(exc).__name__}") from None


def _resolve_config_paths(values: dict, config_dir: Path) -> dict:
    """Resolve relative config-file paths against the config file's parent directory."""
    from .request import refusal

    resolved = dict(values)
    for key in CONFIG_RELATIVE_PATHS:
        raw = resolved.get(key)
        if raw is None:
            continue
        try:
            expanded = Path(raw).expanduser()
        except RuntimeError:
            raise refusal(key, f"{key}: could not expand the home directory") from None
        target = expanded if expanded.is_absolute() else config_dir / expanded
        try:
            resolved[key] = str(normalize_path(target))
        except RuntimeError:
            raise refusal(key, f"{key}: could not resolve path") from None
        except OSError as exc:
            raise refusal(key, f"{key}: {exc.strerror or type(exc).__name__}") from None
    return resolved


def shown_name(name) -> str:
    """A table or field name as a diagnostic may repeat it.

    A name in a settings file is untrusted text and may be a pasted key: only a short plain
    identifier with nothing key-shaped in it is repeated.
    """
    from .keys import looks_like_key
    plain = isinstance(name, str) and _PLAIN_NAME.fullmatch(name) and not looks_like_key(name)
    return name if plain else "(name withheld)"


def parse_position(error: Exception) -> str:
    """Where a parser stopped, as ` (line L, column C)`, or nothing.

    A parser's own message quotes the text it tripped on, which in a file a person wrote may be a key;
    only the numbers are taken from it.
    """
    line, column = getattr(error, "lineno", None), getattr(error, "colno", None)
    if type(line) is not int or type(column) is not int:
        found = re.search(r"\(at line (\d+), column (\d+)\)\Z", str(error))
        if not found:
            return ""
        line, column = found.groups()
    return f" (line {line}, column {column})"


def config_path(explicit: Path | str | None = None, *, environ: Mapping[str, str] | None = None) -> tuple[Path, bool]:
    """Return the selected config path and whether it was explicitly selected."""
    from .xdg import root

    if explicit is not None:
        return Path(explicit).expanduser(), True
    if (override := _CONFIG_OVERRIDE.get()) is not None:
        return override, True
    if value := (os.environ if environ is None else environ).get("DEPOSE_CONFIG"):
        return Path(value).expanduser(), True
    return root("CONFIG") / "config.toml", False


@contextmanager
def use_config(path: Path | None):
    """Scope a CLI config override to the current context."""
    token = _CONFIG_OVERRIDE.set(path.expanduser() if path is not None else None)
    try:
        yield
    finally:
        _CONFIG_OVERRIDE.reset(token)


def settings_path() -> Path:
    return config_path()[0]


def _refuse_stranded_config(path: Path) -> None:
    from .request import refusal

    stranded = path.with_name("settings.toml")
    try:
        stranded.lstat()
    except FileNotFoundError:
        return
    raise refusal("config", f"{stranded}: found legacy settings.toml; move it to {path} (depose now reads config.toml)")


_RETENTION_WINDOW = re.compile(r"([1-9][0-9]{0,3})d")
_RETENTION_KINDS = ("audio", "transcript", "voice_notes")


@dataclass(frozen=True)
class Retention:
    """How long native dictation keeps what it stores.

    `audio` and `transcript` cover a delivered take, `voice_notes` the exported voice notes. Each holds
    "forever", a window of whole days such as "30d" (1 to 3650 days, counted from delivery for a take
    and from the file's modification time for a voice note), or, for `audio` and `transcript` only,
    "after_paste", which removes that kind as soon as the take is delivered.
    """
    audio: str = "forever"
    transcript: str = "forever"
    voice_notes: str = "forever"

    @classmethod
    def of(cls, value):
        """A policy, or the legacy keep flag: true keeps forever, false removes both kinds after paste."""
        if isinstance(value, cls):
            return value
        if type(value) is bool:
            return cls() if value else cls("after_paste", "after_paste")
        raise TypeError("Dictation retention must be a policy or a boolean")

    @staticmethod
    def days(value):
        """The window of an "Nd" value in days, or None for any other value."""
        found = _RETENTION_WINDOW.fullmatch(value) if isinstance(value, str) else None
        return int(found.group(1)) if found and int(found.group(1)) <= 3650 else None

    @classmethod
    def valid(cls, kind, value):
        return value == "forever" or cls.days(value) is not None or (kind != "voice_notes" and value == "after_paste")

    def for_take(self):
        """The part of the policy a take carries: its audio and transcript values."""
        return Retention(self.audio, self.transcript)

    @property
    def keeps_transcript(self):
        return self.transcript != "after_paste"

    def show(self):
        return {kind: getattr(self, kind) for kind in _RETENTION_KINDS}


def _dictation_retention(intake: dict, table) -> Retention:
    """Resolve `[dictation.retention]` or the legacy `keep_history` flag; neither keeps everything."""
    from .request import refusal

    if table is None:
        return Retention.of(intake.get("keep_history", True))
    if "keep_history" in intake:
        raise refusal("dictation.retention",
                      "Choose either [dictation] keep_history or a [dictation.retention] table, not both")
    if not isinstance(table, dict) or table.keys() - set(_RETENTION_KINDS):
        raise refusal("dictation.retention", "Dictation retention accepts audio, transcript and voice_notes")
    for kind, value in table.items():
        if not Retention.valid(kind, value):
            choices = '"forever" or a number of days from "1d" to "3650d"'
            if kind != "voice_notes":
                choices = '"forever", a number of days from "1d" to "3650d", or "after_paste"'
            raise refusal(f"dictation.retention.{kind}", f"dictation.retention.{kind}: choose {choices}")
    return Retention(**table)


@dataclass(frozen=True)
class DictationTrigger:
    """How physical key edges map to recording: `hold`, `toggle`, or `auto` (a short tap latches)."""
    mode: str = "auto"
    tap_ms: int = 300
    latched_silence_stop_seconds: float = 90


TRIGGER_MODES = ("auto", "hold", "toggle")


@dataclass(frozen=True)
class Settings:
    """What the settings file holds: request fields at its top level, and named setups of request fields."""
    values: dict
    setups: dict
    dictionary_recipients: dict = field(default_factory=dict)
    warm_seconds: dict = field(default_factory=dict)
    preload_on_start: dict = field(default_factory=dict)
    service_limits: dict = field(default_factory=dict)
    dictation_retention: Retention = field(default_factory=Retention)
    dictation_paste: dict = field(default_factory=dict)
    dictation_source: str | None = None
    yt_dlp: object = None
    voice_setups: tuple[str, ...] = ()
    live_zdr_workspace: bool = False
    live_zdr_endpoint: str | None = None
    dictation_trigger: DictationTrigger = field(default_factory=DictationTrigger)
    dictation_audio_transcript: str = "local"


def read(path: Path | None = None) -> Settings:
    """Read the config file, with empty settings when the default file is absent.

    The top level holds the tables of request keys. `[setups.NAME]` holds the same tables for one
    named setup. A key the table lacks is refused by name, and so is any `keys` table.
    """
    from .request import flatten, refusal, unknown_key
    try:
        path, is_explicit = config_path(path)
    except RuntimeError:
        raise refusal("config", "Could not expand the config file home directory") from None
    except OSError as exc:
        raise refusal("config", exc.strerror or type(exc).__name__) from None
    try:
        if not is_explicit:
            _refuse_stranded_config(path)
        with path.open("rb") as stream:
            document = tomllib.load(stream)
    except FileNotFoundError:
        if is_explicit:
            raise refusal("config", f"{path}: config file not found") from None
        from . import yt_dlp
        return Settings({}, {}, yt_dlp=yt_dlp.Policy())
    except (tomllib.TOMLDecodeError, UnicodeDecodeError) as exc:
        raise refusal("settings", f"{path}: settings: the file does not parse as TOML{parse_position(exc)}") from None
    except (OSError, ValueError) as exc:
        raise refusal("config", f"{path}: config: {getattr(exc, 'strerror', None) or type(exc).__name__}") from None
    if "keys" in document:
        # Refused before any other entry is read, and stated without the table's contents, which may be a key.
        raise refusal("keys", f"{path}: keys: settings hold nothing about keys; remove the table and run "
                              "`depose key set BACKEND`, or `depose key use BACKEND STORE` "
                              "for a key a store already holds")
    intake = document.pop("dictation", {})
    retention = intake.pop("retention", None) if isinstance(intake, dict) else None
    fields = {"keep_history", "paste", "source", "voice_setups", "live_zdr_workspace", "live_zdr_endpoint",
              "trigger", "tap_ms", "latched_silence_stop_seconds", "audio_transcript"}
    if (not isinstance(intake, dict) or intake.keys() - fields
            or type(intake.get("live_zdr_workspace", False)) is not bool
            or type(intake.get("keep_history", False)) is not bool):
        raise refusal("dictation",
                      "Native dictation accepts keep_history, source, voice_setups, live_zdr_workspace, "
                      "live_zdr_endpoint, trigger, tap_ms, latched_silence_stop_seconds, audio_transcript "
                      "and an application paste table")
    trigger = _dictation_trigger(intake)
    if intake.get("audio_transcript", "local") not in ("local", "off"):
        raise refusal("dictation.audio_transcript", "Choose audio_transcript = \"local\" or \"off\"")
    if "live_zdr_endpoint" in intake:
        from .catalog.published import LIVE
        if intake["live_zdr_endpoint"] not in tuple(f"openrouter:{model}" for model in LIVE):
            raise refusal("dictation.live_zdr_endpoint", "Choose an exact live OpenRouter route ID")
    dictation_retention = _dictation_retention(intake, retention)
    dictation_source = None
    if "source" in intake:
        from .intake_source import validate_source
        try:
            dictation_source = validate_source(intake["source"])
        except ValueError as exc:
            raise refusal("dictation.source", str(exc)) from None
    paste = {}
    if "paste" in intake:
        from .intake_rules import parse_rules
        try:
            paste = parse_rules(intake["paste"])
        except ValueError as exc:
            raise refusal("dictation.paste", str(exc)) from None
    limits = document.pop("service", {})
    if not isinstance(limits, dict) or limits.keys() - {"request_usd", "daily_usd"} or any(
            type(value) not in (int, float) or not math.isfinite(value) or value < 0 for value in limits.values()):
        raise refusal("service", "Service limits accept nonnegative request_usd and daily_usd")
    from . import yt_dlp
    yt_dlp_policy = yt_dlp.parse_config(document.pop("yt_dlp", {}))
    named = document.pop("setups", {})
    if not isinstance(named, dict):
        raise refusal("setups", f"{path}: setups: expected a table of named setups")
    try:
        config_dir = resolve_strict(path).parent
    except (OSError, RuntimeError) as exc:
        raise refusal("config", f"{path}: config: {getattr(exc, 'strerror', None) or type(exc).__name__}") from None
    setups, allowed, warm_seconds, preload_on_start = {}, {}, {}, {}
    for name, fields in named.items():
        if shown_name(name) != name:
            raise unknown_key("setups.(name withheld)", str(path))
        if isinstance(fields, dict) and "dictionary" in fields:
            from .dictionary import recipients
            config = fields.pop("dictionary")
            if not isinstance(config, dict) or set(config) != {"recipients"}:
                raise refusal("dictionary", "A setup dictionary table takes only recipients")
            try:
                allowed[name] = recipients(config["recipients"])
            except ValueError as exc:
                raise refusal("dictionary.recipients", str(exc)) from None
        if isinstance(fields, dict) and "service" in fields:
            fields = dict(fields)
            service = fields.pop("service")
            if not isinstance(service, dict) or not service or set(service) - {"warm_seconds", "preload_on_start"}:
                raise refusal("service.warm_seconds", "Setup service accepts warm_seconds and preload_on_start")
            seconds = service.get("warm_seconds", 0)
            preload = service.get("preload_on_start", False)
            if type(seconds) is not int or not 0 <= seconds <= 3600:
                raise refusal("service.warm_seconds", "Setup service.warm_seconds must be an integer from 0 to 3600")
            if type(preload) is not bool:
                raise refusal("service.preload_on_start", "Setup service.preload_on_start must be boolean")
            if "warm_seconds" in service:
                warm_seconds[name] = seconds
            if "preload_on_start" in service:
                preload_on_start[name] = preload
        setups[name] = _resolve_config_paths(flatten(fields, f"{path}: [setups.{name}]"), config_dir)
    values = _resolve_config_paths(flatten(document, str(path)), config_dir)
    voice = intake.get("voice_setups", [])
    if voice != []:
        from .setups import BUILT_IN
        from .surface import route_selector
        from .adapters.local import LOCAL
        if (not isinstance(voice, list) or any(not isinstance(name, str) or name in BUILT_IN
                                               or name not in setups for name in voice)
                or len(set(voice)) != len(voice)):
            raise refusal("dictation.voice_setups", "Choose distinct named local setups outside the built-in setups")
        for name in voice:
            fields = values | setups[name]
            backend, model = fields.get("routing.backend", "auto"), fields.get("routing.model")
            try:
                local = backend in ("auto", "local") and (
                    route_selector(model)[0] in LOCAL if model else backend == "local")
            except (TypeError, AttributeError, ValueError):
                local = False
            if not local:
                raise refusal("dictation.voice_setups", "Voice setups must select a local model or backend")
    return Settings(values, setups,
                    dictionary_recipients=allowed, warm_seconds=warm_seconds, preload_on_start=preload_on_start,
                    service_limits=limits,
                    dictation_retention=dictation_retention, dictation_paste=paste,
                    dictation_source=dictation_source, yt_dlp=yt_dlp_policy, voice_setups=tuple(voice),
                    live_zdr_workspace=intake.get("live_zdr_workspace", False),
                    live_zdr_endpoint=intake.get("live_zdr_endpoint"), dictation_trigger=trigger,
                    dictation_audio_transcript=intake.get("audio_transcript", "local"))


def _dictation_trigger(intake):
    from .request import refusal

    mode = intake.get("trigger", "auto")
    if mode not in TRIGGER_MODES:
        raise refusal("dictation.trigger", "Choose trigger = \"auto\", \"hold\" or \"toggle\"")
    tap = intake.get("tap_ms", 300)
    if type(tap) is not int or not 100 <= tap <= 1000:
        raise refusal("dictation.tap_ms", "tap_ms must be an integer from 100 to 1000")
    silence = intake.get("latched_silence_stop_seconds", 90)
    if type(silence) is not int or not 0 <= silence <= 3600:
        raise refusal("dictation.latched_silence_stop_seconds",
                      "latched_silence_stop_seconds must be an integer from 0 to 3600 (0 disables)")
    return DictationTrigger(mode, tap, silence)
