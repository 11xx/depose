"""The settings file: request fields the user sets for every call, and named setups."""
from __future__ import annotations

import math
import re
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

_PLAIN_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_-]{0,31}")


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


def settings_path() -> Path:
    from .xdg import root

    return root("CONFIG") / "settings.toml"


@dataclass(frozen=True)
class Settings:
    """What the settings file holds: request fields at its top level, and named setups of request fields."""
    values: dict
    setups: dict
    dictionary_recipients: dict = field(default_factory=dict)
    warm_seconds: dict = field(default_factory=dict)
    service_limits: dict = field(default_factory=dict)
    keep_dictation_history: bool = False
    dictation_paste: dict = field(default_factory=dict)


def read(path: Path | None = None) -> Settings:
    """The settings file, every key of it accepted by the request's field table; a missing file holds nothing.

    The top level holds the tables of request keys. `[setups.NAME]` holds the same tables for one
    named setup. A key the table lacks is refused by name, and so is any `keys` table.
    """
    from .request import flatten, refusal, unknown_key
    path = path or settings_path()
    try:
        with path.open("rb") as stream:
            document = tomllib.load(stream)
    except FileNotFoundError:
        return Settings({}, {})
    except tomllib.TOMLDecodeError as exc:
        raise refusal("settings", f"{path}: settings: the file does not parse as TOML{parse_position(exc)}") from None
    except OSError as exc:
        raise refusal("settings", f"{path}: settings: {exc.strerror or type(exc).__name__}") from None
    if "keys" in document:
        # Refused before any other entry is read, and stated without the table's contents, which may be a key.
        raise refusal("keys", f"{path}: keys: settings hold nothing about keys; remove the table and run "
                              "`depose key set BACKEND`, or `depose key use BACKEND STORE` "
                              "for a key a store already holds")
    intake = document.pop("dictation", {})
    if (not isinstance(intake, dict) or intake.keys() - {"keep_history", "paste"}
            or type(intake.get("keep_history", False)) is not bool):
        raise refusal("dictation", "Native dictation accepts boolean keep_history and an application paste table")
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
    named = document.pop("setups", {})
    if not isinstance(named, dict):
        raise refusal("setups", f"{path}: setups: expected a table of named setups")
    setups, allowed, warm_seconds = {}, {}, {}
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
            seconds = service.get("warm_seconds") if isinstance(service, dict) and set(service) == {"warm_seconds"} else None
            if type(seconds) is not int or not 0 <= seconds <= 3600:
                raise refusal("service.warm_seconds", "Setup service.warm_seconds must be an integer from 0 to 3600")
            warm_seconds[name] = seconds
        setups[name] = flatten(fields, f"{path}: [setups.{name}]")
    return Settings(flatten(document, str(path)), setups, dictionary_recipients=allowed,
                    warm_seconds=warm_seconds, service_limits=limits,
                    keep_dictation_history=intake.get("keep_history", False), dictation_paste=paste)
