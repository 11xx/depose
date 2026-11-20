"""Exact application-class rules for native desktop dictation delivery."""
from dataclasses import dataclass
from pathlib import Path
import re


@dataclass(frozen=True)
class Shortcut:
    mods: str
    key: str


@dataclass(frozen=True)
class Emacs:
    server: str | None = None


@dataclass(frozen=True)
class Command:
    argv: tuple[str, ...]


_TERMINALS = {"kitty", "alacritty", "ghostty", "wezterm", "konsole", "foot", "footclient",
              "terminal", "xterm", "tilix", "terminator"}


def _shortcut(chord):
    if not isinstance(chord, str):
        raise ValueError("A dictation shortcut must be a key chord")
    *modifiers, key = (part.strip() for part in chord.split("+"))
    mods = [mod.upper() for mod in modifiers]
    if (not re.fullmatch(r"[a-zA-Z0-9_]{1,64}", key) or len(mods) != len(set(mods))
            or any(mod not in {"CTRL", "SHIFT", "ALT", "SUPER"} for mod in mods)):
        raise ValueError("Use a keysym with optional CTRL, SHIFT, ALT or SUPER modifiers")
    return Shortcut(" + ".join(mods), key.lower() if len(key) == 1 else key)


def parse_rules(table):
    if not isinstance(table, dict):
        raise ValueError("dictation.paste must be a table keyed by application class")
    rules = {}
    for app, rule in table.items():
        if (not app or app != app.strip() or not app.isprintable() or len(app) > 256
                or app.casefold() in rules or not isinstance(rule, dict)):
            raise ValueError("Use a unique application class for each dictation paste rule")
        if set(rule) == {"shortcut"}:
            action = _shortcut(rule["shortcut"])
        elif set(rule) == {"command"}:
            argv = rule["command"]
            if (not isinstance(argv, list) or not argv or not isinstance(argv[0], str)
                    or not argv[0].strip() or any(not isinstance(arg, str) or "\x00" in arg for arg in argv)):
                raise ValueError("A dictation command must be an argument array with an executable")
            action = Command(tuple(argv))
        elif rule.get("method") == "emacs" and set(rule) <= {"method", "server"}:
            server = rule.get("server")
            if server is not None:
                if not isinstance(server, str) or not server or not server.isprintable():
                    raise ValueError("Choose a local Emacs socket name or absolute path")
                path = Path(server)
                if (not path.is_absolute() and (path.name != server or server == "..")
                        or not path.name or ".." in path.parts):
                    raise ValueError("Choose a local Emacs socket name or absolute path")
            action = Emacs(server)
        else:
            raise ValueError("Choose a shortcut, a command argument array, or the emacs method")
        rules[app.casefold()] = action
    return rules


def for_target(rules, target):
    for app in (target.current_app, target.app):
        if app.casefold() in rules:
            return rules[app.casefold()]
    names = {app.rsplit(".", 1)[-1].casefold() for app in (target.current_app, target.app)}
    if "emacs" in names:
        return Emacs()
    return Shortcut("CTRL + SHIFT" if names & _TERMINALS else "CTRL", "v")
