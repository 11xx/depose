"""Named setups: request fields under a name, built in or written in the settings file."""
from __future__ import annotations

from collections.abc import Mapping

from . import settings as settings_file
from .request import DICTIONARY_TERMS, EVIDENCE_OPTIONS, RETENTION, Request, TABLE, refusal

# A setup is request fields and nothing else. The settings file's `[setups.NAME]` is laid over
# the built-in setup of the same name, and may define a setup of its own.
BUILT_IN: dict[str, dict] = {
    "cli": {"routing.setup_order": "evidence"},
    "evidence": {"routing.setup_order": "evidence"},
    "notes": {"routing.setup_order": "protected", RETENTION: "receipt", "routing.zdr": True, "regions.mode": "observe"},
    "dictation": {"routing.setup_order": "protected", RETENTION: "receipt", "routing.prefer": "cloud", "routing.zdr": True, "routing.fallback": False,
                  "regions.mode": "off", "regions.requires_regions": False},
}
SUMMARIES = {
    "cli": "What the bare command uses.",
    "evidence": "A bundle for a program that reads evidence.",
    "notes": "The user's own speech, kept as notes.",
    "dictation": "The user's own speech, typed where the cursor is.",
}
DEFAULT = "cli"


def resolve(*, setup: str | None = None, call: Mapping | None = None, settings=None) -> Request:
    """The whole request: each layer of fields laid over the one before.

    The table's defaults, the settings file's top level, the built-in setup named, the settings
    file's `[setups.NAME]`, then the call.
    """
    settings = settings_file.read() if settings is None else settings
    layers = [settings.values]
    if setup is not None:
        if setup not in BUILT_IN and setup not in settings.setups:
            raise refusal("setup", f"setup: unknown setup {settings_file.shown_name(setup)}; "
                                   "`ai-transcribe setup list` names them")
        layers += [BUILT_IN.get(setup, {}), settings.setups.get(setup, {})]
    layers.append(call or {})
    if any("routing.preset" in layer for layer in layers) or next(
            (layer["routing.sort"] for layer in reversed(layers) if "routing.sort" in layer), None) == "speed":
        layers.append({"routing.setup_order": None})
    retention = next((layer[RETENTION] for layer in reversed(layers) if RETENTION in layer), "evidence")
    if retention in ("none", "receipt"):
        layers[0] = {key: value for key, value in settings.values.items() if key not in EVIDENCE_OPTIONS}
    if any(layer.get(DICTIONARY_TERMS) for layer in layers):
        raise refusal(DICTIONARY_TERMS, "Personal terms are resolved from the dictionary and the named setup")
    request = Request.over(*layers, setup=setup)
    if request["source.location"] is not None:
        from .dictionary import resolve as personal_dictionary
        return personal_dictionary(request, settings.dictionary_recipients.get(setup, ()))
    return request


def names(settings=None) -> tuple[str, ...]:
    """Every setup a call can name: the built-in ones, then the settings file's own."""
    settings = settings_file.read() if settings is None else settings
    return (*BUILT_IN, *(name for name in settings.setups if name not in BUILT_IN))


def reference() -> str:
    """The built-in setups as the reference documentation prints them."""
    lines = ["| Setup | For | Sets |", "|---|---|---|"]
    for name, fields in BUILT_IN.items():
        sets = ", ".join(f"`{key} = {str(value).lower() if TABLE[key].kind == 'boolean' else value}`"
                         for key, value in fields.items()) or "nothing"
        lines.append(f"| `{name}` | {SUMMARIES[name]} | {sets} |")
    return "\n".join(lines) + "\n"
