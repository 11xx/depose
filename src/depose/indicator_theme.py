"""Preferences and resolved palettes for the dictation indicator."""

import json
import os
import re
import tempfile
import tomllib
from pathlib import Path

from . import settings


DEFAULTS = dict(appearance="system", preset="default", bottom_margin=104,
                shadow_blur=14.0, shadow_opacity=0.40, reduced_motion=False,
                live_transcript=False, live_transcript_lines=2)
SCHEMES = ("dark", "light")
PHASES = ("starting", "recording", "processing", "delivered", "failed")
COLORS = ("surface", "caption_surface", "text", "glyph", "rim_idle", "rim_processing",
          "rim_delivered", "rim_failed", "delivered_glyph", "failed_glyph")
ALPHAS = dict(surface_alpha=(0.2, 1.0), caption_alpha=(0.2, 1.0), sheen_alpha=(0.0, 0.5))


def _palette(surface, caption_surface, text, glyph, idle, processing, delivered, failed,
             delivered_glyph, failed_glyph, opacity=(.94, .92, .07)):
    colors = (surface, caption_surface, text, glyph, idle, processing, delivered, failed,
              delivered_glyph, failed_glyph)
    return dict(zip(COLORS, ("#" + color for color in colors), strict=True),
                **dict(zip(ALPHAS, opacity, strict=True)))


PRESETS = {
    "default": (
        _palette("111216", "111216", "ffffff", "f5f7fa", "ffffff", "cae1ff",
                 "5ce0a0", "ff6b6b", "6ce8ac", "ff7a7a"),
        _palette("f6f7f9", "ffffff", "16181d", "1c1f26", "3c485e", "205b9c",
                 "18724a", "aa2942", "14643d", "a52438", (.94, .94, .16)),
    ),
    "frost": (
        _palette("152235", "1c2e45", "e8f3ff", "cce6ff", "88b8e8", "72c9ff",
                 "63e7d3", "ffa0a5", "91f5df", "ffb0b1", (.88, .93, .13)),
        _palette("edf7ff", "f3faff", "18344b", "214c69", "587fa6", "136f9f",
                 "127676", "a93857", "0c6464", "a22549", (.9, .93, .2)),
    ),
    "amber": (
        _palette("2a1e14", "352419", "fff0d1", "ffe1a1", "d2a568", "ffd189",
                 "abdc8c", "f28870", "c2f09a", "ff9e87", (.95, .95, .1)),
        _palette("fff1d6", "fff8e9", "382609", "564016", "96733a", "9a5c0d",
                 "4d732c", "a94729", "426320", "a53a21", (.96, .96, .18)),
    ),
    "emerald": (
        _palette("122820", "183329", "e3f6eb", "b7efd3", "6fb998", "8edcce",
                 "66e9a5", "fa908c", "8cf2b2", "fda5a0", (.93, .94, .1)),
        _palette("e4f5eb", "f1fbf5", "172f25", "24513d", "567f6b", "187568",
                 "207b45", "a7353f", "1f653c", "9e2a36", (.94, .95, .17)),
    ),
    "rose": (
        _palette("2e1b28", "392132", "ffedf7", "ffd3ec", "c28aac", "d8afff",
                 "9cdeba", "ff898f", "bcf3d0", "ffa4a8", (.94, .95, .1)),
        _palette("fbedf4", "fff5fa", "402334", "622c4d", "936785", "77429a",
                 "26755b", "b42c49", "24674f", "ab2442", (.94, .96, .15)),
    ),
    "high-contrast": (
        _palette("08090b", "08090b", "ffffff", "ffffff", "ffffff", "abdbff",
                 "8fffc1", "ff9797", "8fffc1", "ff9797", (1., 1., 0.)),
        _palette("ffffff", "ffffff", "000000", "000000", "000000", "003b79",
                 "00572b", "87001a", "00572b", "87001a", (1., 1., 0.)),
    ),
}


def config_path():
    return settings.config_path()[0].with_name("indicator.toml")


def _number(name, value, low, high, *, integer=False):
    types = (int,) if integer else (int, float)
    if type(value) not in types or not low <= value <= high:
        raise ValueError(f"{name} must be {'an integer' if integer else 'a number'} between {low} and {high}")
    return value if integer else float(value)


def _colors(values):
    if not isinstance(values, dict):
        raise ValueError("Palette overrides must be a table")
    if unknown := values.keys() - set(COLORS) - ALPHAS.keys():
        raise ValueError(f"Unknown palette setting: {min(unknown)}")
    palette = {}
    for name, value in values.items():
        if name in ALPHAS:
            palette[name] = _number(name, value, *ALPHAS[name])
        elif isinstance(value, str) and re.fullmatch(r"#[0-9a-fA-F]{6}", value):
            palette[name] = value.lower()
        else:
            raise ValueError(f"{name} must be a #RRGGBB color")
    return palette


def validate_config(values):
    if not isinstance(values, dict):
        raise ValueError("Indicator preferences must be a table")
    if unknown := values.keys() - DEFAULTS.keys() - set(SCHEMES):
        raise ValueError(f"Unknown indicator setting: {min(unknown)}")
    config = DEFAULTS | values
    if config["appearance"] not in ("system", *SCHEMES):
        raise ValueError("appearance must be system, dark, or light")
    preset = config["preset"]
    if not isinstance(preset, str) or preset not in PRESETS:
        raise ValueError("Unknown indicator preset")
    if type(config["live_transcript"]) is not bool:
        raise ValueError("live_transcript must be a boolean")
    if type(config["live_transcript_lines"]) is not int or config["live_transcript_lines"] not in (2, 3):
        raise ValueError("live_transcript_lines must be 2 or 3")
    if type(config["reduced_motion"]) is not bool:
        raise ValueError("reduced_motion must be a boolean")
    for name, low, high in (("bottom_margin", 0, 400), ("shadow_blur", 0, 18), ("shadow_opacity", 0, .85)):
        config[name] = _number(name, config[name], low, high, integer=name == "bottom_margin")
    for scheme in SCHEMES:
        if scheme in values:
            if palette := _colors(values[scheme]):
                config[scheme] = palette
            else:
                config.pop(scheme)
    return config


def load_config(path):
    try:
        with Path(path).open("rb") as source:
            return validate_config(tomllib.load(source))
    except FileNotFoundError:
        return DEFAULTS.copy()


def save_config(config, path):
    path = Path(path)
    config = validate_config(config)
    lines = [f"{key} = {json.dumps(config[key])}" for key, default in DEFAULTS.items()
             if config[key] != default]
    for scheme in SCHEMES:
        overrides = config.get(scheme, {})
        if overrides:
            if lines:
                lines.append("")
            lines.append(f"[{scheme}]")
            lines.extend(f"{key} = {json.dumps(overrides[key])}" for key in (*COLORS, *ALPHAS)
                         if key in overrides)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         prefix=".indicator-", delete=False) as target:
            temporary = target.name
            target.write("\n".join(lines) + ("\n" if lines else ""))
            target.flush()
            os.fsync(target.fileno())
        os.replace(temporary, path)
        temporary = None
    finally:
        if temporary is not None:
            Path(temporary).unlink(missing_ok=True)


def resolve_theme(config, portal_scheme):
    config = validate_config(config)
    scheme = config["appearance"]
    if scheme == "system":
        scheme = portal_scheme if portal_scheme in SCHEMES else "dark"
    palette = PRESETS[config["preset"]][SCHEMES.index(scheme)] | config.get(scheme, {})
    return dict(scheme=scheme, **palette, **{name: config[name] for name in tuple(DEFAULTS)[2:]})


def theme_packet(resolved):
    return {"type": "theme", **resolved}


def validate_packet(packet):
    if not isinstance(packet, dict) or packet.get("type") != "theme":
        raise ValueError("Expected an indicator theme packet")
    scheme = packet.get("scheme")
    if scheme not in SCHEMES:
        raise ValueError("Expected a dark or light indicator scheme")
    fields = {key: value for key, value in packet.items() if key not in ("type", "scheme")}
    appearance_fields = {key: fields.pop(key) for key in tuple(DEFAULTS)[2:] if key in fields}
    return theme_packet(resolve_theme({"appearance": scheme, scheme: fields, **appearance_fields}, None))
