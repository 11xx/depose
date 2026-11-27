"""Read-only diagnostics for unmigrated legacy directories and pre-transcripts exports."""
from __future__ import annotations

import json
import os
import stat
from pathlib import Path

from . import xdg

SCHEMA = "depose-doctor/1"
_KNOWN_DATA_ENTRIES = frozenset({"transcripts", "keys", "keys.toml", "dictation-token", "local"})
_KNOWN_LOCAL_ENTRIES = frozenset({"runtimes", "executables", "verification"})


def _mode(path: Path) -> int:
    try:
        return path.lstat().st_mode
    except FileNotFoundError:
        return 0


def _list_names(directory: Path) -> list[str]:
    return sorted(os.listdir(directory))


def _legacy_cache_finding() -> dict | None:
    cache_base = xdg.base("CACHE")
    legacy = cache_base / xdg.LEGACY
    current = cache_base / xdg.CURRENT
    if not stat.S_ISDIR(_mode(legacy)):
        return None
    entries = _list_names(legacy)
    if not entries:
        return None
    return {
        "code": "legacy-cache-directory",
        "severity": "warning",
        "path": str(legacy),
        "target": str(current),
        "entries": entries,
        "message": (
            f"Unmigrated legacy cache directory {legacy} exists with contents; "
            f"migrate manually to {current} per docs/rename.md (depose never moves it automatically)."
        ),
    }


def _data_roots_to_inspect() -> list[Path]:
    data_base = xdg.base("DATA")
    current = data_base / xdg.CURRENT
    legacy = data_base / xdg.LEGACY
    roots = []
    if stat.S_ISDIR(_mode(current)):
        roots.append(current)
    elif stat.S_ISDIR(_mode(legacy)):
        roots.append(legacy)
    return roots


def _legacy_data_export_findings() -> list[dict]:
    findings = []
    for data_root in _data_roots_to_inspect():
        legacy_paths = []
        for name in _list_names(data_root):
            entry = data_root / name
            if name not in _KNOWN_DATA_ENTRIES:
                legacy_paths.append(str(entry))
            elif name == "local" and stat.S_ISDIR(_mode(entry)):
                for child in _list_names(entry):
                    if child not in _KNOWN_LOCAL_ENTRIES:
                        legacy_paths.append(str(entry / child))
        if legacy_paths:
            target = data_root / "transcripts"
            findings.append({
                "code": "legacy-data-exports",
                "severity": "warning",
                "path": str(data_root),
                "target": str(target),
                "paths": legacy_paths,
                "message": (
                    f"Legacy pre-transcripts exports exist directly under {data_root} outside {target}; "
                    "leave them in place or move them manually (depose never moves them automatically)."
                ),
            })
    return findings


def _xdg_conflict_findings() -> list[dict]:
    findings = []
    for kind in xdg.DEFAULTS:
        try:
            xdg.root(kind)
        except OSError:
            parent = xdg.base(kind)
            old, new = parent / xdg.LEGACY, parent / xdg.CURRENT
            present = [str(path) for path in (old, new) if _mode(path)]
            findings.append({
                "code": "xdg-root-conflict",
                "severity": "warning",
                "home": f"XDG_{kind}_HOME",
                "paths": present,
                "message": (
                    f"Conflicting entries under XDG_{kind}_HOME ({', '.join(present)}); "
                    "reconcile them manually per docs/rename.md."
                ),
            })
    return findings


def diagnose() -> dict:
    """Inspect XDG directories read-only and return structured migration findings."""
    findings = []
    if cache := _legacy_cache_finding():
        findings.append(cache)
    findings.extend(_legacy_data_export_findings())
    findings.extend(_xdg_conflict_findings())
    return {
        "schema": SCHEMA,
        "status": "warnings" if findings else "ok",
        "findings": findings,
    }


def render(document: dict) -> str:
    """Format diagnostic findings for human output; empty when no warnings exist."""
    lines = []
    for finding in document["findings"]:
        lines.append(f"warning: {finding['code']}: {finding['message']}")
        for path in finding.get("paths", ()):
            lines.append(f"  {path}")
        for entry in finding.get("entries", ()):
            lines.append(f"  {Path(finding['path']) / entry}")
    return "\n".join(lines) + ("\n" if lines else "")


def main(argv: list[str]) -> int:
    from . import keys
    from .commands import Parser, emit, respond

    keys.adopt_environment()
    parser = Parser(
        prog="depose doctor",
        description="Report unmigrated legacy directories and pre-transcripts exports without modifying files.",
    )
    parser.add_argument("--json", action="store_true", help="Print the depose-doctor/1 diagnostic report")
    as_json = "--json" in argv
    args = respond("doctor", lambda: parser.parse_args(argv))
    if not hasattr(args, "json"):
        return emit(args, as_json)
    document = respond("doctor", diagnose)
    if not isinstance(document, dict):
        return emit(document, args.json)
    if args.json:
        print(json.dumps(document, sort_keys=True, ensure_ascii=False))
    else:
        output = render(document)
        if output:
            print(output, end="")
    return 0
