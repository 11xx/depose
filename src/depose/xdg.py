"""Select application directories without creating or merging them."""
from __future__ import annotations

import errno
import os
import stat
from pathlib import Path

LEGACY = "ai-transcribe"
CURRENT = "depose"
DEFAULTS = {"CONFIG": ".config", "DATA": ".local/share", "STATE": ".local/state", "CACHE": ".cache"}


def base(kind: str) -> Path:
    value = os.environ.get(f"XDG_{kind}_HOME")
    return Path(value) if value and os.path.isabs(value) else Path.home() / DEFAULTS[kind]


def _mode(path: Path) -> int:
    try:
        return path.lstat().st_mode
    except FileNotFoundError:
        return 0


def _migration_alias(link: Path, target: Path) -> bool:
    return (link.is_symlink() and stat.S_ISDIR(_mode(target))
            and os.readlink(link) in (target.name, str(target)))


def root(kind: str) -> Path:
    parent = base(kind)
    new, old = parent / CURRENT, parent / LEGACY
    old_mode, new_mode = _mode(old), _mode(new)
    if stat.S_ISDIR(old_mode) and not new_mode:
        return old
    if not old_mode and (not new_mode or stat.S_ISDIR(new_mode)):
        return new
    if _migration_alias(old, new):
        return new
    if _migration_alias(new, old):
        return old
    raise OSError(errno.EEXIST, f"Resolve conflicting depose directories under XDG_{kind}_HOME")


def migration_path(path: Path, *, historical: bool = False) -> Path:
    """Translate only the documented application-root symlink within an XDG directory."""
    names = (CURRENT,) if historical else (LEGACY, CURRENT)
    if any(name in path.parts for name in names):
        for parent in (path, *path.parents):
            if parent.name not in names or not any(parent.parent == base(kind) for kind in DEFAULTS):
                continue
            other = parent.with_name(CURRENT if parent.name == LEGACY else LEGACY)
            if _migration_alias(parent, other) or (historical and _migration_alias(other, parent)):
                return other / path.relative_to(parent)
    return path
