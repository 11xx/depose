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


def _migration_alias(old: Path, new: Path) -> bool:
    return (old.is_symlink() and stat.S_ISDIR(_mode(new))
            and os.readlink(old) in (CURRENT, str(new)))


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
    raise OSError(errno.EEXIST, f"Resolve conflicting depose directories under XDG_{kind}_HOME")


def migration_path(path: Path, *, historical: bool = False) -> Path:
    """Translate only the documented application-root symlink within an XDG directory."""
    source = CURRENT if historical else LEGACY
    for parent in (path, *path.parents) if source in path.parts else ():
        if parent.name == source and any(parent.parent == base(kind) for kind in DEFAULTS):
            old, new = parent.parent / LEGACY, parent.parent / CURRENT
            if _migration_alias(old, new):
                return (old if historical else new) / path.relative_to(parent)
    return path
