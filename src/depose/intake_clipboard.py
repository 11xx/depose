"""Snapshot a bounded Wayland selection and serve all of its representations."""
from __future__ import annotations

import fcntl
import hashlib
import os
import socket
import subprocess
import stat
import tempfile
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import quote_from_bytes
from uuid import uuid4


LIMIT = 8 * 1024 * 1024


def _owner_binary():
    """Use the packaged owner or build it once in the private XDG cache."""
    packaged = Path(__file__).with_name("intake_clipboard_owner")
    if packaged.is_file():
        return packaged

    source = packaged.with_suffix(".c").read_bytes()
    digest = hashlib.sha256(source).hexdigest()
    cache = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    directory = cache / "depose" / "clipboard"
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    info = directory.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise RuntimeError("Clipboard helper cache is not private")
    binary = directory / digest
    if binary.is_file():
        return binary

    with (directory / "build.lock").open("ab") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not binary.is_file():
            with tempfile.TemporaryDirectory(dir=directory) as scratch:
                candidate = Path(scratch) / "owner"
                subprocess.run(
                    ["cc", "-O2", "-x", "c", "-", "-o", str(candidate), "-lwayland-client"],
                    input=source, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                    check=True, timeout=15,
                )
                os.replace(candidate, binary)
    return binary


def file_bodies(path):
    """The `text/uri-list`, `x-special/gnome-copied-files` and plain-path bodies for one file.

    The URI percent-encodes every byte outside the RFC 3986 unreserved set and `/`.
    """
    absolute = os.fsencode(os.path.abspath(path))
    if b"\0" in absolute:
        raise ValueError("A file path cannot contain NUL")
    uri = b"file://" + quote_from_bytes(absolute, safe="/").encode("ascii")
    return uri + b"\r\n", b"copy\n" + uri, absolute


@contextmanager
def _owned_selection(body, extra):
    binary = _owner_binary()
    marker = "application/x-depose-paste-" + uuid4().hex
    parent, child = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
    with parent, child:
        parent.settimeout(8)
        process = subprocess.Popen(
            [binary, str(child.fileno()), str(LIMIT), marker, *extra],
            stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            pass_fds=(child.fileno(),), start_new_session=True,
        )
        child.close()
        with process.stdin:
            process.stdin.write(body)
        if parent.recv(1) != b"+":
            raise RuntimeError("Clipboard could not be preserved")
        try:
            yield
        finally:
            try:
                parent.sendall(b"R")
                parent.recv(1)
            except OSError:
                pass


@contextmanager
def paste_selection(body):
    """Keep the temporary selection and its restoration in one Wayland client."""
    with _owned_selection(body, ()):
        yield


@contextmanager
def paste_file_selection(path):
    """Offer one file as a URI list, GNOME copied files and its path text, then restore."""
    uri, gnome, text = file_bodies(path)
    with _owned_selection(uri + gnome + text, (f"file:{len(uri)}:{len(gnome)}",)):
        yield
