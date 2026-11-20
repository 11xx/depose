"""Snapshot a bounded Wayland selection and serve all of its representations."""
from __future__ import annotations

import fcntl
import hashlib
import os
import select
import socket
import subprocess
import stat
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4


# X11 negotiation and side-effect targets are never clipboard payloads.
_PROTOCOL_TARGETS = {"TARGETS", "MULTIPLE", "SAVE_TARGETS", "TIMESTAMP", "INCR",
                     "DELETE", "INSERT_SELECTION", "INSERT_PROPERTY"}
_TEXT_ALIASES = {"STRING", "TEXT", "UTF8_STRING", "COMPOUND_TEXT"}
LIMIT = 8 * 1024 * 1024


def formats():
    result = subprocess.run(["wl-paste", "--list-types"], capture_output=True, timeout=2)
    if result.returncode:
        if b"No selection" in result.stderr or b"Nothing is copied" in result.stderr:
            return []
        raise RuntimeError("Clipboard unavailable")
    offered = dict.fromkeys(result.stdout.decode().splitlines())
    names = [m for m in offered if m not in _PROTOCOL_TARGETS]
    if not names or len(names) > 128 or any(not m or m.startswith("-") for m in names):
        raise RuntimeError("Invalid clipboard offer")
    return names


def simple_format(names):
    if len(names) == 1:
        return names[0]
    if all(m in _TEXT_ALIASES or m.lower() in {"text/plain", "text/plain;charset=utf-8"} for m in names):
        return next((m for m in names if m.startswith("text/plain")), names[0])
    return None


def read_format(mime, limit, deadline=None):
    command = ["wl-paste", "--no-newline", "--type", mime]
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) as proc:
        body = bytearray()
        deadline = time.monotonic() + 3 if deadline is None else deadline
        try:
            while len(body) <= limit:
                if not select.select([proc.stdout], [], [], max(0, deadline - time.monotonic()))[0]:
                    raise RuntimeError("Clipboard owner stopped responding")
                block = os.read(proc.stdout.fileno(), min(65536, limit + 1 - len(body)))
                if not block:
                    if proc.wait(timeout=max(0, deadline - time.monotonic())):
                        raise RuntimeError("Clipboard ownership changed")
                    return bytes(body)
                body.extend(block)
            raise RuntimeError("Clipboard too large to preserve")
        finally:
            if proc.poll() is None:
                proc.kill()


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


@contextmanager
def rich_selection(body):
    binary = _owner_binary()
    marker = "application/x-depose-paste-" + uuid4().hex
    parent, child = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
    with parent, child:
        parent.settimeout(8)
        process = subprocess.Popen(
            [binary, str(child.fileno()), str(LIMIT), marker],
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
