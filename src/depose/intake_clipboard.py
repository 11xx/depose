"""Snapshot a bounded Wayland selection and serve all of its representations."""
from __future__ import annotations

import os
import select
import socket
import subprocess
import sys
import time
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


def snapshot():
    deadline = time.monotonic() + 3
    remaining = LIMIT
    payloads = {}
    for mime in formats():
        if time.monotonic() >= deadline:
            raise RuntimeError("Clipboard owner stopped responding")
        payloads[mime] = read_format(mime, remaining, deadline)
        remaining -= len(payloads[mime])
    return payloads


def serve(control, text):
    from PyQt6.QtCore import QMimeData, QSocketNotifier
    from PyQt6.QtGui import QGuiApplication

    app = QGuiApplication(["depose-clipboard"])
    clipboard = app.clipboard()
    app.sync()
    changed = False

    def selection_changed():
        nonlocal changed
        changed = True

    clipboard.dataChanged.connect(selection_changed)
    previous = QMimeData()
    payloads = snapshot()
    for mime, body in payloads.items():
        previous.setData(mime, body)
    # Qt serializes these Wayland formats through typed values on every paste.
    for mime, body in payloads.items():
        if mime == "text/plain":
            encoded = previous.text().encode("utf-8")
        elif mime == "text/uri-list":
            encoded = b"".join(bytes(url.toEncoded()) + b"\r\n" for url in previous.urls())
        elif mime in ("application/x-qt-image", "application/x-color"):
            raise RuntimeError("Typed clipboard format cannot be restored verbatim")
        else:
            encoded = bytes(previous.data(mime))
        if encoded != body:
            raise RuntimeError("Clipboard representation cannot be restored verbatim")
    del payloads
    app.sync()
    clipboard.dataChanged.disconnect(selection_changed)
    if changed:
        raise RuntimeError("Clipboard changed during snapshot")

    marker = "application/x-depose-paste-" + uuid4().hex
    temporary = QMimeData()
    temporary.setData(marker, b"")
    temporary.setData("text/plain", text)
    temporary.setData("text/plain;charset=utf-8", text)
    temporary.setData("x-kde-passwordManagerHint", b"secret")
    clipboard.setMimeData(temporary)
    app.sync()

    def restore():
        app.sync()
        if clipboard.ownsClipboard():
            if previous.formats():
                clipboard.setMimeData(previous)
            else:
                clipboard.clear()
            app.sync()

    notifier = QSocketNotifier(control.fileno(), QSocketNotifier.Type.Read)

    def quit_when_replaced():
        if not clipboard.ownsClipboard():
            app.quit()

    def released(*_):
        notifier.setEnabled(False)
        try:
            control.recv(1)
        except OSError:
            pass
        restore()
        try:
            control.send(b"R")
        except OSError:
            pass
        control.close()
        if clipboard.ownsClipboard():
            clipboard.dataChanged.connect(quit_when_replaced)
        else:
            app.quit()

    notifier.activated.connect(released)
    try:
        available = clipboard.ownsClipboard() and marker in formats()
        control.sendall(b"+" if available else b"-")
    except (OSError, RuntimeError, subprocess.SubprocessError, ValueError):
        # The control socket closes with the parent; its notifier restores the offer.
        try:
            control.shutdown(socket.SHUT_WR)
        except OSError:
            pass
    app.exec()


if __name__ == "__main__":
    with socket.socket(fileno=int(sys.argv[1])) as channel:
        serve(channel, sys.stdin.buffer.read())
