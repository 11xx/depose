"""A private status channel and window-targeted Hyprland paste."""
from __future__ import annotations

import json
import os
import re
import socket
import subprocess
import time
import threading
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path

from .intake_clipboard import LIMIT, formats, read_format as _selection, simple_format


class PasteError(RuntimeError):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class Target:
    address: str
    pid: int
    app: str


def focused_target():
    try:
        query = subprocess.run(["hyprctl", "-j", "activewindow"], capture_output=True, check=True, timeout=2)
        data = json.loads(query.stdout)
        address, pid = data["address"], data["pid"]
        if re.fullmatch(r"0x[0-9a-fA-F]+", address) and type(pid) is int and pid > 0:
            return Target(address, pid, str(data.get("initialClass") or data.get("class", "")).lower())
    except (OSError, subprocess.SubprocessError, ValueError, KeyError, TypeError):
        pass
    return None


def _copy(body, mime, *, sensitive):
    args = ["wl-copy", "--type", mime]
    if sensitive:
        args.append("--sensitive")
    subprocess.run(args, input=body, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True, timeout=3)


def _clipboard():
    names = formats()
    if not names:
        return None
    mime = simple_format(names)
    if mime is None:
        return _MULTIPLE
    return mime, _selection(mime, LIMIT)


_MULTIPLE = object()


@contextmanager
def _rich_selection(body):
    parent, child = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
    with parent, child:
        parent.settimeout(6)
        process = subprocess.Popen(
            ["/usr/bin/python3", "-I", str(Path(__file__).with_name("intake_clipboard.py")), str(child.fileno())],
            stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            pass_fds=(child.fileno(),), env={**os.environ, "QT_QPA_PLATFORM": "wayland",
                                             "QT_WAYLAND_USE_DATA_CONTROL": "1"})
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


def _restore(original, inserted):
    if _selection("text/plain;charset=utf-8", len(inserted)) != inserted:
        return
    if original is None:
        subprocess.run(["wl-copy", "--clear"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=2)
    else:
        _copy(original[1], original[0], sensitive=False)


@contextmanager
def _paste_selection(body):
    original = _clipboard()
    if original is _MULTIPLE:
        with _rich_selection(body):
            yield
        return
    _copy(body, "text/plain;charset=utf-8", sensitive=True)
    try:
        yield
    finally:
        try:
            _restore(original, body)
        except (OSError, RuntimeError, subprocess.SubprocessError, ValueError):
            pass


_PASTE_LOCK = threading.Lock()


def wait_for_clipboard():
    with _PASTE_LOCK:
        pass


def _restore_after_paste(lease):
    try:
        time.sleep(0.3)
    finally:
        lease.close()


def paste_text(text, target):
    if target is None or focused_target() != target:
        raise PasteError("paste-focus-changed", "Destination changed")
    try:
        with ExitStack() as stack:
            _PASTE_LOCK.acquire()
            stack.callback(_PASTE_LOCK.release)
            if focused_target() != target:
                raise PasteError("paste-focus-changed", "Destination changed")
            stack.enter_context(_paste_selection(text.encode("utf-8")))
            _dispatch(target)
            lease = stack.pop_all()
            try:
                threading.Thread(target=_restore_after_paste, args=(lease,),
                                 name="dictation-clipboard-restore", daemon=False).start()
            except RuntimeError:
                _restore_after_paste(lease)
    except PasteError:
        raise
    except (OSError, RuntimeError, subprocess.SubprocessError, ValueError) as exc:
        raise PasteError("paste-clipboard-unavailable", "Clipboard unavailable") from exc


def _dispatch(target):
    if focused_target() != target:
        raise PasteError("paste-focus-changed", "Destination changed")
    terminal = target.app.rsplit(".", 1)[-1] in {
        "kitty", "alacritty", "ghostty", "wezterm", "konsole", "foot", "footclient",
        "terminal", "xterm", "tilix", "terminator"}
    mods = "CTRL + SHIFT" if terminal else "CTRL"
    key = "y" if target.app.rsplit(".", 1)[-1] == "emacs" else "v"
    shortcut = f'hl.dsp.send_shortcut({{mods="{mods}",key="{key}",window="address:{target.address}"}})'
    try:
        result = subprocess.run(["hyprctl", "dispatch", shortcut], capture_output=True, timeout=2)
    except (OSError, subprocess.SubprocessError) as exc:
        raise PasteError("paste-unconfirmed", "Paste dispatch unconfirmed") from exc
    if result.returncode or result.stdout.strip().lower() != b"ok":
        raise PasteError("paste-dispatch-refused", "Compositor did not accept paste")


class Indicator:
    def __init__(self):
        self.process = None
        self.channel = None
        self.restart_after = 0.

    def warm(self):
        import shutil
        import sys

        if self.process is not None and self.process.poll() is None:
            return
        self.close()
        if time.monotonic() < self.restart_after:
            return
        self.restart_after = time.monotonic() + 2
        name = "depose-intake-pill"
        sibling = Path(sys.argv[0]).absolute().with_name(name)
        helper = shutil.which(sibling) or shutil.which(name)
        if helper is None:
            return
        sender, reader = socket.socketpair(socket.AF_UNIX, socket.SOCK_DGRAM)
        with reader:
            try:
                self.process = subprocess.Popen(
                    [helper, str(reader.fileno()), str(os.getpid())],
                    pass_fds=(reader.fileno(),), stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL)
            except OSError:
                sender.close()
                return
        sender.setblocking(False)
        self.channel = sender

    def update(self, state, *, level=None, text=None):
        self.warm()
        if self.channel is None:
            return
        tail = " ".join((text or "").split()[-8:])[-220:]
        packet = json.dumps({"state": state, "level": level, "text": tail}).encode()
        try:
            self.channel.send(packet)
        except BlockingIOError:
            if level is None:
                self.close()
        except OSError:
            self.close()

    def close(self):
        if self.channel:
            self.channel.close()
            self.channel = None
        if self.process and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=1)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        self.process = None
