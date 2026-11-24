"""A private status channel and window-targeted Hyprland paste."""
from __future__ import annotations

import json
import os
import re
import socket
import subprocess
import time
import threading
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

from .indicator_theme import resolve_theme, theme_packet
from .intake_clipboard import paste_selection
from .intake_rules import Command, Emacs, for_target


class PasteError(RuntimeError):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class Target:
    address: str
    pid: int
    app: str
    current_app: str = ""
    xwayland: bool | None = None


def focused_target():
    try:
        query = subprocess.run(["hyprctl", "-j", "activewindow"], capture_output=True, check=True, timeout=2)
        data = json.loads(query.stdout)
        address, pid = data["address"], data["pid"]
        if re.fullmatch(r"0x[0-9a-fA-F]+", address) and type(pid) is int and pid > 0:
            app = str(data.get("class") or "")
            initial = str(data.get("initialClass") or app)
            return Target(address, pid, initial, app, data.get("xwayland"))
    except (OSError, subprocess.SubprocessError, ValueError, KeyError, TypeError):
        pass
    return None


_PASTE_LOCK = threading.Lock()


def wait_for_clipboard():
    with _PASTE_LOCK:
        pass


def _restore_after_paste(lease):
    try:
        time.sleep(0.3)
    finally:
        lease.close()


def _action(target):
    from . import settings
    from .domain import ProviderFailure
    try:
        return for_target(settings.read().dictation_paste, target)
    except (OSError, ValueError, ProviderFailure) as exc:
        raise PasteError("paste-settings-invalid", "Check application paste settings") from exc


def _run_command(command, text, target):
    backend = {True: "xwayland", False: "wayland"}.get(target.xwayland, "")
    env = {**os.environ, "DEPOSE_WINDOW_ADDRESS": target.address, "DEPOSE_WINDOW_PID": str(target.pid),
           "DEPOSE_WINDOW_CLASS": target.current_app or target.app, "DEPOSE_WINDOW_INITIAL_CLASS": target.app,
           "DEPOSE_WINDOW_BACKEND": backend}
    try:
        result = subprocess.run(command.argv, input=text.encode("utf-8"), env=env,
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=5)
    except OSError as exc:
        raise PasteError("paste-command-unavailable", "Application insertion command unavailable") from exc
    except subprocess.TimeoutExpired as exc:
        raise PasteError("paste-unconfirmed", "Application insertion unconfirmed") from exc
    if result.returncode:
        raise PasteError("paste-unconfirmed", "Application insertion unconfirmed")


def paste_text(text, target):
    if target is None or focused_target() != target:
        raise PasteError("paste-focus-changed", "Destination changed")
    try:
        action = _action(target)
        with ExitStack() as stack:
            _PASTE_LOCK.acquire()
            stack.callback(_PASTE_LOCK.release)
            if focused_target() != target:
                raise PasteError("paste-focus-changed", "Destination changed")
            if isinstance(action, Emacs):
                from .intake_emacs import insert_text
                insert_text(text, target, server=action.server, focused_target=focused_target)
                return
            if isinstance(action, Command):
                _run_command(action, text, target)
                return
            stack.enter_context(paste_selection(text.encode("utf-8")))
            _dispatch(target, action)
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


def _dispatch(target, chord):
    if focused_target() != target:
        raise PasteError("paste-focus-changed", "Destination changed")
    shortcut = (f'hl.dsp.send_shortcut({{mods="{chord.mods}",key="{chord.key}",'
                f'window="address:{target.address}"}})')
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
        self.theme = theme_packet(resolve_theme({}, None))
        self.preview_until = None
        self.preview_theme = None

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
        self._send(self.preview_theme or self.theme)

    def _send(self, packet, *, droppable=False):
        if self.channel is None:
            return False
        try:
            self.channel.send(json.dumps(packet, ensure_ascii=False).encode())
            return True
        except BlockingIOError:
            if not droppable:
                self.close()
        except OSError:
            self.close()
        return False

    def _status(self, state, level, text):
        tail = " ".join((text or "").split()[-8:])[-220:]
        return self._send({"state": state, "level": level, "text": tail}, droppable=level is not None)

    def update(self, state, *, level=None, text=None):
        self.finish_preview(hide=False)
        self.warm()
        self._status(state, level, text)

    def set_theme(self, packet):
        self.theme = packet
        if self.preview_until is None:
            self._send(packet)

    def preview(self, phase, text, theme):
        self.warm()
        self.preview_theme = theme or self.theme
        if self._send(self.preview_theme) and self._status(phase, None, text):
            self.preview_until = time.monotonic() + 2.5
            return True
        self.finish_preview()
        return False

    def finish_preview(self, *, hide=True):
        if self.preview_theme is None:
            return
        if hide:
            self._status("idle", None, None)
        self.preview_until = self.preview_theme = None
        self._send(self.theme)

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
