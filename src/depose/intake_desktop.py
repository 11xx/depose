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
from .intake_clipboard import paste_file_selection, paste_selection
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


_SUBPROCESS_RUN = subprocess.run


def _hyprland_ipc(command: bytes, *, timeout: float = 2.0) -> bytes | None:
    if subprocess.run is not _SUBPROCESS_RUN:
        return None
    signature = os.environ.get("HYPRLAND_INSTANCE_SIGNATURE")
    if not signature:
        return None
    runtime = os.environ.get("XDG_RUNTIME_DIR") or f"/run/user/{os.getuid()}"
    sock_path = os.path.join(runtime, "hypr", signature, ".socket.sock")
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as channel:
            channel.settimeout(timeout)
            channel.connect(sock_path)
            channel.sendall(command)
            chunks = []
            while block := channel.recv(65536):
                chunks.append(block)
            return b"".join(chunks)
    except OSError:
        return None


def focused_target():
    try:
        raw = _hyprland_ipc(b"j/activewindow")
        if raw is None:
            query = subprocess.run(["hyprctl", "-j", "activewindow"], capture_output=True, check=True, timeout=2)
            raw = query.stdout
        data = json.loads(raw)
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
    _deliver(text, target, lambda: paste_selection(text.encode("utf-8")))


def paste_file(path, target):
    """Deliver one file: Emacs and commands receive its absolute path as text, shortcut
    applications receive a file selection that also carries the path as text."""
    absolute = os.path.abspath(path)
    _deliver(absolute, target, lambda: paste_file_selection(absolute))


def _deliver(text, target, selection):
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
            stack.enter_context(selection())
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
    raw = _hyprland_ipc(f"/dispatch {shortcut}".encode("utf-8"))
    if raw is not None:
        if raw.strip().lower() != b"ok":
            raise PasteError("paste-dispatch-refused", "Compositor did not accept paste")
        return
    try:
        result = subprocess.run(["hyprctl", "dispatch", shortcut], capture_output=True, timeout=2)
    except (OSError, subprocess.SubprocessError) as exc:
        raise PasteError("paste-unconfirmed", "Paste dispatch unconfirmed") from exc
    if result.returncode or result.stdout.strip().lower() != b"ok":
        raise PasteError("paste-dispatch-refused", "Compositor did not accept paste")


_INDICATOR_PACKET_LIMIT = 4096
_LIVE_CAPTION_MAX_BYTES = 2400


def _utf8_tail(text, max_bytes):
    if len(text.encode("utf-8")) <= max_bytes:
        return text
    lo, hi = 0, len(text)
    while lo < hi:
        mid = (lo + hi) // 2
        if len(text[mid:].encode("utf-8")) <= max_bytes:
            hi = mid
        else:
            lo = mid + 1
    return text[lo:]


def _live_tail(text, max_bytes=_LIVE_CAPTION_MAX_BYTES):
    words = (text or "").split()
    if not words:
        return ""
    joined = " ".join(words)
    if len(joined.encode("utf-8")) <= max_bytes:
        return joined
    kept = []
    used = 0
    for word in reversed(words):
        word_bytes = len(word.encode("utf-8"))
        sep = 1 if kept else 0
        if used + sep + word_bytes > max_bytes:
            break
        kept.append(word)
        used += sep + word_bytes
    if kept:
        kept.reverse()
        return " ".join(kept)
    return _utf8_tail(words[-1], max_bytes)


class Indicator:
    def __init__(self):
        self.process = None
        self.channel = None
        self.restart_after = 0.
        self.live_caption = ""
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
        if state == "recording":
            tail = _live_tail(text)
            budget = _LIVE_CAPTION_MAX_BYTES
            while len(json.dumps({"state": state, "level": level, "text": tail},
                                 ensure_ascii=False).encode("utf-8")) >= _INDICATOR_PACKET_LIMIT and budget > 32:
                budget //= 2
                tail = _live_tail(tail, budget)
        else:
            tail = " ".join((text or "").split()[-8:])[-220:]
        return self._send({"state": state, "level": level, "text": tail}, droppable=level is not None)

    def update(self, state, *, level=None, text=None):
        self.finish_preview(hide=False)
        self.warm()
        if state == "recording":
            if text is not None and self.theme.get("live_transcript"):
                self.live_caption = _live_tail(text)
            text = self.live_caption
        else:
            self.live_caption = ""
        self._status(state, level, text)

    def set_theme(self, packet):
        if self.live_caption and not packet.get("live_transcript"):
            self.live_caption = ""
            self._status("recording", None, "")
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
