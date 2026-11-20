"""A private status channel and window-targeted Hyprland paste."""
from __future__ import annotations

import json
import os
import re
import select
import socket
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path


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


def _selection(mime, limit):
    command = ["wl-paste", "--no-newline", "--type", mime]
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) as proc:
        body = bytearray()
        deadline = time.monotonic() + 3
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


def _clipboard():
    types = subprocess.run(["wl-paste", "--list-types"], capture_output=True, timeout=2)
    if types.returncode:
        if b"No selection" in types.stderr or b"Nothing is copied" in types.stderr:
            return None
        raise RuntimeError("Clipboard unavailable")
    offered = types.stdout.decode().splitlines()
    text_types = {"STRING", "TEXT", "UTF8_STRING", "COMPOUND_TEXT"}
    formats = [m for m in offered if m not in text_types and not m.startswith("text/plain")]
    if len(formats) > 1 or (formats and len(offered) != 1):
        raise RuntimeError("Clipboard has multiple rich formats")
    mime = formats[0] if formats else next((m for m in offered if m.startswith("text/plain")), "UTF8_STRING")
    if not mime or mime.startswith("-"):
        raise RuntimeError("Invalid clipboard format")
    return mime, _selection(mime, 8 * 1024 * 1024)


def _restore(original, inserted):
    if _selection("text/plain;charset=utf-8", len(inserted)) != inserted:
        return
    if original is None:
        subprocess.run(["wl-copy", "--clear"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=2)
    else:
        _copy(original[1], original[0], sensitive=False)


def paste_text(text, target):
    if target is None or focused_target() != target:
        raise RuntimeError("Destination changed")
    original = _clipboard()
    body = text.encode("utf-8")
    _copy(body, "text/plain;charset=utf-8", sensitive=True)
    try:
        if focused_target() != target:
            raise RuntimeError("Destination changed")
        terminal = target.app.rsplit(".", 1)[-1] in {
            "kitty", "alacritty", "ghostty", "wezterm", "konsole", "foot", "footclient",
            "terminal", "xterm", "tilix", "terminator"}
        mods = "CTRL + SHIFT" if terminal else "CTRL"
        key = "y" if target.app.rsplit(".", 1)[-1] == "emacs" else "v"
        shortcut = f'hl.dsp.send_shortcut({{mods="{mods}",key="{key}",window="address:{target.address}"}})'
        result = subprocess.run(["hyprctl", "dispatch", shortcut], capture_output=True, timeout=2)
        if result.returncode or result.stdout.strip().lower() != b"ok":
            raise RuntimeError("Compositor did not accept paste")
        time.sleep(0.3)
    finally:
        try:
            _restore(original, body)
        except (OSError, RuntimeError, subprocess.SubprocessError, ValueError):
            pass


class Indicator:
    def __init__(self):
        self.process = None
        self.channel = None
        self.restart_after = 0.

    def update(self, state, *, level=None, text=None):
        if self.process is None or self.process.poll() is not None:
            if time.monotonic() < self.restart_after:
                return
            self.close()
            self.restart_after = time.monotonic() + 2
            sender, reader = socket.socketpair(socket.AF_UNIX, socket.SOCK_DGRAM)
            try:
                self.process = subprocess.Popen(
                    ["/usr/bin/python3", "-I", str(Path(__file__).with_name("intake_pill.py")), str(reader.fileno())],
                    pass_fds=(reader.fileno(),), stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL)
            except OSError:
                sender.close()
                raise
            finally:
                reader.close()
            sender.setblocking(False)
            self.channel = sender
        tail = " ".join((text or "").split()[-8:])[-220:]
        packet = json.dumps({"state": state, "level": level, "text": tail}).encode()
        try:
            self.channel.send(packet)
        except BlockingIOError:
            if level is None:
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
