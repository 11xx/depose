"""Native dictionary and recovery windows with private, event-driven sessions."""
from __future__ import annotations

import contextvars
import json
import os
import select
import shutil
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

from .domain import ProviderFailure
from .teaching_editor import Editor


_MAX_FRAME = 4 * 1024 * 1024
_PROGRAM = "depose-dictionary-helper"


def _start(*options):
    binary = shutil.which(Path(sys.argv[0]).absolute().with_name(_PROGRAM)) or shutil.which(_PROGRAM)
    if not binary:
        raise FileNotFoundError(_PROGRAM)
    parent, child = socket.socketpair()
    try:
        with child:
            proc = subprocess.Popen([binary, str(child.fileno()), *options], pass_fds=(child.fileno(),),
                                    stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                    stderr=subprocess.DEVNULL, env={k: v for k, v in os.environ.items()
                                                                   if not k.endswith("_API_KEY")})
        parent.settimeout(2)
        return proc, parent
    except Exception:
        parent.close()
        raise


def _send(channel, view):
    packet = json.dumps(view, ensure_ascii=False, separators=(",", ":")).encode() + b"\n"
    if len(packet) > _MAX_FRAME:
        raise ValueError("Window contents are too large")
    channel.sendall(packet)


class Helper:
    """The recorder only queues edges. A separate thread owns the child and all private text."""

    def __init__(self, sources, *, recovery=None):
        self.recovery = recovery
        self.kind = "recovery" if recovery else "dictionary"
        self.sources = sources
        self._session = None
        self.reader, self.sender = socket.socketpair()
        self.sender.setblocking(False)
        self.done = threading.Event()
        self.thread = threading.Thread(target=contextvars.copy_context().run, args=(self._run,),
                                       name=f"dictation-{self.kind}", daemon=True)

    def warm(self):
        self.thread.start()

    def open(self):
        if not self.thread.is_alive() or self.done.is_set():
            raise OSError("Dictionary helper unavailable")
        try:
            self.sender.send(b"o")
        except BlockingIOError:
            pass  # An open request is already pending.

    def close(self):
        self.done.set()
        self.sender.close()
        if self.thread.is_alive():
            self.thread.join(timeout=4)
        self.reader.close()

    def _feedback(self, success):
        controller = self.recovery or self.sources.controller
        with controller.lock:
            if not controller.active and not controller.jobs:
                if success:
                    controller._show("delivered", text="Dictionary updated")
                else:
                    controller._show("failed", text="History unavailable" if self.recovery else "Dictionary unavailable")

    def _light(self):
        return getattr((self.recovery or self.sources.controller).indicator, "theme", {}).get("scheme") == "light"

    def _run(self):
        opening = False
        while not self.done.is_set():
            proc = None
            try:
                proc, channel = _start("--recovery") if self.recovery else _start()
                try:
                    with channel:
                        self._serve(channel, opening)
                finally:
                    if self.recovery and self._session:
                        self._session.stop_audio()
                        self._session = None
                    try:
                        proc.wait(timeout=1)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()
            except (OSError, ValueError, KeyError, TypeError, RuntimeError, ProviderFailure, subprocess.SubprocessError) as exc:
                if not self.done.is_set():
                    code = getattr(proc, "returncode", None) if proc is not None else None
                    detail = f"exit {code}" if code not in (None, 0) else type(exc).__name__
                    print(f"Dictation {self.kind} helper unavailable ({detail})", file=sys.stderr, flush=True)
                    if opening or getattr(self, "_visible", False):
                        self._feedback(False)
            if self.done.is_set() or not self.reader.recv(4096):
                return
            opening = True

    def _serve(self, channel, opening):
        session = None
        epoch = 0
        buffer = bytearray()
        self._visible = False
        while not self.done.is_set():
            if opening:
                opening = False
                self._visible = True
                started = time.monotonic_ns()
                if session is None:
                    if self.recovery:
                        from .recovery_editor import RecoveryEditor
                        session = self._session = RecoveryEditor(self.recovery, epoch + 1)
                    else:
                        session = Editor(self.sources, epoch + 1)
                _send(channel, session.view("show", light=self._light()))
            polling = self.recovery and session and (session.waiting or session.player or session.loading)
            readable, _, _ = select.select([self.reader, channel], [], [], .2 if polling else None)
            if polling and session.poll():
                _send(channel, session.view(light=self._light()))
            if self.reader in readable:
                if not self.reader.recv(4096):
                    return
                opening = True
            if channel not in readable:
                continue
            block = channel.recv(65536)
            if not block:
                raise OSError("Helper exited")
            buffer.extend(block)
            while (end := buffer.find(b"\n")) >= 0:
                event = json.loads(buffer[:end])
                del buffer[:end + 1]
                if not isinstance(event, dict):
                    raise ValueError("Unexpected dictionary reply")
                if session is None or event.get("epoch") != session.epoch:
                    continue
                if event.get("action") == "shown":
                    elapsed = (time.monotonic_ns() - started) / 1_000_000
                    print(json.dumps({f"{self.kind}_open_ms": round(elapsed, 2)}), file=sys.stderr, flush=True)
                    continue
                session.event(event)
                if session.closed:
                    self._visible = False
                    epoch = session.epoch
                    _send(channel, {"op": "hide"})
                    if self.recovery:
                        session.after_hide()
                    elif event["id"] != "cancel":
                        self._feedback(True)
                    session = self._session = None
                else:
                    _send(channel, session.view(ack=event["seq"], light=self._light()))
                del event
            if len(buffer) >= _MAX_FRAME:
                raise ValueError("Dictionary reply too large")
