"""Insert dictation through the verified Emacs process's local server."""
from __future__ import annotations

import base64
import os
import socket
import stat
import struct
import tempfile
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path

from .private_state import private_directory


_TIMEOUT = 2.0
_PEER_CREDENTIALS = struct.Struct("iII")
_WIRE_ESCAPE = str.maketrans({"&": "&&", "-": "&-", " ": "&_", "\n": "&n"})

_INSERT = r"""
(let ((inhibit-message t)
      (message-log-max nil)
      (debug-on-error nil)
      (debug-on-quit nil))
  (condition-case nil
      (if (not (and (= (emacs-pid) %d) (= (user-uid) %d)))
          'depose-wrong-server
        (let* ((file (decode-coding-string (base64-decode-string "%s") 'utf-8-unix))
               (text (condition-case nil
                         (let ((file-name-handler-alist nil))
                           (with-temp-buffer
                             (set-buffer-multibyte nil)
                             (insert-file-contents-literally file)
                             (decode-coding-string (buffer-string) 'utf-8-unix)))
                       (file-error nil)))
               (frames (seq-filter
                        (lambda (frame)
                          (and (display-graphic-p frame)
                               (eq (frame-visible-p frame) t)
                               (eq (frame-focus-state frame) t)))
                        (frame-list))))
          (cond
           ((null text) 'depose-input-unavailable)
           ((or (not (= (length frames) 1))
                (frame-parent (car frames))
                (active-minibuffer-window))
            'depose-no-focus)
           (t
            (let ((window (frame-selected-window (car frames))))
              (if (or (window-minibuffer-p window)
                      (minibufferp (window-buffer window)))
                  'depose-no-focus
                (with-selected-window window
                  (cond
                   (buffer-read-only 'depose-read-only)
                   ((not enable-multibyte-characters) 'depose-unibyte)
                   (t
                    (let ((inhibit-read-only nil)
                          (deactivate-mark nil))
                      (undo-boundary)
                      (atomic-change-group
                        (when (and (bound-and-true-p delete-selection-mode) (use-region-p))
                          (delete-active-region))
                        (insert text))
                      (undo-boundary))
                    'depose-inserted)))))))))
    ((buffer-read-only text-read-only) 'depose-read-only)
    ((error quit) 'depose-unconfirmed)))
"""

_REFUSALS = {
    b"depose-wrong-server": ("paste-emacs-unavailable", "Emacs server identity changed"),
    b"depose-no-focus": ("paste-emacs-no-focus", "Emacs has no unique focused editing window"),
    b"depose-read-only": ("paste-emacs-read-only", "Emacs destination is read-only"),
    b"depose-unibyte": ("paste-emacs-unibyte", "Emacs destination is a unibyte buffer"),
    b"depose-input-unavailable": ("paste-emacs-unavailable", "Emacs insertion input unavailable"),
}


@contextmanager
def _server_connection(runtime, server, pid, uid):
    directory = runtime / "emacs"
    if server is not None:
        path = Path(server)
        if path.is_absolute():
            directory = path.parent
        elif path.name != server or server in {"", ".", ".."}:
            raise OSError("Invalid Emacs server name")

    with private_directory(directory) as fd, ExitStack() as connections:
        names = os.listdir(fd) if server is None else [path.name]
        match = None
        for name in names:
            try:
                info = os.stat(name, dir_fd=fd, follow_symlinks=False)
                if not stat.S_ISSOCK(info.st_mode) or info.st_uid != uid:
                    continue
                with ExitStack() as candidate:
                    peer = candidate.enter_context(socket.socket(socket.AF_UNIX, socket.SOCK_STREAM))
                    peer.settimeout(_TIMEOUT)
                    peer.connect(str(directory / name))
                    peer_pid, peer_uid, _ = _PEER_CREDENTIALS.unpack(
                        peer.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, _PEER_CREDENTIALS.size)
                    )
                    if (peer_pid, peer_uid) != (pid, uid):
                        continue
                    connections.enter_context(candidate.pop_all())
            except OSError:
                continue
            if match is not None:
                raise OSError("Ambiguous Emacs server")
            match = peer
        if match is None:
            raise OSError("Emacs server unavailable")
        yield match


def _insert_request(peer, request, pid):
    # Each connection carries a single request on the socket whose peer was verified.
    deadline = time.monotonic() + _TIMEOUT
    peer.sendall(request)
    reply = b""
    pid_line = b"-emacs-pid %d\n" % pid
    while len(reply) <= 512:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return None
        peer.settimeout(remaining)
        chunk = peer.recv(512)
        if not chunk:
            return None
        reply += chunk
        # A fragmented request can elicit more than one identical PID line.
        while reply.startswith(pid_line + pid_line):
            reply = reply[len(pid_line):]
        if reply.count(b"\n") >= 2:
            prefix = pid_line + b"-print "
            if reply.startswith(prefix) and reply.endswith(b"&n\n"):
                return reply[len(prefix):-3].replace(b"&-", b"-")
            return None
    return None


def insert_text(text, target, *, server=None, focused_target=None):
    """Insert literal UTF-8 in the focused graphical Emacs window, or raise PasteError.

    The focus query must return the same verified target as the caller captured.
    An explicit server is a socket name in the runtime emacs directory or a
    private absolute socket path. Successful insertion returns None. On
    paste-unconfirmed the buffer may already contain the text.
    """
    from .intake_desktop import PasteError
    from .intake_desktop import focused_target as query_focus

    query_focus = query_focus if focused_target is None else focused_target
    if target is None or query_focus() != target:
        raise PasteError("paste-focus-changed", "Destination changed")

    uid = os.getuid()
    runtime = Path(os.environ.get("XDG_RUNTIME_DIR") or f"/run/user/{uid}")
    attempted = False
    try:
        if not runtime.is_absolute():
            raise OSError("Invalid runtime directory")
        with private_directory(runtime), _server_connection(runtime, server, target.pid, uid) as peer:
            with tempfile.NamedTemporaryFile(dir=runtime, prefix="depose-emacs-") as source:
                source.write(text.encode("utf-8"))
                source.flush()
                path = base64.b64encode(source.name.encode("utf-8")).decode("ascii")
                form = _INSERT % (target.pid, uid, path)
                request = f"-eval {form.translate(_WIRE_ESCAPE)} \n".encode("ascii")
                if query_focus() != target:
                    raise PasteError("paste-focus-changed", "Destination changed")
                attempted = True
                reply = _insert_request(peer, request, target.pid)
    except (OSError, ValueError):
        if not attempted:
            raise PasteError("paste-emacs-unavailable", "Emacs insertion unavailable") from None
        reply = None

    if reply == b"depose-inserted":
        return
    if reply in _REFUSALS:
        raise PasteError(*_REFUSALS[reply])
    raise PasteError("paste-unconfirmed", "Emacs insertion unconfirmed")
