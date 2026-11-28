import base64
import os
import secrets
import select
import shutil
import subprocess
import tempfile
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

from depose.intake_desktop import PasteError
from depose.intake_emacs import insert_text


@contextmanager
def child(argv, env, **kwargs):
    with subprocess.Popen(argv, env=env, stderr=subprocess.DEVNULL, **kwargs) as process:
        try:
            yield process
        finally:
            process.terminate()
            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


@pytest.fixture
def sandbox(monkeypatch, tmp_path):
    for command in ("bwrap", "emacs", "emacsclient", "Xvfb", "xauth", "xdotool"):
        if shutil.which(command) is None:
            pytest.skip(f"{command} is needed for the isolated Emacs fixture")

    x11_tmp = tmp_path / "x11-tmp"
    x11_tmp.mkdir()
    os.chmod(x11_tmp, 0o1777)
    (x11_tmp / ".X11-unix").mkdir()
    os.chmod(x11_tmp / ".X11-unix", 0o1777)

    # Keep the Unix socket path short and isolate Xvfb's /tmp and network namespace from the host.
    with tempfile.TemporaryDirectory(prefix="depose-emacs-", dir="/tmp") as directory, ExitStack() as stack:
        root = Path(directory)
        env = {
            "PATH": os.environ["PATH"],
            "LANG": "C.UTF-8",
            "HOME": str(root / "home"),
            "XDG_CONFIG_HOME": str(root / "config"),
            "XDG_DATA_HOME": str(root / "data"),
            "XDG_STATE_HOME": str(root / "state"),
            "XDG_CACHE_HOME": str(root / "cache"),
            "XDG_RUNTIME_DIR": str(root / "run"),
            "DBUS_SESSION_BUS_ADDRESS": f"unix:path={root}/absent-session-bus",
            "DBUS_SYSTEM_BUS_ADDRESS": f"unix:path={root}/absent-system-bus",
            "GDK_BACKEND": "x11",
            "NO_AT_BRIDGE": "1",
            "XAUTHORITY": str(root / "authority"),
        }
        for key in ("HOME", "XDG_CONFIG_HOME", "XDG_DATA_HOME", "XDG_STATE_HOME",
                    "XDG_CACHE_HOME", "XDG_RUNTIME_DIR"):
            Path(env[key]).mkdir(mode=0o700)
        monkeypatch.setenv("XDG_RUNTIME_DIR", env["XDG_RUNTIME_DIR"])

        def boxed(*argv):
            return [
                "bwrap",
                "--die-with-parent",
                "--unshare-net",
                "--ro-bind", "/", "/",
                "--dev", "/dev",
                "--proc", "/proc",
                "--bind", str(x11_tmp), "/tmp",
                "--bind", str(root), str(root),
                "--",
                *argv,
            ]

        def run(*argv):
            return subprocess.check_output(boxed(*argv), env=env, stderr=subprocess.PIPE,
                                           timeout=5, text=True).strip()

        cookie = secrets.token_hex(16)
        run("xauth", "add", ":0", "MIT-MAGIC-COOKIE-1", cookie)
        display = stack.enter_context(child(
            boxed("Xvfb", "-displayfd", "1", "-nolisten", "tcp", "-extension", "GLX", "-auth", env["XAUTHORITY"]),
            env, stdout=subprocess.PIPE,
        ))
        assert select.select([display.stdout], [], [], 5)[0], "private Xvfb failed to start"
        number = display.stdout.readline().strip()
        assert number.isdigit(), "private Xvfb supplied no display number"
        env["DISPLAY"] = ":" + number.decode("ascii")
        run("xauth", "add", env["DISPLAY"], "MIT-MAGIC-COOKIE-1", cookie)

        def daemon(name):
            process = stack.enter_context(child(
                boxed("emacs", "-Q", f"--fg-daemon={name}"), env, stdout=subprocess.DEVNULL,
            ))
            path = root / "run" / "emacs" / name
            deadline = time.monotonic() + 5
            while not path.is_socket() and time.monotonic() < deadline and process.poll() is None:
                time.sleep(0.01)
            assert path.is_socket(), "private Emacs failed to create its socket"
            pid = int(run("emacsclient", "-a", "false", "-s", str(path), "--eval", "(emacs-pid)"))
            return pid, path

        yield root, run, daemon


def test_direct_insert_in_private_emacs(sandbox):
    root, run, daemon = sandbox
    pid, server = daemon("agent")
    other_pid, other_server = daemon("decoy")

    def evaluate(form):
        return run("emacsclient", "-a", "false", "-s", str(server), "--eval", form)

    target = SimpleNamespace(address="0x1", pid=pid, app="emacs", xwayland=False)
    literal = '\ufeffação 日本語 🌿\n(progn (setq depose-test-ran t) "x")\r\nend'

    def focus():
        return target

    def refused(code, **kwargs):
        with pytest.raises(PasteError) as error:
            insert_text(literal, target, focused_target=focus, **kwargs)
        assert error.value.code == code
        assert not list((root / "run").glob("depose-emacs-*"))

    assert int(evaluate("(emacs-pid)")) == pid
    assert other_pid != pid
    refused("paste-emacs-unavailable", server="decoy")
    refused("paste-emacs-no-focus")

    evaluate("""
        (let ((frame (make-frame-on-display (getenv "DISPLAY") '((name . "depose-private")))))
          (with-selected-frame frame
            (switch-to-buffer (get-buffer-create "*depose-test*"))
            (buffer-enable-undo)
            (insert "prefix suffix")
            (goto-char 8)
            (undo-boundary))
          (setq kill-ring (list "fixture kill")
                kill-ring-yank-pointer kill-ring)
          t)
    """)
    run("emacsclient", "-a", "false", "-s", str(other_server), "--eval", """
        (make-frame-on-display (getenv "DISPLAY") '((name . "depose-decoy")))
    """)

    def wait_for(form, expected):
        deadline = time.monotonic() + 3
        while evaluate(form) != expected:
            assert time.monotonic() < deadline, f"private Emacs did not report {expected} for {form}"
            time.sleep(0.03)

    def focus_frame(name, expected):
        run("xdotool", "search", "--sync", "--name", f"^{name}$", "windowfocus", "--sync")
        wait_for("(if (memq t (mapcar #'frame-focus-state (frame-list))) t nil)", expected)

    focus_frame("depose-private", "t")
    focus_frame("depose-decoy", "nil")
    refused("paste-emacs-no-focus")
    focus_frame("depose-private", "t")

    minibuffer_active = "(and (active-minibuffer-window) t)"
    evaluate('(run-at-time 0.01 nil (lambda () (read-from-minibuffer "Private fixture: ")))')
    wait_for(minibuffer_active, "t")
    refused("paste-emacs-no-focus")
    evaluate("(run-at-time 0.01 nil #'abort-recursive-edit)")
    wait_for(minibuffer_active, "nil")

    evaluate('(with-current-buffer "*depose-test*" (setq buffer-read-only t))')
    refused("paste-emacs-read-only", server=str(server))
    evaluate("""
        (with-current-buffer "*depose-test*"
          (setq buffer-read-only nil)
          (add-text-properties 7 9 '(read-only t)))
    """)
    refused("paste-emacs-read-only")
    evaluate("""
        (with-current-buffer "*depose-test*"
          (let ((inhibit-read-only t))
            (remove-text-properties 7 9 '(read-only nil)))
          (delete-selection-mode 1)
          (setq transient-mark-mode t)
          (set-mark 1)
          (setq mark-active t))
    """)
    assert evaluate('(with-current-buffer "*depose-test*" (use-region-p))') == "t"

    insert_text(literal, target, focused_target=focus)
    expected = base64.b64encode(f"{literal}suffix".encode()).decode()
    assert evaluate("(boundp 'depose-test-ran)") == "nil"
    assert evaluate('(and (equal kill-ring \'("fixture kill")) (eq kill-ring-yank-pointer kill-ring))') == "t"
    assert evaluate("""
        (with-current-buffer "*depose-test*"
          (base64-encode-string (encode-coding-string (buffer-string) 'utf-8-unix) t))
    """) == f'"{expected}"'
    assert not list((root / "run").glob("depose-emacs-*"))
    assert evaluate("""
        (with-current-buffer "*depose-test*"
          (let ((inhibit-message t)) (undo-only 1))
          (buffer-string))
    """) == '"prefix suffix"'

    evaluate('(with-current-buffer "*depose-test*" (delete-selection-mode -1) (goto-char 8) (set-mark 1) (setq mark-active t))')
    insert_text("at point", target, focused_target=focus)
    assert evaluate('(with-current-buffer "*depose-test*" (buffer-string))') == '"prefix at pointsuffix"'
