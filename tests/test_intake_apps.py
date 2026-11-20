"""Select each app's configured insertion route through the desktop entry point."""
import json
from contextlib import contextmanager
from subprocess import CompletedProcess
import sys

import pytest

from depose import intake_desktop as desktop, intake_emacs, settings


def configure(monkeypatch, directory, text):
    config = directory / "config" / "depose"
    config.mkdir(parents=True)
    (config / "settings.toml").write_text(text)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(config.parent))


def test_native_emacs_uses_its_verified_editor_and_zen_keeps_addressed_paste(tmp_path, monkeypatch):
    configure(monkeypatch, tmp_path, "")
    address = "0x123"
    app = "Emacs"
    calls = []
    def command(args, **kwargs):
        if args == ["hyprctl", "-j", "activewindow"]:
            data = {"address": address, "pid": 93, "initialClass": app, "class": app, "xwayland": False}
            return CompletedProcess(args, 0, json.dumps(data).encode(), b"")
        calls.append(args)
        return CompletedProcess(args, 0, b"ok\n", b"")

    @contextmanager
    def clipboard(body):
        calls.append(body)
        yield

    def insert(text, target, *, server, focused_target):
        assert target == focused_target()
        assert (target.pid, target.app, target.xwayland, server) == (93, "Emacs", False, None)
        calls.append(text)

    monkeypatch.setattr(desktop.subprocess, "run", command)
    monkeypatch.setattr(desktop, "paste_selection", clipboard)
    monkeypatch.setattr(intake_emacs, "insert_text", insert)
    monkeypatch.setattr(desktop.time, "sleep", lambda _: None)
    desktop.paste_text("editor words", desktop.focused_target())
    assert calls == ["editor words"]
    app = "zen"
    desktop.paste_text("browser words", desktop.focused_target())
    desktop.wait_for_clipboard()
    assert calls[1:] == [b"browser words",
                         ["hyprctl", "dispatch", 'hl.dsp.send_shortcut({mods="CTRL",key="v",window="address:0x123"})']]


def test_configured_command_receives_literal_stdin_and_exact_target(tmp_path, monkeypatch):
    out = tmp_path / "received.json"
    helper = tmp_path / "insert.py"
    helper.write_text("import json,os,sys\nfrom pathlib import Path\n"
                      "Path(sys.argv[1]).write_text(json.dumps([sys.stdin.buffer.read().decode(), "
                      "os.environ['DEPOSE_WINDOW_ADDRESS'], os.environ['DEPOSE_WINDOW_CLASS'], "
                      "os.environ['DEPOSE_WINDOW_BACKEND'], sys.argv[2:]]))")
    argv = [sys.executable, str(helper), str(out), "$HOME", "two arguments?"]
    configure(monkeypatch, tmp_path,
              '[dictation.paste."base.class"]\nshortcut = "SHIFT+Insert"\n'
              '[dictation.paste."Editor.Notes"]\ncommand = ' + json.dumps(argv) + '\n')
    target = desktop.Target("0xa1", 42, "base.class", "editor.notes", True)
    text = "á\n$(literal) — Ελληνικά"
    monkeypatch.setattr(desktop, "focused_target", lambda: target)
    monkeypatch.setattr(desktop, "paste_selection", lambda *_: pytest.fail("clipboard touched"))
    desktop.paste_text(text, target)
    assert json.loads(out.read_text()) == [text, "0xa1", "editor.notes", "xwayland", argv[3:]]


def test_shortcut_override_targets_window_and_rejects_focus_drift(tmp_path, monkeypatch):
    configure(monkeypatch, tmp_path, '[dictation.paste."EMACS"]\nshortcut = "Shift+Insert"')
    target = desktop.Target("0xb", 21, "emacs", "variant")
    held = target
    shortcuts = []
    @contextmanager
    def selection(body):
        yield
    def send(args, **_):
        shortcuts.append(args[-1])
        return CompletedProcess(args, 0, b"ok", b"")
    monkeypatch.setattr(desktop, "focused_target", lambda: held)
    monkeypatch.setattr(desktop, "paste_selection", selection)
    monkeypatch.setattr(desktop.time, "sleep", lambda _: None)
    monkeypatch.setattr(desktop.subprocess, "run", send)
    desktop.paste_text("one", target)
    desktop.wait_for_clipboard()
    held = desktop.Target("0xb", 22, "emacs", "variant")
    with pytest.raises(desktop.PasteError, match="changed"):
        desktop.paste_text("two", target)
    assert shortcuts == ['hl.dsp.send_shortcut({mods="SHIFT",key="Insert",window="address:0xb"})']


@pytest.mark.parametrize("rule", [
    'command = "some shell string"', 'shortcut = \'CTRL+v",window="activewindow\'',
    'method = "emacs"\nserver = "../other"', 'method = "emacs"\ncommand = ["bogus"]',
])
def test_malformed_app_rules_are_rejected_before_delivery(tmp_path, monkeypatch, rule):
    from depose.domain import ProviderFailure
    configure(monkeypatch, tmp_path, '[dictation.paste.test]\n'+rule)
    with pytest.raises(ProviderFailure) as exc:
        settings.read()
    assert exc.value.problem.field == "dictation.paste"
