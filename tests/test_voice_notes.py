"""Voice-note export, conversion, file clipboard bodies and file delivery without a desktop."""
import errno
import json
import os
import re
import stat
import subprocess
import sys
import wave
from contextlib import contextmanager

import pytest

from depose import intake_desktop as desktop
from depose.intake_cli import main
from depose.intake_clipboard import file_bodies
from depose.intake_store import History
from depose.intake_voice_notes import export

NOTE = re.compile(r"\d{4}-\d\d-\d\dT\d\d-\d\d-\d\d-[0-9a-f]{12}\.ogg")


def _opus(path):
    subprocess.run(["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-f", "lavfi",
                    "-i", "sine=frequency=440:duration=0.3:sample_rate=48000", "-ac", "1",
                    "-c:a", "libopus", "-b:a", "24k", "-f", "ogg", "-y", str(path)], check=True, timeout=30)


def _take(history, audio=b"OggS synthetic take"):
    take = history.new(True)
    if audio is not None:
        (take.path / "audio.opus").write_bytes(audio)
    return take


def test_export_links_the_take_audio_under_a_local_time_name(tmp_path):
    take = _take(History(tmp_path / "dictation"))
    root = tmp_path / "voice-notes"
    note = export(take.audio, take.id, root=root)
    assert note.parent == root and NOTE.fullmatch(note.name)
    assert note.name.endswith(take.id[-12:] + ".ogg")
    assert os.stat(note).st_ino == os.stat(take.audio).st_ino
    assert stat.S_IMODE(os.stat(root).st_mode) == 0o700
    assert export(take.audio, take.id, root=root) == note
    assert os.listdir(root) == [note.name]


def test_export_copies_privately_when_the_filesystem_refuses_a_link(tmp_path, monkeypatch):
    take = _take(History(tmp_path / "dictation"))

    def refused(*args, **kwargs):
        raise OSError(errno.EXDEV, "Invalid cross-device link")

    monkeypatch.setattr(os, "link", refused)
    note = export(take.audio, take.id, root=tmp_path / "notes")
    info = os.stat(note)
    assert NOTE.fullmatch(note.name) and info.st_ino != os.stat(take.audio).st_ino
    assert stat.S_IMODE(info.st_mode) == 0o600 and note.read_bytes() == take.audio.read_bytes()
    assert export(take.audio, take.id, root=tmp_path / "notes") == note
    assert os.listdir(tmp_path / "notes") == [note.name]


def test_export_refuses_a_missing_or_empty_recording(tmp_path):
    history = History(tmp_path / "dictation")
    missing = _take(history, audio=None)
    with pytest.raises(ValueError, match="no audio"):
        export(missing.audio, missing.id, root=tmp_path / "notes")
    empty = _take(history, audio=b"")
    with pytest.raises(ValueError, match="no audio"):
        export(empty.audio, empty.id, root=tmp_path / "notes")
    assert not (tmp_path / "notes").exists()


def test_export_command_prints_the_newest_take_with_audio_and_converts_to_wav(tmp_path, capsys):
    history = History()
    take = _take(history, audio=None)
    _opus(take.audio)
    _take(history, audio=None)
    assert main(["export", "last"]) == 0
    printed = capsys.readouterr().out.strip()
    assert printed == str(history.voice_notes / NOTE.fullmatch(printed.rsplit("/", 1)[1]).group())
    assert printed.endswith(take.id[-12:] + ".ogg") and os.path.samefile(printed, take.audio)

    assert main(["export", take.id, "--format", "wav", "--to", str(tmp_path / "out")]) == 0
    converted = capsys.readouterr().out.strip()
    assert converted == str(tmp_path / "out" / (printed.rsplit("/", 1)[1][:-4] + ".wav"))
    with open(converted, "rb") as stream:
        assert stream.read(12)[8:] == b"WAVE"
    with wave.open(converted) as audio:
        assert (audio.getnchannels(), audio.getframerate(), audio.getsampwidth()) == (1, 16000, 2)
    assert [name for name in os.listdir(tmp_path / "out") if name.startswith(".")] == []


def test_export_command_refuses_a_take_without_audio(capsys):
    history = History()
    take = _take(history, audio=None)
    assert main(["export", take.id]) == 1
    assert "has no audio" in capsys.readouterr().err
    assert main(["export", "last"]) == 1
    assert "No saved take has audio" in capsys.readouterr().err
    assert not history.voice_notes.exists()


def test_file_bodies_percent_encode_the_uri_and_keep_the_path_text():
    uri, gnome, text = file_bodies("/tmp/voice notes/ä#1~x.ogg")
    assert uri == b"file:///tmp/voice%20notes/%C3%A4%231~x.ogg\r\n"
    assert gnome == b"copy\nfile:///tmp/voice%20notes/%C3%A4%231~x.ogg"
    assert text == "/tmp/voice notes/ä#1~x.ogg".encode()


def _configure(monkeypatch, directory, text):
    config = directory / "config" / "depose"
    config.mkdir(parents=True)
    (config / "config.toml").write_text(text)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(config.parent))


def test_paste_file_inserts_the_path_text_for_emacs_and_commands(tmp_path, monkeypatch):
    from depose import intake_emacs

    out = tmp_path / "received.json"
    helper = tmp_path / "insert.py"
    helper.write_text("import json,sys\nfrom pathlib import Path\n"
                      "Path(sys.argv[1]).write_text(json.dumps(sys.stdin.buffer.read().decode()))")
    argv = [sys.executable, str(helper), str(out)]
    _configure(monkeypatch, tmp_path, '[dictation.paste."Notes"]\ncommand = ' + json.dumps(argv) + '\n')
    inserted = []
    monkeypatch.setattr(intake_emacs, "insert_text", lambda text, *_, **__: inserted.append(text))
    monkeypatch.setattr(desktop, "paste_selection", lambda *_: pytest.fail("text clipboard touched"))
    monkeypatch.setattr(desktop, "paste_file_selection", lambda *_: pytest.fail("file clipboard touched"))
    note = tmp_path / "voice notes" / "2026-12-18T22-38-20-0123456789ab.ogg"

    target = desktop.Target("0xa1", 42, "Emacs")
    monkeypatch.setattr(desktop, "focused_target", lambda: target)
    desktop.paste_file(note, target)
    assert inserted == [str(note)]

    target = desktop.Target("0xa2", 43, "Notes")
    desktop.paste_file(note, target)
    assert json.loads(out.read_text()) == str(note)


def test_paste_file_offers_the_file_selection_to_shortcut_applications(tmp_path, monkeypatch):
    _configure(monkeypatch, tmp_path, "")
    target = desktop.Target("0xb1", 44, "com.mitchellh.ghostty")
    borrowed, dispatched = [], []

    @contextmanager
    def selection(path):
        borrowed.append(path)
        yield

    monkeypatch.setattr(desktop, "focused_target", lambda: target)
    monkeypatch.setattr(desktop, "paste_selection", lambda *_: pytest.fail("text clipboard touched"))
    monkeypatch.setattr(desktop, "paste_file_selection", selection)
    monkeypatch.setattr(desktop, "_dispatch", lambda *args: dispatched.append(args))
    monkeypatch.setattr(desktop.time, "sleep", lambda _: None)
    desktop.paste_file(tmp_path / "note.ogg", target)
    desktop.wait_for_clipboard()
    assert borrowed == [str(tmp_path / "note.ogg")]
    assert dispatched[0][0] == target and dispatched[0][1].mods == "CTRL + SHIFT"
