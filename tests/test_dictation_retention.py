"""Dictation retention keeps everything by default and removes only what an opt-in policy names."""
import json
import os
import threading
from datetime import datetime, timedelta, timezone

import pytest

from depose import intake_cli, settings
from depose.domain import ProviderFailure
from depose.intake_route import Routes
from depose.intake_store import History
from depose.recovery_editor import RecoveryEditor
from test_native_intake import control_socket, controller, drain

NOW = datetime(2026, 12, 19, 12, tzinfo=timezone.utc)


def routed(tmp_path, config_text):
    """A controller whose stamped policy comes from the config, as in the daemon."""
    config = tmp_path / "config.toml"
    config.write_text(config_text)
    service = controller(tmp_path)
    service.routes = Routes(tmp_path / "state", config=config)
    service.engine.transcribe = lambda audio, expose, **_: "dictated words"
    service.engine.model_status = lambda: {}
    return service


def deliver(service):
    identifier = service.start()["id"]
    service.stop()
    drain(service)
    return service.history.path / identifier


def test_an_unset_policy_keeps_delivered_audio_and_transcript(tmp_path):
    service = routed(tmp_path, "")
    take = deliver(service)
    service.close()
    assert (take / "audio.opus").is_file() and (take / "transcript.txt").read_text() == "dictated words"
    assert service.history.read(take.name).state == "dispatched"


def test_keep_history_false_removes_the_take_on_delivery(tmp_path):
    service = routed(tmp_path, "[dictation]\nkeep_history = false\n")
    take = deliver(service)
    service.close()
    assert not take.exists() and service.history.ids() == []


def test_audio_after_paste_keeps_the_transcript_and_metadata(tmp_path):
    service = routed(tmp_path, '[dictation.retention]\naudio = "after_paste"\ntranscript = "forever"\n')
    take = deliver(service)
    service.close()
    assert not (take / "audio.opus").exists()
    assert (take / "transcript.txt").read_text() == "dictated words" and (take / "state.json").is_file()
    saved = service.history.read(take.name)
    assert saved.state == "dispatched" and datetime.fromisoformat(saved.delivered_at).tzinfo is not None


def _take(history, state, *, delivered_days=None, text="words"):
    take = history.new(True)
    take.audio.write_bytes(b"opus")
    take.save_text(text)
    delivered = (NOW - timedelta(days=delivered_days)).isoformat() if delivered_days is not None else ""
    return take.update(state=state, delivered_at=delivered)


def test_an_audio_window_sweeps_only_takes_delivered_before_it(tmp_path):
    history = History(tmp_path / "takes")
    old, recent = (_take(history, "dispatched", delivered_days=days) for days in (31, 29))
    legacy = _take(history, "dispatched")
    untouched = [_take(history, state, delivered_days=400) for state in ("failed", "ready", "interrupted")]
    history.sweep(settings.Retention(audio="30d"), NOW)
    assert not old.audio.exists() and old.text() == "words" and history.read(old.id).state == "dispatched"
    assert recent.audio.exists() and legacy.audio.exists()
    assert all(take.audio.exists() and take.text() == "words" for take in untouched)
    history.sweep(settings.Retention(audio="30d", transcript="30d"), NOW)
    assert not old.path.exists() and recent.path.exists()


def test_a_voice_note_window_sweeps_only_older_ogg_files(tmp_path):
    history = History(tmp_path / "takes")
    notes = tmp_path / "voice-notes"
    notes.mkdir()
    files = {name: notes / name for name in ("old.ogg", "new.ogg", "old.txt")}
    for name, path in files.items():
        path.write_bytes(b"x")
        stamp = (NOW - timedelta(days=8 if name.startswith("old") else 6)).timestamp()
        os.utime(path, (stamp, stamp))
    history.sweep(settings.Retention(voice_notes="7d"), NOW)
    assert sorted(path.name for path in notes.iterdir()) == ["new.ogg", "old.txt"]
    History(tmp_path / "elsewhere" / "takes").sweep(settings.Retention(voice_notes="7d"), NOW)


@pytest.mark.parametrize(("text", "match"), [
    ('[dictation.retention]\nvoice_notes = "after_paste"\n', "dictation.retention.voice_notes"),
    ('[dictation.retention]\naudio = "3651d"\n', "dictation.retention.audio"),
    ('[dictation]\nkeep_history = true\n[dictation.retention]\naudio = "30d"\n', "not both"),
])
def test_invalid_retention_settings_are_refused(tmp_path, text, match):
    config = tmp_path / "config.toml"
    config.write_text(text)
    with pytest.raises(ProviderFailure, match=match):
        settings.read(config)


def test_retention_settings_resolve_the_table_and_the_legacy_alias(tmp_path):
    config = tmp_path / "config.toml"
    config.write_text('[dictation.retention]\naudio = "30d"\ntranscript = "after_paste"\nvoice_notes = "7d"\n')
    assert settings.read(config).dictation_retention == settings.Retention("30d", "after_paste", "7d")
    config.write_text("[dictation]\nkeep_history = false\n")
    assert settings.read(config).dictation_retention == settings.Retention("after_paste", "after_paste")
    config.write_text("")
    assert settings.read(config).dictation_retention == settings.Retention()


@pytest.mark.parametrize(("keep", "kinds"), [(True, ()), (False, ("after_paste", "after_paste"))])
def test_a_take_recorded_with_only_a_keep_flag_still_reads(tmp_path, keep, kinds):
    retention = settings.Retention(*kinds)
    history = History(tmp_path / "takes")
    take = history.new(True)
    (take.path / "state.json").write_text(json.dumps(
        {"state": "dispatched", "keep": keep, "exposed": False, "issue": "", "paste_on_text": False}))
    saved = history.read(take.id)
    assert saved.retention == retention and saved.keep is keep and saved.delivered_at == ""
    history.recover()
    assert take.path.exists() is keep


def test_delete_refuses_an_active_take_and_removes_a_delivered_one(tmp_path, monkeypatch, capsys):
    service = controller(tmp_path)
    delivered = deliver(service)
    queued = service.history.new(True).update(state="queued")
    with control_socket(monkeypatch, service):
        active = service.start()["id"]
        for identifier in (active, queued.id):
            assert intake_cli.main(["delete", identifier]) == 1
            assert "finish" in capsys.readouterr().err
        assert intake_cli.main(["delete", delivered.name]) == 0
        assert json.loads(capsys.readouterr().out) == {"id": delivered.name, "state": "deleted"}
        service.stop()
        drain(service)
    assert not delivered.exists() and queued.path.exists() and (service.history.path / active).exists()


def test_the_recovery_editor_deletes_on_a_second_press(tmp_path):
    service = controller(tmp_path)
    take = deliver(service)
    ui = RecoveryEditor(service, 1)

    def click(key):
        ui.view()
        assert key in ui.buttons
        ui.event(dict(epoch=ui.epoch, action="click", id=key))

    click("row:0")
    click("delete")
    assert "Press again to delete" in str(ui.view()) and take.exists()
    click("delete")
    assert not take.exists() and ui.panel == "recent" and not ui.rows
    service.close()


def test_status_reports_the_policy_and_the_space_used(tmp_path):
    service = controller(tmp_path)
    service.keep = lambda: settings.Retention(audio="30d")
    take = deliver(service)
    retention = service.status()["retention"]
    service.close()
    used = sum(path.stat().st_size for path in take.iterdir())
    assert retention == {"audio": "30d", "transcript": "forever", "voice_notes": "forever",
                         "dictation_bytes": used, "voice_notes_bytes": 0}


def test_the_daemon_sweeps_at_start_and_after_each_interval_despite_a_failure():
    calls, stopped = [], threading.Event()

    class Store:
        def sweep(self, policy, now):
            calls.append((policy, now.tzinfo))
            if len(calls) == 1:
                raise OSError("synthetic")
            stopped.set()

    intake_cli.sweep_retention(Store(), lambda: "policy", stopped, interval=0)
    assert calls == [("policy", timezone.utc)] * 2
    assert intake_cli.SWEEP_INTERVAL == 24 * 60 * 60
