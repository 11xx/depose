"""Text-only reinsertion through the dictation CLI and its real control socket."""
import json
import threading

import pytest

from depose import intake_cli
from depose.intake_client import IntakeError
from depose.intake_desktop import PasteError
from test_native_intake import control_socket, controller, drain


def record(service, text):
    service.engine.result = text
    identifier = service.start()["id"]
    service.stop()
    drain(service)
    return identifier


@pytest.mark.parametrize("keep", [False, True], ids=["memory", "retained"])
def test_reinsert_exact_latest_text_across_service_lifetimes(tmp_path, monkeypatch, capsys, keep):
    original = "  First line.\r\nSecond line — é.  \n"
    service = controller(tmp_path, keep=keep)
    pasted = []
    service.paste = lambda text, target: pasted.append((text, target))

    with control_socket(monkeypatch, service):
        identifier = record(service, original)
        empty = record(service, " \t")
        assert service.history.read(empty).text() is None
        assert (identifier in service.history.ids()) is keep
        service.focus = lambda: "another editor"
        service.salvage = service.engine.transcribe = forbid_audio
        assert intake_cli.main(["paste"]) == 0
        assert json.loads(capsys.readouterr().out) == {"id": identifier, "state": "queued"}
        drain(service)

    assert pasted == [(original, "original"), (original, "another editor")]
    assert (identifier in service.history.ids()) is keep

    restarted = controller(tmp_path, keep=keep)
    restarted.history.recover()
    restarted.salvage = restarted.engine.transcribe = forbid_audio
    restarted.paste = lambda text, target: pasted.append((text, target))
    with control_socket(monkeypatch, restarted):
        assert intake_cli.main(["paste"]) == (0 if keep else 1)
        response = capsys.readouterr()
        if keep:
            assert json.loads(response.out)["id"] == identifier
        else:
            assert "No transcript available" in response.err
        drain(restarted)
    assert pasted[2:] == ([(original, "original")] if keep else [])


def forbid_audio(*_args):
    pytest.fail("A paste command touched inference or audio recovery")


def test_reinsertion_orders_takes_by_original_id(tmp_path, monkeypatch):
    service = controller(tmp_path, keep=False)
    pasted = []
    service.paste = lambda text, target: pasted.append(text)
    with control_socket(monkeypatch, service):
        newer = record(service, "newer unarchived")
        older = "20000101T000000000000Z-0123456789ab"
        saved = service.history.new(True)
        saved.path.rename(saved.path.with_name(older))
        saved = service.history.read(older)
        saved.save_text("older retained")
        saved.update(state="ready")
        service.salvage = service.engine.transcribe = forbid_audio
        assert intake_cli.exchange({"action": "paste", "id": older})["id"] == older
        drain(service)
        assert intake_cli.exchange({"action": "paste"})["id"] == newer
        drain(service)
        service.keep = lambda: True
        service.engine.transcribe = lambda *_: "newest retained"
        newest = record(service, "unused")
        service.engine.transcribe = forbid_audio
        assert intake_cli.exchange({"action": "paste"})["id"] == newest
        drain(service)
    assert pasted == ["newer unarchived", "older retained", "newer unarchived",
                      "newest retained", "newest retained"]


@pytest.mark.parametrize("keep", [False, True], ids=["memory", "retained"])
def test_reinsert_checks_focus_and_refuses_ambiguous_or_overlapping_delivery(tmp_path, monkeypatch, keep):
    service = controller(tmp_path, keep=keep)
    entered, resume = threading.Event(), threading.Event()
    targets = []
    with control_socket(monkeypatch, service):
        identifier = record(service, "words")
        service.salvage = service.engine.transcribe = forbid_audio
        focus = "first editor"
        service.focus = lambda: focus

        def changed(text, target):
            targets.append(target)
            entered.set()
            assert resume.wait(3)
            if target != focus:
                raise PasteError("paste-focus-changed", "Focus changed")

        service.paste = changed
        assert intake_cli.exchange({"action": "paste"})["id"] == identifier
        try:
            assert entered.wait(3)
            focus = "second editor"
            assert intake_cli.exchange({"action": "status"})["pending"] == [identifier]
            with pytest.raises(IntakeError, match="Already processing"):
                intake_cli.exchange({"action": "paste"})
        finally:
            resume.set()
        drain(service)
        status = intake_cli.exchange({"action": "status"})
        assert status["last_paste"]["issue"] == "paste-focus-changed"
        assert targets == ["first editor"]

        if keep:
            with pytest.raises(IntakeError, match="already have been dispatched"):
                intake_cli.exchange({"action": "retry", "id": identifier})

        def unconfirmed(text, target):
            targets.append(target)
            raise PasteError("paste-unconfirmed", "Dispatch unconfirmed")

        service.paste = unconfirmed
        assert intake_cli.exchange({"action": "paste"})["id"] == identifier
        drain(service)
        assert targets == ["first editor", "second editor"]
        assert intake_cli.exchange({"action": "status"})["last_paste"]["issue"] == "paste-unconfirmed"
        service.paste = lambda text, target: targets.append(target)
        assert intake_cli.exchange({"action": "paste"})["id"] == identifier
        drain(service)
        assert targets == ["first editor", "second editor", "second editor"]
        if keep:
            with pytest.raises(IntakeError, match="already have been dispatched"):
                intake_cli.exchange({"action": "retry", "id": identifier})
            service.paste = lambda text, target: targets.append(target)
            assert intake_cli.exchange({"action": "paste", "id": identifier})["id"] == identifier
            drain(service)
            assert targets[-1] == "second editor"


def test_reinsert_after_restart_requires_an_explicit_request_for_a_potentially_inserted_take(tmp_path, monkeypatch):
    service = controller(tmp_path)
    older = service.history.new(True)
    older.save_text("older")
    older.delivered()
    newer = service.history.new(False)
    newer.save_text("may have reached the editor")
    newer.update(state="processing")
    service.close()

    restarted = controller(tmp_path)
    restarted.history.recover()
    restarted.salvage = restarted.engine.transcribe = forbid_audio
    pasted = []
    restarted.paste = lambda text, target: pasted.append(text)
    with control_socket(monkeypatch, restarted):
        assert not pasted
        assert intake_cli.exchange({"action": "paste"})["id"] == newer.id
        drain(restarted)
        assert intake_cli.exchange({"action": "paste"})["id"] == newer.id
        drain(restarted)
    assert pasted == ["may have reached the editor"] * 2
    assert restarted.history.ids() == [older.id]


@pytest.mark.parametrize("explicit", [False, True], ids=["last", "by-id"])
def test_text_only_paste_does_not_recover_audio_when_queued_text_disappears(tmp_path, monkeypatch, explicit):
    service = controller(tmp_path)
    queued, resume = threading.Event(), threading.Event()
    audio_calls, pasted = [], []

    def hold_worker():
        queued.set()
        assert resume.wait(3)

    with control_socket(monkeypatch, service):
        take = service.history.read(record(service, "words to delete"))
        service.salvage = service.engine.transcribe = lambda *args: audio_calls.append(args)
        service.paste = lambda *args: pasted.append(args)
        service.processing.submit(hold_worker)
        try:
            assert queued.wait(3)
            command = {"action": "paste"}
            if explicit:
                command["id"] = take.id
            assert intake_cli.exchange(command)["id"] == take.id
            (take.path / "transcript.txt").unlink()
        finally:
            resume.set()
        drain(service)
        assert not audio_calls and not pasted
        assert intake_cli.exchange({"action": "status"})["last_paste"] == {
            "id": take.id, "state": "failed", "issue": "transcript-unavailable"}
        assert service.history.read(take.id).state == "dispatched"
        assert take.audio.exists()
