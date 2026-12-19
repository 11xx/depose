"""Desktop controls, local custody, and repeat-safe delivery with an isolated socket."""
import json
import os
import socket
import threading
from contextlib import contextmanager

import pytest

from depose import intake_cli, intake_client, intake_desktop, settings
from depose.intake_controller import Controller, IntakeError
from depose.intake_store import History


class Capture:
    def __init__(self, path, on_level, on_error):
        self.path = path

    def start(self):
        self.path.write_bytes(b"synthetic capture")
        self.path.chmod(0o600)

    def finish(self):
        return self.path


class Engine:
    def __init__(self):
        self.calls = []
        self.result = "dictated words"

    def transcribe(self, path, mark_exposed):
        mark_exposed()
        self.calls.append(path)
        assert path.exists()
        return self.result

    def close(self):
        pass


class Indicator:
    def update(self, *args, **fields):
        pass

    def close(self):
        pass


def controller(tmp, *, keep=True):
    return Controller(History(tmp / "takes"), Capture, lambda path: path, Engine(), Indicator(),
                      lambda: "original", lambda text, target: None, lambda: keep)


def drain(service):
    service.processing.submit(lambda: None).result(timeout=5)


@contextmanager
def control_socket(monkeypatch, service):
    # Linux abstract sockets keep pytest's temporary directory length out of sockaddr_un.
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(service.history.path.parent))
    name = "\0depose-intake-" + os.urandom(12).hex()
    monkeypatch.setattr(intake_client, "socket_path", lambda: name)
    with socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as listener:
        listener.bind(name)
        listener.listen()
        read, write = socket.socketpair()
        with read, write:
            thread = threading.Thread(target=intake_cli.serve, args=(listener, service, read))
            thread.start()
            try:
                yield
            finally:
                write.send(b"x")
                thread.join(4)
                assert not thread.is_alive()
                service.close()


def test_controls_queue_new_capture_while_an_earlier_take_transcribes(tmp_path, monkeypatch, capsys):
    service = controller(tmp_path)
    entered, resume = threading.Event(), threading.Event()
    transcribe = service.engine.transcribe
    delivered = []

    def blocked(path, mark_exposed):
        entered.set()
        assert resume.wait(4)
        return transcribe(path, mark_exposed)

    service.engine.transcribe = blocked
    service.paste = lambda text, target: delivered.append((text, target))
    with control_socket(monkeypatch, service):
        assert intake_cli.main(["start"]) == 0
        a = json.loads(capsys.readouterr().out)["id"]
        assert intake_cli.exchange({"action": "start"})["id"] == a
        assert intake_cli.exchange({"action": "stop"})["id"] == a
        assert entered.wait(3)
        b = intake_cli.exchange({"action": "start"})["id"]
        assert a != b and intake_cli.exchange({"action": "status"})["recording"] == b
        assert intake_cli.exchange({"action": "stop"})["id"] == b
        resume.set()
        drain(service)
    assert [t for t, _ in delivered] == ["dictated words"] * 2
    for identifier in (a, b):
        take = service.history.read(identifier)
        assert take.state == "dispatched" and take.exposed and take.text() == "dictated words"
        assert take.audio.read_bytes() == b"synthetic capture"
        assert (take.path.stat().st_mode & 0o777) == 0o700
        assert ((take.path / "transcript.txt").stat().st_mode & 0o777) == 0o600


def test_empty_audio_and_failed_delivery_remain_recoverable_without_duplicate_spend(tmp_path):
    service = controller(tmp_path)
    service.engine.result = " "
    identifier = service.start()["id"]
    service.stop()
    drain(service)
    take = service.history.read(identifier)
    assert take.state == "failed" and take.exposed and take.audio.exists() and take.text() is None
    with pytest.raises(IntakeError, match="charge"):
        service.submit(identifier, paste_only=False, accept_charge=False)
    service.engine.result = "recovered"
    service.paste = lambda *_: (_ for _ in ()).throw(RuntimeError("focus changed"))
    service.submit(identifier, paste_only=False, accept_charge=True)
    drain(service)
    take = service.history.read(identifier)
    assert take.text() == "recovered" and take.state == "ready"
    service.close()

    restarted = controller(tmp_path)
    restarted.submit(identifier, paste_only=True, accept_charge=False)
    drain(restarted)
    assert not restarted.engine.calls and restarted.history.read(identifier).state == "dispatched"
    with pytest.raises(IntakeError, match="paste"):
        restarted.submit(identifier, paste_only=False, accept_charge=False)
    restarted.close()


def test_salvage_transcribes_only_the_playable_copy_and_preserves_interrupted_original(tmp_path):
    service = controller(tmp_path)
    identifier = service.start()["id"]
    service.close()
    restarted = controller(tmp_path)
    take = restarted.history.read(identifier)
    assert take.state == "interrupted" and take.audio.exists()
    recovered = take.audio.with_suffix(".recovered.ogg")
    recovered.write_bytes(b"playable")
    restarted.salvage = lambda _: recovered
    restarted.submit(identifier, paste_only=False, accept_charge=False)
    drain(restarted)
    assert restarted.engine.calls == [recovered] and take.audio.exists()
    restarted.close()


def test_unarchived_take_retires_only_after_delivery_and_configuration_is_boolean(tmp_path):
    service = controller(tmp_path, keep=False)
    identifier = service.start()["id"]
    service.stop()
    drain(service)
    assert service.history.ids() == [] and service.engine.calls[0].parent.name == identifier
    service.close()
    path = tmp_path / "config.toml"
    path.write_text("[dictation]\nkeep_history=true\n")
    assert settings.read(path).dictation_retention == settings.Retention()
    path.write_text('[dictation]\nkeep_history="yes"\n')
    with pytest.raises(Exception, match="keep_history"):
        settings.read(path)


def test_changed_focus_refuses_before_reading_or_changing_the_clipboard(monkeypatch):
    monkeypatch.setattr(intake_desktop, "focused_target", lambda: None)
    monkeypatch.setattr(intake_desktop, "paste_selection", lambda *_: pytest.fail("clipboard accessed"))
    with pytest.raises(RuntimeError, match="changed"):
        intake_desktop.paste_text("private text", intake_desktop.Target("0x123", 1, "editor"))


def test_crash_states_offer_recovery_without_resending_or_repasting(tmp_path):
    history = History(tmp_path / "takes")
    active = history.new(True)
    processing = history.new(True).update(state="processing", exposed=True)
    anchored = history.new(True).update(state="pasting", exposed=True)
    anchored.save_text("saved words")
    history.recover()
    assert history.read(active.id).state == "interrupted"
    assert history.read(processing.id).exposed and history.read(processing.id).state == "interrupted"
    assert history.read(anchored.id).issue == "paste-unconfirmed" and anchored.text() == "saved words"


def test_a_late_keydown_cannot_open_the_microphone_after_keyup(tmp_path):
    service = controller(tmp_path)
    service.key("stop", 123)
    assert service.key("start", 122)["state"] == "idle"
    assert service.key("start", 123)["state"] == "idle"
    assert not service.history.ids()
    identifier = service.key("start", 130)["id"]
    assert service.key("stop", 128)["recording"] == identifier
    assert service.key("stop", 131)["id"] == identifier
    service.close()


def test_paste_addresses_only_original_window(monkeypatch):
    from subprocess import CompletedProcess

    target = intake_desktop.Target("0x123", 42, "com.mitchellh.ghostty")
    writes, shortcuts = [], []
    @contextmanager
    def selection(body):
        writes.append(body)
        yield

    def command(argv, **kwargs):
        assert argv[:2] == ["hyprctl", "dispatch"]
        shortcuts.append(argv[-1])
        return CompletedProcess(argv, 0, b"ok", b"")

    monkeypatch.setattr(intake_desktop, "focused_target", lambda: target)
    monkeypatch.setattr(intake_desktop, "paste_selection", selection)
    monkeypatch.setattr(intake_desktop.time, "sleep", lambda _: None)
    monkeypatch.setattr(intake_desktop.subprocess, "run", command)
    intake_desktop.paste_text("private words", target)
    intake_desktop.wait_for_clipboard()
    assert writes == [b"private words"]
    assert len(shortcuts) == 1
    assert 'window="address:0x123"' in shortcuts[0] and 'mods="CTRL + SHIFT"' in shortcuts[0]
    assert "private words" not in shortcuts[0]


def test_next_dictation_waits_until_the_previous_clipboard_is_released(monkeypatch):
    target = intake_desktop.Target("0x123", 42, "editor")
    first_held, second_started, release = (threading.Event() for _ in range(3))
    events = []

    @contextmanager
    def selection(body):
        events.append(("borrow", body))
        yield
        if body == b"first":
            first_held.set()
            assert release.wait(3)
        events.append(("release", body))

    def second():
        second_started.set()
        intake_desktop.paste_text("second", target)

    monkeypatch.setattr(intake_desktop, "focused_target", lambda: target)
    monkeypatch.setattr(intake_desktop, "paste_selection", selection)
    monkeypatch.setattr(intake_desktop.time, "sleep", lambda _: None)
    monkeypatch.setattr(intake_desktop, "_dispatch", lambda *args: events.append(("paste", None)))
    intake_desktop.paste_text("first", target)
    assert first_held.wait(2) and intake_desktop._PASTE_LOCK.locked()
    other = threading.Thread(target=second)
    other.start()
    try:
        assert second_started.wait(2)
        assert events == [("borrow", b"first"), ("paste", None)]
    finally:
        release.set()
        other.join(3)
        intake_desktop.wait_for_clipboard()
    assert events == [
        ("borrow", b"first"), ("paste", None), ("release", b"first"),
        ("borrow", b"second"), ("paste", None), ("release", b"second"),
    ]


def test_saved_take_reports_delivery_cause_and_pastes_without_inference(tmp_path):
    service = controller(tmp_path)
    messages = []
    service.indicator.update = lambda _, **fields: messages.append(fields.get("text"))
    def changed(*_):
        raise intake_desktop.PasteError("paste-focus-changed", "Destination changed")
    service.paste = changed
    identifier = service.start()["id"]
    service.stop()
    drain(service)
    take = service.history.read(identifier)
    assert (take.state, take.issue, take.text()) == ("ready", "paste-focus-changed", "dictated words")
    assert messages[-1] == "Focus changed · transcript saved"
    service.paste = lambda *_: None
    service.submit(identifier, paste_only=True, accept_charge=False)
    drain(service)
    assert service.history.read(identifier).state == "dispatched" and len(service.engine.calls) == 1
    service.close()


def test_hotkey_client_reaches_the_socket_without_loading_transcription():
    import subprocess
    import sys
    probe = """
import os,sys
from unittest.mock import patch
from depose.cli import main
os.environ['DEPOSE_OPENROUTER_API_KEY'] = 'synthetic-key'
with patch('depose.intake_client.exchange', return_value={'state':'idle'}) as exchange:
    assert main(['dictation','start']) == 0
    assert exchange.call_args.args[0]['edge_tick'] > 0
assert 'DEPOSE_OPENROUTER_API_KEY' not in os.environ
assert 'depose.intake_controller' not in sys.modules
assert 'depose.engine' not in sys.modules
assert 'depose.keys' not in sys.modules
"""
    subprocess.run([sys.executable, "-c", probe], check=True)


def test_feedback_precedes_microphone_and_next_press_survives_a_slow_seal(tmp_path):
    service = controller(tmp_path)
    entered, finish, sampled = (threading.Event() for _ in range(3))
    states = []
    service.indicator.update = lambda state, **_: states.append(state)

    class SlowSeal(Capture):
        def start(self):
            assert states[-1] == "starting"
            super().start()

        def request_stop(self):
            sampled.set()

        def finish(self):
            entered.set()
            assert finish.wait(5)
            return super().finish()

    service.capture = SlowSeal
    a = service.start()["id"]
    service.stop()
    try:
        assert entered.wait(2) and sampled.is_set()
        b = service.start()["id"]
        assert a != b and service.status()["recording"] == b
        service.stop()
    finally:
        finish.set()
        service.close()
    assert [service.history.read(i).state for i in (a,b)] == ["dispatched", "dispatched"]


def test_saved_text_with_durable_paste_intent_requires_explicit_paste_after_restart(tmp_path):
    service = controller(tmp_path)
    take = service.history.new(True).update(state="processing", exposed=True)
    take.save_text("already offered to the window")
    service.history.recover()
    assert service.history.read(take.id).issue == "paste-unconfirmed"
    with pytest.raises(IntakeError, match="dispatched"):
        service.submit(take.id, paste_only=False, accept_charge=False)
    service.submit(take.id, paste_only=True, accept_charge=False)
    drain(service)
    assert service.history.read(take.id).state == "dispatched"
    assert service.engine.calls == []
    service.close()


def test_prior_capture_failure_cannot_cover_another_take_in_processing(tmp_path):
    from depose.intake_audio import CaptureError
    service = controller(tmp_path)
    states = []
    service.indicator.update = lambda state, **fields: states.append((state, fields.get("text")))
    fail = threading.Event()

    class Incomplete(Capture):
        def finish(self):
            assert fail.wait(5)
            raise CaptureError("synthetic fault", code="capture-encoder-failed")

    service.capture = Incomplete
    a = service.start()["id"]
    service.stop()
    try:
        service.capture = Capture
        b = service.start()["id"]
        service.stop()
    finally:
        fail.set()
        service.close()
    assert service.history.read(a).issue == "capture-encoder-failed"
    assert service.history.read(b).state == "dispatched"
    assert ("failed", "Encoder failed · inspect audio") not in states


def test_inference_worker_requires_exposure_ack_and_drains_metadata_after_delivery(tmp_path, monkeypatch):
    from depose import intake_worker, intake_engine, keys
    from depose.intake_engine import NativeTranscriptionError

    posts = []
    draining, release = threading.Event(), threading.Event()
    monkeypatch.setattr(keys, "_ONE_OFF", {})

    class Backend:
        warm_until = 0

        def transcribe(self, path, reserve):
            assert keys._ONE_OFF["openrouter"] == "synthetic-worker-key"
            for _ in range(2):
                try:
                    reserve()
                except Exception:
                    raise NativeTranscriptionError("exposure") from None
                posts.append(path)
            return "synthetic reading"

        def finish_metadata(self):
            draining.set()
            assert release.wait(3)

        def close(self):
            pass

    monkeypatch.setattr(intake_engine, "NativeEngine", Backend)
    parent, child = socket.socketpair()
    def run():
        with child, child.makefile("rwb") as stream:
            intake_worker.run(stream)
    thread = threading.Thread(target=run)
    thread.start()
    try:
        with parent, parent.makefile("rwb") as stream:
            intake_worker._send(stream, {"openrouter": "synthetic-worker-key"})
            for granted in (False, True):
                intake_worker._send(stream, {"path": str(tmp_path / "take.opus")})
                assert intake_worker._receive(stream) == {"reserve": True}
                intake_worker._send(stream, granted)
                if granted:
                    assert intake_worker._receive(stream) == {"reserve": True}
                    intake_worker._send(stream, True)
                    assert intake_worker._receive(stream) == {"text": "synthetic reading"}
                else:
                    assert intake_worker._receive(stream) == {"error": "exposure"} and not posts
        assert draining.wait(1) and len(posts) == 2
    finally:
        release.set()
        thread.join(3)
    assert not thread.is_alive()


def test_worker_forwards_credential_detail_over_socket(tmp_path, monkeypatch):
    from depose import intake_engine, intake_worker
    from depose.intake_engine import NativeTranscriptionError

    detail = {"backend": "openrouter", "reason": "store-locked", "store_kind": "pass",
              "store_label": "pass:ai-transcribe"}

    class LockedBackend:
        warm_until = 0

        def transcribe(self, path, reserve):
            raise NativeTranscriptionError("credential-store-locked", detail=detail)

        def finish_metadata(self):
            pass

        def close(self):
            pass

    monkeypatch.setattr(intake_engine, "NativeEngine", LockedBackend)
    parent, child = socket.socketpair()

    def run():
        with child, child.makefile("rwb") as stream:
            intake_worker.run(stream)

    thread = threading.Thread(target=run)
    thread.start()
    try:
        with parent, parent.makefile("rwb") as stream:
            intake_worker._send(stream, {})
            intake_worker._send(stream, {"path": str(tmp_path / "take.opus")})
            assert intake_worker._receive(stream) == {"error": "credential-store-locked", "detail": detail}
    finally:
        thread.join(3)
    assert not thread.is_alive()


def test_credential_store_locked_notifies_and_unlock_retry_delivers_to_original_window(tmp_path):
    from depose.intake_notify import CredentialNotifier
    from depose.intake_worker import WorkerError

    class FakeBus:
        def __init__(self, on_action, on_closed):
            self.on_action = on_action
            self.on_closed = on_closed
            self.supports_actions = True
            self.available = True
            self.next_id = 1
            self.sent = []
            self.closed = []

        def fileno(self):
            return -1

        def notify(self, **kwargs):
            nid = self.next_id
            self.next_id += 1
            self.sent.append((nid, kwargs))
            return nid

        def close_notification(self, nid):
            self.closed.append(nid)

        def process(self):
            pass

        def close(self):
            self.available = False

    holder = {}

    def make_bus(on_action, on_closed):
        bus = FakeBus(on_action, on_closed)
        holder["bus"] = bus
        return bus

    unlocked_backends = []
    retry_queued = threading.Event()
    detail = {"backend": "openrouter", "reason": "store-locked", "store_kind": "pass",
              "store_label": "pass:ai-transcribe"}

    def unlock_backend(name):
        unlocked_backends.append(name)

    notifier = CredentialNotifier(unlock_backend=unlock_backend, bus_factory=make_bus)
    service = controller(tmp_path)
    service.notifier = notifier

    def tracked_retry(take_id):
        queued = service.retry_after_unlock(take_id)
        retry_queued.set()
        return queued

    notifier.on_unlock_retry = tracked_retry
    messages, delivered = [], []
    service.indicator.update = lambda state, **fields: messages.append((state, fields.get("text")))
    service.paste = lambda text, target: delivered.append((text, target))
    focus_window = ["original-editor"]
    service.focus = lambda: focus_window[0]

    locked = [True]
    original_transcribe = service.engine.transcribe

    def flaky_transcribe(path, mark_exposed):
        if locked[0]:
            raise WorkerError("credential-store-locked", detail=detail)
        return original_transcribe(path, mark_exposed)

    service.engine.transcribe = flaky_transcribe
    try:
        identifier = service.start()["id"]
        service.stop()
        drain(service)
        notifier.process()

        take = service.history.read(identifier)
        assert (take.state, take.issue, take.exposed) == ("failed", "credential-store-locked", False)
        assert messages[-1] == ("failed", "GPG key locked · audio saved")
        bus = holder["bus"]
        assert len(bus.sent) == 1
        nid, notice = bus.sent[0]
        assert notice["summary"] == "Depose: GPG key locked"
        assert "pass:ai-transcribe" in notice["body"] and "depose key unlock openrouter" in notice["body"]
        assert notice["actions"] == [("unlock-retry", "Unlock & retry"), ("unlock", "Unlock only")]

        # Simulate clicking "Unlock & retry" after switching focus elsewhere; original target is preserved.
        locked[0] = False
        focus_window[0] = "other-window"
        bus.on_action(nid, "unlock-retry")
        assert retry_queued.wait(3)
        drain(service)
        notifier.process()

        assert unlocked_backends == ["openrouter"]
        assert delivered == [("dictated words", "original-editor")]
        assert service.history.read(identifier).state == "dispatched"
        assert nid in bus.closed
    finally:
        notifier.close()
        service.close()


def test_unlock_retry_notifies_when_focus_changed_and_handles_rejected_or_cancelled(tmp_path):
    from depose import keys
    from depose.intake_notify import CredentialNotifier, format_credential_notice
    from depose.intake_worker import WorkerError

    icon, summary, body, actions = format_credential_notice(
        "credential-rejected", {"backend": "openrouter", "http_status": 401})
    assert icon == "dialog-error" and summary == "Depose: Provider rejected key"
    assert "HTTP 401" in body and "depose key list --check" in body and actions == []

    icon, summary, body, actions = format_credential_notice(
        "credential-unavailable", {"backend": "openrouter", "reason": "absent"})
    assert summary == "Depose: Provider key missing" and "depose key set openrouter" in body and actions == []

    class FakeBus:
        def __init__(self, on_action, on_closed):
            self.on_action = on_action
            self.on_closed = on_closed
            self.supports_actions = True
            self.available = True
            self.sent = []

        def fileno(self):
            return -1

        def notify(self, **kwargs):
            nid = len(self.sent) + 1
            self.sent.append((nid, kwargs))
            return nid

        def close_notification(self, nid):
            pass

        def process(self):
            pass

        def close(self):
            self.available = False

    holder = {}
    cancel_once = [True]
    retry_queued = threading.Event()

    def unlock_backend(name):
        if cancel_once[0]:
            cancel_once[0] = False
            raise keys.KeyUnavailable(name, "store-locked", "still locked")

    notifier = CredentialNotifier(
        unlock_backend=unlock_backend,
        bus_factory=lambda a, c: holder.setdefault("bus", FakeBus(a, c)),
    )
    service = controller(tmp_path)
    service.notifier = notifier

    def tracked_retry(take_id):
        queued = service.retry_after_unlock(take_id)
        retry_queued.set()
        return queued

    notifier.on_unlock_retry = tracked_retry
    messages = []
    service.indicator.update = lambda state, **fields: messages.append((state, fields.get("text")))
    locked = [True]
    original_transcribe = service.engine.transcribe
    detail = {"backend": "openrouter", "reason": "store-locked", "store_kind": "secret-service",
              "store_label": "secret-service"}

    def flaky_transcribe(path, mark_exposed):
        if locked[0]:
            raise WorkerError("credential-store-locked", detail=detail)
        return original_transcribe(path, mark_exposed)

    service.engine.transcribe = flaky_transcribe
    service.paste = lambda *_: (_ for _ in ()).throw(intake_desktop.PasteError("paste-focus-changed", "changed"))
    try:
        identifier = service.start()["id"]
        service.stop()
        drain(service)
        notifier.process()
        assert messages[-1] == ("failed", "Keyring locked · audio saved")

        bus = holder["bus"]
        first_id = bus.sent[-1][0]
        # Cancelled unlock re-posts a retryable notice.
        bus.on_action(first_id, "unlock-retry")
        deadline = threading.Event()
        for _ in range(300):
            notifier.process()
            if len(bus.sent) >= 2 and not notifier._unlocking:
                break
            deadline.wait(0.01)
        assert bus.sent[-1][1]["summary"] == "Depose: Key store still locked"

        # Second attempt succeeds, transcribes, saves transcript, and notifies because focus changed.
        locked[0] = False
        bus.on_action(bus.sent[-1][0], "unlock-retry")
        assert retry_queued.wait(3)
        drain(service)
        notifier.process()
        take = service.history.read(identifier)
        assert (take.state, take.issue, take.text()) == ("ready", "paste-focus-changed", "dictated words")
        assert any(notice["summary"] == "Depose: Transcript ready to paste" for _, notice in bus.sent)
    finally:
        notifier.close()
        service.close()


@pytest.mark.parametrize("backend,store,reason,label", [
    ("openai", "pass", "store-locked", "GPG locked"),
    ("elevenlabs", "secret-service", "store-locked", "Keyring locked"),
    ("openai", "command", "store-timeout", "Store timed out"),
    (None, "pass", "store-locked", "GPG locked"),
    ("unsupported", "secret-service", "store-locked", "Keyring locked"),
])
def test_live_unlock_hints_target_only_the_reported_provider(backend, store, reason, label):
    from depose.intake_controller import _credential_pill_text
    from depose.intake_notify import format_credential_notice

    info = {"live": True, "backend": backend, "reason": reason, "store_kind": store}
    issue = "credential-store-locked"
    pill = _credential_pill_text(issue, info)
    _, _, body, actions = format_credential_notice(issue, info)
    assert label in pill and len(pill.split()) <= 8
    assert "openrouter" not in (pill + body).lower()
    if backend in ("openai", "elevenlabs"):
        command = f"depose key unlock {backend}"
        assert pill.endswith(command) and body.endswith(command)
        assert [key for key, _ in actions] == ["unlock"]
    else:
        assert "unsupported" not in pill + body and "depose key unlock" not in pill + body
        assert "depose key list" in pill and "depose key list" in body and not actions
