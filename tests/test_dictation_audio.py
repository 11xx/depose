"""Audio-note takes: no upload, an exported file pasted as audio, and an optional local transcript."""
import threading
from collections import namedtuple
from types import SimpleNamespace

import pytest

from depose import settings
from depose.intake_controller import Controller
from depose.intake_store import History

Trigger = namedtuple("Trigger", "mode tap_ms latched_silence_stop_seconds")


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

    def transcribe(self, path, mark_exposed, **options):
        self.calls.append(options)
        return "local words"

    def model_status(self):
        return {"state": "unloaded"}

    def close(self):
        pass


class Indicator:
    def __init__(self):
        self.texts = []

    def update(self, state, **fields):
        if "text" in fields:
            self.texts.append(fields["text"])

    def close(self):
        pass


class Routes:
    def __init__(self, network=False, installed=True):
        self.route = SimpleNamespace(network_eligible=network, setup="fast", pinned_route="local:fixture")
        self.installed = installed

    def current(self):
        from depose.intake_client import IntakeError

        raise IntakeError("No configured file route in this fixture")

    def show(self):
        return {}

    def fast(self):
        from depose.intake_client import IntakeError

        if not self.installed:
            raise IntakeError("Fast dictation requires a pinned local setup")
        return self.route, True


_OPEN = []


@pytest.fixture(autouse=True)
def _close_recorders():
    yield
    while _OPEN:
        service = _OPEN.pop()
        if service.active:
            service.stop()
        service.close()


def recorder(tmp, *, transcript="off", allowed=True, routes=None):
    events = []
    service = Controller(History(tmp / "takes"), Capture, lambda path: path, Engine(), Indicator(),
                         lambda: "original", lambda text, target: events.append(("text", text, target)),
                         lambda: True)
    service.trigger = lambda: Trigger("auto", 300, 90)
    service.tick_hz = 100
    service.audio_transcript = lambda: transcript
    service.transcript_allowed = lambda target: allowed
    service.export_audio = lambda take: events.append(("export", take.id)) or tmp / f"{take.id[-12:]}.ogg"
    service.paste_file = lambda path, target: events.append(("file", path.name, target))
    service.events = events
    _OPEN.append(service)
    if routes is not None:
        # Only the fast-route lookup is consulted for an audio note's transcript.
        service.routes = routes
    return service


def drain(service):
    service.processing.submit(lambda: None).result(timeout=5)


def test_start_audio_take_is_exported_and_pasted_without_any_engine_call(tmp_path):
    service = recorder(tmp_path)
    identifier = service.key("start-audio", 100)["id"]
    assert service.status()["audio"] is True
    service.key("stop", 160)
    drain(service)
    take = service.history.read(identifier)
    assert service.engine.calls == [] and not take.exposed
    assert service.events == [("export", identifier), ("file", f"{identifier[-12:]}.ogg", "original")]
    assert take.state == "dispatched" and take.output == "audio" and not take.text()
    assert "Audio note" in service.indicator.texts and service.indicator.texts[-1] == "Audio attached"


def test_switching_a_held_take_to_audio_skips_transcription(tmp_path):
    service = recorder(tmp_path)
    identifier = service.key("start", 100)["id"]
    assert service.key("audio", 120)["audio"] is True
    service.key("stop", 160)
    drain(service)
    assert service.engine.calls == [] and [event[0] for event in service.events] == ["export", "file"]
    assert service.history.read(identifier).describe()["output"] == "audio"


def test_a_late_audio_edge_applies_only_before_the_upload_begins(tmp_path):
    service = recorder(tmp_path)
    gate = threading.Event()
    service.processing.submit(gate.wait, 5)
    first = service.key("start", 100)["id"]
    service.key("stop", 160)
    assert service.key("audio", 130) == {"id": first, "state": "audio"}
    gate.set()
    drain(service)
    assert service.engine.calls == [] and service.history.read(first).output == "audio"

    second = service.key("start", 300)["id"]
    service.key("stop", 360)
    drain(service)
    assert service.key("audio", 330)["state"] == "idle"
    take = service.history.read(second)
    assert take.output == "text" and len(service.engine.calls) == 1


def test_local_transcript_follows_the_audio_on_a_local_route_only(tmp_path):
    service = recorder(tmp_path, transcript="local", routes=Routes())
    identifier = service.key("start-audio", 100)["id"]
    service.key("stop", 160)
    drain(service)
    assert [event[0] for event in service.events] == ["export", "file", "text"]
    assert service.events[-1][1] == "local words" and service.history.read(identifier).text() == "local words"
    assert service.engine.calls[0]["routing"].network_eligible is False
    assert not service.history.read(identifier).exposed

    remote = recorder(tmp_path / "remote", transcript="local", routes=Routes(network=True))
    remote.key("start-audio", 100)
    remote.key("stop", 160)
    drain(remote)
    assert remote.engine.calls == [] and [event[0] for event in remote.events] == ["export", "file"]
    assert remote.indicator.texts[-1] == "Audio attached · no local model"


def test_local_transcript_is_skipped_where_the_destination_refuses_it(tmp_path):
    service = recorder(tmp_path, transcript="local", allowed=False, routes=Routes())
    service.key("start-audio", 100)
    service.key("stop", 160)
    drain(service)
    assert service.engine.calls == [] and [event[0] for event in service.events] == ["export", "file"]


def test_a_failed_export_keeps_the_recording_for_recovery(tmp_path):
    service = recorder(tmp_path)

    def refuse(take):
        raise OSError("disk full")

    service.export_audio = refuse
    identifier = service.key("start-audio", 100)["id"]
    service.key("stop", 160)
    drain(service)
    take = service.history.read(identifier)
    assert take.state == "failed" and take.issue == "audio-export-failed" and take.audio.exists()
    assert service.events == [] and service.engine.calls == []


def test_audio_transcript_setting_is_validated(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text('[dictation]\naudio_transcript = "cloud"\n')
    with pytest.raises(Exception, match="audio_transcript"):
        settings.read(path)
    path.write_text('[dictation]\naudio_transcript = "off"\n')
    assert settings.read(path).dictation_audio_transcript == "off"
    path.write_text("")
    assert settings.read(path).dictation_audio_transcript == "local"


def test_an_audio_take_is_exported_as_a_linked_ogg_voice_note(tmp_path):
    service = recorder(tmp_path)
    service.export_audio = None
    identifier = service.key("start-audio", 100)["id"]
    service.key("stop", 160)
    drain(service)
    (kind, name, target), = [event for event in service.events if event[0] == "file"]
    note = service.history.voice_notes / name
    assert name.endswith(f"-{identifier[-12:]}.ogg") and target == "original"
    assert note.stat().st_ino == service.history.read(identifier).audio.stat().st_ino
