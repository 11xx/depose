"""Physical key edges under the hold, toggle and auto trigger policies, latched guards and cancel."""
import time
from collections import namedtuple

import pytest

from depose import settings
from depose.intake_controller import Controller
from depose.intake_store import History

# Duck-typed policy so the probe imports, and fails on behavior, against code without trigger support.
DictationTrigger = namedtuple("DictationTrigger", "mode tap_ms latched_silence_stop_seconds")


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

    def transcribe(self, path, mark_exposed):
        mark_exposed()
        self.calls.append(path)
        return "dictated words"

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


_OPEN = []


@pytest.fixture(autouse=True)
def _close_recorders():
    yield
    while _OPEN:
        service = _OPEN.pop()
        if service.active:
            service.stop()
        service.close()
    

def recorder(tmp, mode="auto", *, tap_ms=300, silence=90):
    pastes = []
    service = Controller(History(tmp / "takes"), Capture, lambda path: path, Engine(), Indicator(),
                         lambda: "original", lambda text, target: pastes.append(text), lambda: True)
    service.trigger = lambda: DictationTrigger(mode, tap_ms, silence)
    service.tick_hz = 100
    service.pastes = pastes
    _OPEN.append(service)
    return service


def drain(service):
    service.processing.submit(lambda: None).result(timeout=5)


def test_auto_tap_latches_and_the_next_press_stops_one_take(tmp_path):
    service = recorder(tmp_path)
    identifier = service.key("start", 100)["id"]
    assert service.key("stop", 110)["latched"] is True
    assert service.status()["recording"] == identifier
    assert service.key("start", 400)["id"] == identifier
    assert service.key("stop", 405)["state"] in ("processing", "idle")
    drain(service)
    assert service.history.ids() == [identifier]
    assert service.pastes == ["dictated words"]
    assert any(text.startswith("Locked") for text in service.indicator.texts)


def test_auto_long_hold_stops_on_release(tmp_path):
    service = recorder(tmp_path)
    identifier = service.key("start", 100)["id"]
    assert service.key("stop", 140)["id"] == identifier
    drain(service)
    assert service.pastes == ["dictated words"] and not service.status()["latched"]


def test_toggle_ignores_releases(tmp_path):
    service = recorder(tmp_path, "toggle")
    identifier = service.key("start", 100)["id"]
    assert service.key("stop", 400)["recording"] == identifier
    assert service.key("start", 900)["id"] == identifier
    assert service.key("stop", 901)["state"] in ("processing", "idle")
    drain(service)
    assert service.history.ids() == [identifier] and service.pastes == ["dictated words"]


def test_hold_stops_even_a_short_tap(tmp_path):
    service = recorder(tmp_path, "hold")
    identifier = service.key("start", 100)["id"]
    assert service.key("stop", 101)["id"] == identifier
    drain(service)
    assert service.pastes == ["dictated words"]


def test_latched_silence_stop_saves_audio_without_transcribing_or_pasting(tmp_path):
    service = recorder(tmp_path, silence=0.05)
    service.silence_poll = 0.01
    identifier = service.key("start", 100)["id"]
    service.key("stop", 105)
    deadline = time.monotonic() + 5
    while service.status()["recording"] and time.monotonic() < deadline:
        time.sleep(0.01)
    drain(service)
    take = service.history.read(identifier)
    assert take.issue == "latched-silence" and take.audio.exists() and not take.text()
    assert service.engine.calls == [] and service.pastes == [] and not take.exposed


def test_cancel_on_a_file_route_keeps_audio_and_pastes_nothing(tmp_path):
    service = recorder(tmp_path, "hold")
    identifier = service.key("start", 100)["id"]
    service.key("cancel", 120)
    drain(service)
    take = service.history.read(identifier)
    assert take.issue == "cancelled" and take.state == "failed" and take.audio.exists()
    assert service.engine.calls == [] and service.pastes == [] and not take.exposed


def test_out_of_order_edges_never_start_a_second_take(tmp_path):
    service = recorder(tmp_path)
    identifier = service.key("start", 100)["id"]
    service.key("stop", 105)
    service.key("start", 300)
    assert service.key("start", 200)["state"] in ("processing", "idle")
    assert service.key("stop", 305)["state"] in ("processing", "idle")
    drain(service)
    assert service.history.ids() == [identifier]


@pytest.mark.parametrize("body, field", [
    ('trigger = "push"', "trigger"),
    ("tap_ms = 50", "tap_ms"),
    ("latched_silence_stop_seconds = -1", "latched_silence_stop_seconds"),
])
def test_trigger_settings_are_validated(tmp_path, body, field):
    path = tmp_path / "config.toml"
    path.write_text(f"[dictation]\n{body}\n")
    with pytest.raises(Exception, match=field):
        settings.read(path)
    path.write_text('[dictation]\ntrigger = "toggle"\ntap_ms = 250\nlatched_silence_stop_seconds = 0\n')
    trigger = settings.read(path).dictation_trigger
    assert (trigger.mode, trigger.tap_ms, trigger.latched_silence_stop_seconds) == ("toggle", 250, 0)
    path.write_text("")
    trigger = settings.read(path).dictation_trigger
    assert (trigger.mode, trigger.tap_ms, trigger.latched_silence_stop_seconds) == ("auto", 300, 90)


def test_flip_latches_a_held_take_once_without_changing_the_policy(tmp_path):
    service = recorder(tmp_path, "hold")
    identifier = service.key("start", 100)["id"]
    assert service.key("flip", 120)["latched"] is True
    assert service.key("stop", 160)["recording"] == identifier
    service.key("start", 400)
    service.key("stop", 410)
    drain(service)
    assert service.history.ids() == [identifier] and service.pastes == ["dictated words"]
    second = service.key("start", 600)["id"]
    assert service.key("stop", 660)["id"] == second


def test_flip_makes_a_toggle_take_stop_on_release(tmp_path):
    service = recorder(tmp_path, "toggle")
    identifier = service.key("start", 100)["id"]
    assert service.key("flip", 120)["latched"] is False
    assert service.key("stop", 160)["id"] == identifier
    drain(service)
    assert service.pastes == ["dictated words"]
    service.key("start", 400)
    assert service.key("stop", 460)["latched"] is True


def test_a_flip_from_before_the_take_is_ignored(tmp_path):
    service = recorder(tmp_path, "hold")
    service.key("start", 100)
    assert service.key("flip", 90)["latched"] is False
