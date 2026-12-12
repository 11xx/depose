"""Private transcript lookups, shortcut commands and single-offer edit collection."""
import json
import os
import socket
import struct
import threading
from queue import Queue

import pytest

from depose import cli, intake_client, intake_teaching, teaching, teaching_edits
from depose.intake_desktop import PasteError
from support.wayland_wire import WaylandWire, string
from test_intake_reinsert import record
from test_native_intake import control_socket, controller, drain


@pytest.fixture
def service(tmp_path, monkeypatch):
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    instance = controller(tmp_path)
    instance.sources = intake_teaching.Sources(instance)
    try:
        yield instance
    finally:
        instance.close()


def test_sources_are_text_only_original_identity_and_local_time(service, monkeypatch):
    sources = service.sources
    trace = [{"before": "plaça", "after": "praça", "span": [0, 5], "output_span": [0, 5]}]
    service.engine.last_edits = trace
    first = record(service, "praça azul.")
    assert sources.latest()[0]["edits"] == trace
    service.engine.last_edits = []
    second = record(service, "PRAÇA verde.")
    third = record(service, "texto")
    assert [row["id"] for row in sources.recent()] == [first, second, third]
    assert [row["id"] for row in sources.search("Praça")] == [second, first]
    assert sources.search("AZUL praça")[0]["edits"] == trace
    assert sources.search(third)[0]["text"] == "texto"
    assert sources.search(sources.latest()[0]["label"])[0]["id"] == third
    service.salvage = service.engine.transcribe = lambda *_: pytest.fail("unexpected audio access")
    service.engine.last_edits = trace
    service.submit(second, paste_only=True, accept_charge=False)
    drain(service)
    assert [row["id"] for row in sources.recent()] == [first, third, second]
    assert sources.latest()[0]["id"] == third
    assert "edits" not in sources.recent()[-1]
    service.focus = lambda: "another window"
    service.paste_last()
    drain(service)
    assert [row["id"] for row in sources.recent()] == [third]
    monkeypatch.setattr(service.history, "ids", lambda: pytest.fail("scan on first frame"))
    assert sources.latest()[0]["text"] == "texto"
    service.history.read(third).save_text("changed outside intake")
    assert not sources.recent()
    assert sources.latest()[0]["id"] == second


def test_restart_warms_latest_and_search_skips_missing_or_unusable_text(service, monkeypatch):
    for i in range(22):
        take = service.history.new(True)
        take.save_text(f"word {i}")
        take.delivered()
    service.history.new(True)
    corrupt = service.history.new(True)
    corrupt.save_text("unsafe")
    (corrupt.path / "transcript.txt").chmod(0o644)
    service.sources.warm()
    service.sources.worker.submit(lambda: None).result(timeout=3)
    assert len(service.sources.search("")) == 20
    assert not service.sources.search("unsafe")
    monkeypatch.setattr(service.history, "ids", lambda: pytest.fail("scan on first frame"))
    assert service.sources.latest()[0]["text"] == "word 21"
    assert not service.sources.recent()


def test_history_off_keeps_only_the_retired_take_and_uncertain_paste_disarms(service, monkeypatch):
    sources = service.sources
    record(service, "old retained")
    service.keep = lambda: False
    older = service.history.new(False)
    older.save_text("older recovery")
    record(service, "first retired")
    last = record(service, "last retired")
    service.paste_last()
    drain(service)
    monkeypatch.setattr(service.history, "ids", lambda: pytest.fail("history disabled"))
    assert not sources.search("")
    assert [r["id"] for r in sources.recent()] == [last]
    assert sources.latest()[0]["text"] == "last retired"

    service.submit(older.id, paste_only=False, accept_charge=False)
    drain(service)
    assert not sources.group
    assert sources.latest()[0]["id"] == last

    def refused(*_):
        raise PasteError("paste-unconfirmed", "uncertain")

    service.paste = refused
    record(service, "failed attempt")
    assert not sources.recent()
    assert sources.latest()[0]["id"] == last


def test_collect_complete_burst_only_with_outer_anchors(service, monkeypatch):
    monkeypatch.setattr(teaching_edits, "_pending", [])
    first = record(service, "Open Folder today.")
    second = record(service, "Check the tune list next.")
    sources = service.sources

    class Offer:
        selected = intake_teaching._now()

        def read(self, deadline):
            return self.text

    offer = Offer()
    offer.text = "Unrelated text. Open Foldmark today. Check the playlist next."
    assert not sources._collect(offer, sources.group, offer.selected)
    offer.text = "Open Foldmark today. Check the playlist next."
    assert sources._collect(offer, sources.group, offer.selected) == 2
    row, = teaching_edits.pending()
    assert row["take"] == first + "+" + second
    assert [item["after"] for item in row["changes"]] == ["Foldmark", "playlist"]


def test_socket_actions_never_accept_or_report_text(tmp_path, monkeypatch, capsys):
    service = controller(tmp_path)
    seen = []

    class Helper:
        def __init__(self, sources):
            assert sources.controller is service

        def warm(self):
            seen.append("warm")

        def open(self):
            seen.append("open")

        def close(self):
            seen.append("close")

    monkeypatch.setattr(teaching, "Helper", Helper)
    service.enable_teaching()
    monkeypatch.setattr(service.sources, "collect", lambda: seen.append("collect"))
    with control_socket(monkeypatch, service):
        for action in ("dictionary", "collect"):
            assert cli.main(["dictation", action]) == 0
            assert json.loads(capsys.readouterr().out) == {"state": "queued"}
            for key in ("id", "text", "edge_tick"):
                with pytest.raises(intake_client.IntakeError, match="Invalid dictation command"):
                    intake_client.exchange({"action": action, key: "private"})
    assert seen == ["warm", "open", "collect", "close"]


def test_missing_helper_never_blocks_recording_or_paste(tmp_path, monkeypatch):
    service = controller(tmp_path)
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    def unavailable(_):
        raise OSError

    monkeypatch.setattr(teaching, "Helper", unavailable)
    service.enable_teaching()
    with control_socket(monkeypatch, service):
        with pytest.raises(intake_client.IntakeError, match="unavailable"):
            intake_client.exchange({"action": "dictionary"})
        identifier = record(service, "usable")
        assert intake_client.exchange({"action": "paste"})["id"] == identifier
        drain(service)
        assert service.last_paste["state"] == "dispatched"


def _sync(wire):
    callback, = wire.payload(1, 0, 1)
    wire.event(callback, 0, 0)
    wire.event(1, 1, callback)
    return callback


def _offer(wire, device, offer, *, regular=False):
    wire.event(device, 0, offer)
    wire.event(offer, 0, suffix=string("text/plain"))
    wire.event(offer, 0, suffix=string("text/plain;charset=utf-8"))
    wire.event(device, 1 if regular else 3, offer)


def _attach(wire, interface):
    registry, = wire.payload(1, 1, 1)
    for index, name in enumerate(("wl_seat", interface), 1):
        wire.event(registry, 0, index, suffix=string(name) + struct.pack("=I", 2))
    assert _sync(wire) == 3
    seat = struct.unpack_from("=I", wire.request(registry, 0), -4)[0]
    manager = struct.unpack_from("=I", wire.request(registry, 0), -4)[0]
    device, actual_seat = wire.payload(manager, 1, 2)
    assert seat == actual_seat
    assert (registry, seat, manager, device) == (2, 4, 5, 6)
    _offer(wire, device, 0xff000001)
    _offer(wire, device, 0xff000002, regular=True)
    assert _sync(wire) == 7
    assert wire.request(0xff000002, 1) == b""
    return device


@pytest.mark.parametrize("case", ["fresh", "focus", "expired", "changed", "late-focus", "ambiguous", "oversized", "timeout"])
def test_only_a_fresh_unique_primary_selection_can_queue_edits(service, monkeypatch, tmp_path, case):
    monkeypatch.setattr(teaching_edits, "_pending", [])
    flashes = Queue()
    service.indicator.update = lambda state, **kwargs: flashes.put((state, kwargs.get("text")))
    original = "Please open Folder today"
    if case == "ambiguous":
        record(service, "Please open Muze today")
    socket_path = os.path.join(os.environ["HOME"], "wl")
    monkeypatch.setenv("WAYLAND_DISPLAY", socket_path)
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    seen = threading.Event()
    with socket.socket(socket.AF_UNIX) as listener:
        listener.settimeout(3)
        listener.bind(socket_path)
        listener.listen()
        identifier = record(service, original)
        flashes = Queue()
        channel, _ = listener.accept()
        with channel:
            wire = WaylandWire(channel)
            device = _attach(wire, "zwlr_data_control_manager_v1" if case == "fresh" else "ext_data_control_manager_v1")
            service.teach("collect")
            assert flashes.get(timeout=2) == ("failed", intake_teaching._FALLBACK)
            assert not teaching_edits.pending()

            service.focus = lambda: seen.set() or "original"
            _offer(wire, device, 0xff000003)
            assert wire.request(0xff000001, 1) == b""
            assert seen.wait(2)
            if case == "focus":
                service.focus = lambda: "switched"
            elif case == "expired":
                now = intake_teaching._now()
                monkeypatch.setattr(intake_teaching, "_now", lambda: now + 16)
            elif case == "timeout":
                monkeypatch.setattr(intake_teaching, "_TRANSFER", 0.25)
            service.teach("collect")
            if case not in {"focus", "expired"}:
                _sync(wire)
                assert wire.request(0xff000003, 0) == string("text/plain;charset=utf-8")
                with os.fdopen(wire.fds.pop(), "wb", buffering=0) as fd:
                    if case == "timeout":
                        assert flashes.get(timeout=2) == ("failed", intake_teaching._FALLBACK)
                        assert not teaching_edits.pending()
                        return
                    if case == "changed":
                        _offer(wire, device, 0xff000004)
                    if case == "late-focus":
                        service.focus = lambda: "another window"
                    fd.write(b"x" * (intake_teaching._LIMIT + 1) if case == "oversized"
                             else b"Please open foldmark today")
                if case != "oversized":
                    _sync(wire)
            if case == "fresh":
                assert flashes.get(timeout=2) == ("delivered", "1 edit queued for review")
                row, = teaching_edits.pending()
                assert row["take"] == identifier
                assert row["changes"][0]["after"] == "foldmark"
                assert "Please" not in repr(row)
                service.teach("collect")
                assert flashes.get(timeout=2) == ("failed", intake_teaching._FALLBACK)
            else:
                assert flashes.get(timeout=2) == ("failed", intake_teaching._FALLBACK)
                assert not teaching_edits.pending()
