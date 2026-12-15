"""Preferences and socket behavior of the native dictation indicator."""

import json
import os
import select
import socket
import time
from threading import Event
from types import SimpleNamespace

import pytest

from depose import cli, indicator_watch, intake_cli, intake_desktop
from depose.indicator_theme import (
    DEFAULTS,
    PRESETS,
    load_config,
    resolve_theme,
    save_config,
    theme_packet,
)
from depose.intake_client import IntakeError, exchange
from test_native_intake import control_socket, controller


def test_preferences_round_trip_through_atomic_replace(tmp_path, monkeypatch):
    path = tmp_path / "indicator.toml"
    assert load_config(path) == DEFAULTS
    path.write_text('[dark]\nsurface = "#F0AB50"\n[light]\nsheen_alpha = 0.35\n')
    config = load_config(path)
    assert config["dark"] == {"surface": "#f0ab50"}
    assert config["light"] == {"sheen_alpha": 0.35}
    replacements = []
    replace = os.replace

    def observe(source, destination):
        assert path.read_text().startswith('[dark]\nsurface = "#F0AB50"')
        assert source != path and os.path.dirname(source) == str(path.parent)
        replacements.append(destination)
        replace(source, destination)

    with monkeypatch.context() as scoped:
        scoped.setattr(os, "replace", observe)
        save_config(config, path)
    assert replacements == [path]
    written = path.read_bytes()
    assert written == b'[dark]\nsurface = "#f0ab50"\n\n[light]\nsheen_alpha = 0.35\n'
    assert load_config(path) == config
    save_config(dict(reversed(tuple(config.items()))), path)
    assert path.read_bytes() == written
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("body", [
    'appearance = "auto"', 'preset = "imaginary"', 'portal_scheme = "dark"',
    'bottom_margin = 1.5', 'bottom_margin = 401', 'shadow_blur = 18.001',
    'shadow_opacity = nan', 'reduced_motion = 1', 'live_transcript = 1',
    'live_transcript_lines = 1', 'live_transcript_lines = 4',
    'live_transcript_lines = 2.0', 'live_transcript_lines = true',
    'live_transcript_lines = "3"', '[dark]\nsurface = "#1234"',
    '[light]\ncaption_alpha = 0.19', '[dark]\nsheen_alpha = 0.51', '[light]\nextraneous = true',
])
def test_malformed_or_out_of_range_preferences_are_rejected(tmp_path, body):
    path = tmp_path / "indicator.toml"
    path.write_text(body)
    with pytest.raises(ValueError):
        load_config(path)


def test_system_explicit_and_preset_resolution():
    dark = resolve_theme({}, None)
    light = resolve_theme({}, "light")
    assert dark["surface"] == "#111216" and dark["rim_delivered"] == "#5ce0a0"
    assert light["surface"] == "#f6f7f9" and light["text"] == "#16181d"
    assert theme_packet(light)["type"] == "theme"
    assert resolve_theme({"appearance": "dark"}, "light") == dark
    assert resolve_theme({"appearance": "light"}, "dark") == light
    surfaces = set()
    for preset in PRESETS:
        for scheme in ("dark", "light"):
            palette = resolve_theme({"preset": preset, scheme: {"glyph": "#214365"}}, scheme)
            assert palette["scheme"] == scheme and palette["glyph"] == "#214365"
            surfaces.add(palette["surface"])
    assert len(surfaces) == 12


def test_live_transcript_lines_defaults_persists_and_validates(tmp_path):
    from depose.indicator_theme import validate_packet

    path = tmp_path / "indicator.toml"
    assert load_config(path)["live_transcript_lines"] == 2
    save_config({"live_transcript": True, "live_transcript_lines": 2}, path)
    assert "live_transcript_lines" not in path.read_text()

    save_config({"live_transcript": True, "live_transcript_lines": 3}, path)
    assert "live_transcript_lines = 3" in path.read_text()
    loaded = load_config(path)
    assert loaded["live_transcript"] is True and loaded["live_transcript_lines"] == 3

    packet = theme_packet(resolve_theme(loaded, "dark"))
    assert packet["live_transcript_lines"] == 3
    assert validate_packet(packet) == packet

    for bad in (1, 4, True, "3", 2.0):
        with pytest.raises(ValueError):
            validate_packet({**packet, "live_transcript_lines": bad})


def test_file_watcher_tracks_creation_replace_and_delete(tmp_path):
    path = tmp_path / "settings" / "depose" / "indicator.toml"
    watcher = indicator_watch.ConfigWatcher(path)
    try:
        (tmp_path / "unrelated").write_text("other file")
        assert not watcher.process()
        save_config({"preset": "amber"}, path)
        assert select.select([watcher], [], [], 1)[0] and watcher.process()
        assert not watcher.process()
        save_config({"preset": "rose"}, path)
        assert select.select([watcher], [], [], 1)[0] and watcher.process()
        path.unlink()
        assert select.select([watcher], [], [], 1)[0] and watcher.process()
        discarded = tmp_path / "discarded"
        path.parent.rename(discarded)
        assert select.select([watcher], [], [], 1)[0] and watcher.process()
        save_config({"preset": "emerald"}, path)
        assert select.select([watcher], [], [], 1)[0] and watcher.process()
    finally:
        watcher.close()
    assert watcher.fileno() == -1


def test_missing_portal_library_disables_watcher(monkeypatch):
    def missing(_name):
        raise OSError("library missing")

    monkeypatch.setattr(indicator_watch.c, "CDLL", missing)
    portal = indicator_watch.PortalWatcher()
    assert portal.fileno() == -1 and portal.scheme is None
    assert not portal.process()
    portal.close()


def test_missing_user_bus_disables_portal(tmp_path, monkeypatch):
    monkeypatch.setenv("DBUS_SESSION_BUS_ADDRESS", f"unix:path={tmp_path / 'missing-bus'}")
    portal = indicator_watch.PortalWatcher()
    try:
        assert portal.fileno() == -1 and portal.scheme is None
    finally:
        portal.close()


def test_cli_show_resolves_selected_sibling(tmp_path, monkeypatch, capsys):
    path = tmp_path / "indicator.toml"
    save_config({"preset": "frost", "light": {"glyph": "#121212"}}, path)
    monkeypatch.setattr(indicator_watch, "PortalWatcher",
                        lambda: SimpleNamespace(scheme="light", close=lambda: None))
    (tmp_path / "other.toml").touch()
    assert cli.main(["dictation", "indicator", "show", "--json", "--config", str(tmp_path / "other.toml")]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["path"] == str(path)
    assert result["portal_scheme"] == result["scheme"] == "light"
    assert result["preset"] == "frost" and result["theme"]["glyph"] == "#121212"


def test_customizer_actions_preview_over_socket_and_save_preferences(tmp_path, monkeypatch):
    from depose import intake_pill

    path = tmp_path / "indicator.toml"
    theme = theme_packet(resolve_theme({"appearance": "light"}, None))
    preview = {"action": "preview", "phase": "failed", "theme": theme}
    config = {"preset": "rose", "light": {"surface": "#102030"}}
    save = {"action": "save", "config": config}
    commands = []
    program = tmp_path / "customizer"
    program.write_text(f"#!/bin/sh\nprintf '%s\\n' '{json.dumps(preview)}' '{json.dumps(save)}'\n")
    program.chmod(0o700)
    (tmp_path / "settings.toml").touch()
    monkeypatch.setenv("DEPOSE_CONFIG", str(tmp_path / "settings.toml"))
    monkeypatch.setattr(intake_pill, "ensure_customizer", lambda: program)
    monkeypatch.setattr(intake_cli, "exchange", commands.append)
    monkeypatch.setattr(indicator_watch, "PortalWatcher",
                        lambda: SimpleNamespace(scheme=None, close=lambda: None))
    assert cli.main(["dictation", "indicator"]) == 0
    assert commands == [preview]
    assert load_config(path) == DEFAULTS | config


def test_daemon_reloads_and_restores_latest_theme_after_preview(tmp_path, monkeypatch, capsys):
    path = tmp_path / "indicator.toml"
    monkeypatch.setenv("DEPOSE_CONFIG", str(tmp_path / "config.toml"))
    service = controller(tmp_path)
    read, write = os.pipe2(os.O_CLOEXEC | os.O_NONBLOCK)

    class Portal:
        scheme = None

        def fileno(self):
            return read

        def process(self):
            self.scheme = os.read(read, 8).decode()
            return True

        def close(self):
            os.close(read)

    monkeypatch.setattr(indicator_watch, "PortalWatcher", Portal)
    clock = SimpleNamespace(now=time.monotonic())
    monkeypatch.setattr(intake_desktop, "time", SimpleNamespace(monotonic=lambda: clock.now))
    monkeypatch.setattr(intake_cli, "time", SimpleNamespace(monotonic=lambda: clock.now))

    indicator = service.indicator = intake_desktop.Indicator()
    reader, writer = socket.socketpair(socket.AF_UNIX, socket.SOCK_DGRAM)
    indicator.channel = writer
    reader.settimeout(3)
    monkeypatch.setattr(indicator, "warm", lambda: None)
    updated = Event()
    real_theme = theme_packet(resolve_theme({"preset": "emerald"}, "light"))
    set_theme = indicator.set_theme

    def observe_theme(packet):
        set_theme(packet)
        if packet == real_theme:
            updated.set()

    monkeypatch.setattr(indicator, "set_theme", observe_theme)

    def receive():
        return json.loads(reader.recv(4096))

    with reader, os.fdopen(write, "wb", buffering=0) as portal, control_socket(monkeypatch, service):
        assert receive() == theme_packet(resolve_theme({}, None))
        save_config({"preset": "frost"}, path)
        assert receive()["surface"] == resolve_theme({"preset": "frost"}, "dark")["surface"]
        os.replace(_malformed_file(tmp_path), path)
        assert receive()["surface"] == resolve_theme({"preset": "frost"}, "dark")["surface"]
        assert "Dictation indicator settings" in capsys.readouterr().err

        preview_theme = theme_packet(resolve_theme({"appearance": "light", "preset": "rose"}, None))
        preview = {"action": "preview", "phase": "processing", "text": "Example", "theme": preview_theme}
        assert exchange(preview) == {"preview": "processing"}
        assert receive() == preview_theme
        assert receive() == {"state": "processing", "level": None, "text": "Example"}

        save_config({"preset": "emerald"}, path)
        portal.write(b"light")
        assert updated.wait(2), "daemon did not resolve the saved palette under the portal scheme"
        clock.now += 2.6
        # A control exchange wakes the selector after the simulated deadline.
        exchange({"action": "status"})
        assert receive()["state"] == "idle"
        assert receive() == real_theme

        service.active = (SimpleNamespace(id="recording"),)
        try:
            with pytest.raises(IntakeError, match="Wait for the current dictation"):
                exchange(preview)
        finally:
            service.active = None


def _malformed_file(directory):
    path = directory / "malformed"
    path.write_text("appearance =")
    return path


def test_portal_watcher_retries_after_boot_race_and_reloads_daemon(tmp_path, monkeypatch):
    monkeypatch.setenv("DEPOSE_CONFIG", str(tmp_path / "config.toml"))
    service = controller(tmp_path)
    read, write = os.pipe2(os.O_CLOEXEC | os.O_NONBLOCK)
    clock = SimpleNamespace(now=100.0)
    monkeypatch.setattr(intake_cli, "time", SimpleNamespace(monotonic=lambda: clock.now))
    monkeypatch.setattr(intake_desktop, "time", SimpleNamespace(monotonic=lambda: clock.now))

    class DelayedPortal:
        scheme = None
        retry_at = 100.0
        retries = 0

        def fileno(self):
            return read

        def process(self):
            os.read(read, 8)
            return False

        def retry(self):
            self.retries += 1
            self.scheme = "light"
            self.retry_at = None
            return True

        def close(self):
            os.close(read)

    portal = DelayedPortal()
    monkeypatch.setattr(indicator_watch, "PortalWatcher", lambda: portal)
    indicator = service.indicator = intake_desktop.Indicator()
    reader, writer = socket.socketpair(socket.AF_UNIX, socket.SOCK_DGRAM)
    indicator.channel = writer
    reader.settimeout(3)
    monkeypatch.setattr(indicator, "warm", lambda: None)

    with reader, os.fdopen(write, "wb", buffering=0), control_socket(monkeypatch, service):
        first = json.loads(reader.recv(4096))
        second = json.loads(reader.recv(4096))
        assert first["scheme"] == "dark"
        assert second["scheme"] == "light"
        assert portal.retries == 1 and portal.retry_at is None


def test_portal_watcher_keeps_bus_open_when_initial_portal_read_fails(monkeypatch):
    calls = {"read": 0, "matches": []}

    def open_user(out):
        out._obj.value = 42
        return 0

    def set_timeout(_bus, _us):
        return 0

    def add_match(_bus, _slot, rule, cb, _ud):
        calls["matches"].append((rule, cb))
        return 0

    def call_method(_bus, _dest, _path, _iface, _method, _err, reply, _sig, _ns, _key):
        calls["read"] += 1
        if calls["read"] <= 2:
            return -1
        reply._obj.value = 99
        return 0

    def enter(_msg, _t, _c):
        return 1

    def read_basic(_msg, _t, out):
        out._obj.value = 2  # light
        return 1

    def unref(_ptr):
        return None

    def get_fd(_bus):
        return 7

    def process(_bus, _msg):
        return 0

    fake = SimpleNamespace(
        sd_bus_open_user=open_user,
        sd_bus_set_method_call_timeout=set_timeout,
        sd_bus_add_match=add_match,
        sd_bus_call_method=call_method,
        sd_bus_message_enter_container=enter,
        sd_bus_message_read_basic=read_basic,
        sd_bus_message_unref=unref,
        sd_bus_get_fd=get_fd,
        sd_bus_process=process,
        sd_bus_unref=unref,
    )
    monkeypatch.setattr(indicator_watch.c, "CDLL", lambda _name: fake)
    watcher = indicator_watch.PortalWatcher()
    try:
        assert watcher.fileno() == 7
        assert watcher.scheme is None
        assert watcher.retry_at is not None
        assert any(b"NameOwnerChanged" in rule for rule, _ in calls["matches"])
        assert watcher.retry() is True
        assert watcher.scheme == "light"
        assert watcher.retry_at is None
    finally:
        watcher.close()
    assert watcher.fileno() == -1 and watcher.retry_at is None
