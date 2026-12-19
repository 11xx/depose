"""Microphone source configuration, CLI controls, picker integration, and capture dispatch."""
import json
from types import SimpleNamespace

import pytest

from depose import cli, indicator_watch, intake_audio, intake_pill, intake_source, settings
from depose.domain import ProviderFailure
from depose.intake_client import IntakeError
from depose.intake_controller import Controller
from depose.intake_store import History
from test_native_intake import Engine, Indicator


class RecordingCapture:
    def __init__(self, path, on_level, on_error, *, device=None):
        self.path = path
        self.device = device

    def start(self):
        self.path.write_bytes(b"synthetic capture")
        self.path.chmod(0o600)

    def finish(self):
        return self.path


def test_settings_accepts_valid_dictation_source_and_rejects_bad_values(tmp_path):
    config = tmp_path / "config.toml"
    config.write_text('[dictation]\nkeep_history = true\nsource = "front_mic_mono"\n')
    loaded = settings.read(config)
    assert loaded.dictation_source == "front_mic_mono"
    assert loaded.dictation_retention == settings.Retention()

    for bad in ('""', '" leading"', '"trailing "', '"-flag"', '"bad\\nname"', "123"):
        config.write_text(f"[dictation]\nsource = {bad}\n")
        with pytest.raises(ProviderFailure):
            settings.read(config)


def test_save_source_preserves_comments_and_round_trips_atomically(tmp_path):
    config = tmp_path / "config.toml"
    original = (
        "# Top comment\n"
        "[dictation]\n"
        "# Keep recordings\n"
        "keep_history = true\n"
        "\n"
        "[routing]\n"
        'prefer = "cloud"\n'
    )
    config.write_text(original, encoding="utf-8")

    intake_source.save_source("front_mic_mono", config)
    after_insert = config.read_text(encoding="utf-8")
    assert "# Top comment" in after_insert
    assert "# Keep recordings" in after_insert
    assert 'prefer = "cloud"' in after_insert
    assert settings.read(config).dictation_source == "front_mic_mono"

    intake_source.save_source("front_mic_filtered", config)
    assert settings.read(config).dictation_source == "front_mic_filtered"
    assert "# Keep recordings" in config.read_text(encoding="utf-8")

    intake_source.save_source(None, config)
    assert settings.read(config).dictation_source is None
    assert config.read_text(encoding="utf-8") == original
    assert list(tmp_path.iterdir()) == [config]


def test_save_source_creates_missing_file_and_appends_table(tmp_path):
    missing = tmp_path / "new.toml"
    intake_source.save_source(None, missing)
    assert not missing.exists()

    intake_source.save_source("usb_mic", missing)
    assert settings.read(missing).dictation_source == "usb_mic"

    existing = tmp_path / "routing-only.toml"
    existing.write_text('[routing]\nprefer = "local"\n', encoding="utf-8")
    intake_source.save_source("front_mic_mono", existing)
    loaded = settings.read(existing)
    assert loaded.dictation_source == "front_mic_mono"
    assert loaded.values["routing.prefer"] == "local"


def test_list_sources_filters_monitors_and_orders_default_first(monkeypatch):
    def fake_pactl(*args):
        if args == ("--format=json", "info"):
            return json.dumps({"default_source_name": "front_mic_mono"})
        assert args == ("--format=json", "list", "sources")
        return json.dumps([
            {"name": "out.monitor", "description": "Monitor of Out", "state": "RUNNING", "monitor_source": "out"},
            {"name": "usb_mic", "description": "USB Mic", "state": "SUSPENDED", "monitor_source": ""},
            {"name": "front_mic_mono", "description": "Front Mic (Mono)", "state": "SUSPENDED", "monitor_source": ""},
        ])

    monkeypatch.setattr(intake_source, "_run_pactl", fake_pactl)
    sources, default_name = intake_source.list_sources()
    assert default_name == "front_mic_mono"
    assert [item["name"] for item in sources] == ["front_mic_mono", "usb_mic"]
    assert sources[0]["is_default"] is True and sources[1]["is_default"] is False

    all_sources, _ = intake_source.list_sources(include_monitors=True)
    assert len(all_sources) == 3


def test_source_command_passes_default_or_explicit_device():
    assert "--device=@DEFAULT_SOURCE@" in intake_audio._source_command()
    assert "--device=front_mic_mono" in intake_audio._source_command("front_mic_mono")


def test_controller_uses_live_source_and_refuses_unavailable_device(tmp_path):
    seen = []

    def capture_factory(path, on_level, on_error, *, device=None):
        seen.append(device)
        return RecordingCapture(path, on_level, on_error, device=device)

    selected = {"value": "front_mic_mono"}
    available = {"value": True}
    indicator_events = []

    class SpyIndicator(Indicator):
        def update(self, *args, **fields):
            indicator_events.append((args, fields))

    service = Controller(
        History(tmp_path / "takes"),
        capture_factory,
        lambda path: path,
        Engine(),
        SpyIndicator(),
        lambda: "window",
        lambda text, target: None,
        lambda: True,
        source=lambda: selected["value"],
        source_available=lambda name: available["value"] and name == "front_mic_mono",
    )
    try:
        assert service.status()["source"] == "front_mic_mono"
        service.start()
        service.stop()
        assert seen == ["front_mic_mono"]

        available["value"] = False
        with pytest.raises(IntakeError, match="unavailable"):
            service.start()
        assert seen == ["front_mic_mono"]
        assert any(fields.get("text") == "Configured microphone unavailable" for _, fields in indicator_events)

        selected["value"] = None
        service.start()
        service.stop()
        assert seen == ["front_mic_mono", None]
    finally:
        service.close()


def test_cli_mic_show_list_set_reset_and_picker(tmp_path, monkeypatch, capsys):
    config = tmp_path / "config.toml"
    config.write_text("[dictation]\nkeep_history = true\n", encoding="utf-8")
    fake_sources = [
        {"name": "front_mic_mono", "description": "Front Mic (Mono)", "state": "SUSPENDED", "is_default": True},
        {"name": "front_mic_filtered", "description": "Front Mic (Filtered)", "state": "SUSPENDED", "is_default": False},
    ]
    monkeypatch.setattr(intake_source, "list_sources", lambda include_monitors=False: (fake_sources, "front_mic_mono"))
    monkeypatch.setattr(indicator_watch, "PortalWatcher",
                        lambda: SimpleNamespace(scheme="dark", close=lambda: None))

    assert cli.main(["dictation", "mic", "list", "--json", "--config", str(config)]) == 0
    listed = json.loads(capsys.readouterr().out)
    assert listed["default_source"] == "front_mic_mono"
    assert len(listed["sources"]) == 2

    assert cli.main(["dictation", "mic", "set", "front_mic_filtered", "--config", str(config)]) == 0
    capsys.readouterr()
    assert settings.read(config).dictation_source == "front_mic_filtered"

    assert cli.main(["dictation", "mic", "show", "--json", "--config", str(config)]) == 0
    shown = json.loads(capsys.readouterr().out)
    assert shown["configured"] == "front_mic_filtered" and shown["available"] is True

    assert cli.main(["dictation", "mic", "set", "missing_mic", "--config", str(config)]) == 1
    assert "Unknown audio source" in capsys.readouterr().err

    assert cli.main(["dictation", "mic", "set", "missing_mic", "--force", "--config", str(config)]) == 0
    capsys.readouterr()
    assert settings.read(config).dictation_source == "missing_mic"

    picker = tmp_path / "picker"
    picker.write_text('#!/bin/sh\nprintf \'{"action":"save","source":"front_mic_mono"}\\n\'\n')
    picker.chmod(0o700)
    monkeypatch.setattr(intake_pill, "ensure_mic_picker", lambda: picker)
    assert cli.main(["dictation", "mic", "--config", str(config)]) == 0
    assert settings.read(config).dictation_source == "front_mic_mono"

    assert cli.main(["dictation", "mic", "reset", "--config", str(config)]) == 0
    capsys.readouterr()
    assert settings.read(config).dictation_source is None
