import json
import os
import socket
import sys

import pytest

from depose.intake_desktop import Indicator


def test_warm_starts_one_hidden_helper_and_delivers_status_packets(tmp_path, monkeypatch):
    import depose.intake_desktop as desktop

    launcher = tmp_path / "depose"
    helper = launcher.with_name("depose-intake-pill")
    helper.touch(mode=0o700)
    monkeypatch.setattr(sys, "argv", [str(launcher)])

    launches = []

    class Child:
        def __init__(self, args, *, pass_fds, **kwargs):
            self.args = args
            self.channel = socket.socket(fileno=os.dup(pass_fds[0]))
            self.channel.setblocking(False)
            self.closed = False
            launches.append(self)

        def poll(self):
            return 0 if self.closed else None

        def terminate(self):
            self.closed = True
            self.channel.close()

        def wait(self, *, timeout):
            assert self.closed

    monkeypatch.setattr(desktop.subprocess, "Popen", Child)
    indicator = Indicator()
    try:
        indicator.warm()
        indicator.warm()
        [child] = launches
        assert str(child.args[0]) == str(helper)
        assert child.args[2] == str(os.getpid())
        assert json.loads(child.channel.recv(4096)) == indicator.theme
        with pytest.raises(BlockingIOError):
            child.channel.recv(4096)

        indicator.update("starting")
        indicator.update("recording", level=0.37)
        indicator.update("processing")
        indicator.update("delivered", text="drop this α β γ δ ε ζ η θ")
        assert [json.loads(child.channel.recv(4096)) for _ in range(4)] == [
            {"state": "starting", "level": None, "text": ""},
            {"state": "recording", "level": 0.37, "text": ""},
            {"state": "processing", "level": None, "text": ""},
            {"state": "delivered", "level": None, "text": "α β γ δ ε ζ η θ"},
        ]
        assert launches == [child]
    finally:
        indicator.close()
    assert child.closed


def test_missing_native_helper_leaves_indicator_optional(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", [str(tmp_path / "depose")])
    monkeypatch.setenv("PATH", str(tmp_path))
    indicator = Indicator()
    indicator.warm()
    indicator.update("starting")
    indicator.close()
    assert indicator.process is None


def test_recording_live_caption_keeps_multiline_tail_within_utf8_packet_limit():
    reader, writer = socket.socketpair(socket.AF_UNIX, socket.SOCK_DGRAM)
    reader.settimeout(2)
    indicator = Indicator()
    indicator.channel = writer
    indicator.warm = lambda: None
    try:
        indicator.set_theme(dict(indicator.theme, live_transcript=True, live_transcript_lines=3))
        theme_pkt = json.loads(reader.recv(4096))
        assert theme_pkt["live_transcript"] is True and theme_pkt["live_transcript_lines"] == 3

        sentence = (
            "One two three four five six seven eight nine ten eleven twelve "
            "thirteen fourteen fifteen sixteen seventeen eighteen"
        )
        indicator.update("recording", text=sentence)
        live_pkt = json.loads(reader.recv(4096))
        assert live_pkt["state"] == "recording"
        assert live_pkt["text"] == sentence

        # Preview recording also preserves full multi-line sample text.
        sample = (
            "Live captions wrap cleanly above the meter as you speak so the newest words "
            "stay easy to read while earlier lines gently roll out of view across two or three compact lines."
        )
        assert indicator.preview("recording", sample, indicator.theme) is True
        _ = reader.recv(4096)  # preview theme packet
        preview_pkt = json.loads(reader.recv(4096))
        assert preview_pkt["state"] == "recording" and preview_pkt["text"] == sample

        # Extreme UTF-8 + escaped quotes stay valid UTF-8 and strictly below PACKET_SIZE (4096).
        huge = ("café日本語\"\\" + "x" * 20 + " ") * 400
        indicator.update("recording", text=huge)
        restored = json.loads(reader.recv(4096))
        assert restored["type"] == "theme"
        raw = reader.recv(4096)
        assert len(raw) < 4096
        bounded = json.loads(raw.decode("utf-8"))
        assert bounded["state"] == "recording" and bounded["text"]
        assert bounded["text"].endswith("café日本語\"\\" + "x" * 20)

        # Single unbroken multi-byte token trims cleanly on Unicode codepoints.
        unbroken = "αβγδεζηθ" * 600
        indicator.update("recording", text=unbroken)
        raw_unbroken = reader.recv(4096)
        assert len(raw_unbroken) < 4096
        unbroken_pkt = json.loads(raw_unbroken.decode("utf-8"))
        assert unbroken_pkt["text"] and unbroken.endswith(unbroken_pkt["text"])

        # Delivered still keeps only the last eight words.
        indicator.update("delivered", text="a b c d e f g h i j")
        delivered_pkt = json.loads(reader.recv(4096))
        assert delivered_pkt["state"] == "delivered"
        assert delivered_pkt["text"] == "c d e f g h i j"
    finally:
        reader.close()
        indicator.close()
