from __future__ import annotations

from yt_transcribe.render import format_timestamp


def test_format_timestamp_minutes() -> None:
    assert format_timestamp(125.9) == "02:05"


def test_format_timestamp_hours() -> None:
    assert format_timestamp(3661) == "01:01:01"

