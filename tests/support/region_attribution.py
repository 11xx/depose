

from ai_transcribe.compact import pack, unpack
from ai_transcribe.domain import (SpeechMap)


def force_compact_maps(monkeypatch):
    original = SpeechMap.to_dict
    monkeypatch.setattr(SpeechMap, "to_dict", lambda value: pack(unpack(original(value)), threshold=1))
