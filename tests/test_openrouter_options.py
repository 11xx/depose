"""Documented supplier mappings are encodable offline and unqualified for dispatch."""
from dataclasses import replace
from types import SimpleNamespace

import pytest

from ai_transcribe.adapters.contract import AudioPayload
from ai_transcribe.adapters.openrouter import OPENROUTER
from ai_transcribe.adapters.openrouter_options import documented_hints, documented_scribe_options
from ai_transcribe.catalog import presets
from ai_transcribe.domain import ProviderFailure
from ai_transcribe.feature_requests import supports

pytestmark = pytest.mark.production_catalog


@pytest.mark.landing_cases("assembly")
@pytest.mark.parametrize("model,wire", [
    ("assemblyai/universal-3-6-pro", {"assemblyai": {"prompt": "A meeting", "keyterms_prompt": ["Example"]}}),
    ("microsoft/mai-transcribe-2", {"azure": {"phraseList": {"phrases": ["Example"]}}}),
    ("openai/whisper-large-v3", {"groq": {"prompt": "A meeting"}}),
], ids=("assembly", "azure", "groq"))
def test_documented_hint_does_not_authorize_standard_tariff(model, wire):
    assert documented_hints(model, prompt="A meeting", keywords=("Example",)) == wire
    row = presets.builtin_candidate(model)
    if row is None:
        # The Groq example is an exact-ID route outside the shipped roster.
        plain = presets.builtin_candidate("openai/whisper-large-v3-turbo")
        row = replace(plain, model=model, explicit_only=True)
    feature = "prompt" if "azure" not in wire else "vocabulary"
    assert row.features[feature].status == "documented"
    assert not supports(row, feature, {"mode": "require"})
    with pytest.raises(ProviderFailure, match="qualified request and tariff"):
        OPENROUTER.request(row, AudioPayload(b"example", "wav"),
                           SimpleNamespace(prompt="A meeting", keywords=("Example",)))


def test_scribe_documented_controls_preserve_qualified_default_shape():
    model = "elevenlabs/scribe-v2"
    assert documented_scribe_options(model, diarize=True, num_speakers=2, tag_audio_events=True, seed=0) == {
        "elevenlabs": {"diarize": True, "num_speakers": 2, "tag_audio_events": True, "seed": 0}}
    with pytest.raises(ValueError, match="sizing"):
        documented_scribe_options(model, num_speakers=2)
    with pytest.raises(ValueError, match="Unknown"):
        documented_scribe_options(model, keyterms=["Example"])
    candidate = presets.builtin_candidate(model)
    request = OPENROUTER.request(candidate, AudioPayload(b"example", "ogg"),
        SimpleNamespace(prompt=None, keywords=(), languages=(), speakers=None,
                        policy=SimpleNamespace(mai_diarization=True, require_zdr=False)))
    assert request.provider_options == {"elevenlabs": {"tag_audio_events": False}}
