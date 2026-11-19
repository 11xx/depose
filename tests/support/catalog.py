"""The catalog tests of mechanism run against: a few invented routes, installed over the shipped one.

Every label, price, date, benchmark figure and memory figure here is the tests' own, so a
shipped row can be re-priced, re-dated or removed without touching a test of routing,
eligibility, pricing, fallback or features. A route keeps a real model id only where
something outside the catalog's data is keyed on it: request code that branches on the id
or family (`microsoft/mai-transcribe-2`, `gpt-transcribe`, the `elevenlabs/` prefix), a
retained provider response that names the model which produced it, and the local engines.
"""
from dataclasses import replace

import pytest

from ai_transcribe import catalog
from ai_transcribe.catalog import presets
from ai_transcribe.catalog.features import Advertised, Claim, Parameter
from ai_transcribe.catalog.rows import (MediaPolicy, ModelCandidate, ModelCapabilities, Preset,
                                        ShutdownAnnouncement, StructuredTimingQualification)

SNAPSHOT_DATE = "2026-10-05"
OBSERVED_ON = "2026-10-05"
# Later than the date most tests run as, so these routes are refused as priced in the future
# unless a test moves its own date.
OBSERVED_LATER = "2026-10-10"
OPENROUTER_SOURCE = "https://example.invalid/openrouter/prices"
OPENAI_SOURCE = "https://example.invalid/openai/prices"
MIB = 1024 * 1024

DIRECT_MEDIA = MediaPolicy(frozenset({"aac", "mp3"}), 25 * MIB, "aac", "m4a", "mp4",
                           ("-ac", "1", "-ar", "16000", "-c:a", "aac", "-b:a", "64k"), 64_000 // 8)
OGG_MEDIA = MediaPolicy(frozenset({"opus", "vorbis", "mp3", "flac"}), 10 * MIB, "opus", "ogg", "ogg",
                        ("-ac", "1", "-ar", "16000", "-c:a", "libopus", "-b:a", "32k"), 32_000 // 8)
WAVE_MEDIA = MediaPolicy(frozenset({"pcm_s16le"}), 10 * MIB, "pcm_s16le", "wav", "wav",
                         ("-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le"), 16_000 * 2)
SMALL_WAVE_MEDIA = replace(WAVE_MEDIA, max_chunk_bytes=7 * MIB // 2)

HINT_OBSERVATION = {"observed_on": OBSERVED_ON, "languages_tested": ["fr"], "provider": "Example Host",
                    "outcome": "Unhinted French speech returned in English"}
RETIREMENT = ShutdownAnnouncement("2026-08-01", "2027-02-01", OBSERVED_ON, "Example API",
                                  "https://example.invalid/retirements")


def relayed(model, label, usd_per_1000min, *, zdr=True, wer="unranked", speed_factor=None, media=OGG_MEDIA, **fields):
    """An OpenRouter route that takes one language hint and nothing else."""
    return ModelCandidate(
        "openrouter", model, label, f"${usd_per_1000min:g}/1000 min", wer, speed_factor, f"{label}, an invented route.",
        ModelCapabilities(language_hints=1), media, zdr=zdr, usd_per_1000min=usd_per_1000min,
        **{"price_observed_on": OBSERVED_ON, "price_sources": (OPENROUTER_SOURCE,), **fields})


def direct(model, label, usd_per_1000min, capabilities, *, wer="unranked", speed_factor=None, **fields):
    """An OpenAI route."""
    return ModelCandidate(
        "openai", model, label, f"${usd_per_1000min:g}/1000 min" if usd_per_1000min else "billed per token", wer,
        speed_factor, f"{label}, an invented route.",
        capabilities, DIRECT_MEDIA, usd_per_1000min=usd_per_1000min, price_observed_on=OBSERVED_ON,
        price_sources=(OPENAI_SOURCE,) if usd_per_1000min else (), **fields)


def advertised(model, names, **fields):
    """A route whose model page advertises features that no retained request qualifies."""
    return relayed(model, advertised=Advertised(OBSERVED_ON, names, f"https://example.invalid/pages/{model}"), **fields)


FEATURE_SOURCE = "https://example.invalid/relay/features"
RELAY_NOTE = "Invented: the combined request is unqualified."
# What the invented catalog records of the routes whose retained timing requests carry more than timing.
SPEAKER_LABELS = (Claim("speakers", "qualified", ("labels-present", "chunk-scope"), mapping="openrouter-structured/1",
                        output_scope="chunk", affects=("segments", "words")),)
WORDS = (
    Claim("word_confidence", "qualified", ("native-confidence-shape",), mapping="openrouter-structured/1",
          output_scope="word", note="Invented: a native uncalibrated field."),
    Claim("speakers", "documented", statement="Invented: speaker options are listed.", sources=(FEATURE_SOURCE,),
          observed_on=OBSERVED_ON, parameters={"max_speakers": Parameter("int", 1, 32)}, output_scope="chunk",
          affects=("text", "words", "segments"), note=RELAY_NOTE),
    Claim("sound_events", "documented", statement="Invented: an event option is listed.", sources=(FEATURE_SOURCE,),
          observed_on=OBSERVED_ON, affects=("text", "words", "segments"), note=RELAY_NOTE),
    Claim("seed", "documented", statement="Invented: a seed is a best-effort control.", sources=(FEATURE_SOURCE,),
          observed_on=OBSERVED_ON, parameters={"value": Parameter("int", 0, 2147483647)},
          affects=("text", "words", "segments"), note=RELAY_NOTE),
    Claim("vocabulary", "unsupported", note="Invented: no vocabulary control on this transport."),
)
CLEAN_TEXT = (Claim("text_policy", "documented", statement="Invented: a clean-text option is listed.",
                    sources=(FEATURE_SOURCE,), observed_on=OBSERVED_ON,
                    parameters={"value": Parameter("enum", values=("clean",))}, affects=("text", "words", "segments"),
                    conflicts=("sound_events",), note="Invented: the effect is unqualified."),)
UNVERIFIED_TEXT = (Claim("text_policy", "unknown", parameters={"value": Parameter("enum", values=("verbatim", "clean"))},
                         conflicts=("sound_events",), note="Invented: the clean policy is unverified."),)


OPENROUTER_MAI_2 = relayed(
    "microsoft/mai-transcribe-2", "Example Prime", 5 / 3, wer="2.0%", speed_factor=400,
    use_cases={"technical": 2, "verbatim": 2}, use_case_note="Invented leaning.",
    structured_timing=StructuredTimingQualification(
        requested_model="microsoft/mai-transcribe-2", requested_provider="azure",
        response_format="verbose_json", granularities=("segment", "word"),
        reported_model="microsoft/mai-transcribe-2-20260903", reported_provider="Azure",
        observed_on="2026-10-06", fixture="tests/fixtures/cloud/mai-qualification-2026-10-06.json",
        fixture_sha256="46e40a632f98934a47722141b31a89433eb9f03def75267ae171d3af8af80a66",
        provider_options={"azure": {"diarization": {"enabled": True}}}),
    timing_qualification_attempt={
        "status": "unavailable", "reason": "http-429", "observed_on": "2026-10-05",
        "requested_model": "microsoft/mai-transcribe-2", "requested_provider": "azure",
        "response_format": "verbose_json", "granularities": ("segment", "word"),
        "reported_model": None, "reported_provider": None,
        "fixture": "tests/fixtures/cloud/mai-qualification-429.json",
        "fixture_sha256": "c11bb39d70e0a56bd60f98f54c2405a3854daa5b0c5f861aedd4c4278781bf73"},
    claims=SPEAKER_LABELS)
OPENROUTER_MAI_2 = replace(OPENROUTER_MAI_2, capabilities=ModelCapabilities(language_hints=1, diarization=True),
                           price_sources=(OPENROUTER_SOURCE, "https://example.invalid/prime"))
OPENROUTER_STEADY = relayed("example/steady", "Example Steady", 3.0, wer="3.6%", speed_factor=80)
OPENROUTER_SCRIBE_V2 = relayed(
    "elevenlabs/scribe-v2", "Example Words", 11 / 3, wer="2.2%", speed_factor=70,
    use_cases={"evidence": 2, "technical": 1}, use_case_note="Invented leaning.",
    structured_timing=StructuredTimingQualification(
        requested_model="elevenlabs/scribe-v2", requested_provider="elevenlabs",
        response_format="verbose_json", granularities=("segment", "word"),
        reported_model="elevenlabs/scribe-v2-20260929", reported_provider="ElevenLabs",
        observed_on="2026-10-10", fixture="tests/fixtures/cloud/scribe-v2-qualification-2026-10-10.json",
        provider_options={"elevenlabs": {"tag_audio_events": False}},
        fixture_sha256="f7b87c463b6f109ed3fec42d09b54b00adfc5c75ed0e1942cfc7d5df6d3a6854"),
    price_observed_on=OBSERVED_LATER, claims=(*WORDS, *CLEAN_TEXT))
OPENROUTER_SCRIBE_V2_MEDICAL = relayed(
    "elevenlabs/scribe-v2-medical", "Example Words Medical", 11 / 3, speed_factor=30,
    use_cases={"medical": 2}, use_case_note="Invented leaning.",
    structured_timing=StructuredTimingQualification(
        requested_model="elevenlabs/scribe-v2-medical", requested_provider="elevenlabs",
        response_format="verbose_json", granularities=("segment", "word"),
        reported_model="elevenlabs/scribe-v2-medical-20260929", reported_provider="ElevenLabs",
        observed_on="2026-10-10", fixture="tests/fixtures/cloud/scribe-v2-medical-qualification-2026-10-10.json",
        provider_options={"elevenlabs": {"tag_audio_events": False}},
        fixture_sha256="7c2de9c7d08c8b88a9e0cd50a148a03fd9cb39f26a15956bc0bffa421873bc04"),
    price_observed_on=OBSERVED_LATER, claims=(*WORDS, *UNVERIFIED_TEXT))
OPENROUTER_CHEAPEST = relayed("example/cheapest", "Example Cheapest", .1998, wer="4.6%", speed_factor=130)
OPENROUTER_FASTEST = relayed("example/fastest", "Example Fastest", 1.5, wer="4.5%", speed_factor=650)
OPENROUTER_PREDECESSOR = relayed("example/predecessor", "Example Predecessor", 6.0, wer="2.4%", speed_factor=195,
                                 use_cases={"technical": -1}, use_case_note="Invented leaning.")
OPENROUTER_NEEDS_HINT = relayed("example/needs-hint", "Example Needs Hint", 1.0, wer="3.8%", speed_factor=48,
                                auto_requires_language_hint=True, language_hint_observation=HINT_OBSERVATION)
OPENROUTER_NEEDS_HINT_SMALL = relayed("example/needs-hint-small", "Example Needs Hint Small", 3.0, wer="2.8%",
                                      speed_factor=65, auto_requires_language_hint=True,
                                      language_hint_observation=HINT_OBSERVATION)
OPENROUTER_WAVE_ONLY = relayed("example/wave-only", "Example Wave Only", 7.5, wer="3.0%", media=SMALL_WAVE_MEDIA)
OPENROUTER_WAVE_OPEN = relayed("example/wave-open", "Example Wave Open", 3.0, zdr=False, media=WAVE_MEDIA)
OPENROUTER_ADVERTISED = advertised("example/advertised", ("timing", "speakers", "vocabulary"),
                                   label="Example Advertised", usd_per_1000min=4.0, media=WAVE_MEDIA)
OPENROUTER_RELAY = relayed("example/relay", "Example Relay", 4.5, zdr=False, wer="3.3%", speed_factor=44)
OPENROUTER_RETIRING = relayed("example/retiring", "Example Retiring", 6.0, zdr=False, wer="4.1%", speed_factor=29,
                              shutdown=RETIREMENT)
OPENROUTER_OUTSIDE = relayed("example/outside", "Example Outside", 6.0)

OPENAI_GPT_TRANSCRIBE = direct(
    "gpt-transcribe", "Example Direct", 4.5,
    ModelCapabilities(prompt=True, keywords=True, language_hints=None, formatting_prompt=True),
    wer="3.3%", speed_factor=44, use_cases={"technical": 1, "readable": 1, "verbatim": -1},
    use_case_note="Invented leaning.")
OPENAI_MINI = direct("example-mini", "Example Direct Mini", 3.0,
                     ModelCapabilities(prompt=True, language_hints=1, formatting_prompt=True), wer="4.5%", speed_factor=50)
OPENAI_PLAIN = direct("example-plain", "Example Direct Plain", 6.0,
                      ModelCapabilities(prompt=True, language_hints=1, formatting_prompt=True), wer="4.0%", speed_factor=36)
OPENAI_TIMED = direct("example-timed", "Example Direct Timed", 6.0,
                      ModelCapabilities(prompt=True, language_hints=1, timestamps=True), shutdown=RETIREMENT)
OPENAI_SPEAKERS = direct("example-speakers", "Example Direct Speakers", None, ModelCapabilities(diarization=True))

PRESETS = {
    "balanced": Preset("balanced", "Invented balance.", (
        OPENROUTER_MAI_2, OPENROUTER_STEADY, OPENROUTER_SCRIBE_V2, OPENAI_GPT_TRANSCRIBE, OPENAI_MINI, OPENAI_PLAIN)),
    "best": Preset("best", "Invented best.", (
        OPENROUTER_MAI_2, OPENROUTER_SCRIBE_V2, OPENAI_GPT_TRANSCRIBE, OPENAI_PLAIN, OPENROUTER_STEADY, OPENAI_MINI)),
    "cheap": Preset("cheap", "Invented cheap.", (OPENROUTER_CHEAPEST, OPENROUTER_FASTEST, OPENROUTER_MAI_2, OPENAI_MINI)),
    "fast": Preset("fast", "Invented fast.", (OPENROUTER_FASTEST, OPENROUTER_MAI_2, OPENAI_MINI)),
}
SPECIAL_CANDIDATES = {"timestamps": OPENAI_TIMED, "diarized": OPENAI_SPEAKERS}
CATALOG_CANDIDATES = (
    OPENROUTER_SCRIBE_V2_MEDICAL, OPENROUTER_PREDECESSOR, OPENROUTER_NEEDS_HINT, OPENROUTER_NEEDS_HINT_SMALL,
    OPENROUTER_WAVE_ONLY, OPENROUTER_WAVE_OPEN, OPENROUTER_ADVERTISED, OPENROUTER_RELAY, OPENROUTER_RETIRING,
    OPENROUTER_OUTSIDE)

Memory = catalog.GPUMemoryRequirement
LARGE_V3_MEMORY = (Memory("float16", 4200, "measured", "Invented peak"), Memory("int8_float16", 2300, "measured", "Invented peak"))
TURBO_MEMORY = (Memory("float16", 3000, "estimated", "Invented scaling"), Memory("int8_float16", 1800, "estimated", "Invented scaling"))
UNKNOWN_MEMORY = (Memory("float16", 6000, "estimated", "Invented headroom"), Memory("int8_float16", 3500, "estimated", "Invented headroom"))
COHERE_MEMORY = (Memory("bfloat16", 4919, "measured", "Invented peak"),)
ALIGNER_MEMORY = (Memory("bfloat16", 2560, "measured", "Invented peak"),)
LOCAL_CANDIDATES = (
    catalog.LocalCandidate("large-v3", "Example Local Large", gpu_memory=LARGE_V3_MEMORY),
    catalog.LocalCandidate("turbo", "Example Local Turbo", gpu_memory=TURBO_MEMORY),
    catalog.LocalCandidate("cohere-transcribe", "Example Local Untimed", engine="cohere-transcribe",
                           segment_timing="unavailable", word_timing="unavailable", gpu_memory=COHERE_MEMORY,
                           auto_select=False),
)

# Catalog data lives in module attributes that the code reads at each use.
INSTALLED = {
    catalog: {"PRESETS": PRESETS, "SPECIAL_CANDIDATES": SPECIAL_CANDIDATES, "CATALOG_CANDIDATES": CATALOG_CANDIDATES,
              "PRESET_SNAPSHOT_DATE": SNAPSHOT_DATE, "LOCAL_CANDIDATES": LOCAL_CANDIDATES,
              "UNKNOWN_MEMORY": UNKNOWN_MEMORY, "ALIGNER_MEMORY": ALIGNER_MEMORY,
              "ALIGNER_REFERENCE_SECONDS": 35.0, "ALIGNER_MEASURED_MEMORY_MB": 2560,
              "ALIGNER_VARIABLE_MEMORY_MB": 1024, "ALIGNER_FIXED_MEMORY_MB": 1536},
    presets: {"PRESETS": PRESETS, "SPECIAL_CANDIDATES": SPECIAL_CANDIDATES, "CATALOG_CANDIDATES": CATALOG_CANDIDATES,
              "PRESET_SNAPSHOT_DATE": SNAPSHOT_DATE, "SETUP_ROUTES": {}},
}


@pytest.fixture(autouse=True)
def synthetic_catalog(request, monkeypatch):
    """Install the invented catalog, except for a test marked `production_catalog`."""
    if request.node.get_closest_marker("production_catalog"):
        return
    for module, values in INSTALLED.items():
        for name, value in values.items():
            monkeypatch.setattr(module, name, value)
