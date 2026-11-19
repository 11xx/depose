import json
from dataclasses import replace

import pytest

from ai_transcribe.evidence import read_bytes
from support.catalog import OPENROUTER_MAI_2
from ai_transcribe.cloud import _native
from ai_transcribe.cloud_timing import normalize
from ai_transcribe.domain import TimingOrigin
from support.cloud_timing import qualified
from support.project import end, fixture, projection, start
import support


def overlap_response():
    return {
        "text": "Red green.\nBlue gold.", "model": OPENROUTER_MAI_2.model, "provider": "Azure",
        "segments": [{"text": "Red green.", "start": .1, "end": 1.2},
                     {"text": "Blue gold.", "start": .2, "end": 1.3}],
        "words": [{"word": word, "start": left, "end": right} for word, left, right in
                  [("Red", .1, .2), ("Blue", .2, .3), ("green.", 1, 1.2), ("gold.", 1.2, 1.3)]],
    }


@pytest.mark.parametrize("adapter", ["openai", "qualified", "unqualified"])
def test_interleaved_flat_words_never_replace_segment_text(adapter):
    plan, speech_map = fixture()
    chunk = plan.chunks[0]
    raw = overlap_response()
    observed = {}
    if adapter == "openai":
        native = _native(raw, chunk, observed)
        assert observed["word_assignment"]["reason"] == "ambiguous-word-segment-overlap"
    else:
        native, timing = normalize(qualified() if adapter == "qualified" else
                                  replace(OPENROUTER_MAI_2, structured_timing=None), raw, chunk, identity=raw)
        assert timing.basis is (TimingOrigin.CLOUD_SEGMENT if adapter == "qualified" else TimingOrigin.CHUNK_ONLY)
        assert timing.reason == ("ambiguous-word-segment-overlap" if adapter == "qualified" else "route-not-qualified")
    result = projection(plan, speech_map, [start(chunk), *[
        {"record": "segment", "chunk": {"id": chunk.id}, "native": n} for n in native], end(chunk)])
    assert [u.text for u in result.utterances] == ["Red green.", "Blue gold."]
    assert all(not u.words for u in result.utterances)


@pytest.mark.parametrize("adapter", ["openai", "openrouter"])
@pytest.mark.parametrize("segments", [False, True])
def test_provider_boundaries_survive_without_word_timing(adapter, segments):
    plan, _ = fixture()
    raw = {"text": "First line.\n\nSecond line."}
    if segments:
        raw["segments"] = [{"text": "First segment."}, {"text": "Second segment."}]
    native = (_native(raw, plan.chunks[0]) if adapter == "openai" else
              normalize(OPENROUTER_MAI_2, raw, plan.chunks[0], identity=raw)[0])
    assert [n["text"] for n in native] == (["First segment.", "Second segment."] if segments else
                                          ["First line.", "Second line."])
    assert all(not n["words"] for n in native)


@pytest.mark.parametrize("adapter", ["openai", "qualified"])
def test_disjoint_segments_consume_words_by_text_and_midpoints(adapter):
    plan, _ = fixture()
    raw = overlap_response()
    raw["segments"][0]["end"] = .5
    raw["segments"][1]["start"] = .6
    raw["words"] = [{"word": word, "start": left, "end": right} for word, left, right in
                    [("Red", .1, .2), ("green.", .3, .5), ("Blue", .6, .8), ("gold.", 1.2, 1.3)]]
    native = (_native(raw, plan.chunks[0]) if adapter == "openai" else
              normalize(qualified(), raw, plan.chunks[0], identity=raw)[0])
    assert [[w["word"] for w in n["words"]] for n in native] == [["Red", "green."], ["Blue", "gold."]]
    raw["words"][1]["word"] = "Blue"
    native = (_native(raw, plan.chunks[0]) if adapter == "openai" else
              normalize(qualified(), raw, plan.chunks[0], identity=raw)[0])
    assert all(not n["words"] for n in native)


def test_chunk_boundary_cut_crosses_provider_segment_boundaries():
    plan, speech_map = fixture()
    a, b = plan.chunks
    inputs = [
        (a, {"segments": [{"text": "An example telling you"}, {"text": "what it thinks"}]}),
        (b, {"text": "telling you\nwhat it thinks\nnext example"}),
    ]
    rows = []
    for chunk, raw in inputs:
        native, _ = normalize(OPENROUTER_MAI_2, raw, chunk, identity=raw)
        rows.extend([start(chunk), *[{"record": "segment", "chunk": {"id": chunk.id}, "native": n}
                                    for n in native], end(chunk)])
    result = projection(plan, speech_map, rows)
    assert [u.text for u in result.utterances] == ["An example telling you", "what it thinks", "next example"]
    assert result.header.options["chunk_text_overlap"]["boundaries"][0]["merged"]


@pytest.mark.parametrize("adapter", ["openai", "qualified"])
def test_explicit_segment_owned_words_preserve_overlapping_turns(adapter):
    plan, _ = fixture()
    raw = overlap_response()
    raw["segments"][0]["words"] = [raw["words"][0], raw["words"][2]]
    raw["segments"][1]["words"] = [raw["words"][1], raw["words"][3]]
    native = (_native(raw, plan.chunks[0]) if adapter == "openai" else
              normalize(qualified(), raw, plan.chunks[0], identity=raw)[0])
    assert [[w["word"] for w in n["words"]] for n in native] == [["Red", "green."], ["Blue", "gold."]]


@pytest.mark.parametrize("adapter", ["openai", "qualified"])
def test_word_boundary_jitter_preserves_text_order_and_original_word_intervals(adapter):
    plan, speech_map = fixture()
    interval = plan.chunks[0]
    raw = json.loads(read_bytes(support.FIXTURES / "cloud/whisper-boundary-jitter.json"))
    observed = {}
    if adapter == "openai":
        native = _native(raw, interval, observed)
        assert observed["word_assignment"] == {"rule": "segment-text-order-and-midpoint/1", "reason": None}
    else:
        raw.update(model=OPENROUTER_MAI_2.model, provider="Azure")
        native, timing = normalize(qualified(), raw, interval, identity=raw)
        assert timing.status == "accepted" and timing.basis is TimingOrigin.CLOUD_WORD
    assert [[w["word"] for w in n["words"]] for n in native] == [["Hello", "lake."], ["Next", "phrase."]]
    assert native[0]["words"][1]["end"] == 1.02 and native[0]["end"] == 1.0
    result = projection(plan, speech_map, [start(interval), *[
        {"record": "segment", "chunk": {"id": interval.id}, "native": n} for n in native], end(interval)])
    assert [w.text for u in result.utterances for w in u.words] == ["Hello", "lake.", "Next", "phrase."]
    assert result.utterances[0].words[1].end == pytest.approx(6.02)


@pytest.mark.parametrize("explicit", [False, True])
def test_word_text_order_and_time_ownership_are_independent_guards(explicit):
    plan, _ = fixture()
    raw = {"text": "First. Second.", "segments": [{"text": "First.", "start": 0, "end": 1},
                                                   {"text": "Second.", "start": 1, "end": 2}],
           "words": [{"word": "First.", "start": .9, "end": 1.02},
                     {"word": "Second.", "start": 1.1, "end": 1.9}]}
    if explicit:
        for segment, word in zip(raw["segments"], raw["words"]):
            segment["words"] = [word]
    observed = {}
    native = _native(raw, plan.chunks[0], observed)
    assert bool(native[0]["words"]) is (not explicit)
    if explicit:
        assert observed["word_assignment"]["reason"] == "inconsistent-word-segment-timing"
    else:
        raw["words"][0].update(start=1.0, end=1.1)
        native = _native(raw, plan.chunks[0], observed)
        assert all(not n["words"] for n in native)
        assert observed["word_assignment"]["reason"] == "inconsistent-word-segment-timing"


def test_supplier_text_segments_choose_valid_structure_or_preserve_fallback_lines():
    from ai_transcribe.cloud_text import text_segments
    from ai_transcribe.domain import ProviderFailure

    structured = [{"text": "first "}, {"text": "\t"}, {"text": " final", "speaker": 7}]
    try:
        owned = text_segments({"segments": structured})
    except ProviderFailure as error:
        pytest.fail(f"Qualified structured text was refused: {error}")
    assert owned == [
        {"text": "first ", "_source_index": 0}, {"text": " final", "speaker": 7, "_source_index": 2},
    ]
    fallback = [{"text": "plain", "_source_index": 0}, {"text": " fallback ", "_source_index": 2}]
    for invalid_segments in ([], 42, [False], [{"text": False}]):
        try:
            output = text_segments({"text": "plain\n\n fallback ", "segments": invalid_segments})
        except (AttributeError, KeyError, TypeError, ValueError) as error:
            pytest.fail(f"Available raw supplier text was lost on invalid optional segments: {error}")
        assert output == fallback
    with pytest.raises((ProviderFailure, AttributeError, KeyError)) as invalid:
        text_segments({"text": 7, "segments": []})
    assert type(invalid.value) is ProviderFailure
    assert invalid.value.problem.field == "response"


def test_word_assignment_checks_exact_owner_and_does_not_drop_extra_words():
    from ai_transcribe.cloud_text import WordAssignmentError, assign_words

    def word(text, start, end):
        return {"word": text, "start": start, "end": end}

    def segment(text, start, end):
        return {"text": text, "start": start, "end": end}

    first = segment("first", 0, 1)
    second = segment("second", 1, 2)
    left = word("first", 0, 0.5)
    middle = word("second", 0.75, 1.25)
    right = word("second", 1, 1.5)
    inner = word(".", 0.5, 0.75)
    at_boundary = word(".", 1, 1)
    def retained(segments, words):
        try:
            return assign_words(segments, words)
        except (IndexError, KeyError, TypeError, ValueError) as error:
            pytest.fail(f"Qualified flat or explicit words did not retain their expected ownership: {error}")

    assert retained([first, second], [left, middle]) == [[left], [middle]]
    assert retained([first, second], [left, inner, right]) == [[left, inner], [right]]
    assert retained([first, second], [left, at_boundary, right]) == [[left], [at_boundary, right]]
    assert retained([segment("first second", 0, 2)], [left, right]) == [[left, right]]
    exact = [{"word": "first", "start": 0, "end": 1}]
    assert retained([{**first, "words": exact}], exact) == [exact]
    point = [word("first", .5, .5)]
    assert retained([{**first, "words": point}], point) == [point]
    for segments, words, reason in (
        ([first, {**second, "start": .75}], [left, right], "ambiguous-word-segment-overlap"),
        ([first], [word("first", 1, 1)], "inconsistent-word-segment-timing"),
        ([first], [left, right], "inconsistent-word-segment-text"),
        ([first, second], [left], "inconsistent-word-segment-text"),
        ([first, segment("...", 1, 2)], [left], "inconsistent-word-segment-text"),
        ([{**first, "words": [right]}], [right], "inconsistent-word-segment-text"),
        ([{**first, "words": [left]}, {**second, "words": []}], [left], "incomplete-segment-words"),
        ([{**first, "words": {"first": left}}], [left], "incomplete-segment-words"),
    ):
        with pytest.raises((WordAssignmentError, IndexError, TypeError, KeyError)) as refusal:
            assign_words(segments, words)
        assert type(refusal.value) is WordAssignmentError and str(refusal.value) == reason
