import pytest

from ai_transcribe.catalog.presets import OPENROUTER_MAI_2
from ai_transcribe.cloud import _native
from ai_transcribe.cloud_timing import normalize
from ai_transcribe.domain import TimingOrigin
from test_cloud_timing import qualified
from test_project import end, fixture, projection, start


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
        native, timing = normalize(qualified() if adapter == "qualified" else OPENROUTER_MAI_2, raw, chunk)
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
              normalize(OPENROUTER_MAI_2, raw, plan.chunks[0])[0])
    assert [n["text"] for n in native] == (["First segment.", "Second segment."] if segments else
                                          ["First line.", "Second line."])
    assert all(not n["words"] for n in native)


@pytest.mark.parametrize("adapter", ["openai", "qualified"])
def test_disjoint_segments_consume_words_by_text_and_containment(adapter):
    plan, _ = fixture()
    raw = overlap_response()
    raw["segments"][0]["end"] = .5
    raw["segments"][1]["start"] = .6
    raw["words"] = [{"word": word, "start": left, "end": right} for word, left, right in
                    [("Red", .1, .2), ("green.", .3, .5), ("Blue", .6, .8), ("gold.", 1.2, 1.3)]]
    native = (_native(raw, plan.chunks[0]) if adapter == "openai" else
              normalize(qualified(), raw, plan.chunks[0])[0])
    assert [[w["word"] for w in n["words"]] for n in native] == [["Red", "green."], ["Blue", "gold."]]
    raw["words"][1]["word"] = "Blue"
    native = (_native(raw, plan.chunks[0]) if adapter == "openai" else
              normalize(qualified(), raw, plan.chunks[0])[0])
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
        native, _ = normalize(OPENROUTER_MAI_2, raw, chunk)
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
              normalize(qualified(), raw, plan.chunks[0])[0])
    assert [[w["word"] for w in n["words"]] for n in native] == [["Red", "green."], ["Blue", "gold."]]
