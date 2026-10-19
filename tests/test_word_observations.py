from ai_transcribe.domain import TimingOrigin
from test_project import end, fixture, projection, start


def test_aligned_words_never_inherit_asr_confidence():
    # Rejects a native field carried onto words whose timing another producer supplied.
    plan, speech_map = fixture()
    interval = plan.chunks[0]
    words = [{"word": "Hello", "start": .1, "end": .4, "probability": .5},
             {"word": "lake", "start": .5, "end": .9, "probability": .25}]
    native = projection(plan, speech_map, [start(interval), {"record": "segment", "chunk": {"id": interval.id},
        "native": {"text": "Hello lake", "start": .1, "end": .9, "words": words}}, end(interval)])
    aligned = projection(plan, speech_map, [start(interval), {"record": "segment", "chunk": {"id": interval.id},
        "native": {"text": "Hello lake", "start": None, "end": None, "words": words, "timing_origin": "aligned"}},
        end(interval)])
    assert [item[1:] for item in native.word_confidence] == [
        (0, interval.id, "probability", .5), (1, interval.id, "probability", .25)]
    assert aligned.utterances[0].words[0].timing_origin is TimingOrigin.ALIGNED and aligned.word_confidence == ()
