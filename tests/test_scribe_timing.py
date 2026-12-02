"""Direct Scribe event-interval preservation, lexical ordering, and alignment-entry tests."""
import json
from types import SimpleNamespace

import pytest

from depose import catalog
from depose.adapters.elevenlabs import ELEVENLABS
from depose.catalog import presets
from depose.catalog.rows import ModelCandidate, ModelCapabilities
from depose.cloud import HTTPResponse
from depose.convert import convert, verify_conversion
from depose.domain import (
    ChunkPlan, Classification, EngineLimits, EvidenceRecord, IdKind, OpaqueId, PlanInterval,
    Producer, Processing, SampleClock, Selection, Sha256, SpeechMap, SpeechRegion, Status,
    TimingOrigin,
)
from depose.evidence import EvidenceWriter, verify_bundle
from depose.evidence_view import _audio_events, view
from depose.jobs import JobStore
from depose.project import project
from depose.provider import ProviderPolicy, provide
from depose.result import projection_text
from depose.setups import resolve
from depose.surface import execute_private
from support.catalog import DIRECT_MEDIA, OBSERVED_ON
from support.cloud import TransportTools

P = Producer("example", "1")
ROUTE = "elevenlabs:scribe-example"
RATE = 100


def _token(text, start=None, end=None, *, kind="word", speaker=None, score=None):
    return {
        "type": kind, "text": text, "start": start, "end": end,
        "speaker_id": speaker, "logprob": score,
    }


def _response(text, *tokens):
    return {"text": text, "words": list(tokens)}


def _project_readings(payloads, *, padded=False, clock=SampleClock(0, .01), speakers="optional"):
    duration = 15 if padded else 8
    region = SpeechRegion(OpaqueId.mint(IdKind.RECORD), 0, duration, Classification.SPEECH,
                          Selection.SELECTED, "synthetic", ())
    speech_map = SpeechMap(OpaqueId.mint(IdKind.SEGMENTATION), duration, P, (), (region,))
    bounds = [(0, 8, 0, 9), (8, 15, 7, 15)] if padded else [(0, 8, 0, 8)]
    chunks = tuple(PlanInterval(f"c{i}", region.id, *span) for i, span in enumerate(bounds))
    plan = ChunkPlan(OpaqueId.mint(IdKind.PLAN), speech_map.id, P, (), {}, EngineLimits(P),
                     Sha256.of(b"synthetic clock"), RATE, duration * RATE, clock, chunks)
    rows = [{"record": "audio", "sample_rate": RATE}]
    supplied = []
    for chunk, payload in zip(chunks, payloads, strict=True):
        reading = ELEVENLABS.read(ROUTE, payload, candidate=None, interval=chunk, request_data={},
                                  context=SimpleNamespace(speakers=speakers))
        supplied.append(({"status": "succeeded", "window": chunk.id, "route": ROUTE,
                          "evidence": {"path": f"records/synthetic-{chunk.id}.json"}}, reading.evidence))
        rows.extend([
            {"record": "chunk-start", "chunk": {"id": chunk.id}, "bounds": chunk.worker_chunk(),
             "sample_start": round(chunk.input_start * RATE), "sample_end": round(chunk.input_end * RATE)},
            *reading.segment_rows(chunk),
            {"record": "chunk-end", "chunk": {"id": chunk.id}, "status": "complete"},
        ])
    job = OpaqueId.mint(IdKind.JOB)
    projected = project(tuple(rows), plan, speech_map, job_id=job, references=())
    return plan, speech_map, job, supplied, projected


def _write_bundle(directory, plan, speech_map, job, projected):
    with EvidenceWriter(directory, job_id=job, producer=P) as writer:
        accepted = Status(Processing.SUCCEEDED)
        assert writer.add_record(EvidenceRecord(speech_map.id, "segmentation", P, {}, accepted,
                                                data={"speech_map": speech_map.to_dict()}))
        assert writer.add_record(EvidenceRecord(plan.id, "chunk-plan", P, {}, accepted,
                                                data={"plan": plan.to_dict()}))
        assert writer.add_projection(projected.header, projected.records) is not None
        writer.finish()
    assert verify_bundle(directory) == ()


def test_direct_scribe_events_keep_precise_owned_intervals_in_subtitles(tmp_path):
    """Bound audio events keep source-clock intervals, midpoint ownership, gaps, and subtitle cues."""
    payload = _response(
        "\tHello 你好\n(laugh)\u00a0世界!",
        _token("Hello", .2, .7, speaker="speaker_0", score=-.12),
        _token(" ", kind="spacing"),
        _token("你", .7, .75, speaker="speaker_0"),
        _token("好", .75, .8, speaker="speaker_2"),
        _token("(laugh)", .9, 1.2, kind="audio_event"),
        _token("世界!", 1.4, 1.7, score=-2.3),
    )
    plan, speech_map, job, _, projected = _project_readings([payload])
    assert "".join(u.text for u in projected.utterances) == payload["text"]
    event_utterances = [u for u in projected.utterances if "(laugh)" in u.text]
    assert len(event_utterances) == 1
    sound = event_utterances[0]
    assert (sound.start, sound.end, sound.timing_origin, sound.words, sound.speaker) == (
        .9, 1.2, TimingOrigin.CLOUD_SEGMENT, (), None)
    empty = [(round(c.start, 8), round(c.end, 8)) for c in projected.coverage
             if c.state.value == "transcribed-empty"]
    assert (.8, .9) in empty and (1.2, 1.4) in empty

    bundle = tmp_path / "single" / "bundle"
    bundle.parent.mkdir()
    _write_bundle(bundle, plan, speech_map, job, projected)
    for fmt, cue in (("srt", "00:00:00,900 --> 00:00:01,200"), ("vtt", "00:00:00.900 --> 00:00:01.200")):
        out = tmp_path / "single" / f"out.{fmt}"
        descriptor = convert(bundle, projection=projected.header.id, format=fmt, output=out)
        assert verify_conversion(bundle, out) == ()
        assert cue in out.read_text()
        assert "chunk-only" not in descriptor.converter.options["timing_quality"]
    md_out = tmp_path / "single" / "out.md"
    md_descriptor = convert(bundle, projection=projected.header.id, format="md", output=md_out)
    assert verify_conversion(bundle, md_out) == ()
    assert "chunk-only" not in md_descriptor.converter.options["timing_quality"]

    # Disjoint adjacent audio events remain separate segments and keep the empty gap between them.
    adjacent = _response(
        "(laugh) (clap)",
        _token("(laugh)", .9, 1.2, kind="audio_event"),
        _token("(clap)", 2.0, 2.3, kind="audio_event"),
    )
    _, _, _, _, adj_proj = _project_readings([adjacent])
    assert [(u.text, u.start, u.end, u.timing_origin) for u in adj_proj.utterances] == [
        ("(laugh) ", .9, 1.2, TimingOrigin.CLOUD_SEGMENT),
        ("(clap)", 2.0, 2.3, TimingOrigin.CLOUD_SEGMENT),
    ]
    adj_empty = [(round(c.start, 8), round(c.end, 8)) for c in adj_proj.coverage
                 if c.state.value == "transcribed-empty"]
    assert (1.2, 2.0) in adj_empty

    # Absent, invalid, or unbound event timing makes no precise projected-event claim.
    for untimed_payload in (
        _response("(laugh)", _token("(laugh)", kind="audio_event")),
        _response("(laugh)", _token("(laugh)", 2.0, 1.0, kind="audio_event")),
        _response("Unbound text", _token("(laugh)", .9, 1.2, kind="audio_event")),
    ):
        _, _, _, _, untimed = _project_readings([untimed_payload])
        assert [(u.start, u.end, u.timing_origin) for u in untimed.utterances] == [(0.0, 8.0, TimingOrigin.CHUNK_ONLY)]

    # Padded multi-chunk ownership uses the half-open core midpoint rule on the reference sample clock.
    clock = SampleClock(3, .0125)
    for case, span, expected_source, owner in (
        ("right", (8.25, 8.75), (13.3125, 13.9375), "c1"),
        ("left", (7.25, 7.75), (12.0625, 12.6875), "c0"),
        ("boundary", (7.75, 8.25), (12.6875, 13.3125), "c1"),
    ):
        first = _response("Left (laugh)", _token("Left", 6, 6.5),
                          _token("(laugh)", *span, kind="audio_event", speaker="sound"))
        second = _response("(laugh) Right", _token("(laugh)", *(t - 7 for t in span), kind="audio_event", speaker="sound"),
                           _token("Right", 2.25, 2.5))
        plan, speech_map, job, supplied, projected = _project_readings([first, second], padded=True, clock=clock)
        assert [len(native.get("audio_events", ())) for _, native in supplied] == [1, 1]
        units = projected.header.options["source_units"]
        owned = [u for u in projected.utterances if "(laugh)" in u.text]
        assert len(owned) == 1
        assert units[str(owned[0].id)]["window"] == owner
        assert (owned[0].start, owned[0].end) == pytest.approx(expected_source)
        assert owned[0].words == () and owned[0].speaker == f"chunk {owner} speaker sound"
        assert not any(f.reason.startswith("unresolved-overlap:") for f in projected.flags)

        view_events = _audio_events(SimpleNamespace(plan=plan), supplied)
        assert len(view_events) == 1
        assert view_events[0]["window"] == owner
        assert (view_events[0]["start"], view_events[0]["end"]) == pytest.approx(expected_source)
        assert view_events[0]["evidence"] == {"path": f"records/synthetic-{owner}.json"}

        if case == "boundary":
            case_bundle = tmp_path / case / "bundle"
            case_bundle.parent.mkdir()
            _write_bundle(case_bundle, plan, speech_map, job, projected)
            srt_path = tmp_path / case / "out.srt"
            convert(case_bundle, projection=projected.header.id, format="srt", output=srt_path)
            assert verify_conversion(case_bundle, srt_path) == ()

    # A padding-only observation with no accepting owner stays in raw attempt evidence and out of projection/view.
    orphan_first = _response("Left (laugh)", _token("Left", 6, 6.5),
                             _token("(laugh)", 8.25, 8.75, kind="audio_event"))
    orphan_second = _response("Right", _token("Right", 2.25, 2.5))
    plan, _, _, supplied, orphan_proj = _project_readings([orphan_first, orphan_second], padded=True, clock=clock)
    assert len(supplied[0][1]["audio_events"]) == 1
    assert not any("(laugh)" in u.text for u in orphan_proj.utterances)
    assert _audio_events(SimpleNamespace(plan=plan), supplied) == []


def test_direct_scribe_nonmonotonic_words_degrade_without_reordering_text():
    """Contradictory lexical runs degrade to chunk-only while ordered forms and projector envelopes stay valid."""
    for bounds in (
        [(5, 5.5), (1, 1.5)],
        [(1, 5.5), (2, 3)],
        [(2, 3), (1, 4)],
        [(3, 4), (None, None), (1, 2)],
    ):
        words = ["First", "Second"] if len(bounds) == 2 else ["First", "Middle", "Second"]
        text = " ".join(words)
        tokens = [_token(word, *span, speaker="speaker_0", score=-.25) for word, span in zip(words, bounds, strict=True)]
        _, _, _, _, projected = _project_readings([_response(text, *tokens)])
        assert "".join(u.text for u in projected.utterances) == text
        assert len(projected.utterances) == 1
        unit = projected.utterances[0]
        assert (unit.timing_origin, unit.words, unit.speaker) == (
            TimingOrigin.CHUNK_ONLY, (), "chunk c0 speaker speaker_0")
        assert projected.word_confidence == ()

    for bounds in ([(1, 2.5), (2, 3)], [(1, 2), (1, 2)]):
        payload = _response("First Second", _token("First", *bounds[0], score=-.25), _token("Second", *bounds[1], score=-.5))
        _, _, _, _, projected = _project_readings([payload])
        unit, = projected.utterances
        assert (unit.start, unit.end, unit.timing_origin) == (bounds[0][0], bounds[1][1], TimingOrigin.CLOUD_WORD_DERIVED)
        assert [(w.start, w.end, w.timing_origin) for w in unit.words] == [
            (*bounds[0], TimingOrigin.CLOUD_WORD), (*bounds[1], TimingOrigin.CLOUD_WORD)]
        assert [row[-1] for row in projected.word_confidence] == [-.25, -.5]

    partial = _response("First Second", _token("First", 1, 2), _token("Second"))
    _, _, _, _, partial_proj = _project_readings([partial])
    unit, = partial_proj.utterances
    assert (unit.start, unit.end, unit.timing_origin) == (1.0, 2.0, TimingOrigin.CLOUD_WORD_DERIVED)
    assert [(w.text, w.start, w.end, w.timing_origin) for w in unit.words] == [
        ("First", 1.0, 2.0, TimingOrigin.CLOUD_WORD), ("Second", None, None, TimingOrigin.UNTIMED)]

    # Direct projector envelope guards against inconsistent native-cloud-word rows supplied by another path.
    plan, speech_map, _, _, _ = _project_readings([_response("First Second")])
    chunk = plan.chunks[0]
    for raw_bounds in ([(5, 5.5), (1, 1.5)], [(1, 5.5), (2, 3)]):
        rows = (
            {"record": "audio", "sample_rate": RATE},
            {"record": "chunk-start", "chunk": {"id": chunk.id}, "bounds": chunk.worker_chunk(),
             "sample_start": 0, "sample_end": 800},
            {"record": "segment", "chunk": {"id": chunk.id}, "native": {
                "text": "First Second", "verbatim_fragments": True, "word_timing_origin": "native-cloud-word",
                "words": [
                    {"word": "First", "text_fragment": "First ", "start": raw_bounds[0][0], "end": raw_bounds[0][1]},
                    {"word": "Second", "text_fragment": "Second", "start": raw_bounds[1][0], "end": raw_bounds[1][1]},
                ]}},
            {"record": "chunk-end", "chunk": {"id": chunk.id}, "status": "complete"},
        )
        enveloped = project(rows, plan, speech_map, job_id=OpaqueId.mint(IdKind.JOB), references=())
        assert (enveloped.utterances[0].start, enveloped.utterances[0].end) == (1.0, 5.5)


@pytest.mark.parametrize("case,payload,languages,expected_stage,durable", [
    ("event-without-hint",
     _response("First (laugh) Second", _token("First", .2, .6),
               _token("(laugh)", .8, 1.1, kind="audio_event"), _token("Second", 1.5, 2.0)),
     (), None, True),
    ("event-with-hint",
     _response("First (laugh) Second", _token("First", .2, .6),
               _token("(laugh)", .8, 1.1, kind="audio_event"), _token("Second", 1.5, 2.0)),
     ("en",), None, False),
    ("wordless-speech", {"text": "First Second"}, ("en",), "align", False),
    ("degraded-words", _response("First Second", _token("First", 5, 5.5), _token("Second", 1, 1.5)),
     ("en",), "align", False),
], ids=["event-without-hint", "event-with-hint", "wordless-speech", "degraded-words"])
def test_direct_scribe_audio_event_does_not_trigger_word_alignment(
    tmp_path, monkeypatch, case, payload, languages, expected_stage, durable,
):
    """Non-lexical event segments bypass word alignment while wordless speech still enters it."""
    candidate = ModelCandidate(
        "elevenlabs", "scribe-example", "Example Direct Scribe", "$3.33/1000 min", "unranked", None,
        "Invented direct Scribe route.",
        ModelCapabilities(language_hints=None, keywords=True, timestamps=True, diarization=True,
                          segment_timing_from_words=True),
        DIRECT_MEDIA, zdr=False, usd_per_1000min=10 / 3, price_observed_on=OBSERVED_ON,
        price_sources=("https://example.invalid/elevenlabs/prices",), explicit_only=True,
    )
    monkeypatch.setattr(catalog, "CATALOG_CANDIDATES", (*catalog.CATALOG_CANDIDATES, candidate))
    monkeypatch.setattr(presets, "CATALOG_CANDIDATES", (*presets.CATALOG_CANDIDATES, candidate))

    class AlignmentReached(Exception):
        pass

    stages = []
    calls = []

    def mark(stage):
        def intercepted(*args, **kwargs):
            stages.append(stage)
            raise AlignmentReached(stage)
        return intercepted

    def forbidden(*args, **kwargs):
        raise AssertionError("credential resolution or local worker was attempted")

    root = tmp_path / case
    root.mkdir()
    source = root / "synthetic.webm"
    source.write_bytes(b"example fake input")
    bundle = root / "bundle"
    request = resolve(call={
        "source.location": str(source),
        "output.retention": "evidence" if durable else "none",
        "output.bundle_dir": str(bundle) if durable else None,
        "regions.mode": "off", "routing.model": ROUTE, "routing.zdr": False,
        "features.timestamps": "word", "hints.languages": languages,
    })
    policy = ProviderPolicy(request, as_of=OBSERVED_ON, credentials={"elevenlabs": True})

    def transport(wire):
        assert wire.backend == "elevenlabs"
        calls.append(wire.backend)
        return HTTPResponse(200, json.dumps(payload).encode())

    monkeypatch.setattr("depose.keys.resolve", forbidden)
    monkeypatch.setattr("depose.surface.identify_language_stage", mark("identify-language"))
    monkeypatch.setattr("depose.surface.align_stage", mark("align"))
    outcome = None
    try:
        if durable:
            with JobStore(root / "jobs") as store:
                outcome = provide(request, store=store, policy=policy, runner=TransportTools(duration=8),
                                  worker=forbidden, http_transport=transport)
        else:
            outcome = execute_private(request, root, policy=policy, runner=TransportTools(duration=8),
                                      worker=forbidden, http_transport=transport)
    except AlignmentReached:
        pass
    assert calls == ["elevenlabs"]
    assert next(iter(stages), None) == expected_stage
    if expected_stage is None:
        if durable:
            assert outcome is not None and outcome.status.processing is Processing.SUCCEEDED
            assert verify_bundle(bundle) == ()
            assert view(bundle)["readings"][0]["text"] == payload["text"]
        else:
            assert outcome is not None and outcome.attempt.status.processing is Processing.SUCCEEDED
            assert projection_text(outcome.projection.header, outcome.projection.utterances) == payload["text"]
