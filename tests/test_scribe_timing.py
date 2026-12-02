"""Direct Scribe event-interval preservation, lexical ordering, and alignment-entry tests."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from depose import catalog
from depose.adapters.elevenlabs import ELEVENLABS
from depose.catalog import presets
from depose.catalog.rows import ModelCandidate, ModelCapabilities
from depose.cloud import HTTPResponse
from depose.convert import UnrepresentableTimingError, convert, read_projection, unit_provenance, verify_conversion
from depose.domain import (
    ChunkPlan, Classification, EngineLimits, EvidenceRecord, IdKind, OpaqueId, PlanInterval,
    Producer, Processing, SampleClock, Selection, Sha256, SpeechMap, SpeechRegion, Status,
    TimingOrigin, Utterance,
)
from depose.evidence import EvidenceWriter, read_bytes, verify_bundle
from depose.evidence_view import _audio_events, view
from depose.jobs import JobStore
from depose.local import transformer_worker
from depose.local.assets import LocalPaths
from depose.local.composition import merge_alignment
from depose.local.models import verify_model
from depose.passes import window_texts
from depose.project import project
from depose.provider import ProviderPolicy, enrich, provide
from depose.result import projection_text
from depose.setups import resolve
from depose.surface import execute_private
from support.catalog import DIRECT_MEDIA, OBSERVED_ON
from support.cloud import TransportTools
from support.cohere_route import install
from support.enrich import tree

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
    ("event-only-without-hint",
     _response("(laugh)", _token("(laugh)", .8, 1.1, kind="audio_event")),
     (), None, False),
    ("event-with-hint",
     _response("First (laugh) Second", _token("First", .2, .6),
               _token("(laugh)", .8, 1.1, kind="audio_event"), _token("Second", 1.5, 2.0)),
     ("en",), None, False),
    ("wordless-speech", {"text": "First Second"}, ("en",), "align", False),
    ("wordless-speech-without-hint", {"text": "First Second"}, (), "identify-language", False),
    ("degraded-words", _response("First Second", _token("First", 5, 5.5), _token("Second", 1, 1.5)),
     ("en",), "align", False),
    ("degraded-mixed-without-hint",
     _response("First Second (laugh)", _token("First", 5, 5.5), _token("Second", 1, 1.5),
               _token("(laugh)", 6, 7, kind="audio_event")),
     (), "identify-language", False),
], ids=[
    "event-without-hint", "event-only-without-hint", "event-with-hint",
    "wordless-speech", "wordless-speech-without-hint", "degraded-words", "degraded-mixed-without-hint",
])
def test_direct_scribe_audio_event_does_not_trigger_word_alignment(
    tmp_path, monkeypatch, case, payload, languages, expected_stage, durable,
):
    """Non-lexical event segments bypass word alignment while wordless speech still enters it."""
    _register_example_scribe(monkeypatch)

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


def _register_example_scribe(monkeypatch):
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


def test_direct_scribe_oversized_integer_timestamps_preserve_chunk_text(tmp_path, monkeypatch):
    """Out-of-range JSON integer timestamps degrade to absent timing without failing the reading."""
    _register_example_scribe(monkeypatch)

    def forbidden(*args, **kwargs):
        raise AssertionError("credential resolution or local worker was attempted")

    monkeypatch.setattr("depose.keys.resolve", forbidden)
    huge = 10 ** 400
    for kind, text, score in (("word", "Example", -huge), ("audio_event", "(laugh)", None)):
        root = tmp_path / kind
        root.mkdir()
        source = root / "synthetic.webm"
        source.write_bytes(b"example fake input")
        bundle = root / "bundle"
        request = resolve(call={
            "source.location": str(source), "output.bundle_dir": str(bundle),
            "regions.mode": "off", "routing.model": ROUTE, "routing.zdr": False,
            "features.timestamps": "chunk",
        })
        policy = ProviderPolicy(request, as_of=OBSERVED_ON, credentials={"elevenlabs": True})
        payload = _response(text, _token(text, 1, huge, kind=kind, score=score))
        calls = []

        def transport(wire, body=payload, seen=calls):
            assert wire.backend == "elevenlabs"
            seen.append(wire.backend)
            return HTTPResponse(200, json.dumps(body).encode())

        with JobStore(root / "jobs") as store:
            outcome = provide(request, store=store, policy=policy, runner=TransportTools(duration=8),
                              worker=forbidden, http_transport=transport)
        assert calls == ["elevenlabs"]
        assert outcome.status.processing is Processing.SUCCEEDED
        assert verify_bundle(bundle) == ()
        doc = view(bundle)
        primary = next(r for r in doc["readings"] if r["id"] == doc["primary_reading_id"])
        assert primary["text"] == text
        assert len(primary["utterances"]) == 1
        unit = primary["utterances"][0]
        assert (unit["text"], unit["start"], unit["end"], unit["timing_origin"]) == (text, 0.0, 8.0, "chunk-only")
        if kind == "word":
            assert [(w["text"], w["start"], w["end"], w["timing_origin"]) for w in unit["words"]] == [
                (text, None, None, "untimed")]
        else:
            assert unit["words"] == []
            assert primary["audio_events"] and all("start" not in e and "end" not in e for e in primary["audio_events"])


def test_direct_scribe_mixed_alignment_preserves_owned_event_cues(tmp_path, monkeypatch):
    """Speech alignment scopes to lexical runs and preserves valid audio events through reading and subtitles."""
    payload = _response(
        "First Second (laugh)",
        _token("First", 5, 5.5),
        _token("Second", 1, 1.5),
        _token("(laugh)", 6, 7, kind="audio_event"),
    )
    units = [
        {"word": "First", "start": 1.0, "end": 1.5, "matched": True, "reason": None},
        {"word": "Second", "start": 2.0, "end": 2.5, "matched": True, "reason": None},
    ]
    root, bundle, seen_align_texts, primary, _ = _run_public_aligned_scribe(
        tmp_path, monkeypatch, "mixed", payload, units,
    )
    assert seen_align_texts == [("en", "First Second ")]
    assert primary["text"] == "First Second (laugh)"
    assert [(u["text"], u["start"], u["end"], u["timing_origin"]) for u in primary["utterances"]] == [
        ("First Second ", 1.0, 2.5, "aligned"),
        ("(laugh)", 6.0, 7.0, "cloud-segment"),
    ]
    assert [(w["text"], w["start"], w["end"]) for w in primary["utterances"][0]["words"]] == [
        ("First", 1.0, 1.5), ("Second", 2.0, 2.5)]
    assert primary["utterances"][1]["words"] == []
    event, = primary["audio_events"]
    assert (event["text"], event["start"], event["end"]) == ("(laugh)", 6.0, 7.0)
    assert event["evidence"]["path"].startswith("records/")

    for fmt, speech_cue, event_cue in (
        ("srt", "00:00:01,000 --> 00:00:02,500\nFirst Second", "00:00:06,000 --> 00:00:07,000\n(laugh)"),
        ("vtt", "00:00:01.000 --> 00:00:02.500\nFirst Second", "00:00:06.000 --> 00:00:07.000\n(laugh)"),
    ):
        out = root / f"out.{fmt}"
        descriptor = convert(bundle, format=fmt, output=out)
        assert verify_conversion(bundle, out) == ()
        body = out.read_text()
        assert speech_cue in body and event_cue in body
        assert "chunk-only" not in descriptor.converter.options["timing_quality"]

    # Interleaved and partially-native mixed windows keep event place, native confidence, and lexical order.
    region = SpeechRegion(OpaqueId.mint(IdKind.RECORD), 0, 8, Classification.SPEECH, Selection.SELECTED, "synthetic", ())
    speech_map = SpeechMap(OpaqueId.mint(IdKind.SEGMENTATION), 8, P, (), (region,))
    chunk = PlanInterval("c0", region.id, 0, 8, 0, 8)
    plan = ChunkPlan(OpaqueId.mint(IdKind.PLAN), speech_map.id, P, (), {}, EngineLimits(P),
                     Sha256.of(b"synthetic clock"), RATE, 800, SampleClock(0, .01), (chunk,))
    mixed_payload = _response(
        "Hello (laugh) First Second",
        _token("Hello", .2, .7, score=-.1),
        _token("(laugh)", .9, 1.2, kind="audio_event"),
        _token("First", 5, 5.5),
        _token("Second", 1, 1.5),
    )
    reading = ELEVENLABS.read(ROUTE, mixed_payload, candidate=None, interval=chunk, request_data={})
    asr_rows = (
        {"record": "audio", "sample_rate": RATE},
        {"record": "chunk-start", "chunk": {"id": "c0"}, "bounds": chunk.worker_chunk(),
         "sample_start": 0, "sample_end": 800},
        *reading.segment_rows(chunk),
        {"record": "chunk-end", "chunk": {"id": "c0"}, "status": "complete"},
    )
    assert window_texts(asr_rows, SimpleNamespace(plan=plan)) == {"c0": "Hello First Second"}
    align_rows = ({
        "record": "segment", "chunk": {"id": "c0"}, "segment_index": 0,
        "native": {"text": "Hello First Second", "start": None, "end": None, "timing_origin": "aligned",
                   "word_joiner": " ", "words": [
                       {"word": "Hello", "start": .25, "end": .65, "matched": True},
                       {"word": "First", "start": 2.0, "end": 2.5, "matched": True},
                       {"word": "Second", "start": 3.0, "end": 3.5, "matched": True},
                   ]},
    },)
    merged = merge_alignment(asr_rows, align_rows, preserve_native=True)
    projected = project(merged, plan, speech_map, job_id=OpaqueId.mint(IdKind.JOB), references=())
    assert projection_text(projected.header, projected.utterances) == mixed_payload["text"]
    assert [(u.text, round(u.start, 8), round(u.end, 8), u.timing_origin) for u in projected.utterances] == [
        ("Hello ", .2, .7, TimingOrigin.CLOUD_WORD_DERIVED),
        ("(laugh) ", .9, 1.2, TimingOrigin.CLOUD_SEGMENT),
        ("First Second", 2.0, 3.5, TimingOrigin.ALIGNED),
    ]
    assert [row[-1] for row in projected.word_confidence] == [-.1]

    between_payload = _response(
        "One Two (laugh) Three Four",
        _token("One", 5, 5.5), _token("Two", 1, 1.5),
        _token("(laugh)", 3, 3.5, kind="audio_event"),
        _token("Three", 7, 7.5), _token("Four", 4, 4.5),
    )
    between_reading = ELEVENLABS.read(ROUTE, between_payload, candidate=None, interval=chunk, request_data={})
    between_rows = (
        {"record": "audio", "sample_rate": RATE},
        {"record": "chunk-start", "chunk": {"id": "c0"}, "bounds": chunk.worker_chunk(),
         "sample_start": 0, "sample_end": 800},
        *between_reading.segment_rows(chunk),
        {"record": "chunk-end", "chunk": {"id": "c0"}, "status": "complete"},
    )
    assert window_texts(between_rows, SimpleNamespace(plan=plan)) == {"c0": "One Two Three Four"}
    between_align = ({
        "record": "segment", "chunk": {"id": "c0"}, "segment_index": 0,
        "native": {"text": "One Two Three Four", "start": None, "end": None, "timing_origin": "aligned",
                   "word_joiner": " ", "words": [
                       {"word": "One", "start": 1.0, "end": 1.5, "matched": True},
                       {"word": "Two", "start": 2.0, "end": 2.5, "matched": True},
                       {"word": "Three", "start": 4.0, "end": 4.5, "matched": True},
                       {"word": "Four", "start": 5.0, "end": 5.5, "matched": True},
                   ]},
    },)
    between_proj = project(merge_alignment(between_rows, between_align, preserve_native=True),
                           plan, speech_map, job_id=OpaqueId.mint(IdKind.JOB), references=())
    assert projection_text(between_proj.header, between_proj.utterances) == between_payload["text"]
    assert [(u.text, round(u.start, 8), round(u.end, 8), u.timing_origin) for u in between_proj.utterances] == [
        ("One Two ", 1.0, 2.5, TimingOrigin.ALIGNED),
        ("(laugh) ", 3.0, 3.5, TimingOrigin.CLOUD_SEGMENT),
        ("Three Four", 4.0, 5.5, TimingOrigin.ALIGNED),
    ]


def _run_public_aligned_scribe(tmp_path, monkeypatch, name, payload, aligned_units):
    _register_example_scribe(monkeypatch)

    def forbidden(*args, **kwargs):
        raise AssertionError("credential resolution was attempted")

    monkeypatch.setattr("depose.keys.resolve", forbidden)
    root = tmp_path / name
    root.mkdir()
    (root / "models").mkdir()
    source = root / "synthetic.webm"
    source.write_bytes(b"example fake input")
    bundle = root / "bundle"
    request = resolve(call={
        "source.location": str(source), "output.bundle_dir": str(bundle),
        "regions.mode": "off", "routing.model": ROUTE, "routing.zdr": False,
        "features.timestamps": "word", "hints.languages": ("en",),
    })
    policy = ProviderPolicy(request, as_of=OBSERVED_ON, credentials={"elevenlabs": True}, paths=LocalPaths())
    install(policy, root / "models", "cpu")
    seen = []

    class FakeAlignBackend:
        def infer(self, audio, language, text):
            seen.append((language, text))
            return {"text": text, "raw": aligned_units, "units": aligned_units}

    def fake_worker(request_path, output_path, **options):
        assets = verify_model(options["model_digest"], paths=policy.paths)
        cache = root / "align-cache"
        cache.mkdir(exist_ok=True)
        return transformer_worker.run_worker(
            request_path, output_path, engine="qwen3-align", device="cpu", compute_type="float32",
            model_path=Path(assets["path"]), model_manifest_digest=options["model_digest"], hub_cache=cache)

    monkeypatch.setattr(transformer_worker, "load_backend", lambda *args: FakeAlignBackend())
    with JobStore(root / "jobs") as store:
        outcome = provide(request, store=store, policy=policy, runner=TransportTools(duration=8),
                          worker=fake_worker,
                          http_transport=lambda wire: HTTPResponse(200, json.dumps(payload).encode()))
    assert outcome.status.processing is Processing.SUCCEEDED
    assert verify_bundle(bundle) == ()
    doc = view(bundle)
    primary = next(r for r in doc["readings"] if r["id"] == doc["primary_reading_id"])
    manifest = json.loads(read_bytes(bundle / "manifest.json").decode("utf-8"))
    passes = next(
        json.loads(read_bytes(bundle / item["path"]).decode("utf-8"))["data"]["passes"]
        for item in manifest["records"]
        if json.loads(read_bytes(bundle / item["path"]).decode("utf-8"))["kind"] == "transcription-passes"
    )
    align_pass = next(item for item in passes if item["kind"] == "align")
    return root, bundle, seen, primary, align_pass


def test_direct_scribe_unbindable_interleaved_alignment_preserves_order_text_and_speakers(tmp_path, monkeypatch):
    """Normalized interleaved aligner units keep original row order, verbatim spacing, speakers, and event."""
    text = "7  Two? (laugh) Three\u00a0Four!"
    payload = _response(
        text,
        _token("7", 5, 5.5, speaker="speaker_0"),
        _token("Two?", 1, 1.5, speaker="speaker_0"),
        _token("(laugh)", 3, 3.5, kind="audio_event"),
        _token("Three", 7, 7.5, speaker="speaker_1"),
        _token("Four!", 4, 4.5, speaker="speaker_1"),
    )
    units = [
        {"word": "seven", "start": 1.0, "end": 1.5, "matched": True, "reason": None},
        {"word": "Two", "start": 2.0, "end": 2.5, "matched": True, "reason": None},
        {"word": "Three", "start": 4.0, "end": 4.5, "matched": True, "reason": None},
        {"word": "Four", "start": 5.0, "end": 5.5, "matched": True, "reason": None},
    ]
    root, bundle, seen, primary, align_pass = _run_public_aligned_scribe(
        tmp_path, monkeypatch, "interleaved-normalized", payload, units,
    )
    assert seen == [("en", "7  Two? Three\u00a0Four!")]
    assert primary["text"] == text
    assert [(u["text"], u["start"], u["end"], u["timing_origin"], u["words"]) for u in primary["utterances"]] == [
        ("7  Two? ", 0.0, 8.0, "chunk-only", []),
        ("(laugh) ", 3.0, 3.5, "cloud-segment", []),
        ("Three\u00a0Four!", 0.0, 8.0, "chunk-only", []),
    ]
    event, = primary["audio_events"]
    assert (event["text"], event["start"], event["end"]) == ("(laugh)", 3.0, 3.5)
    assert align_pass["alignment"]["matched_units"] == 4
    assert [u["text"] for u in align_pass["alignment"]["units"]] == ["seven", "Two", "Three", "Four"]

    for fmt in ("srt", "vtt"):
        out = root / f"out.{fmt}"
        with pytest.raises(UnrepresentableTimingError):
            convert(bundle, format=fmt, output=out)
        assert not out.exists()
    md_out = root / "out.md"
    convert(bundle, format="md", output=md_out)
    assert verify_conversion(bundle, md_out) == ()

    # At merge/project with speakers enabled, both all-degraded and native-then-untimed preserve verbatim rows,
    # speakers, event ownership, and native confidence under both preserve_native modes.
    region = SpeechRegion(OpaqueId.mint(IdKind.RECORD), 0, 8, Classification.SPEECH, Selection.SELECTED, "synthetic", ())
    speech_map = SpeechMap(OpaqueId.mint(IdKind.SEGMENTATION), 8, P, (), (region,))
    chunk = PlanInterval("c0", region.id, 0, 8, 0, 8)
    plan = ChunkPlan(OpaqueId.mint(IdKind.PLAN), speech_map.id, P, (), {}, EngineLimits(P),
                     Sha256.of(b"synthetic clock"), RATE, 800, SampleClock(0, .01), (chunk,))
    native_first = _response(
        text,
        _token("7", 1.0, 1.5, speaker="speaker_0", score=-.1),
        _token("Two?", 2.0, 2.5, speaker="speaker_0", score=-.2),
        _token("(laugh)", 3.0, 3.5, kind="audio_event"),
        _token("Three", 7.0, 7.5, speaker="speaker_1"),
        _token("Four!", 4.0, 4.5, speaker="speaker_1"),
    )
    align_rows = ({
        "record": "segment", "chunk": {"id": "c0"}, "segment_index": 0,
        "native": {"text": "7  Two? Three\u00a0Four!", "start": None, "end": None, "timing_origin": "aligned",
                   "word_joiner": " ", "words": units},
    },)
    for case_payload, first_expected, expected_conf in (
        (payload, ("7  Two? ", 0.0, 8.0, TimingOrigin.CHUNK_ONLY, "chunk c0 speaker speaker_0"), []),
        (native_first, ("7  Two? ", 1.0, 2.5, TimingOrigin.CLOUD_WORD_DERIVED, "chunk c0 speaker speaker_0"), [-.1, -.2]),
    ):
        reading = ELEVENLABS.read(ROUTE, case_payload, candidate=None, interval=chunk, request_data={},
                                  context=SimpleNamespace(speakers="optional"))
        asr_rows = (
            {"record": "audio", "sample_rate": RATE},
            {"record": "chunk-start", "chunk": {"id": "c0"}, "bounds": chunk.worker_chunk(),
             "sample_start": 0, "sample_end": 800},
            *reading.segment_rows(chunk),
            {"record": "chunk-end", "chunk": {"id": "c0"}, "status": "complete"},
        )
        for preserve_native in (True, False):
            merged = merge_alignment(asr_rows, align_rows, preserve_native=preserve_native)
            projected = project(merged, plan, speech_map, job_id=OpaqueId.mint(IdKind.JOB), references=())
            assert projection_text(projected.header, projected.utterances) == text
            assert [(u.text, round(u.start, 8), round(u.end, 8), u.timing_origin, u.speaker)
                    for u in projected.utterances] == [
                first_expected,
                ("(laugh) ", 3.0, 3.5, TimingOrigin.CLOUD_SEGMENT, None),
                ("Three\u00a0Four!", 0.0, 8.0, TimingOrigin.CHUNK_ONLY, "chunk c0 speaker speaker_1"),
            ]
            assert [row[-1] for row in projected.word_confidence] == expected_conf

    # Ordinary valid punctuation + NBSP + partial-null alignment still binds cleanly and keeps speakers and event.
    valid_text = "One,  Two? (laugh) Three\u00a0Four!"
    valid_payload = _response(
        valid_text,
        _token("One,", 5, 5.5, speaker="speaker_0"),
        _token("Two?", 1, 1.5, speaker="speaker_0"),
        _token("(laugh)", 3, 3.5, kind="audio_event"),
        _token("Three", 7, 7.5, speaker="speaker_1"),
        _token("Four!", 4, 4.5, speaker="speaker_1"),
    )
    valid_reading = ELEVENLABS.read(ROUTE, valid_payload, candidate=None, interval=chunk, request_data={},
                                    context=SimpleNamespace(speakers="optional"))
    valid_asr = (
        {"record": "audio", "sample_rate": RATE},
        {"record": "chunk-start", "chunk": {"id": "c0"}, "bounds": chunk.worker_chunk(),
         "sample_start": 0, "sample_end": 800},
        *valid_reading.segment_rows(chunk),
        {"record": "chunk-end", "chunk": {"id": "c0"}, "status": "complete"},
    )
    valid_align = ({
        "record": "segment", "chunk": {"id": "c0"}, "segment_index": 0,
        "native": {"text": "One,  Two? Three\u00a0Four!", "start": None, "end": None, "timing_origin": "aligned",
                   "word_joiner": " ", "words": [
                       {"word": "One", "start": 1.0, "end": 1.5, "matched": True},
                       {"word": "Two", "start": None, "end": None, "matched": False},
                       {"word": "Three", "start": 4.0, "end": 4.5, "matched": True},
                       {"word": "Four", "start": 5.0, "end": 5.5, "matched": True},
                   ]},
    },)
    valid_proj = project(merge_alignment(valid_asr, valid_align, preserve_native=True),
                         plan, speech_map, job_id=OpaqueId.mint(IdKind.JOB), references=())
    assert projection_text(valid_proj.header, valid_proj.utterances) == valid_text
    assert [(u.text, round(u.start, 8), round(u.end, 8), u.timing_origin, u.speaker)
            for u in valid_proj.utterances] == [
        ("One,  Two? ", 1.0, 1.5, TimingOrigin.ALIGNED, "chunk c0 speaker speaker_0"),
        ("(laugh) ", 3.0, 3.5, TimingOrigin.CLOUD_SEGMENT, None),
        ("Three\u00a0Four!", 4.0, 5.5, TimingOrigin.ALIGNED, "chunk c0 speaker speaker_1"),
    ]
    assert [(w.text, w.start, w.end, w.timing_origin) for w in valid_proj.utterances[0].words] == [
        ("One", 1.0, 1.5, TimingOrigin.ALIGNED),
        ("Two", None, None, TimingOrigin.UNTIMED),
    ]


def test_direct_scribe_unbindable_single_run_preserves_verbatim_spacing_and_subtitles(tmp_path, monkeypatch):
    """Normalized or unbindable single-run aligner units keep verbatim spacing and representable subtitles."""
    text = "7  Two?(laugh)"
    payload = _response(
        text,
        _token("7", 5, 5.5),
        _token("Two?", 1, 1.5),
        _token("(laugh)", 6, 7, kind="audio_event"),
    )
    units = [
        {"word": "seven", "start": 1.0, "end": 1.5, "matched": True, "reason": None},
        {"word": "Two", "start": 2.0, "end": 2.5, "matched": True, "reason": None},
    ]
    root, bundle, seen, primary, align_pass = _run_public_aligned_scribe(
        tmp_path, monkeypatch, "single-normalized", payload, units,
    )
    assert seen == [("en", "7  Two?")]
    assert primary["text"] == text
    assert [(u["text"], u["start"], u["end"], u["timing_origin"], u["words"]) for u in primary["utterances"]] == [
        ("7  Two?", 0.0, 8.0, "chunk-only", []),
        ("(laugh)", 6.0, 7.0, "cloud-segment", []),
    ]
    event, = primary["audio_events"]
    assert (event["text"], event["start"], event["end"]) == ("(laugh)", 6.0, 7.0)
    assert align_pass["alignment"]["matched_units"] == 2
    assert [u["text"] for u in align_pass["alignment"]["units"]] == ["seven", "Two"]

    for fmt, speech_cue, event_cue in (
        ("srt", "00:00:00,000 --> 00:00:08,000\n7  Two?", "00:00:06,000 --> 00:00:07,000\n(laugh)"),
        ("vtt", "00:00:00.000 --> 00:00:08.000\n7  Two?", "00:00:06.000 --> 00:00:07.000\n(laugh)"),
    ):
        out = root / f"out.{fmt}"
        descriptor = convert(bundle, format=fmt, output=out)
        assert verify_conversion(bundle, out) == ()
        body = out.read_text()
        assert speech_cue in body and event_cue in body
        assert "chunk-only" in descriptor.converter.options["timing_quality"]

    # Matching alnum units that cannot bind verbatim (e.g. stripped apostrophe) also preserve no-space verbatim text.
    region = SpeechRegion(OpaqueId.mint(IdKind.RECORD), 0, 8, Classification.SPEECH, Selection.SELECTED, "synthetic", ())
    speech_map = SpeechMap(OpaqueId.mint(IdKind.SEGMENTATION), 8, P, (), (region,))
    chunk = PlanInterval("c0", region.id, 0, 8, 0, 8)
    plan = ChunkPlan(OpaqueId.mint(IdKind.PLAN), speech_map.id, P, (), {}, EngineLimits(P),
                     Sha256.of(b"synthetic clock"), RATE, 800, SampleClock(0, .01), (chunk,))
    contraction = _response(
        "I don't(laugh)",
        _token("I", 5, 5.5),
        _token("don't", 1, 1.5),
        _token("(laugh)", 6, 7, kind="audio_event"),
    )
    reading = ELEVENLABS.read(ROUTE, contraction, candidate=None, interval=chunk, request_data={})
    asr_rows = (
        {"record": "audio", "sample_rate": RATE},
        {"record": "chunk-start", "chunk": {"id": "c0"}, "bounds": chunk.worker_chunk(),
         "sample_start": 0, "sample_end": 800},
        *reading.segment_rows(chunk),
        {"record": "chunk-end", "chunk": {"id": "c0"}, "status": "complete"},
    )
    align_rows = ({
        "record": "segment", "chunk": {"id": "c0"}, "segment_index": 0,
        "native": {"text": "I don't", "start": None, "end": None, "timing_origin": "aligned",
                   "word_joiner": " ", "words": [
                       {"word": "I", "start": 1.0, "end": 1.2, "matched": True},
                       {"word": "dont", "start": 1.3, "end": 1.8, "matched": True},
                   ]},
    },)
    projected = project(merge_alignment(asr_rows, align_rows, preserve_native=True),
                        plan, speech_map, job_id=OpaqueId.mint(IdKind.JOB), references=())
    assert projection_text(projected.header, projected.utterances) == "I don't(laugh)"
    assert [(u.text, round(u.start, 8), round(u.end, 8), u.timing_origin) for u in projected.utterances] == [
        ("I don't", 0.0, 8.0, TimingOrigin.CHUNK_ONLY),
        ("(laugh)", 6.0, 7.0, TimingOrigin.CLOUD_SEGMENT),
    ]


def _run_public_enrich_scribe(tmp_path, monkeypatch, name, payloads, aligner, *,
                              speakers=None, duration=8, chunk_seconds=None, route=ROUTE, credentials=None,
                              timestamps="chunk", as_of=OBSERVED_ON):
    _register_example_scribe(monkeypatch)

    def forbidden(*args, **kwargs):
        raise AssertionError("credential resolution was attempted")

    monkeypatch.setattr("depose.keys.resolve", forbidden)
    root = tmp_path / name
    root.mkdir()
    (root / "models").mkdir()
    source = root / "synthetic.webm"
    source.write_bytes(b"example fake input")
    bundle = root / "bundle"
    call = {
        "source.location": str(source), "output.bundle_dir": str(bundle),
        "regions.mode": "off", "routing.model": route, "routing.zdr": False,
        "features.timestamps": timestamps,
    }
    if speakers is not None:
        call["features.speakers"] = speakers
    if chunk_seconds is not None:
        call["audio.chunk_seconds"] = chunk_seconds
    request = resolve(call=call)
    creds = credentials if credentials is not None else {"elevenlabs": True}
    policy = ProviderPolicy(request, as_of=as_of, credentials=creds, paths=LocalPaths())
    install(policy, root / "models", "cpu")
    seen = []

    class FakeAlignBackend:
        def infer(self, audio, language, text):
            seen.append((language, text))
            units = aligner(text) if callable(aligner) else aligner
            return {"text": text, "raw": units, "units": units}

    def fake_worker(request_path, output_path, **options):
        assets = verify_model(options["model_digest"], paths=policy.paths)
        cache = root / "align-cache"
        cache.mkdir(exist_ok=True)
        return transformer_worker.run_worker(
            request_path, output_path, engine="qwen3-align", device="cpu", compute_type="float32",
            model_path=Path(assets["path"]), model_manifest_digest=options["model_digest"], hub_cache=cache)

    monkeypatch.setattr(transformer_worker, "load_backend", lambda *args: FakeAlignBackend())
    responses = iter(payloads if isinstance(payloads, list) else [payloads])
    with JobStore(root / "jobs") as store:
        src = provide(request, store=store, policy=policy, runner=TransportTools(duration=duration),
                      worker=fake_worker,
                      http_transport=lambda wire: HTTPResponse(200, json.dumps(next(responses)).encode()))
        assert src.status.processing is Processing.SUCCEEDED
        assert verify_bundle(bundle) == ()
        src_before = tree(bundle)
        src_doc = view(bundle)
        src_primary = next(r for r in src_doc["readings"] if r["id"] == src_doc["primary_reading_id"])
        enr = enrich(src.job_id, align=True, language="en", profile="cpu", store=store, policy=policy,
                     runner=TransportTools(duration=duration), worker=fake_worker)
        assert tree(bundle) == src_before
    enr_bundle = Path(enr.data["bundle_dir"])
    assert verify_bundle(enr_bundle) == ()
    enr_doc = view(enr_bundle)
    enr_primary = next(r for r in enr_doc["readings"] if r["id"] == enr_doc["primary_reading_id"])
    return root, bundle, enr_bundle, seen, src_primary, enr, enr_primary


def test_direct_scribe_enrich_partial_binding_preserves_order_and_refuses_backwards_subtitles(tmp_path, monkeypatch):
    """Partial alignment binding in enrich keeps source order, coarse fallback, and honest subtitle refusal."""
    text = "First (laugh) I don't"
    payload = _response(
        text,
        _token("First", 1.0, 1.5),
        _token("(laugh)", 3.0, 3.5, kind="audio_event"),
        _token("I", 7.0, 7.5),
        _token("don't", 4.0, 4.5),
    )
    units = [
        {"word": "First", "start": 1.25, "end": 1.75, "matched": True, "reason": None},
        {"word": "I", "start": 4.0, "end": 4.5, "matched": True, "reason": None},
        {"word": "dont", "start": 5.0, "end": 5.5, "matched": True, "reason": None},
    ]
    root, src_bundle, enr_bundle, seen, src_primary, enr, primary = _run_public_enrich_scribe(
        tmp_path, monkeypatch, "enrich-partial", payload, units,
    )
    assert seen == [("en", "First I don't")]
    assert src_primary["text"] == text
    for fmt in ("srt", "vtt"):
        out = root / f"src.{fmt}"
        with pytest.raises(UnrepresentableTimingError):
            convert(src_bundle, format=fmt, output=out)
        assert not out.exists()

    assert enr.status.processing is Processing.SUCCEEDED and enr.problems == ()
    assert primary["text"] == text
    assert [(u["text"], u["start"], u["end"], u["timing_origin"], u["speaker"]) for u in primary["utterances"]] == [
        ("First ", 1.25, 1.75, "aligned", None),
        ("(laugh) ", 3.0, 3.5, "cloud-segment", None),
        ("I don't", 0.0, 8.0, "chunk-only", None),
    ]
    src_first, src_event, src_unbound = src_primary["utterances"]
    enr_first, enr_event, enr_unbound = primary["utterances"]
    assert enr_first["source_unit"]["source_utterance_id"] == src_first["id"]
    assert enr_first["layers"]["timing"]["path"] != enr_first["layers"]["text"]["path"]
    assert [(w["text"], w["start"], w["end"], w["timing_origin"]) for w in enr_first["words"]] == [
        ("First", 1.25, 1.75, "aligned")]
    assert enr_event["id"] == src_event["id"]
    assert enr_event["layers"]["timing"]["path"] == enr_event["layers"]["text"]["path"]
    assert enr_unbound["id"] == src_unbound["id"]
    assert enr_unbound["layers"]["timing"]["path"] == enr_unbound["layers"]["text"]["path"]
    assert enr_unbound["words"] == []
    event, = primary["audio_events"]
    assert (event["text"], event["start"], event["end"]) == ("(laugh)", 3.0, 3.5)
    assert event["evidence"]["path"].startswith("records/")

    _, serialized_rows = read_projection(enr_bundle)
    serialized = [r for r in serialized_rows if isinstance(r, Utterance)]
    assert [(u.text, u.start, u.end, u.timing_origin) for u in serialized] == [
        ("First ", 1.25, 1.75, TimingOrigin.ALIGNED),
        ("(laugh) ", 3.0, 3.5, TimingOrigin.CLOUD_SEGMENT),
        ("I don't", 0.0, 8.0, TimingOrigin.CHUNK_ONLY),
    ]
    for fmt in ("srt", "vtt"):
        out = root / f"enr.{fmt}"
        with pytest.raises(UnrepresentableTimingError):
            convert(enr_bundle, format=fmt, output=out)
        assert not out.exists()
    for fmt in ("md", "segments-jsonl"):
        out = root / f"enr.{fmt}"
        convert(enr_bundle, format=fmt, output=out)
        assert verify_conversion(enr_bundle, out) == ()


def test_direct_scribe_enrich_attributed_runs_update_speakers_and_keep_event(tmp_path, monkeypatch):
    """Exact attributed multi-run enrich updates both lexical timings, keeps speakers and event, and verifies export."""
    text = "First (laugh) Last"
    payload = _response(
        text,
        _token("First", 1.0, 1.5, speaker="A"),
        _token("(laugh)", 3.0, 3.5, kind="audio_event"),
        _token("Last", 4.0, 4.5, speaker="B"),
    )
    units = [
        {"word": "First", "start": 1.25, "end": 1.75, "matched": True, "reason": None},
        {"word": "Last", "start": 4.25, "end": 4.75, "matched": True, "reason": None},
    ]
    root, _, enr_bundle, seen, src_primary, enr, primary = _run_public_enrich_scribe(
        tmp_path, monkeypatch, "enrich-attributed", payload, units, speakers="optional",
    )
    assert seen == [("en", "First Last")]
    assert enr.status.processing is Processing.SUCCEEDED and enr.problems == ()
    assert primary["text"] == text
    assert primary["speaker_scope"] == "chunk-local"
    assert [(u["text"], u["start"], u["end"], u["timing_origin"], u["speaker"]) for u in primary["utterances"]] == [
        ("First ", 1.25, 1.75, "aligned", "chunk chunk-1 speaker A"),
        ("(laugh) ", 3.0, 3.5, "cloud-segment", None),
        ("Last", 4.25, 4.75, "aligned", "chunk chunk-1 speaker B"),
    ]
    src_first, src_event, src_last = src_primary["utterances"]
    enr_first, enr_event, enr_last = primary["utterances"]
    for enr_u, src_u, sid in ((enr_first, src_first, "A"), (enr_last, src_last, "B")):
        assert enr_u["source_unit"]["source_utterance_id"] == src_u["id"]
        assert enr_u["source_unit"]["speaker_scope"] == "chunk-local"
        assert enr_u["source_unit"]["speaker_id"] == sid
        assert enr_u["layers"]["timing"]["path"] != enr_u["layers"]["text"]["path"]
    assert enr_event["id"] == src_event["id"]
    assert enr_event["layers"]["timing"]["path"] == enr_event["layers"]["text"]["path"]
    event, = primary["audio_events"]
    assert (event["text"], event["start"], event["end"]) == ("(laugh)", 3.0, 3.5)
    assert event["evidence"]["path"].startswith("records/")

    _, serialized_rows = read_projection(enr_bundle)
    serialized = [r for r in serialized_rows if isinstance(r, Utterance)]
    assert [(u.text, u.start, u.end, u.timing_origin, u.speaker) for u in serialized] == [
        ("First ", 1.25, 1.75, TimingOrigin.ALIGNED, "chunk chunk-1 speaker A"),
        ("(laugh) ", 3.0, 3.5, TimingOrigin.CLOUD_SEGMENT, None),
        ("Last", 4.25, 4.75, TimingOrigin.ALIGNED, "chunk chunk-1 speaker B"),
    ]
    for fmt, cues in (
        ("srt", (
            "00:00:01,250 --> 00:00:01,750\nchunk chunk-1 speaker A: First",
            "00:00:03,000 --> 00:00:03,500\n(laugh)",
            "00:00:04,250 --> 00:00:04,750\nchunk chunk-1 speaker B: Last",
        )),
        ("vtt", (
            "00:00:01.250 --> 00:00:01.750\n<v chunk chunk-1 speaker A>First</v>",
            "00:00:03.000 --> 00:00:03.500\n(laugh)",
            "00:00:04.250 --> 00:00:04.750\n<v chunk chunk-1 speaker B>Last</v>",
        )),
    ):
        out = root / f"enr.{fmt}"
        descriptor = convert(enr_bundle, format=fmt, output=out)
        assert verify_conversion(enr_bundle, out) == ()
        body = out.read_text()
        positions = [body.index(cue) for cue in cues]
        assert positions == sorted(positions)
        assert "chunk-only" not in descriptor.converter.options["timing_quality"]
        provenance = unit_provenance(enr_bundle, descriptor)
        assert provenance[enr_first["id"]]["source"]["source_utterance_id"] == src_first["id"]
        assert provenance[enr_last["id"]]["source"]["source_utterance_id"] == src_last["id"]


def test_direct_scribe_enrich_multiwindow_and_ordinary_route_controls(tmp_path, monkeypatch):
    """Multi-window Scribe enrich keeps window/row order, boundary events, and speakers; ordinary enrich stays intact."""
    # 1. Multi-window padded Scribe with boundary event owned once by chunk-2 and attributed speakers in both windows.
    # Cores: chunk-1 [0, 8) input [0, 9]; chunk-2 [8, 15) input [7, 15].
    chunk1 = _response(
        "First Second (laugh)",
        _token("First", 1.0, 1.5, speaker="A"),
        _token("Second", 4.0, 4.5, speaker="B"),
        _token("(laugh)", 8.25, 8.75, kind="audio_event"),
    )
    chunk2 = _response(
        "(laugh) Third (clap) Last",
        _token("(laugh)", 1.25, 1.75, kind="audio_event"),
        _token("Third", 3.0, 3.5, speaker="C"),
        _token("(clap)", 4.5, 5.0, kind="audio_event"),
        _token("Last", 6.0, 6.5, speaker="D"),
    )

    def multi_aligner(text):
        if text == "First Second ":
            return [
                {"word": "First", "start": 1.25, "end": 1.75, "matched": True},
                {"word": "Second", "start": 4.25, "end": 4.75, "matched": True},
            ]
        assert text == "Third Last"
        return [
            {"word": "Third", "start": 3.25, "end": 3.75, "matched": True},
            {"word": "Last", "start": 6.25, "end": 6.75, "matched": True},
        ]

    root, _, enr_bundle, seen, _, enr, primary = _run_public_enrich_scribe(
        tmp_path, monkeypatch, "enrich-multiwindow", [chunk1, chunk2], multi_aligner,
        speakers="optional", duration=15, chunk_seconds=8,
    )
    assert enr.status.processing is Processing.SUCCEEDED and enr.problems == ()
    assert seen == [("en", "First Second "), ("en", "Third Last")]
    assert [(u["text"], round(u["start"], 6), round(u["end"], 6), u["timing_origin"], u["speaker"])
            for u in primary["utterances"]] == [
        ("First ", 1.25, 1.75, "aligned", "chunk chunk-1 speaker A"),
        ("Second ", 4.25, 4.75, "aligned", "chunk chunk-1 speaker B"),
        ("(laugh) ", 8.25, 8.75, "cloud-segment", None),
        ("Third ", 10.25, 10.75, "aligned", "chunk chunk-2 speaker C"),
        ("(clap) ", 11.5, 12.0, "cloud-segment", None),
        ("Last", 13.25, 13.75, "aligned", "chunk chunk-2 speaker D"),
    ]
    assert [(e["text"], round(e["start"], 6), round(e["end"], 6), e["window"]) for e in primary["audio_events"]] == [
        ("(laugh)", 8.25, 8.75, "chunk-2"),
        ("(clap)", 11.5, 12.0, "chunk-2"),
    ]
    for fmt in ("srt", "vtt"):
        out = root / f"multi.{fmt}"
        convert(enr_bundle, format=fmt, output=out)
        assert verify_conversion(enr_bundle, out) == ()

    # 2. Multi-window where chunk-1 stays untouched (mixed native + event + chunk-only) while chunk-2 aligns:
    # untouched chunk-1 must keep its exact source order instead of sorting its 0..8 run to the front.
    untouched_chunk1 = _response(
        "First (laugh) I don't",
        _token("First", 1.0, 1.5),
        _token("(laugh)", 3.0, 3.5, kind="audio_event"),
        _token("I", 7.0, 7.5),
        _token("don't", 4.0, 4.5),
    )
    aligned_chunk2 = _response("Next", _token("Next", 3.0, 3.5))

    def partial_multi_aligner(text):
        if text == "First I don't":
            return [{"word": "mismatch", "start": 1.0, "end": 1.5, "matched": True}]
        assert text == "Next"
        return [{"word": "Next", "start": 3.25, "end": 3.75, "matched": True}]

    _, _, partial_enr_bundle, _, _, partial_enr, partial_primary = _run_public_enrich_scribe(
        tmp_path, monkeypatch, "enrich-multiwindow-untouched", [untouched_chunk1, aligned_chunk2],
        partial_multi_aligner, duration=15, chunk_seconds=8,
    )
    assert partial_enr.status.processing is Processing.SUCCEEDED
    assert [(u["text"], round(u["start"], 6), round(u["end"], 6), u["timing_origin"])
            for u in partial_primary["utterances"]] == [
        ("First ", 1.0, 1.5, "cloud-word-derived"),
        ("(laugh) ", 3.0, 3.5, "cloud-segment"),
        ("I don't", 0.0, 8.0, "chunk-only"),
        ("Next", 10.25, 10.75, "aligned"),
    ]
    with pytest.raises(UnrepresentableTimingError):
        convert(partial_enr_bundle, format="srt", output=tmp_path / "enrich-multiwindow-untouched" / "out.srt")

    # 3. Ordinary unstructured non-Scribe enrich positive control keeps whole-window alignment and verified export.
    ord_root, _, ord_bundle, ord_seen, _, ord_enr, ord_primary = _run_public_enrich_scribe(
        tmp_path, monkeypatch, "enrich-ordinary", {"text": "Hello world"},
        [
            {"word": "Hello", "start": 1.0, "end": 1.5, "matched": True},
            {"word": "world", "start": 2.0, "end": 2.5, "matched": True},
        ],
        route="openai:gpt-transcribe", credentials={"openai": True},
    )
    assert ord_enr.status.processing is Processing.SUCCEEDED and ord_enr.problems == ()
    assert ord_seen == [("en", "Hello world")]
    assert [(u["text"], u["start"], u["end"], u["timing_origin"]) for u in ord_primary["utterances"]] == [
        ("Hello world", 1.0, 2.5, "aligned"),
    ]
    for fmt in ("srt", "vtt"):
        out = ord_root / f"ord.{fmt}"
        convert(ord_bundle, format=fmt, output=out)
        assert verify_conversion(ord_bundle, out) == ()


def test_direct_scribe_enrich_preserves_fully_omitted_padding_run_and_owned_control(tmp_path, monkeypatch):
    """Structured enrich keeps an originally owned run when alignment projects all its words into padding."""
    chunk1 = _response("Left", _token("Left", 2.0, 2.5))
    chunk2 = _response(
        "Echo (laugh) Echo",
        _token("Echo", 1.15, 1.35, speaker="A"),
        _token("(laugh)", 3.0, 3.5, kind="audio_event"),
        _token("Echo", 5.0, 5.5, speaker="A"),
    )

    def omitted_aligner(text):
        if text == "Left":
            return [{"word": "Left", "start": 2.1, "end": 2.6, "matched": True}]
        assert text == "Echo Echo"
        return [
            {"word": "Echo", "start": 0.3, "end": 0.5, "matched": True},
            {"word": "Echo", "start": 5.25, "end": 5.75, "matched": True},
        ]

    root, src_bundle, enr_bundle, seen, src_primary, enr, primary = _run_public_enrich_scribe(
        tmp_path, monkeypatch, "enrich-padding-omitted", [chunk1, chunk2], omitted_aligner,
        speakers="optional", duration=15, chunk_seconds=8,
    )
    assert seen == [("en", "Left"), ("en", "Echo Echo")]
    assert enr.status.processing is Processing.SUCCEEDED and enr.problems == ()
    assert src_primary["text"] == "Left Echo (laugh) Echo"
    assert primary["text"] == "Left Echo (laugh) Echo"
    assert [(u["text"], round(u["start"], 6), round(u["end"], 6), u["timing_origin"], u["speaker"])
            for u in primary["utterances"]] == [
        ("Left", 2.1, 2.6, "aligned", None),
        ("Echo ", 8.15, 8.35, "cloud-word-derived", "chunk chunk-2 speaker A"),
        ("(laugh) ", 10.0, 10.5, "cloud-segment", None),
        ("Echo", 12.25, 12.75, "aligned", "chunk chunk-2 speaker A"),
    ]
    src_left, src_echo1, src_event, src_echo2 = src_primary["utterances"]
    enr_left, enr_echo1, enr_event, enr_echo2 = primary["utterances"]
    assert enr_left["source_unit"]["source_utterance_id"] == src_left["id"]
    assert enr_echo1["id"] == src_echo1["id"]
    assert enr_echo1["layers"]["timing"]["path"] == enr_echo1["layers"]["text"]["path"]
    assert enr_event["id"] == src_event["id"]
    assert enr_echo2["source_unit"]["source_utterance_id"] == src_echo2["id"]
    assert enr_echo2["source_unit"]["source_utterance_id"] != src_echo1["id"]
    assert enr_echo2["layers"]["timing"]["path"] != enr_echo2["layers"]["text"]["path"]
    event, = primary["audio_events"]
    assert (event["text"], event["start"], event["end"], event["window"]) == ("(laugh)", 10.0, 10.5, "chunk-2")
    assert event["evidence"]["path"] == src_primary["audio_events"][0]["evidence"]["path"]

    for fmt, expected_cues in (
        ("srt", (
            "00:00:02,100 --> 00:00:02,600\nLeft",
            "00:00:08,150 --> 00:00:08,350\nchunk chunk-2 speaker A: Echo",
            "00:00:10,000 --> 00:00:10,500\n(laugh)",
            "00:00:12,250 --> 00:00:12,750\nchunk chunk-2 speaker A: Echo",
        )),
        ("vtt", (
            "00:00:02.100 --> 00:00:02.600\nLeft",
            "00:00:08.150 --> 00:00:08.350\n<v chunk chunk-2 speaker A>Echo</v>",
            "00:00:10.000 --> 00:00:10.500\n(laugh)",
            "00:00:12.250 --> 00:00:12.750\n<v chunk chunk-2 speaker A>Echo</v>",
        )),
    ):
        for label, bundle in (("src", src_bundle), ("enr", enr_bundle)):
            out = root / f"{label}.{fmt}"
            descriptor = convert(bundle, format=fmt, output=out)
            assert verify_conversion(bundle, out) == ()
            if label == "enr":
                body = out.read_text()
                positions = [body.index(cue) for cue in expected_cues]
                assert positions == sorted(positions)
                assert descriptor.converter.options["timing_quality"] == [
                    "aligned", "cloud-segment", "cloud-word-derived",
                ]

    # Same-text owned control: when the first aligned Echo lands in chunk-2 core, both align to distinct original IDs.
    def owned_aligner(text):
        if text == "Left":
            return [{"word": "Left", "start": 2.1, "end": 2.6, "matched": True}]
        return [
            {"word": "Echo", "start": 1.35, "end": 1.55, "matched": True},
            {"word": "Echo", "start": 5.25, "end": 5.75, "matched": True},
        ]

    owned_root, _, owned_bundle, _, owned_src, owned_enr, owned_primary = _run_public_enrich_scribe(
        tmp_path, monkeypatch, "enrich-padding-owned-control", [chunk1, chunk2], owned_aligner,
        speakers="optional", duration=15, chunk_seconds=8,
    )
    assert owned_enr.status.processing is Processing.SUCCEEDED and owned_enr.problems == ()
    assert owned_primary["text"] == "Left Echo (laugh) Echo"
    assert [(u["text"], round(u["start"], 6), round(u["end"], 6), u["timing_origin"])
            for u in owned_primary["utterances"]] == [
        ("Left", 2.1, 2.6, "aligned"),
        ("Echo ", 8.35, 8.55, "aligned"),
        ("(laugh) ", 10.0, 10.5, "cloud-segment"),
        ("Echo", 12.25, 12.75, "aligned"),
    ]
    assert owned_primary["utterances"][1]["source_unit"]["source_utterance_id"] == owned_src["utterances"][1]["id"]
    assert owned_primary["utterances"][3]["source_unit"]["source_utterance_id"] == owned_src["utterances"][3]["id"]
    for fmt in ("srt", "vtt"):
        out = owned_root / f"owned.{fmt}"
        descriptor = convert(owned_bundle, format=fmt, output=out)
        assert verify_conversion(owned_bundle, out) == ()
        assert descriptor.converter.options["timing_quality"] == ["aligned", "cloud-segment"]


def test_direct_scribe_enrich_preserves_partially_clipped_run_and_avoids_padding_duplication(tmp_path, monkeypatch):
    """Structured enrich retains full source text when aligned words are clipped and never duplicates padding rows."""
    chunk1 = _response(
        "Left Echo",
        _token("Left", 2.0, 2.5, speaker="A"),
        _token("Echo", 8.15, 8.35, speaker="B"),
    )
    chunk2 = _response(
        "Echo more (laugh) Echo",
        _token("Echo", 1.15, 1.35, speaker="A"),
        _token("more", 2.0, 2.25, speaker="A"),
        _token("(laugh)", 3.0, 3.5, kind="audio_event"),
        _token("Echo", 5.0, 5.5, speaker="A"),
    )

    def clipped_aligner(text):
        if text == "Left Echo":
            # Shifts chunk-1's unowned right-padding Echo into chunk-1 core; must not duplicate chunk-2's Echo.
            return [
                {"word": "Left", "start": 2.1, "end": 2.6, "matched": True},
                {"word": "Echo", "start": 7.3, "end": 7.5, "matched": True},
            ]
        assert text == "Echo more Echo"
        return [
            {"word": "Echo", "start": 0.3, "end": 0.5, "matched": True},
            {"word": "more", "start": 2.1, "end": 2.35, "matched": True},
            {"word": "Echo", "start": 5.25, "end": 5.75, "matched": True},
        ]

    root, src_bundle, enr_bundle, seen, src_primary, enr, primary = _run_public_enrich_scribe(
        tmp_path, monkeypatch, "enrich-padding-clipped", [chunk1, chunk2], clipped_aligner,
        speakers="optional", duration=15, chunk_seconds=8,
    )
    assert seen == [("en", "Left Echo"), ("en", "Echo more Echo")]
    assert enr.status.processing is Processing.SUCCEEDED and enr.problems == ()
    assert src_primary["text"] == "Left Echo more (laugh) Echo"
    assert primary["text"] == "Left Echo more (laugh) Echo"
    assert [(u["text"], round(u["start"], 6), round(u["end"], 6), u["timing_origin"], u["speaker"])
            for u in primary["utterances"]] == [
        ("Left ", 2.1, 2.6, "aligned", "chunk chunk-1 speaker A"),
        ("Echo more ", 8.15, 9.25, "cloud-word-derived", "chunk chunk-2 speaker A"),
        ("(laugh) ", 10.0, 10.5, "cloud-segment", None),
        ("Echo", 12.25, 12.75, "aligned", "chunk chunk-2 speaker A"),
    ]
    src_left, src_clipped, src_event, src_echo2 = src_primary["utterances"]
    enr_left, enr_clipped, enr_event, enr_echo2 = primary["utterances"]
    assert enr_left["source_unit"]["source_utterance_id"] == src_left["id"]
    assert enr_clipped["id"] == src_clipped["id"]
    assert enr_clipped["layers"]["timing"]["path"] == enr_clipped["layers"]["text"]["path"]
    assert [(w["text"], round(w["start"], 6), round(w["end"], 6)) for w in enr_clipped["words"]] == [
        ("Echo", 8.15, 8.35), ("more", 9.0, 9.25),
    ]
    assert enr_event["id"] == src_event["id"]
    assert enr_echo2["source_unit"]["source_utterance_id"] == src_echo2["id"]
    for fmt, expected_cues in (
        ("srt", (
            "00:00:02,100 --> 00:00:02,600\nchunk chunk-1 speaker A: Left",
            "00:00:08,150 --> 00:00:09,250\nchunk chunk-2 speaker A: Echo more",
            "00:00:10,000 --> 00:00:10,500\n(laugh)",
            "00:00:12,250 --> 00:00:12,750\nchunk chunk-2 speaker A: Echo",
        )),
        ("vtt", (
            "00:00:02.100 --> 00:00:02.600\n<v chunk chunk-1 speaker A>Left</v>",
            "00:00:08.150 --> 00:00:09.250\n<v chunk chunk-2 speaker A>Echo more</v>",
            "00:00:10.000 --> 00:00:10.500\n(laugh)",
            "00:00:12.250 --> 00:00:12.750\n<v chunk chunk-2 speaker A>Echo</v>",
        )),
    ):
        for label, bundle in (("src", src_bundle), ("enr", enr_bundle)):
            out = root / f"{label}.{fmt}"
            descriptor = convert(bundle, format=fmt, output=out)
            assert verify_conversion(bundle, out) == ()
            if label == "enr":
                body = out.read_text()
                positions = [body.index(cue) for cue in expected_cues]
                assert positions == sorted(positions)
                assert descriptor.converter.options["timing_quality"] == [
                    "aligned", "cloud-segment", "cloud-word-derived",
                ]

    # When every aligned word in a structured window falls into padding (candidate emits no rows for that window),
    # or a chunk-only fallback run falls into padding, retain the original utterances and fallback timing intact.
    from depose.project import merge_timing
    region = SpeechRegion(OpaqueId.mint(IdKind.RECORD), 0, 15, Classification.SPEECH,
                          Selection.SELECTED, "synthetic", ())
    speech_map = SpeechMap(OpaqueId.mint(IdKind.SEGMENTATION), 15, P, (), (region,))
    c0, c1 = PlanInterval("c0", region.id, 0, 8, 0, 9), PlanInterval("c1", region.id, 8, 15, 7, 15)
    plan = ChunkPlan(OpaqueId.mint(IdKind.PLAN), speech_map.id, P, (), {}, EngineLimits(P),
                     Sha256.of(b"all-padding"), RATE, 15 * RATE, SampleClock(0, .01), (c0, c1))
    src_rows = (
        {"record": "audio", "sample_rate": RATE},
        {"record": "chunk-start", "chunk": {"id": c0.id}, "bounds": c0.worker_chunk(), "sample_start": 0, "sample_end": 900},
        {"record": "segment", "chunk": {"id": c0.id}, "segment_index": 0,
         "native": {"text": "Left", "verbatim_fragments": True, "word_timing_origin": "native-cloud-word",
                    "words": [{"word": "Left", "text_fragment": "Left", "start": 2.0, "end": 2.5}]}},
        {"record": "chunk-end", "chunk": {"id": c0.id}, "status": "complete"},
        {"record": "chunk-start", "chunk": {"id": c1.id}, "bounds": c1.worker_chunk(), "sample_start": 700, "sample_end": 1500},
        {"record": "segment", "chunk": {"id": c1.id}, "segment_index": 0,
         "native": {"text": "Fallback", "verbatim_fragments": True, "words": []}},
        {"record": "chunk-end", "chunk": {"id": c1.id}, "status": "complete"},
    )
    cand_rows = (
        *src_rows[:2],
        {"record": "segment", "chunk": {"id": c0.id}, "segment_index": 0, "_source_partitioned": True,
         "native": {"text": "Left", "verbatim_fragments": True, "timing_origin": "aligned",
                    "words": [{"word": "Left", "text_fragment": "Left", "start": 2.1, "end": 2.6}]}},
        src_rows[3], src_rows[4],
        {"record": "segment", "chunk": {"id": c1.id}, "segment_index": 0, "_source_partitioned": True,
         "native": {"text": "Fallback", "verbatim_fragments": True, "timing_origin": "aligned",
                    "words": [{"word": "Fallback", "text_fragment": "Fallback", "start": 0.3, "end": 0.5}]}},
        src_rows[6],
    )
    job = OpaqueId.mint(IdKind.JOB)
    src_proj = project(src_rows, plan, speech_map, job_id=job, references=())
    cand_proj = project(cand_rows, plan, speech_map, job_id=job, references=(), text_ownership=False)
    assert [u.text for u in cand_proj.utterances] == ["Left"]
    merged = merge_timing(src_proj, cand_proj, aligned_windows=(c0.id, c1.id), raw_source=src_proj, plan=plan)
    assert [(u.text, round(u.start, 6), round(u.end, 6), u.timing_origin) for u in merged.utterances] == [
        ("Left", 2.1, 2.6, TimingOrigin.ALIGNED),
        ("Fallback", 8.0, 15.0, TimingOrigin.CHUNK_ONLY),
    ]
    assert merged.utterances[1].id == src_proj.utterances[1].id


def test_unstructured_overlapping_windows_enrich_chronologically_and_mixed_windows_preserve_structured_order(
    tmp_path, monkeypatch,
):
    """Unstructured segment overlaps keep chronological subtitle order; mixed merges keep structured order."""
    payloads = [
        {"text": "Late", "segments": [{"text": "Late", "start": 7.8, "end": 8.2}]},
        {"text": "Early", "segments": [{"text": "Early", "start": 0.3, "end": 1.5}]},
        {"text": "Last", "segments": [{"text": "Last", "start": 2.0, "end": 2.5}]},
    ]

    def partial_aligner(text):
        if text == "Last":
            return [{"word": "Last", "start": 3.0, "end": 3.5, "matched": True}]
        return [{"word": text, "start": None, "end": None, "matched": False}]

    root, src_bundle, enr_bundle, seen, src_primary, enr, primary = _run_public_enrich_scribe(
        tmp_path, monkeypatch, "enrich-ordinary-overlap", payloads, partial_aligner,
        duration=22, chunk_seconds=8, route="openai:example-timed", credentials={"openai": True},
        timestamps="segment",
    )
    assert seen == [("en", "Late"), ("en", "Early"), ("en", "Last")]
    assert enr.status.processing is Processing.SUCCEEDED and enr.problems == ()
    for fmt in ("srt", "vtt"):
        out = root / f"src.{fmt}"
        with pytest.raises(UnrepresentableTimingError):
            convert(src_bundle, format=fmt, output=out)
        assert not out.exists()

    assert [(u["text"], round(u["start"], 6), round(u["end"], 6), u["timing_origin"])
            for u in primary["utterances"]] == [
        ("Early", 7.3, 8.5, "engine"),
        ("Late", 7.8, 8.2, "engine"),
        ("Last", 18.0, 18.5, "aligned"),
    ]
    src_late, src_early, src_last = src_primary["utterances"]
    enr_early, enr_late, enr_last = primary["utterances"]
    assert enr_early["id"] == src_early["id"]
    assert enr_late["id"] == src_late["id"]
    assert enr_last["source_unit"]["source_utterance_ids"] == [src_last["id"]]
    for fmt, cues in (
        ("srt", (
            "00:00:07,300 --> 00:00:08,500\nEarly",
            "00:00:07,800 --> 00:00:08,200\nLate",
            "00:00:18,000 --> 00:00:18,500\nLast",
        )),
        ("vtt", (
            "00:00:07.300 --> 00:00:08.500\nEarly",
            "00:00:07.800 --> 00:00:08.200\nLate",
            "00:00:18.000 --> 00:00:18.500\nLast",
        )),
    ):
        out = root / f"enr.{fmt}"
        descriptor = convert(enr_bundle, format=fmt, output=out)
        assert verify_conversion(enr_bundle, out) == ()
        body = out.read_text()
        positions = [body.index(cue) for cue in cues]
        assert positions == sorted(positions)
        assert descriptor.converter.options["timing_quality"] == ["aligned", "engine"]

    # Mixed windows: unstructured overlapping windows sort chronologically while a structured window keeps row order.
    from depose.project import merge_timing
    region = SpeechRegion(OpaqueId.mint(IdKind.RECORD), 0, 22, Classification.SPEECH,
                          Selection.SELECTED, "synthetic", ())
    speech_map = SpeechMap(OpaqueId.mint(IdKind.SEGMENTATION), 22, P, (), (region,))
    chunks = (
        PlanInterval("c0", region.id, 0, 8, 0, 9),
        PlanInterval("c1", region.id, 8, 15, 7, 16),
        PlanInterval("c2", region.id, 15, 22, 14, 22),
    )
    plan = ChunkPlan(OpaqueId.mint(IdKind.PLAN), speech_map.id, P, (), {}, EngineLimits(P),
                     Sha256.of(b"mixed clock"), RATE, 22 * RATE, SampleClock(0, .01), chunks)
    c0, c1, c2 = chunks
    source_rows = (
        {"record": "audio", "sample_rate": RATE},
        {"record": "chunk-start", "chunk": {"id": c0.id}, "bounds": c0.worker_chunk(),
         "sample_start": 0, "sample_end": 900},
        {"record": "segment", "chunk": {"id": c0.id}, "segment_index": 0,
         "native": {"text": "Late", "start": 7.8, "end": 8.2, "words": []}},
        {"record": "chunk-end", "chunk": {"id": c0.id}, "status": "complete"},
        {"record": "chunk-start", "chunk": {"id": c1.id}, "bounds": c1.worker_chunk(),
         "sample_start": 700, "sample_end": 1600},
        {"record": "segment", "chunk": {"id": c1.id}, "segment_index": 0,
         "native": {"text": "Early", "start": 0.3, "end": 1.5, "words": []}},
        {"record": "chunk-end", "chunk": {"id": c1.id}, "status": "complete"},
        {"record": "chunk-start", "chunk": {"id": c2.id}, "bounds": c2.worker_chunk(),
         "sample_start": 1400, "sample_end": 2200},
        {"record": "segment", "chunk": {"id": c2.id}, "segment_index": 0,
         "native": {"text": "First ", "verbatim_fragments": True, "word_timing_origin": "native-cloud-word",
                    "words": [{"word": "First", "text_fragment": "First ", "start": 2.0, "end": 2.5}]}},
        {"record": "segment", "chunk": {"id": c2.id}, "segment_index": 1,
         "native": {"text": "(laugh) ", "verbatim_fragments": True, "audio_event": True,
                    "start": 3.0, "end": 3.5, "segment_timing_origin": "cloud-segment", "words": []}},
        {"record": "segment", "chunk": {"id": c2.id}, "segment_index": 2,
         "native": {"text": "Fallback", "verbatim_fragments": True, "words": []}},
        {"record": "chunk-end", "chunk": {"id": c2.id}, "status": "complete"},
    )
    cand_rows = (
        *source_rows[:8],
        {"record": "segment", "chunk": {"id": c2.id}, "segment_index": 0, "_source_partitioned": True,
         "native": {"text": "First ", "verbatim_fragments": True, "timing_origin": "aligned",
                    "words": [{"word": "First", "text_fragment": "First ", "start": 2.1, "end": 2.6}]}},
        {**source_rows[9], "_source_partitioned": True},
        {**source_rows[10], "_source_partitioned": True},
        source_rows[11],
    )
    job = OpaqueId.mint(IdKind.JOB)
    src_proj = project(source_rows, plan, speech_map, job_id=job, references=())
    cand_proj = project(cand_rows, plan, speech_map, job_id=job, references=(), text_ownership=False)
    merged = merge_timing(src_proj, cand_proj, aligned_windows=(c2.id,), raw_source=src_proj, plan=plan)
    assert [(u.text, round(u.start, 6), round(u.end, 6), u.timing_origin) for u in merged.utterances] == [
        ("Early", 7.3, 8.5, TimingOrigin.ENGINE),
        ("Late", 7.8, 8.2, TimingOrigin.ENGINE),
        ("First ", 16.1, 16.6, TimingOrigin.ALIGNED),
        ("(laugh) ", 17.0, 17.5, TimingOrigin.CLOUD_SEGMENT),
        ("Fallback", 15.0, 22.0, TimingOrigin.CHUNK_ONLY),
    ]
