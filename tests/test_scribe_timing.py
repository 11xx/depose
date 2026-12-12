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
    Producer, Processing, ReviewFlag, SampleClock, Selection, Sha256, SpeechMap, SpeechRegion, Status,
    TimingOrigin, Utterance,
)
from depose.evidence import EvidenceWriter, read_bytes, verify_bundle
from depose.evidence_view import _audio_events, view
from depose.jobs import JobStore
from depose.local import transformer_worker
from depose.local.assets import LocalPaths
from depose.local.composition import merge_alignment
from depose.local.models import import_model, verify_model
from depose.local.runtime import install_runtime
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
from support.local_assets import fake_installer
from support.transformer_worker import model as fake_model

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
    align_root, _ = fake_model(root / "models", "qwen3-align")
    import_model(align_root, paths=policy.paths, name="qwen3-align")
    install_runtime("cpu", paths=policy.paths, engine="qwen3-align", installer=fake_installer)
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
        src_before = tree(bundle)
        src_doc = view(bundle)
        src_primary = next(r for r in src_doc["readings"] if r["id"] == src_doc["primary_reading_id"])
        enr = enrich(src.job_id, align=True, language="en", profile="cpu", store=store, policy=policy,
                     runner=TransportTools(duration=duration), worker=fake_worker)
        assert tree(bundle) == src_before
    enr_bundle = Path(enr.data["bundle_dir"])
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


@pytest.mark.landing_cases("left-confirms-owner")
@pytest.mark.parametrize("mode", ["left-confirms-owner", "both-confirm-owner", "left-partial"])
def test_direct_scribe_enrich_keeps_trimmed_neighbor_when_aligned_owner_retains_overlap(tmp_path, monkeypatch, mode):
    """Public Scribe enrichment keeps a trimmed right neighbor when the aligned left still owns the overlap phrase."""
    left = "An example telling you what it thinks"
    right = "telling you what it thinks next example"

    def aligner(text):
        if text == left:
            words = text.split()
            if mode == "left-partial":
                return [
                    {"word": words[0], "start": 6.0, "end": 6.2, "matched": True},
                    {"word": words[1], "start": 6.2, "end": 6.4, "matched": True},
                    *[{"word": w, "start": None, "end": None, "matched": False} for w in words[2:]],
                ]
            starts = [6.0, 6.2, 6.4, 6.6, 6.8, 7.1, 7.38]
            return [{"word": w, "start": s, "end": s + 0.2, "matched": True} for w, s in zip(words, starts)]
        if mode == "both-confirm-owner":
            starts = [0.1, 0.25, 0.4, 0.55, 0.7, 1.3, 1.5]
            return [{"word": w, "start": s, "end": s + 0.18, "matched": True} for w, s in zip(text.split(), starts)]
        return [{"word": w, "start": None, "end": None, "matched": False} for w in text.split()]

    root, src_bundle, enr_bundle, seen, src_primary, enr, primary = _run_public_enrich_scribe(
        tmp_path, monkeypatch, f"scribe-{mode}", [{"text": left}, {"text": right}], aligner,
        duration=15, chunk_seconds=8,
    )
    assert seen == [("en", left), ("en", right)]
    assert enr.status.processing is Processing.SUCCEEDED and enr.problems == ()
    assert src_primary["text"] == "An example telling you what it thinks next example"
    assert primary["text"] == "An example telling you what it thinks next example"
    src_left, src_right = src_primary["utterances"]
    enr_left, enr_right = primary["utterances"]
    assert enr_left["text"] == left and enr_left["timing_origin"] == "aligned"
    assert enr_left["source_unit"]["source_utterance_id"] == src_left["id"]
    if mode == "both-confirm-owner":
        assert (round(enr_left["start"], 6), round(enr_left["end"], 6)) == (6.0, 7.58)
        assert (enr_right["text"], round(enr_right["start"], 6), round(enr_right["end"], 6), enr_right["timing_origin"]) == (
            "next example", 8.3, 8.68, "aligned",
        )
        assert enr_right["source_unit"]["source_utterance_id"] == src_right["id"]
        expected_quality = ["aligned"]
    else:
        expected_end = 6.4 if mode == "left-partial" else 7.58
        assert (round(enr_left["start"], 6), round(enr_left["end"], 6)) == (6.0, expected_end)
        assert (enr_right["text"], round(enr_right["start"], 6), round(enr_right["end"], 6), enr_right["timing_origin"]) == (
            "next example", 8.0, 15.0, "chunk-only",
        )
        assert enr_right["id"] == src_right["id"]
        enr_header, _ = read_projection(enr_bundle)
        boundary, = enr_header.options["chunk_text_overlap"]["boundaries"]
        assert boundary["merged"] and boundary["owner"] == "chunk-1"
        assert boundary["removed_right_prefix"] == "telling you what it thinks "
        expected_quality = ["aligned", "chunk-only"]
    for fmt in ("srt", "vtt"):
        for label, bundle in (("src", src_bundle), ("enr", enr_bundle)):
            out = root / f"{label}.{fmt}"
            descriptor = convert(bundle, format=fmt, output=out)
            assert verify_conversion(bundle, out) == ()
            body = out.read_text()
            assert body.count("telling you what it thinks") == 1
            assert "next example" in body
            if label == "enr":
                assert descriptor.converter.options["timing_quality"] == expected_quality


@pytest.mark.landing_cases("right-partial")
@pytest.mark.parametrize("mode", ["owned", "partial", "lost", "right-partial", "right-dropped", "right-owned"])
def test_unstructured_enrich_overlap_ownership_keeps_retained_and_restores_lost_owner(tmp_path, monkeypatch, mode):
    """Unstructured enrichment assigns one selected owner per overlapped portion in both directions."""
    left = "An example telling you what it thinks"
    right = "telling you what it thinks next example"

    def aligner(text):
        words = text.split()
        if mode in ("owned", "partial", "lost"):
            if text == left:
                if mode == "owned":
                    starts = [6.0, 6.2, 6.4, 6.6, 6.8, 7.1, 7.38]
                elif mode == "partial":
                    starts = [6.0, 6.2, 6.4, 6.6, 6.8, 8.12, 8.42]
                else:
                    starts = [1.0, 1.35, 8.08, 8.22, 8.36, 8.5, 8.64]
                return [{"word": w, "start": s, "end": s + 0.1, "matched": True} for w, s in zip(words, starts)]
            return [{"word": w, "start": None, "end": None, "matched": False} for w in words]
        if text == right:
            if mode == "right-partial":
                starts = [0.1, 0.3, 0.5, 1.1, 1.4, 2.0, 2.3]
            elif mode == "right-dropped":
                starts = [0.1, 0.25, 0.4, 0.55, 0.7, 1.3, 1.5]
            else:
                starts = [1.1, 1.3, 1.5, 1.7, 1.9, 2.2, 2.5]
            return [{"word": w, "start": s, "end": s + 0.1, "matched": True} for w, s in zip(words, starts)]
        return [{"word": w, "start": None, "end": None, "matched": False} for w in words]

    root, _, enr_bundle, _, src_primary, enr, primary = _run_public_enrich_scribe(
        tmp_path, monkeypatch, f"openai-{mode}", [{"text": left}, {"text": right}], aligner,
        duration=15, chunk_seconds=8, route="openai:gpt-transcribe", credentials={"openai": True},
    )
    assert enr.status.processing is Processing.SUCCEEDED and enr.problems == ()
    enr_header, enr_rows = read_projection(enr_bundle)
    enr_utts = tuple(row for row in enr_rows if isinstance(row, Utterance))
    boundary, = enr_header.options["chunk_text_overlap"]["boundaries"]
    expected_full = "An example telling you what it thinks next example"
    assert projection_text(enr_header, enr_utts) == expected_full
    assert boundary["source_overlap"]["normalized_units"] == ["telling", "you", "what", "it", "thinks"]
    expected_rows = {
        "owned": [(left, "aligned"), ("next example", "chunk-only")],
        "partial": [("An example telling you what", "aligned"), ("it thinks next example", "chunk-only")],
        "lost": [("An example", "aligned"), (right, "chunk-only")],
        "right-partial": [("An example telling you what", "chunk-only"), ("it thinks next example", "aligned")],
        "right-dropped": [(left, "chunk-only"), ("next example", "aligned")],
        "right-owned": [("An example", "chunk-only"), (right, "aligned")],
    }[mode]
    assert [(u["text"], u["timing_origin"]) for u in primary["utterances"]] == expected_rows
    if mode == "owned":
        assert primary["utterances"][1]["id"] == src_primary["utterances"][1]["id"]
        assert boundary["merged"] and boundary["owner"] == "chunk-1" and boundary["retained_left_units"] == 5
    elif mode == "partial":
        assert primary["utterances"][1]["source_unit"]["source_utterance_ids"] == [src_primary["utterances"][1]["id"]]
        assert boundary["merged"] and boundary["reason"] == "partial-timed-overlap"
        assert boundary["owner"] == "chunk-1" and boundary["retained_left_units"] == 3
        assert boundary["removed_right_prefix"] == "telling you what "
    elif mode == "lost":
        assert primary["utterances"][1]["source_unit"]["source_utterance_ids"] == [src_primary["utterances"][1]["id"]]
        assert not boundary["merged"] and boundary["reason"] == "missing-incomplete-or-timed-output"
        assert boundary["retained_left_units"] == 0
    elif mode == "right-partial":
        assert primary["utterances"][0]["source_unit"]["source_utterance_ids"] == [src_primary["utterances"][0]["id"]]
        assert boundary["merged"] and boundary["reason"] == "partial-timed-overlap"
        assert boundary["owner"] == "chunk-2" and boundary["retained_left_units"] == 3
        assert boundary["removed_left_suffix"] == "it thinks"
    elif mode == "right-dropped":
        assert primary["utterances"][0]["id"] == src_primary["utterances"][0]["id"]
        assert not boundary["merged"] and boundary["reason"] == "missing-incomplete-or-timed-output"
        assert boundary["retained_left_units"] == 5
    else:
        assert primary["utterances"][0]["source_unit"]["source_utterance_ids"] == [src_primary["utterances"][0]["id"]]
        assert boundary["merged"] and boundary["reason"] == "partial-timed-overlap"
        assert boundary["owner"] == "chunk-2" and boundary["retained_left_units"] == 0
    for fmt in ("srt", "vtt"):
        out = root / f"enr.{fmt}"
        convert(enr_bundle, format=fmt, output=out)
        assert verify_conversion(enr_bundle, out) == ()
        body = out.read_text()
        assert body.count("telling you what") == 1
        assert body.count("it thinks") == 1
        assert body.count("next example") == 1


@pytest.mark.landing_cases("repeat-stable")
@pytest.mark.parametrize(("repeat", "followups"), [
    pytest.param(False, ("lost", "unproven", "retained", "partial"), id="plain"),
    pytest.param(True, ("lost", "unproven"), id="repeat-stable"),
    pytest.param(True, ("retained", "partial"), id="repeat-reassigned"),
])
def test_public_successive_enrichment_reconciles_original_cut_and_preserves_stable_ids(
    tmp_path, monkeypatch, repeat, followups,
):
    """Successive enrichment after full loss reconciles the original cut and rejects unproven rewrites."""
    overlap = "telling you what it thinks"
    left = f"{overlap} 7 examples walking beside the old city gates {overlap}" if repeat else f"7 examples {overlap}"
    right = f"{overlap} next example"
    expected_count = 2 if repeat else 1
    phase = {"mode": "lost"}

    def aligner(text):
        words = text.split()
        if text == right:
            return [{"word": w, "start": None, "end": None, "matched": False} for w in words]
        assert text == left
        if phase["mode"] == "lost":
            prefix = len(words) - 5
            starts = [1.0 + 0.35 * i for i in range(prefix)] + [8.08 + 0.14 * i for i in range(5)]
        elif phase["mode"] == "unproven":
            words = ["seven" if w == "7" else w for w in words]
            prefix = len(words) - 2
            starts = [1.0 + 0.30 * i for i in range(prefix)] + [8.12, 8.42]
        elif phase["mode"] == "partial":
            prefix = len(words) - 2
            starts = [1.0 + 0.30 * i for i in range(prefix)] + [8.12, 8.42]
        else:
            starts = [1.0 + 0.34 * i for i in range(len(words))]
        return [{"word": w, "start": s, "end": s + 0.1, "matched": True} for w, s in zip(words, starts)]

    root, src_bundle, first_bundle, _, src_primary, first_outcome, first_primary = _run_public_enrich_scribe(
        tmp_path, monkeypatch, f"successive-{'repeat' if repeat else 'plain'}", [{"text": left}, {"text": right}],
        aligner, duration=15, chunk_seconds=8, route="openai:gpt-transcribe", credentials={"openai": True},
    )
    assert first_outcome.status.processing is Processing.SUCCEEDED and first_outcome.problems == ()
    first_header, first_rows = read_projection(first_bundle)
    first_text = projection_text(first_header, (r for r in first_rows if isinstance(r, Utterance)))
    assert first_text.count(overlap) == expected_count
    first_left, first_right = first_primary["utterances"]
    assert first_left["timing_origin"] == "aligned"
    assert (first_right["text"], first_right["timing_origin"]) == (right, "chunk-only")
    assert first_right["source_unit"]["source_utterance_ids"] == [src_primary["utterances"][1]["id"]]
    boundary, = first_header.options["chunk_text_overlap"]["boundaries"]
    assert not boundary["merged"] and boundary["reason"] == "missing-incomplete-or-timed-output"
    assert boundary["retained_left_units"] == 0
    assert boundary["source_overlap"]["normalized_units"] == overlap.split()

    policy = ProviderPolicy(resolve(), as_of=OBSERVED_ON, credentials={"openai": True}, paths=LocalPaths())

    def fake_worker(request_path, output_path, **options):
        assets = verify_model(options["model_digest"], paths=policy.paths)
        return transformer_worker.run_worker(
            request_path, output_path, engine="qwen3-align", device="cpu", compute_type="float32",
            model_path=Path(assets["path"]), model_manifest_digest=options["model_digest"],
            hub_cache=root / "align-cache",
        )

    src_before, first_before = tree(src_bundle), tree(first_bundle)
    with JobStore(root / "jobs-second") as store:
        expected_rights = {"lost": right, "unproven": right, "retained": "next example", "partial": "it thinks next example"}
        for next_mode in followups:
            expected_right = expected_rights[next_mode]
            phase["mode"] = next_mode
            second_dir = root / f"second-{next_mode}"
            outcome = enrich(
                first_bundle, align=True, language="en", profile="cpu", store=store, policy=policy,
                runner=TransportTools(duration=15), worker=fake_worker, bundle_dir=second_dir,
            )
            assert outcome.status.processing is Processing.SUCCEEDED and outcome.problems == ()
            doc = view(second_dir)
            sec_primary = next(r for r in doc["readings"] if r["id"] == doc["primary_reading_id"])
            sec_header, sec_rows = read_projection(second_dir)
            sec_text = projection_text(sec_header, (r for r in sec_rows if isinstance(r, Utterance)))
            assert sec_text.count(overlap) == expected_count
            assert sec_text.count("telling you what") == expected_count
            assert sec_text.count("it thinks") == expected_count
            assert sec_primary["utterances"][1]["text"] == expected_right
            if next_mode == "unproven":
                assert [u["id"] for u in sec_primary["utterances"]] == [u["id"] for u in first_primary["utterances"]]
                assert [(u["text"], u["timing_origin"]) for u in sec_primary["utterances"]] == [
                    (u["text"], u["timing_origin"]) for u in first_primary["utterances"]
                ]
            elif next_mode == "lost":
                assert sec_primary["utterances"][1]["id"] == first_primary["utterances"][1]["id"]
            else:
                assert sec_primary["utterances"][1]["source_unit"]["source_utterance_ids"] == [
                    first_primary["utterances"][1]["id"]
                ]
            for fmt in ("srt", "vtt"):
                out = root / f"second-{next_mode}.{fmt}"
                convert(second_dir, format=fmt, output=out)
                assert verify_conversion(second_dir, out) == ()
                body = out.read_text()
                assert body.count("telling you what") == expected_count
                assert body.count("it thinks") == expected_count
                assert "seven" not in body
    assert tree(src_bundle) == src_before
    assert tree(first_bundle) == first_before


def test_overlap_ownership_handles_repeated_words_chains_trailing_units_and_structured_events():
    """Lineage-based ownership distinguishes repeated occurrences, 3-chunk chains, trailing units, and events."""
    from depose.project import merge_timing

    def make_plan(bounds, duration, tag):
        region = SpeechRegion(OpaqueId.mint(IdKind.RECORD), 0, duration, Classification.SPEECH,
                              Selection.SELECTED, "synthetic", ())
        speech_map = SpeechMap(OpaqueId.mint(IdKind.SEGMENTATION), duration, P, (), (region,))
        chunks = tuple(PlanInterval(f"c{i}", region.id, *span) for i, span in enumerate(bounds))
        plan = ChunkPlan(OpaqueId.mint(IdKind.PLAN), speech_map.id, P, (), {}, EngineLimits(P),
                         Sha256.of(tag.encode()), RATE, duration * RATE, SampleClock(0, .01), chunks)
        return plan, speech_map, chunks

    def chunk_rows(chunk, *segments):
        return [
            {"record": "chunk-start", "chunk": {"id": chunk.id}, "bounds": chunk.worker_chunk(),
             "sample_start": round(chunk.input_start * RATE), "sample_end": round(chunk.input_end * RATE)},
            *[{"record": "segment", "chunk": {"id": chunk.id}, "segment_index": i, **seg}
              for i, seg in enumerate(segments)],
            {"record": "chunk-end", "chunk": {"id": chunk.id}, "status": "complete"},
        ]

    # 1. Repeated phrase trap: occurrence #1 stays in core while occurrence #2 (which supported the cut) falls in padding.
    plan, speech_map, (c0, c1) = make_plan([(0, 8, 0, 8.5), (8, 15, 7.5, 15)], 15, "repeat-trap")
    left_rep = "telling you what it thinks one two three four five six seven telling you what it thinks"
    right_rep = "telling you what it thinks next example"
    base_rows = (
        {"record": "audio", "sample_rate": RATE},
        *chunk_rows(c0, {"native": {"text": left_rep, "words": [], "word_joiner": " "}}),
        *chunk_rows(c1, {"native": {"text": right_rep, "words": [], "word_joiner": " "}}),
    )
    job = OpaqueId.mint(IdKind.JOB)
    src = project(base_rows, plan, speech_map, job_id=job, references=())
    raw = project(base_rows, plan, speech_map, job_id=job, references=(), text_ownership=False)
    assert [u.text for u in src.utterances] == [left_rep, "next example"]

    words_rep = left_rep.split()
    dropped_tail_words = [
        {"word": w, "start": 1.0 + i * 0.2 if i < 5 else 8.05 + (i - 5) * 0.03,
         "end": 1.15 + i * 0.2 if i < 5 else 8.07 + (i - 5) * 0.03}
        for i, w in enumerate(words_rep)
    ]
    cand_lost = project(
        ({"record": "audio", "sample_rate": RATE},
         *chunk_rows(c0, {"native": {"text": left_rep, "words": dropped_tail_words,
                                     "timing_origin": "aligned", "word_joiner": " "}}),
         *chunk_rows(c1, {"native": {"text": right_rep, "words": [], "word_joiner": " "}})),
        plan, speech_map, job_id=job, references=(), text_ownership=False,
    )
    assert [u.text for u in cand_lost.utterances] == ["telling you what it thinks", right_rep]
    merged_lost = merge_timing(src, cand_lost, aligned_windows=(c0.id,), raw_source=raw, plan=plan)
    assert [u.text for u in merged_lost.utterances] == ["telling you what it thinks", right_rep]
    assert not merged_lost.header.options["chunk_text_overlap"]["boundaries"][0]["merged"]

    kept_all_words = [
        {"word": w, "start": 1.0 + i * 0.3, "end": 1.2 + i * 0.3} for i, w in enumerate(words_rep)
    ]
    cand_kept = project(
        ({"record": "audio", "sample_rate": RATE},
         *chunk_rows(c0, {"native": {"text": left_rep, "words": kept_all_words,
                                     "timing_origin": "aligned", "word_joiner": " "}}),
         *chunk_rows(c1, {"native": {"text": right_rep, "words": [], "word_joiner": " "}})),
        plan, speech_map, job_id=job, references=(), text_ownership=False,
    )
    merged_kept = merge_timing(src, cand_kept, aligned_windows=(c0.id,), raw_source=raw, plan=plan)
    assert [u.text for u in merged_kept.utterances] == [left_rep, "next example"]
    assert merged_kept.utterances[1].id == src.utterances[1].id
    assert merged_kept.header.options["chunk_text_overlap"]["boundaries"][0]["merged"]

    # 2. Three-chunk chain: middle drops left padding while retaining right overlap; re-enrichment stays idempotent.
    plan3, map3, (w0, w1, w2) = make_plan([(0, 8, 0, 9), (8, 15, 7, 16), (15, 22, 14, 22)], 22, "chain3")
    t0 = "Zero alpha beta gamma delta"
    t1 = "alpha beta gamma delta middle telling you what it thinks"
    t2 = "telling you what it thinks final example"
    rows3 = (
        {"record": "audio", "sample_rate": RATE},
        *chunk_rows(w0, {"native": {"text": t0, "words": [], "word_joiner": " "}}),
        *chunk_rows(w1, {"native": {"text": t1, "words": [], "word_joiner": " "}}),
        *chunk_rows(w2, {"native": {"text": t2, "words": [], "word_joiner": " "}}),
    )
    src3 = project(rows3, plan3, map3, job_id=job, references=())
    raw3 = project(rows3, plan3, map3, job_id=job, references=(), text_ownership=False)
    assert [u.text for u in src3.utterances] == [t0, "middle telling you what it thinks", "final example"]

    w1_words = [
        {"word": w, "start": 0.1 + i * 0.2 if i < 4 else 1.5 + (i - 4) * 0.5,
         "end": 0.25 + i * 0.2 if i < 4 else 1.8 + (i - 4) * 0.5}
        for i, w in enumerate(t1.split())
    ]
    cand_mid = project(
        ({"record": "audio", "sample_rate": RATE},
         *chunk_rows(w0, {"native": {"text": t0, "words": [], "word_joiner": " "}}),
         *chunk_rows(w1, {"native": {"text": t1, "words": w1_words, "timing_origin": "aligned", "word_joiner": " "}}),
         *chunk_rows(w2, {"native": {"text": t2, "words": [], "word_joiner": " "}})),
        plan3, map3, job_id=job, references=(), text_ownership=False,
    )
    merged_mid = merge_timing(src3, cand_mid, aligned_windows=(w1.id,), raw_source=raw3, plan=plan3)
    assert [u.text for u in merged_mid.utterances] == [t0, "middle telling you what it thinks", "final example"]
    assert merged_mid.utterances[2].id == src3.utterances[2].id
    assert [b["merged"] for b in merged_mid.header.options["chunk_text_overlap"]["boundaries"]] == [False, True]

    w0_words = [{"word": w, "start": 5.0 + i * 0.4, "end": 5.3 + i * 0.4} for i, w in enumerate(t0.split())]
    cand_w0 = project(
        ({"record": "audio", "sample_rate": RATE},
         *chunk_rows(w0, {"native": {"text": t0, "words": w0_words, "timing_origin": "aligned", "word_joiner": " "}}),
         *chunk_rows(w1, {"native": {"text": t1, "words": [], "word_joiner": " "}}),
         *chunk_rows(w2, {"native": {"text": t2, "words": [], "word_joiner": " "}})),
        plan3, map3, job_id=job, references=(), text_ownership=False,
    )
    enr1 = merge_timing(src3, cand_w0, aligned_windows=(w0.id,), raw_source=raw3, plan=plan3)
    assert [u.text for u in enr1.utterances] == [t0, "middle telling you what it thinks", "final example"]
    assert enr1.utterances[1].id == src3.utterances[1].id
    assert [b["merged"] for b in enr1.header.options["chunk_text_overlap"]["boundaries"]] == [True, True]

    w2_words = [
        {"word": w, "start": 0.1 + i * 0.15 if i < 5 else 1.5 + (i - 5) * 0.3,
         "end": 0.2 + i * 0.15 if i < 5 else 1.7 + (i - 5) * 0.3}
        for i, w in enumerate(t2.split())
    ]
    cand_w2 = project(
        ({"record": "audio", "sample_rate": RATE},
         *chunk_rows(w0, {"native": {"text": t0, "words": [], "word_joiner": " "}}),
         *chunk_rows(w1, {"native": {"text": t1, "words": [], "word_joiner": " "}}),
         *chunk_rows(w2, {"native": {"text": t2, "words": w2_words, "timing_origin": "aligned", "word_joiner": " "}})),
        plan3, map3, job_id=job, references=(), text_ownership=False,
    )
    enr2 = merge_timing(enr1, cand_w2, aligned_windows=(w2.id,), raw_source=raw3, plan=plan3)
    assert [u.text for u in enr2.utterances] == [t0, "middle telling you what it thinks", "final example"]
    assert enr2.utterances[1].id == enr1.utterances[1].id

    # Re-enriching w0 so "gamma delta" drops into right padding recovers only "gamma delta" on w1 (no "alpha beta" replay).
    w0_lost = [
        {"word": w, "start": 5.0 + i * 0.4 if i < 3 else 8.1 + (i - 3) * 0.3,
         "end": 5.3 + i * 0.4 if i < 3 else 8.3 + (i - 3) * 0.3}
        for i, w in enumerate(t0.split())
    ]
    cand_w0_lost = project(
        ({"record": "audio", "sample_rate": RATE},
         *chunk_rows(w0, {"native": {"text": t0, "words": w0_lost, "timing_origin": "aligned", "word_joiner": " "}}),
         *chunk_rows(w1, {"native": {"text": t1, "words": [], "word_joiner": " "}}),
         *chunk_rows(w2, {"native": {"text": t2, "words": [], "word_joiner": " "}})),
        plan3, map3, job_id=job, references=(), text_ownership=False,
    )
    enr2_lost = merge_timing(enr1, cand_w0_lost, aligned_windows=(w0.id,), raw_source=raw3, plan=plan3)
    assert [u.text for u in enr2_lost.utterances] == [
        "Zero alpha beta", "gamma delta middle telling you what it thinks", "final example",
    ]
    assert enr2_lost.utterances[2].id == enr1.utterances[2].id

    # Simultaneous left-partial (w0 drops "gamma delta") and right-partial (w2 keeps "it thinks") on chunk-only middle w1.
    w2_partial = [
        {"word": w, "start": 0.1 + i * 0.15 if i < 3 else 1.2 + (i - 3) * 0.3,
         "end": 0.2 + i * 0.15 if i < 3 else 1.4 + (i - 3) * 0.3}
        for i, w in enumerate(t2.split())
    ]
    cand_both_edges = project(
        ({"record": "audio", "sample_rate": RATE},
         *chunk_rows(w0, {"native": {"text": t0, "words": w0_lost, "timing_origin": "aligned", "word_joiner": " "}}),
         *chunk_rows(w1, {"native": {"text": t1, "words": [], "word_joiner": " "}}),
         *chunk_rows(w2, {"native": {"text": t2, "words": w2_partial, "timing_origin": "aligned", "word_joiner": " "}})),
        plan3, map3, job_id=job, references=(), text_ownership=False,
    )
    enr_both_edges = merge_timing(enr2_lost, cand_both_edges, aligned_windows=(w0.id, w2.id), raw_source=raw3, plan=plan3)
    assert [u.text for u in enr_both_edges.utterances] == [
        "Zero alpha beta", "gamma delta middle telling you what", "it thinks final example",
    ]

    # Re-enriching w2 after right-partial so w2 drops all overlap words recovers w1's full tail.
    enr_recover_tail = merge_timing(enr_both_edges, cand_w2, aligned_windows=(w2.id,), raw_source=raw3, plan=plan3)
    assert [u.text for u in enr_recover_tail.utterances] == [
        "Zero alpha beta", "gamma delta middle telling you what it thinks", "final example",
    ]

    # 3. Trailing left unit dropped vs matched phrase word dropped.
    plan_t, map_t, (t_left, t_right) = make_plan([(0, 8, 0, 9), (8, 15, 7, 15)], 15, "trailing")
    lt_text = "An example telling you what it thinks sometimes"
    rt_text = "telling you what it thinks next example"
    rows_t = (
        {"record": "audio", "sample_rate": RATE},
        *chunk_rows(t_left, {"native": {"text": lt_text, "words": [], "word_joiner": " "}}),
        *chunk_rows(t_right, {"native": {"text": rt_text, "words": [], "word_joiner": " "}}),
    )
    src_t = project(rows_t, plan_t, map_t, job_id=job, references=())
    raw_t = project(rows_t, plan_t, map_t, job_id=job, references=(), text_ownership=False)
    assert [u.text for u in src_t.utterances] == [lt_text, "next example"]
    assert src_t.header.options["chunk_text_overlap"]["boundaries"][0]["left_trailing_units"] == 1

    drop_trailing_only = [
        {"word": w, "start": 5.0 + i * 0.3 if i < 7 else 8.2, "end": 5.2 + i * 0.3 if i < 7 else 8.4}
        for i, w in enumerate(lt_text.split())
    ]
    cand_tr = project(
        ({"record": "audio", "sample_rate": RATE},
         *chunk_rows(t_left, {"native": {"text": lt_text, "words": drop_trailing_only,
                                         "timing_origin": "aligned", "word_joiner": " "}}),
         *chunk_rows(t_right, {"native": {"text": rt_text, "words": [], "word_joiner": " "}})),
        plan_t, map_t, job_id=job, references=(), text_ownership=False,
    )
    merged_tr = merge_timing(src_t, cand_tr, aligned_windows=(t_left.id,), raw_source=raw_t, plan=plan_t)
    assert [u.text for u in merged_tr.utterances] == ["An example telling you what it thinks", "next example"]
    assert merged_tr.utterances[1].id == src_t.utterances[1].id

    drop_phrase_word = [
        {"word": w, "start": 5.0 + i * 0.3 if i < 6 else 8.1 + (i - 6) * 0.3,
         "end": 5.2 + i * 0.3 if i < 6 else 8.3 + (i - 6) * 0.3}
        for i, w in enumerate(lt_text.split())
    ]
    cand_tr_lost = project(
        ({"record": "audio", "sample_rate": RATE},
         *chunk_rows(t_left, {"native": {"text": lt_text, "words": drop_phrase_word,
                                         "timing_origin": "aligned", "word_joiner": " "}}),
         *chunk_rows(t_right, {"native": {"text": rt_text, "words": [], "word_joiner": " "}})),
        plan_t, map_t, job_id=job, references=(), text_ownership=False,
    )
    merged_tr_lost = merge_timing(src_t, cand_tr_lost, aligned_windows=(t_left.id,), raw_source=raw_t, plan=plan_t)
    assert [u.text for u in merged_tr_lost.utterances] == ["An example telling you what it", "thinks next example"]

    # Non-monotonic drop inside overlap phrase ("you" dropped while later "what it thinks" stay in core):
    # cannot safely split without duplicating or reordering, so original selected coarse text and IDs survive.
    non_monotonic_words = [
        {"word": w, "start": 8.2 if i == 3 else 5.0 + i * 0.3, "end": 8.4 if i == 3 else 5.2 + i * 0.3}
        for i, w in enumerate(lt_text.split())
    ]
    cand_unsafe = project(
        ({"record": "audio", "sample_rate": RATE},
         *chunk_rows(t_left, {"native": {"text": lt_text, "words": non_monotonic_words,
                                         "timing_origin": "aligned", "word_joiner": " "}}),
         *chunk_rows(t_right, {"native": {"text": rt_text, "words": [], "word_joiner": " "}})),
        plan_t, map_t, job_id=job, references=(), text_ownership=False,
    )
    merged_unsafe = merge_timing(src_t, cand_unsafe, aligned_windows=(t_left.id,), raw_source=raw_t, plan=plan_t)
    assert [u.text for u in merged_unsafe.utterances] == [lt_text, "next example"]
    assert [u.id for u in merged_unsafe.utterances] == [u.id for u in src_t.utterances]
    assert all(u.timing_origin is TimingOrigin.CHUNK_ONLY for u in merged_unsafe.utterances)

    # 4. Structured multi-segment window with speakers and audio_event: partial alignment keeps order and trimmed right.
    plan_s, map_s, (s_left, s_right) = make_plan([(0, 8, 0, 9), (8, 15, 7, 15)], 15, "structured-event-overlap")
    s_rows = (
        {"record": "audio", "sample_rate": RATE},
        *chunk_rows(
            s_left,
            {"native": {"text": "An example ", "verbatim_fragments": True, "speaker": "A", "words": []}},
            {"native": {"text": "(laugh) ", "verbatim_fragments": True, "audio_event": True, "words": []}},
            {"native": {"text": "telling you what it thinks", "verbatim_fragments": True, "speaker": "B", "words": []}},
        ),
        *chunk_rows(
            s_right,
            {"native": {"text": rt_text, "verbatim_fragments": True, "speaker": "B", "words": []}},
        ),
    )
    src_s = project(s_rows, plan_s, map_s, job_id=job, references=())
    raw_s = project(s_rows, plan_s, map_s, job_id=job, references=(), text_ownership=False)
    assert [u.text for u in src_s.utterances] == ["An example ", "(laugh) ", "telling you what it thinks", "next example"]
    cand_s = project(
        ({"record": "audio", "sample_rate": RATE},
         *chunk_rows(
             s_left,
             {"_source_partitioned": True,
              "native": {"text": "An example ", "verbatim_fragments": True, "speaker": "A", "timing_origin": "aligned",
                         "words": [{"word": "An", "text_fragment": "An ", "start": 1.0, "end": 1.2},
                                   {"word": "example", "text_fragment": "example ", "start": 1.2, "end": 1.5}]}},
             {"_source_partitioned": True,
              "native": {"text": "(laugh) ", "verbatim_fragments": True, "audio_event": True, "words": []}},
             {"_source_partitioned": True,
              "native": {"text": "telling you what it thinks", "verbatim_fragments": True, "speaker": "B", "words": []}},
         ),
         *chunk_rows(
             s_right,
             {"native": {"text": rt_text, "verbatim_fragments": True, "speaker": "B", "words": []}},
         )),
        plan_s, map_s, job_id=job, references=(), text_ownership=False,
    )
    merged_s = merge_timing(src_s, cand_s, aligned_windows=(s_left.id,), raw_source=raw_s, plan=plan_s)
    assert [(u.text, u.speaker, u.timing_origin) for u in merged_s.utterances] == [
        ("An example ", "A", TimingOrigin.ALIGNED),
        ("(laugh) ", None, TimingOrigin.CHUNK_ONLY),
        ("telling you what it thinks", "B", TimingOrigin.CHUNK_ONLY),
        ("next example", "B", TimingOrigin.CHUNK_ONLY),
    ]
    assert merged_s.utterances[3].id == src_s.utterances[3].id
    assert merged_s.header.options["chunk_text_overlap"]["boundaries"][0]["merged"]

    # 5. Non-numeral token rewrite in either direction is unproven and rejected, preserving coarse IDs and boundaries.
    plan_rn, map_rn, (rn_left, rn_right) = make_plan([(0, 8, 0, 9), (8, 15, 7, 15)], 15, "non-numeral-rewrite")
    lt_mr = "Mr examples telling you what it thinks"
    rt_dr = "telling you what it thinks Dr examples"
    rows_rn = (
        {"record": "audio", "sample_rate": RATE},
        *chunk_rows(rn_left, {"native": {"text": lt_mr, "words": [], "word_joiner": " "}}),
        *chunk_rows(rn_right, {"native": {"text": rt_dr, "words": [], "word_joiner": " "}}),
    )
    src_rn = project(rows_rn, plan_rn, map_rn, job_id=job, references=(), language="en")
    raw_rn = project(rows_rn, plan_rn, map_rn, job_id=job, references=(), language="en", text_ownership=False)
    assert [u.text for u in src_rn.utterances] == [lt_mr, "Dr examples"]
    left_rewritten = [
        {"word": ("Mister" if i == 0 else w), "start": 6.0 + i * 0.2 if i < 5 else 8.12 + (i - 5) * 0.3,
         "end": 6.1 + i * 0.2 if i < 5 else 8.22 + (i - 5) * 0.3}
        for i, w in enumerate(lt_mr.split())
    ]
    cand_rn_left = project(
        ({"record": "audio", "sample_rate": RATE},
         *chunk_rows(rn_left, {"native": {"text": lt_mr, "words": left_rewritten,
                                          "timing_origin": "aligned", "word_joiner": " "}}),
         *chunk_rows(rn_right, {"native": {"text": rt_dr, "words": [], "word_joiner": " "}})),
        plan_rn, map_rn, job_id=job, references=(), language="en", text_ownership=False,
    )
    merged_rn_left = merge_timing(src_rn, cand_rn_left, aligned_windows=(rn_left.id,), raw_source=raw_rn, plan=plan_rn, language="en")
    assert [(u.text, u.id, u.timing_origin) for u in merged_rn_left.utterances] == [
        (u.text, u.id, TimingOrigin.CHUNK_ONLY) for u in src_rn.utterances
    ]
    right_rewritten = [
        {"word": ("Doctor" if i == 5 else w), "start": 0.1 + i * 0.2 if i < 3 else 1.1 + (i - 3) * 0.3,
         "end": 0.2 + i * 0.2 if i < 3 else 1.2 + (i - 3) * 0.3}
        for i, w in enumerate(rt_dr.split())
    ]
    cand_rn_right = project(
        ({"record": "audio", "sample_rate": RATE},
         *chunk_rows(rn_left, {"native": {"text": lt_mr, "words": [], "word_joiner": " "}}),
         *chunk_rows(rn_right, {"native": {"text": rt_dr, "words": right_rewritten,
                                           "timing_origin": "aligned", "word_joiner": " "}})),
        plan_rn, map_rn, job_id=job, references=(), language="en", text_ownership=False,
    )
    merged_rn_right = merge_timing(src_rn, cand_rn_right, aligned_windows=(rn_right.id,), raw_source=raw_rn, plan=plan_rn, language="en")
    assert [(u.text, u.id, u.timing_origin) for u in merged_rn_right.utterances] == [
        (u.text, u.id, TimingOrigin.CHUNK_ONLY) for u in src_rn.utterances
    ]

    # 6. Carried prior-aligned window with uncertain ownership preserves its chunk-only neighbor instead of restoring raw.
    from dataclasses import replace as dc_replace
    plan_c, map_c, (c_a, c_b, c_c) = make_plan([(0, 8, 0, 9), (8, 15, 7, 16), (15, 22, 14, 22)], 22, "carried-uncertain")
    t_a = "7 examples telling you what it thinks"
    t_b = "telling you what it thinks middle alpha"
    t_c = "Unrelated final line"
    rows_c = (
        {"record": "audio", "sample_rate": RATE},
        *chunk_rows(c_a, {"native": {"text": t_a, "words": [], "word_joiner": " "}}),
        *chunk_rows(c_b, {"native": {"text": t_b, "words": [], "word_joiner": " "}}),
        *chunk_rows(c_c, {"native": {"text": t_c, "words": [], "word_joiner": " "}}),
    )
    src_c = project(rows_c, plan_c, map_c, job_id=job, references=())
    raw_c = project(rows_c, plan_c, map_c, job_id=job, references=(), text_ownership=False)
    carried_a = dc_replace(
        src_c.utterances[0], text="seven examples telling you what", start=6.0, end=6.9,
        timing_origin=TimingOrigin.ALIGNED,
    )
    carried_b = dc_replace(src_c.utterances[1], text="it thinks middle alpha")
    prior_bounds_c = list(src_c.header.options["chunk_text_overlap"]["boundaries"])
    prior_bounds_c[0] = {
        "left": c_a.id, "right": c_b.id, "rule": prior_bounds_c[0]["rule"],
        "shared_input_seconds": 2.0, "merged": False, "reason": "missing-incomplete-or-timed-output",
        "source_overlap": {k: prior_bounds_c[0][k] for k in (
            "owner", "language", "normalized_units", "left_trailing_units",
            "right_leading_units", "left_tail", "removed_right_prefix", "right_prefix_characters",
        ) if k in prior_bounds_c[0]},
    }
    src_carried = dc_replace(
        src_c,
        utterances=(carried_a, carried_b, src_c.utterances[2]),
        header=dc_replace(src_c.header, options={
            **src_c.header.options,
            "chunk_text_overlap": {**src_c.header.options["chunk_text_overlap"], "boundaries": prior_bounds_c},
        }),
    )
    c_c_words = [{"word": w, "start": 2.0 + i * 0.3, "end": 2.2 + i * 0.3} for i, w in enumerate(t_c.split())]
    cand_c = project(
        ({"record": "audio", "sample_rate": RATE},
         *chunk_rows(c_a, {"native": {"text": t_a, "words": [], "word_joiner": " "}}),
         *chunk_rows(c_b, {"native": {"text": t_b, "words": [], "word_joiner": " "}}),
         *chunk_rows(c_c, {"native": {"text": t_c, "words": c_c_words, "timing_origin": "aligned", "word_joiner": " "}})),
        plan_c, map_c, job_id=job, references=(), text_ownership=False,
    )
    merged_c = merge_timing(src_carried, cand_c, aligned_windows=(c_c.id,), raw_source=raw_c, plan=plan_c)
    assert [(u.text, u.timing_origin) for u in merged_c.utterances] == [
        ("seven examples telling you what", TimingOrigin.ALIGNED),
        ("it thinks middle alpha", TimingOrigin.CHUNK_ONLY),
        ("Unrelated final line", TimingOrigin.ALIGNED),
    ]
    assert merged_c.utterances[0].id == carried_a.id
    assert merged_c.utterances[1].id == carried_b.id

    # 7. Carried uncertain boundary touching a newly aligned right neighbor across a recorded cut declines the new alignment.
    plan_cu, map_cu, (cu0, cu1, cu2) = make_plan([(0, 8, 0, 9), (8, 15, 7, 16), (15, 22, 14, 22)], 22, "carried-edge")
    ut0 = "7 examples telling you what it thinks"
    ut1 = "telling you what it thinks middle alpha beta gamma delta"
    ut2 = "alpha beta gamma delta final example"
    rows_cu = (
        {"record": "audio", "sample_rate": RATE},
        *chunk_rows(cu0, {"native": {"text": ut0, "words": [], "word_joiner": " "}}),
        *chunk_rows(cu1, {"native": {"text": ut1, "words": [], "word_joiner": " "}}),
        *chunk_rows(cu2, {"native": {"text": ut2, "words": [], "word_joiner": " "}}),
    )
    src_cu = project(rows_cu, plan_cu, map_cu, job_id=job, references=())
    raw_cu = project(rows_cu, plan_cu, map_cu, job_id=job, references=(), text_ownership=False)
    carried_cu0 = dc_replace(
        src_cu.utterances[0], text="seven examples telling you what", start=6.0, end=6.9,
        timing_origin=TimingOrigin.ALIGNED,
    )
    carried_cu1 = dc_replace(src_cu.utterances[1], text="it thinks middle alpha beta gamma delta")
    cu_bounds = list(src_cu.header.options["chunk_text_overlap"]["boundaries"])
    cu_bounds[0] = {
        "left": cu0.id, "right": cu1.id, "rule": cu_bounds[0]["rule"],
        "shared_input_seconds": 2.0, "merged": False, "reason": "missing-incomplete-or-timed-output",
        "source_overlap": {k: cu_bounds[0][k] for k in (
            "owner", "language", "normalized_units", "left_trailing_units",
            "right_leading_units", "left_tail", "removed_right_prefix", "right_prefix_characters",
        ) if k in cu_bounds[0]},
    }
    src_cu_carried = dc_replace(
        src_cu,
        utterances=(carried_cu0, carried_cu1, src_cu.utterances[2]),
        header=dc_replace(src_cu.header, options={
            **src_cu.header.options,
            "chunk_text_overlap": {**src_cu.header.options["chunk_text_overlap"], "boundaries": cu_bounds},
        }),
    )
    cu2_partial = [
        {"word": w, "start": 0.1 + i * 0.2 if i < 2 else 1.2 + (i - 2) * 0.3,
         "end": 0.2 + i * 0.2 if i < 2 else 1.4 + (i - 2) * 0.3}
        for i, w in enumerate(ut2.split())
    ]
    cand_cu = project(
        ({"record": "audio", "sample_rate": RATE},
         *chunk_rows(cu0, {"native": {"text": ut0, "words": [], "word_joiner": " "}}),
         *chunk_rows(cu1, {"native": {"text": ut1, "words": [], "word_joiner": " "}}),
         *chunk_rows(cu2, {"native": {"text": ut2, "words": cu2_partial, "timing_origin": "aligned", "word_joiner": " "}})),
        plan_cu, map_cu, job_id=job, references=(), text_ownership=False,
    )
    merged_cu = merge_timing(src_cu_carried, cand_cu, aligned_windows=(cu2.id,), raw_source=raw_cu, plan=plan_cu)
    assert [(u.text, u.id, u.timing_origin) for u in merged_cu.utterances] == [
        (u.text, u.id, u.timing_origin) for u in src_cu_carried.utterances
    ]

    # 8. Repeat enrichment over a prior partial-aligned boundary rejects unproven normalization and keeps prior IDs.
    partial_left_words = [
        {"word": w, "start": 6.0 + i * 0.2 if i < 5 else 8.12 + (i - 5) * 0.3,
         "end": 6.1 + i * 0.2 if i < 5 else 8.22 + (i - 5) * 0.3}
        for i, w in enumerate(lt_mr.split())
    ]
    cand_rn_partial = project(
        ({"record": "audio", "sample_rate": RATE},
         *chunk_rows(rn_left, {"native": {"text": lt_mr, "words": partial_left_words,
                                          "timing_origin": "aligned", "word_joiner": " "}}),
         *chunk_rows(rn_right, {"native": {"text": rt_dr, "words": [], "word_joiner": " "}})),
        plan_rn, map_rn, job_id=job, references=(), language="en", text_ownership=False,
    )
    prior_partial = merge_timing(src_rn, cand_rn_partial, aligned_windows=(rn_left.id,), raw_source=raw_rn, plan=plan_rn, language="en")
    assert [(u.text, u.timing_origin) for u in prior_partial.utterances] == [
        ("Mr examples telling you what", TimingOrigin.ALIGNED),
        ("it thinks Dr examples", TimingOrigin.CHUNK_ONLY),
    ]
    repeat_unproven = merge_timing(prior_partial, cand_rn_left, aligned_windows=(rn_left.id,), raw_source=raw_rn, plan=plan_rn, language="en")
    assert [(u.text, u.id, u.timing_origin) for u in repeat_unproven.utterances] == [
        (u.text, u.id, u.timing_origin) for u in prior_partial.utterances
    ]

    # 9. Compatible neighboring prefix/suffix cuts coexist with a recorded coarse cut across language shifts;
    # declining an unproven left rewrite does not reject a compatible right alignment, and punctuation-only
    # remainders decline the conflicting alignment.
    plan_adj, map_adj, (a0, a1, a2, a3) = make_plan(
        [(0, 8, 0, 9), (8, 15, 7, 16), (15, 22, 14, 23), (22, 29, 21, 29)], 29, "adj-coarse-replay",
    )
    at0 = "7 examples seven eight trees"
    at1 = "seven eight trees middle alpha beta gamma delta"
    at2 = "alpha beta gamma delta final example"
    at3 = "Final line"
    rows_adj = (
        {"record": "audio", "sample_rate": RATE},
        *chunk_rows(a0, {"native": {"text": at0, "words": [], "word_joiner": " "}}),
        *chunk_rows(a1, {"native": {"text": at1, "words": [], "word_joiner": " "}}),
        *chunk_rows(a2, {"native": {"text": at2, "words": [], "word_joiner": " "}}),
        *chunk_rows(a3, {"native": {"text": at3, "words": [], "word_joiner": " "}}),
    )
    src_adj = project(rows_adj, plan_adj, map_adj, job_id=job, references=())
    raw_adj = project(rows_adj, plan_adj, map_adj, job_id=job, references=(), text_ownership=False)
    assert [u.text for u in src_adj.utterances] == [at0, "middle alpha beta gamma delta", "final example", at3]
    a0_bad = [
        {"word": "seven" if i == 0 else w, "start": 6.0 + i * 0.2 if i < 3 else 8.1 + (i - 3) * 0.2,
         "end": 6.1 + i * 0.2 if i < 3 else 8.2 + (i - 3) * 0.2}
        for i, w in enumerate(at0.split())
    ]
    a2_good = [
        {"word": w, "start": 0.1 + i * 0.2 if i < 2 else 1.2 + (i - 2) * 0.3,
         "end": 0.2 + i * 0.2 if i < 2 else 1.4 + (i - 2) * 0.3}
        for i, w in enumerate(at2.split())
    ]
    cand_adj = project(
        ({"record": "audio", "sample_rate": RATE},
         *chunk_rows(a0, {"native": {"text": at0, "words": a0_bad, "timing_origin": "aligned", "word_joiner": " "}}),
         *chunk_rows(a1, {"native": {"text": at1, "words": [], "word_joiner": " "}}),
         *chunk_rows(a2, {"native": {"text": at2, "words": a2_good, "timing_origin": "aligned", "word_joiner": " "}}),
         *chunk_rows(a3, {"native": {"text": at3, "words": [], "word_joiner": " "}})),
        plan_adj, map_adj, job_id=job, references=(), language="en", text_ownership=False,
    )
    merged_adj = merge_timing(src_adj, cand_adj, aligned_windows=(a0.id, a2.id), raw_source=raw_adj, plan=plan_adj, language="en")
    assert [(u.text, u.timing_origin) for u in merged_adj.utterances] == [
        (at0, TimingOrigin.CHUNK_ONLY),
        ("middle alpha beta", TimingOrigin.CHUNK_ONLY),
        ("gamma delta final example", TimingOrigin.ALIGNED),
        (at3, TimingOrigin.CHUNK_ONLY),
    ]
    assert merged_adj.utterances[0].id == src_adj.utterances[0].id
    b_adj = merged_adj.header.options["chunk_text_overlap"]["boundaries"]
    assert b_adj[0]["merged"] and b_adj[0]["language"] is None
    assert b_adj[0]["right_window"] == "seven eight trees middle alpha beta"
    assert b_adj[1]["reason"] == "partial-timed-overlap" and b_adj[1]["owner"] == a2.id
    assert b_adj[2]["reason"] == "missing-incomplete-or-timed-output" and "right_window" not in b_adj[2]

    # Successive enrichment aligning the 4th window keeps windows 0..2 IDs and active decisions intact.
    a3_words = [{"word": w, "start": 2.0 + i * 0.3, "end": 2.1 + i * 0.3} for i, w in enumerate(at3.split())]
    cand_adj2 = project(
        ({"record": "audio", "sample_rate": RATE},
         *chunk_rows(a0, {"native": {"text": at0, "words": [], "word_joiner": " "}}),
         *chunk_rows(a1, {"native": {"text": at1, "words": [], "word_joiner": " "}}),
         *chunk_rows(a2, {"native": {"text": at2, "words": [], "word_joiner": " "}}),
         *chunk_rows(a3, {"native": {"text": at3, "words": a3_words, "timing_origin": "aligned", "word_joiner": " "}})),
        plan_adj, map_adj, job_id=job, references=(), language="en", text_ownership=False,
    )
    merged_adj2 = merge_timing(merged_adj, cand_adj2, aligned_windows=(a3.id,), raw_source=raw_adj, plan=plan_adj, language="en")
    assert [(u.text, u.id, u.timing_origin) for u in merged_adj2.utterances[:3]] == [
        (u.text, u.id, u.timing_origin) for u in merged_adj.utterances[:3]
    ]
    assert merged_adj2.utterances[3].timing_origin is TimingOrigin.ALIGNED
    assert merged_adj2.header.options["chunk_text_overlap"]["boundaries"][:2] == b_adj[:2]

    # Left compatible prefix adjustment adjacent to a language=None coarse cut preserves the right cut and ID.
    plan_lp, map_lp, (lp0, lp1, lp2) = make_plan([(0, 8, 0, 9), (8, 15, 7, 16), (15, 22, 14, 22)], 22, "left-prefix-adj")
    lpt0 = "Zero alpha beta gamma delta"
    lpt1 = "alpha beta gamma delta middle seven eight trees"
    lpt2 = "seven eight trees final words"
    rows_lp = (
        {"record": "audio", "sample_rate": RATE},
        *chunk_rows(lp0, {"native": {"text": lpt0, "words": [], "word_joiner": " "}}),
        *chunk_rows(lp1, {"native": {"text": lpt1, "words": [], "word_joiner": " "}}),
        *chunk_rows(lp2, {"native": {"text": lpt2, "words": [], "word_joiner": " "}}),
    )
    src_lp = project(rows_lp, plan_lp, map_lp, job_id=job, references=())
    raw_lp = project(rows_lp, plan_lp, map_lp, job_id=job, references=(), text_ownership=False)
    lp0_partial = [
        {"word": w, "start": 5.0 + i * 0.4 if i < 3 else 8.1 + (i - 3) * 0.3,
         "end": 5.2 + i * 0.4 if i < 3 else 8.3 + (i - 3) * 0.3}
        for i, w in enumerate(lpt0.split())
    ]
    cand_lp = project(
        ({"record": "audio", "sample_rate": RATE},
         *chunk_rows(lp0, {"native": {"text": lpt0, "words": lp0_partial, "timing_origin": "aligned", "word_joiner": " "}}),
         *chunk_rows(lp1, {"native": {"text": lpt1, "words": [], "word_joiner": " "}}),
         *chunk_rows(lp2, {"native": {"text": lpt2, "words": [], "word_joiner": " "}})),
        plan_lp, map_lp, job_id=job, references=(), language="en", text_ownership=False,
    )
    merged_lp = merge_timing(src_lp, cand_lp, aligned_windows=(lp0.id,), raw_source=raw_lp, plan=plan_lp, language="en")
    assert [(u.text, u.timing_origin) for u in merged_lp.utterances] == [
        ("Zero alpha beta", TimingOrigin.ALIGNED),
        ("gamma delta middle seven eight trees", TimingOrigin.CHUNK_ONLY),
        ("final words", TimingOrigin.CHUNK_ONLY),
    ]
    assert merged_lp.utterances[2].id == src_lp.utterances[2].id
    assert merged_lp.header.options["chunk_text_overlap"]["boundaries"][1]["language"] is None
    assert merged_lp.header.options["chunk_text_overlap"]["boundaries"][1]["left_window"] == "gamma delta middle seven eight trees"

    # Punctuation-only remainder between a coarse prefix cut and a right suffix cut declines the conflicting alignment.
    plan_px, map_px, (px0, px1, px2) = make_plan([(0, 8, 0, 9), (8, 15, 7, 16), (15, 22, 14, 22)], 22, "punct-collision")
    pxt0 = "7 examples seven eight trees"
    pxt1 = "seven eight trees , alpha beta gamma delta"
    pxt2 = "alpha beta gamma delta final example"
    rows_px = (
        {"record": "audio", "sample_rate": RATE},
        *chunk_rows(px0, {"native": {"text": pxt0, "words": [], "word_joiner": " "}}),
        *chunk_rows(px1, {"native": {"text": pxt1, "words": [], "word_joiner": " "}}),
        *chunk_rows(px2, {"native": {"text": pxt2, "words": [], "word_joiner": " "}}),
    )
    src_px_base = project(rows_px, plan_px, map_px, job_id=job, references=())
    raw_px = project(rows_px, plan_px, map_px, job_id=job, references=(), text_ownership=False)
    px_bounds = list(src_px_base.header.options["chunk_text_overlap"]["boundaries"])
    px_bounds[0] = {**px_bounds[0], "right_prefix_characters": 18, "removed_right_prefix": "seven eight trees "}
    px_bounds[1] = {
        "left": px1.id, "right": px2.id, "rule": px_bounds[1]["rule"], "shared_input_seconds": 2.0,
        "merged": True, "reason": "bounded-local-alignment", "owner": px1.id, "language": None,
        "normalized_units": ["alpha", "beta", "gamma", "delta"],
        "left_trailing_units": 0, "right_leading_units": 0,
        "left_tail": "alpha beta gamma delta", "removed_right_prefix": "alpha beta gamma delta ",
        "right_prefix_characters": 23,
    }
    src_px = dc_replace(
        src_px_base,
        header=dc_replace(src_px_base.header, options={
            **src_px_base.header.options,
            "chunk_text_overlap": {**src_px_base.header.options["chunk_text_overlap"], "boundaries": px_bounds},
        }),
    )
    px2_all = [{"word": w, "start": 1.2 + i * 0.2, "end": 1.3 + i * 0.2} for i, w in enumerate(pxt2.split())]
    cand_px = project(
        ({"record": "audio", "sample_rate": RATE},
         *chunk_rows(px0, {"native": {"text": pxt0, "words": [], "word_joiner": " "}}),
         *chunk_rows(px1, {"native": {"text": pxt1, "words": [], "word_joiner": " "}}),
         *chunk_rows(px2, {"native": {"text": pxt2, "words": px2_all, "timing_origin": "aligned", "word_joiner": " "}})),
        plan_px, map_px, job_id=job, references=(), language="en", text_ownership=False,
    )
    merged_px = merge_timing(src_px, cand_px, aligned_windows=(px2.id,), raw_source=raw_px, plan=plan_px, language="en")
    assert [(u.text, u.id, u.timing_origin) for u in merged_px.utterances] == [
        (u.text, u.id, u.timing_origin) for u in src_px.utterances
    ]

    # 10. Multi-segment coarse window with native flags on dropped and kept segments keeps exact IDs and zero orphan flags.
    plan_ms, map_ms, (ms0, ms1, ms2) = make_plan([(0, 8, 0, 9), (8, 15, 7, 16), (15, 22, 14, 22)], 22, "multiseg-flags")
    rows_ms = (
        {"record": "audio", "sample_rate": RATE},
        *chunk_rows(ms0, {"native": {"text": "7 examples ", "verbatim_fragments": True, "words": []}},
                    {"native": {"text": "seven eight trees", "verbatim_fragments": True, "words": []}}),
        *chunk_rows(ms1, {"native": {"text": "seven eight trees ", "verbatim_fragments": True, "words": [],
                                     "no_speech_prob": 0.9, "avg_logprob": -2.0}},
                    {"native": {"text": "next example", "verbatim_fragments": True, "words": [],
                                "no_speech_prob": 0.9, "avg_logprob": -2.0}}),
        *chunk_rows(ms2, {"native": {"text": "Final line", "verbatim_fragments": True, "words": []}}),
    )
    src_ms = project(rows_ms, plan_ms, map_ms, job_id=job, references=())
    raw_ms = project(rows_ms, plan_ms, map_ms, job_id=job, references=(), text_ownership=False)
    assert [u.text for u in src_ms.utterances] == ["7 examples ", "seven eight trees", "next example", "Final line"]
    cand_ms = project(
        ({"record": "audio", "sample_rate": RATE},
         *chunk_rows(ms0, {"native": {"text": "7 examples ", "verbatim_fragments": True, "words": []}},
                     {"native": {"text": "seven eight trees", "verbatim_fragments": True, "words": []}}),
         *chunk_rows(ms1, {"native": {"text": "seven eight trees ", "verbatim_fragments": True, "words": []}},
                     {"native": {"text": "next example", "verbatim_fragments": True, "words": []}}),
         *chunk_rows(ms2, {"_source_partitioned": True,
                           "native": {"text": "Final line", "verbatim_fragments": True, "timing_origin": "aligned",
                                      "words": [{"word": "Final", "text_fragment": "Final ", "start": 2.0, "end": 2.1},
                                                {"word": "line", "text_fragment": "line", "start": 2.3, "end": 2.4}]}})),
        plan_ms, map_ms, job_id=job, references=(), language="en", text_ownership=False,
    )
    merged_ms = merge_timing(src_ms, cand_ms, aligned_windows=(ms2.id,), raw_source=raw_ms, plan=plan_ms, language="en")
    assert [u.text for u in merged_ms.utterances] == ["7 examples ", "seven eight trees", "next example", "Final line"]
    assert [u.id for u in merged_ms.utterances[:3]] == [u.id for u in src_ms.utterances[:3]]
    ms_ids = {u.id for u in merged_ms.utterances}
    ms_utt_flags = [fl for fl in merged_ms.flags if fl.utterance_id is not None]
    assert all(fl.utterance_id in ms_ids for fl in ms_utt_flags)
    assert [(fl.utterance_id, fl.reason) for fl in ms_utt_flags] == [
        (src_ms.utterances[2].id, "no-speech-low-logprob: both configured thresholds exceeded"),
    ]

    # 11. Genuine repeated speech keeps both copies while headerless historical projections discover first cuts.
    plan_rh, map_rh, (rh0, rh1, rh2) = make_plan([(0, 8, 0, 9), (8, 15, 7, 16), (15, 22, 14, 22)], 22, "repeat-hist")
    rht0 = "Example alpha beta gamma delta"
    rht1 = "alpha beta gamma delta alpha beta gamma delta next example"
    rht2 = "Final line"
    rows_rh = (
        {"record": "audio", "sample_rate": RATE},
        *chunk_rows(rh0, {"native": {"text": rht0, "words": [], "word_joiner": " "}}),
        *chunk_rows(rh1, {"native": {"text": rht1, "words": [], "word_joiner": " "}}),
        *chunk_rows(rh2, {"native": {"text": rht2, "words": [], "word_joiner": " "}}),
    )
    src_rh = project(rows_rh, plan_rh, map_rh, job_id=job, references=())
    raw_rh = project(rows_rh, plan_rh, map_rh, job_id=job, references=(), text_ownership=False)
    assert not src_rh.header.options["chunk_text_overlap"]["boundaries"][0]["merged"]
    cand_rh = project(
        ({"record": "audio", "sample_rate": RATE},
         *chunk_rows(rh0, {"native": {"text": rht0, "words": [], "word_joiner": " "}}),
         *chunk_rows(rh1, {"native": {"text": rht1, "words": [], "word_joiner": " "}}),
         *chunk_rows(rh2, {"native": {"text": rht2, "timing_origin": "aligned", "word_joiner": " ",
                                      "words": [{"word": "Final", "start": 2.0, "end": 2.1},
                                                {"word": "line", "start": 2.3, "end": 2.4}]}})),
        plan_rh, map_rh, job_id=job, references=(), language="en", text_ownership=False,
    )
    merged_rh = merge_timing(src_rh, cand_rh, aligned_windows=(rh2.id,), raw_source=raw_rh, plan=plan_rh, language="en")
    assert [u.text for u in merged_rh.utterances] == [rht0, rht1, rht2]
    assert merged_rh.header.options["chunk_text_overlap"]["boundaries"][0]["reason"] == "repeated-phrase"
    assert merged_rh.header.options["chunk_text_overlap"]["boundaries"][1]["reason"] == "missing-incomplete-or-timed-output"


@pytest.mark.landing_cases("left-normalized", "right-normalized")
@pytest.mark.parametrize("mode", [
    "left-normalized", "right-normalized", "left-normalized-with-unaffected", "language-shift-with-unaffected",
])
def test_public_enrich_preserves_recorded_cut_when_boundary_correspondence_is_unproven(tmp_path, monkeypatch, mode):
    """Unproven alignment at a recorded-cut mixed boundary preserves prior text, timing, IDs, and verified exports."""
    third_window = mode.endswith("-with-unaffected")
    overlap = "seven eight trees" if mode == "language-shift-with-unaffected" else "telling you what it thinks"
    left = f"7 examples {overlap}"
    right = f"{overlap} 2 examples" if mode == "right-normalized" else f"{overlap} next example"
    clipped = mode == "language-shift-with-unaffected"
    ending = "Outside final line" if clipped else "Final line"
    texts = [left, right, ending] if third_window else [left, right]
    duration = 23 if len(texts) == 3 else 15

    def units(text, starts, replacement=None):
        words = text.split()
        if replacement is not None:
            words[replacement[0]] = replacement[1]
        return [
            {"word": w, "start": s, "end": (s + 0.1 if s is not None else None), "matched": s is not None}
            for w, s in zip(words, starts, strict=True)
        ]

    def aligner(text):
        if mode != "right-normalized" and text == left:
            starts = [6.0 + 0.2 * i for i in range(len(text.split()) - 2)]
            return units(text, [*starts, 8.12, 8.42], (0, "seven"))
        if mode == "right-normalized" and text == right:
            return units(text, [0.1, 0.3, 0.5, 1.1, 1.4, 2.0, 2.3], (5, "two"))
        if third_window and text == ending:
            return units(text, [0.1, 2.0, 2.3] if clipped else [2.0, 2.3])
        return units(text, [None] * len(text.split()))

    root, src_bundle, enr_bundle, _, src_primary, enr, primary = _run_public_enrich_scribe(
        tmp_path, monkeypatch, f"unproven-{mode}", [{"text": t} for t in texts], aligner,
        duration=duration, chunk_seconds=8, route="openai:gpt-transcribe", credentials={"openai": True},
    )
    assert enr.status.processing is Processing.SUCCEEDED and enr.problems == ()
    src_header, src_rows = read_projection(src_bundle)
    src_utts = tuple(row for row in src_rows if isinstance(row, Utterance))
    expected_full = projection_text(src_header, src_utts)
    enr_header, enr_rows = read_projection(enr_bundle)
    enr_utts = tuple(row for row in enr_rows if isinstance(row, Utterance))
    expected_reading = expected_full.replace("Outside final line", "final line") if clipped else expected_full
    assert projection_text(enr_header, enr_utts) == expected_reading
    assert expected_full.count(overlap) == 1

    # Recorded-cut pair keeps exact coarse text, intervals, cue IDs, suppliers, and merged boundary.
    for idx in (0, 1):
        src_u, enr_u = src_primary["utterances"][idx], primary["utterances"][idx]
        assert enr_u["id"] == src_u["id"]
        assert enr_u["text"] == src_u["text"]
        assert (round(enr_u["start"], 6), round(enr_u["end"], 6)) == (round(src_u["start"], 6), round(src_u["end"], 6))
        assert enr_u["timing_origin"] == "chunk-only"
        for layer in ("text", "timing"):
            assert enr_u["layers"][layer] == src_u["layers"][layer]
    boundary = enr_header.options["chunk_text_overlap"]["boundaries"][0]
    assert boundary["merged"] and boundary["owner"] == "chunk-1"
    assert boundary["normalized_units"] == overlap.split()
    assert boundary["language"] == src_header.options["chunk_text_overlap"]["boundaries"][0]["language"]

    if third_window:
        third = primary["utterances"][2]
        assert third["text"] == ("final line" if clipped else "Final line")
        assert third["timing_origin"] == "aligned"
        adjacent = enr_header.options["chunk_text_overlap"]["boundaries"][1]
        assert adjacent["reason"] == "missing-incomplete-or-timed-output"
        assert "right_window" not in adjacent
        expected_quality = ["aligned", "chunk-only"]
    else:
        expected_quality = ["chunk-only"]

    for fmt in ("srt", "vtt"):
        out = root / f"{mode}.{fmt}"
        descriptor = convert(enr_bundle, format=fmt, output=out)
        assert verify_conversion(enr_bundle, out) == ()
        assert descriptor.converter.options["timing_quality"] == expected_quality
        body = out.read_text()
        if clipped:
            assert "final line" in body and "Outside" not in body
        assert body.count(overlap) == 1
        assert all(body.split().count(word) == 1 for word in overlap.split())
        assert "seven examples" not in body and "two examples" not in body


@pytest.mark.landing_cases("scribe-left")
@pytest.mark.parametrize("mode", [
    "scribe-left",
    "scribe-right",
    "scribe-unmatched",
    "openai-unmatched",
    "scribe-chain",
    "openai-connected-successive",
    "scribe-multiseg-repeat",
    "openai-historical",
])
def test_public_enrich_replays_recorded_coarse_cuts_across_routes_and_neighbors(tmp_path, monkeypatch, mode):
    """Public Scribe/OpenAI enrich replays proven coarse cuts across early rejections, unmatched pairs, chains,
    compatible connected timing, multi-segment/repeated speech, historical projections, and successive enrichments."""
    from dataclasses import replace as dc_replace
    import depose.surface as surface

    phrase = "seven eight trees"
    second_phrase = "alpha beta gamma delta"
    direct = mode.startswith("scribe-")
    route = ROUTE if direct else "openai:gpt-transcribe"
    credentials = {"elevenlabs": True} if direct else {"openai": True}

    def units(text, starts, replacement=None):
        words = text.split()
        if replacement is not None:
            words[replacement[0]] = replacement[1]
        return [
            {"word": w, "start": s, "end": (s + 0.1 if s is not None else None), "matched": s is not None}
            for w, s in zip(words, starts, strict=True)
        ]

    def supplier_kind(bundle, ref):
        record = json.loads(read_bytes(bundle / ref["path"]))
        return record.get("data", {}).get("kind") or record.get("kind") or record.get("type")

    def check_exports_and_flags(bundle, label, primary, expected_text, expected_quality):
        header, rows = read_projection(bundle)
        utts = tuple(row for row in rows if isinstance(row, Utterance))
        flags = tuple(row for row in rows if isinstance(row, ReviewFlag))
        utt_ids = {u.id for u in utts}
        cov_ids = {row.id for row in rows if getattr(row, "kind", None) == "coverage"}
        assert all(fl.utterance_id in utt_ids for fl in flags if fl.utterance_id is not None)
        assert all(fl.coverage_id in cov_ids for fl in flags if fl.coverage_id is not None)
        assert [str(u.id) for u in utts] == [u["id"] for u in primary["utterances"]]
        assert projection_text(header, utts) == expected_text
        for fmt in ("srt", "vtt"):
            out = root / f"{label}.{fmt}"
            descriptor = convert(bundle, format=fmt, output=out)
            assert verify_conversion(bundle, out) == ()
            assert descriptor.converter.options["timing_quality"] == expected_quality
            body = out.read_text()
            blocks = [block.splitlines() for block in body.strip().split("\n\n") if " --> " in block]
            expected_lines = [
                (f"<v {u['speaker']}>{u['text'].strip()}</v>" if fmt == "vtt" else f"{u['speaker']}: {u['text'].strip()}")
                if u.get("speaker") else u["text"].strip()
                for u in primary["utterances"]
            ]
            assert [block[2] for block in blocks] == expected_lines
            if fmt == "vtt":
                assert [block[0] for block in blocks] == [u["id"] for u in primary["utterances"]]
        return header

    if mode == "openai-historical":
        texts = [
            "7 examples telling you what it thinks",
            "telling you what it thinks next example",
            "Final line",
        ]
        orig_project = surface.project

        def historical_project(*args, **kwargs):
            proj = orig_project(*args, **kwargs, text_ownership=False)
            opts = {k: v for k, v in proj.header.options.items() if k not in ("chunk_text_overlap", "source_units")}
            return dc_replace(proj, header=dc_replace(proj.header, options=opts))

        monkeypatch.setattr(surface, "project", historical_project)
        root = tmp_path / mode
        root.mkdir()
        (root / "models").mkdir()
        src_media = root / "synthetic.webm"
        src_media.write_bytes(b"example fake input")
        src_bundle = root / "bundle"
        request = resolve(call={
            "source.location": str(src_media), "output.bundle_dir": str(src_bundle),
            "regions.mode": "off", "routing.model": route, "routing.zdr": False,
            "features.timestamps": "chunk", "audio.chunk_seconds": 8,
        })
        policy = ProviderPolicy(request, as_of=OBSERVED_ON, credentials=credentials, paths=LocalPaths())
        align_root, _ = fake_model(root / "models", "qwen3-align")
        import_model(align_root, paths=policy.paths, name="qwen3-align")
        install_runtime("cpu", paths=policy.paths, engine="qwen3-align", installer=fake_installer)

        class HistoricalAlignBackend:
            def infer(self, audio, language, text):
                us = units(text, [2.0, 2.3]) if text == "Final line" else units(text, [None] * len(text.split()))
                return {"text": text, "raw": us, "units": us}

        def fake_worker(request_path, output_path, **options):
            assets = verify_model(options["model_digest"], paths=policy.paths)
            cache = root / "align-cache"
            cache.mkdir(exist_ok=True)
            return transformer_worker.run_worker(
                request_path, output_path, engine="qwen3-align", device="cpu", compute_type="float32",
                model_path=Path(assets["path"]), model_manifest_digest=options["model_digest"], hub_cache=cache,
            )

        monkeypatch.setattr(transformer_worker, "load_backend", lambda *args: HistoricalAlignBackend())
        responses = iter([{"text": t} for t in texts])
        with JobStore(root / "jobs") as store:
            src_out = provide(request, store=store, policy=policy, runner=TransportTools(duration=23),
                              worker=fake_worker,
                              http_transport=lambda wire: HTTPResponse(200, json.dumps(next(responses)).encode()))
            assert src_out.status.processing is Processing.SUCCEEDED
            assert verify_bundle(src_bundle) == ()
            src_header, _ = read_projection(src_bundle)
            assert "chunk_text_overlap" not in src_header.options
            monkeypatch.setattr(surface, "project", orig_project)
            src_before = tree(src_bundle)
            enr_out = enrich(src_out.job_id, align=True, language="en", profile="cpu", store=store,
                             policy=policy, runner=TransportTools(duration=23), worker=fake_worker)
            assert tree(src_bundle) == src_before
        assert enr_out.status.processing is Processing.SUCCEEDED and enr_out.problems == ()
        enr_bundle = Path(enr_out.data["bundle_dir"])
        enr_doc = view(enr_bundle)
        enr_primary = next(r for r in enr_doc["readings"] if r["id"] == enr_doc["primary_reading_id"])
        enr_header = check_exports_and_flags(
            enr_bundle, mode, enr_primary,
            "7 examples telling you what it thinks next example Final line", ["aligned", "chunk-only"],
        )
        assert [u["text"] for u in enr_primary["utterances"]] == [
            "7 examples telling you what it thinks", "next example", "Final line",
        ]
        bounds = enr_header.options["chunk_text_overlap"]["boundaries"]
        assert bounds[0]["merged"] and bounds[0]["language"] == "en"
        assert bounds[1]["reason"] == "missing-incomplete-or-timed-output"
        assert supplier_kind(enr_bundle, enr_primary["utterances"][2]["layers"]["timing"]) == "align"
        return

    phase = {"step": 1}
    if mode == "openai-connected-successive":
        a = f"7 examples {phrase}"
        b = f"{phrase} middle {second_phrase}"
        c = f"{second_phrase} third example"
        d = "Final line"
        payloads = [{"text": t} for t in (a, b, c, d)]
        duration = 31

        def aligner(text):
            if phase["step"] == 1:
                if text == a:
                    return units(text, [6.0, 6.2, 6.4, 8.12, 8.42], (0, "seven"))
                if text == c:
                    return units(text, [0.1, 0.3, 1.2, 1.5, 2.0, 2.3])
                return units(text, [None] * len(text.split()))
            if text == d:
                return units(text, [2.0, 2.3])
            return units(text, [None] * len(text.split()))
    elif mode == "scribe-multiseg-repeat":
        a = f"7 examples {phrase}"
        b = f"{phrase} next {second_phrase}"
        c = f"{second_phrase} {second_phrase} end"
        d = "Final line"
        b_payload = _response(
            b,
            _token("seven", 2.0, 2.5, speaker="speaker_0"), _token(" ", kind="spacing"),
            _token("eight", 1.0, 1.5, speaker="speaker_0"), _token(" ", kind="spacing"),
            _token("trees", 1.6, 1.9, speaker="speaker_0"), _token(" ", kind="spacing"),
            _token("next", 4.0, 4.5, speaker="speaker_1"), _token(" ", kind="spacing"),
            _token("alpha", 3.0, 3.5, speaker="speaker_1"), _token(" ", kind="spacing"),
            _token("beta", 3.6, 3.9, speaker="speaker_1"), _token(" ", kind="spacing"),
            _token("gamma", 4.1, 4.4, speaker="speaker_1"), _token(" ", kind="spacing"),
            _token("delta", 4.5, 4.8, speaker="speaker_1"),
        )
        payloads = [{"text": a}, b_payload, {"text": c}, {"text": d}]
        duration = 31

        def aligner(text):
            if text == a:
                return units(text, [6.0, 6.2, 6.4, 8.12, 8.42], (0, "seven"))
            if text == d:
                return units(text, [2.0, 2.3])
            return units(text, [None] * len(text.split()))
    else:
        chain = mode == "scribe-chain"
        clipped = mode == "openai-unmatched"
        a = f"7 examples {phrase}"
        b = phrase + (" 2 examples" if mode == "scribe-right" else " next example")
        if chain:
            b += f" {second_phrase}"
        ending = "Outside final line" if clipped else "Final line"
        texts = [a, b, *([f"{second_phrase} middle example"] if chain else []), ending]
        payloads = [{"text": t} for t in texts]
        duration = len(texts) * 8 - 1

        def aligner(text):
            if text == ending:
                return units(text, [0.1, 2.0, 2.3] if clipped else [2.0, 2.3])
            if text == a and mode in ("scribe-left", "scribe-chain"):
                return units(text, [6.0, 6.2, 6.4, 8.12, 8.42], (0, "seven"))
            if text == b and mode == "scribe-right":
                return units(text, [0.1, 0.3, 1.1, 1.5, 1.8], (3, "two"))
            return units(text, [None] * len(text.split()))

    root, src_bundle, enr_bundle, _, src_primary, enr, primary = _run_public_enrich_scribe(
        tmp_path, monkeypatch, f"replay-{mode}", payloads, aligner,
        duration=duration, chunk_seconds=8, route=route, credentials=credentials,
        **({"speakers": "optional"} if mode == "scribe-multiseg-repeat" else {}),
    )
    assert enr.status.processing is Processing.SUCCEEDED and enr.problems == ()
    src_header, src_rows = read_projection(src_bundle)
    src_utts = tuple(row for row in src_rows if isinstance(row, Utterance))
    src_text = projection_text(src_header, src_utts)

    if mode == "openai-connected-successive":
        enr_header = check_exports_and_flags(enr_bundle, f"{mode}-1", primary, src_text, ["aligned", "chunk-only"])
        assert [u["text"] for u in primary["utterances"]] == [
            a, "middle alpha beta", "gamma delta third example", "Final line",
        ]
        assert primary["utterances"][0]["id"] == src_primary["utterances"][0]["id"]
        assert primary["utterances"][0]["layers"]["text"] == src_primary["utterances"][0]["layers"]["text"]
        assert primary["utterances"][0]["layers"]["timing"] == src_primary["utterances"][0]["layers"]["timing"]
        assert primary["utterances"][2]["timing_origin"] == "aligned"
        assert supplier_kind(enr_bundle, primary["utterances"][2]["layers"]["timing"]) == "align"
        b1 = enr_header.options["chunk_text_overlap"]["boundaries"]
        assert b1[0]["merged"] and b1[0]["language"] is None
        assert b1[0]["right_window"] == f"{phrase} middle alpha beta"
        assert b1[1]["reason"] == "partial-timed-overlap" and b1[1]["owner"] == "chunk-3"
        assert b1[2]["reason"] == "missing-incomplete-or-timed-output" and "right_window" not in b1[2]

        # Successive enrichment aligning the 4th window preserves cues 0..2, IDs, suppliers, and boundaries 0..1.
        phase["step"] = 2
        policy = ProviderPolicy(resolve(), as_of=OBSERVED_ON, credentials=credentials, paths=LocalPaths())

        def fake_worker(request_path, output_path, **options):
            assets = verify_model(options["model_digest"], paths=policy.paths)
            return transformer_worker.run_worker(
                request_path, output_path, engine="qwen3-align", device="cpu", compute_type="float32",
                model_path=Path(assets["path"]), model_manifest_digest=options["model_digest"],
                hub_cache=root / "align-cache",
            )

        enr1_before = tree(enr_bundle)
        with JobStore(root / "jobs-step2") as store:
            step2_dir = root / "bundle-step2"
            out2 = enrich(
                enr_bundle, align=True, language="en", profile="cpu", store=store, policy=policy,
                runner=TransportTools(duration=duration), worker=fake_worker, bundle_dir=step2_dir,
            )
        assert tree(enr_bundle) == enr1_before
        assert out2.status.processing is Processing.SUCCEEDED and out2.problems == ()
        doc2 = view(step2_dir)
        primary2 = next(r for r in doc2["readings"] if r["id"] == doc2["primary_reading_id"])
        header2 = check_exports_and_flags(step2_dir, f"{mode}-2", primary2, src_text, ["aligned", "chunk-only"])
        for idx in (0, 1, 2):
            u1, u2 = primary["utterances"][idx], primary2["utterances"][idx]
            assert (u2["id"], u2["text"], round(u2["start"], 6), round(u2["end"], 6), u2["timing_origin"]) == (
                u1["id"], u1["text"], round(u1["start"], 6), round(u1["end"], 6), u1["timing_origin"],
            )
            assert u2["layers"]["text"] == u1["layers"]["text"]
            assert u2["layers"]["timing"] == u1["layers"]["timing"]
        assert primary2["utterances"][3]["timing_origin"] == "aligned"
        assert supplier_kind(step2_dir, primary2["utterances"][3]["layers"]["timing"]) == "align"
        assert header2.options["chunk_text_overlap"]["boundaries"][:2] == b1[:2]
        assert header2.options["chunk_text_overlap"]["boundaries"][2]["reason"] == "missing-incomplete-or-timed-output"
        return

    expected_reading = src_text.replace("Outside final line", "final line") if mode == "openai-unmatched" else src_text
    enr_header = check_exports_and_flags(enr_bundle, mode, primary, expected_reading, ["aligned", "chunk-only"])
    assert expected_reading.count(phrase) == 1
    if mode == "scribe-multiseg-repeat":
        assert expected_reading.count(second_phrase) == 3
        assert primary["utterances"][1]["speaker"] == "chunk chunk-2 speaker speaker_1"
    preserve_count = len(src_primary["utterances"]) - 1
    exact_id_count = 2 if mode == "scribe-multiseg-repeat" else preserve_count
    for idx in range(preserve_count):
        src_u, enr_u = src_primary["utterances"][idx], primary["utterances"][idx]
        if idx < exact_id_count:
            assert enr_u["id"] == src_u["id"]
        else:
            assert enr_u["source_unit"]["source_utterance_ids"] == [src_u["id"]]
        assert enr_u["text"] == src_u["text"]
        assert (round(enr_u["start"], 6), round(enr_u["end"], 6)) == (round(src_u["start"], 6), round(src_u["end"], 6))
        assert enr_u["timing_origin"] == "chunk-only"
        for layer in ("text", "timing"):
            assert enr_u["layers"][layer] == src_u["layers"][layer]
    src_bounds = src_header.options["chunk_text_overlap"]["boundaries"]
    enr_bounds = enr_header.options["chunk_text_overlap"]["boundaries"]
    assert enr_bounds[0] == src_bounds[0] and enr_bounds[0]["language"] is None
    if mode == "scribe-chain":
        assert enr_bounds[1] == src_bounds[1] and enr_bounds[1]["merged"]
    if mode == "scribe-multiseg-repeat":
        assert not enr_bounds[1]["merged"] and enr_bounds[1]["reason"] == "repeated-phrase"
    assert enr_bounds[-1]["reason"] == "missing-incomplete-or-timed-output"
    assert "right_window" not in enr_bounds[-1]
    last = primary["utterances"][-1]
    assert last["timing_origin"] == "aligned"
    assert last["layers"]["text"] == src_primary["utterances"][-1]["layers"]["text"]
    assert last["layers"]["timing"] != src_primary["utterances"][-1]["layers"]["timing"]
    assert supplier_kind(enr_bundle, last["layers"]["timing"]) == "align"


@pytest.mark.landing_cases("partial")
@pytest.mark.parametrize("mode", ["partial", "recovered-successive"])
def test_public_enrich_preserves_unchanged_cue_id_and_parentage_in_mixed_rows_window(tmp_path, monkeypatch, mode):
    """A partial cut in a multi-row window preserves untouched cue IDs, suppliers, flags, and exact parentage."""
    left = "An example telling you what it thinks"
    right = (
        "telling you what it thinks\nmiddle.\nPlease subscribe."
        if mode == "recovered-successive"
        else "telling you what it thinks middle.\nPlease subscribe."
    )
    phase = {"step": 1}

    def aligner(text):
        words = text.split()
        if text == left:
            starts = [6.0, 6.2, 6.4, 6.6, 6.8, 8.2, 8.4] if phase["step"] == 1 else [6.0, 6.2, 8.05, 8.15, 8.25, 8.35, 8.45]
            return [{"word": w, "start": s, "end": s + 0.1, "matched": True} for w, s in zip(words, starts, strict=True)]
        return [{"word": w, "start": None, "end": None, "matched": False} for w in words]

    root, src_bundle, enr_bundle, _, src_primary, enr, primary = _run_public_enrich_scribe(
        tmp_path, monkeypatch, f"mixed-rows-{mode}", [{"text": left}, {"text": right}], aligner,
        duration=15, chunk_seconds=8, route="openai:gpt-transcribe", credentials={"openai": True},
    )
    assert enr.status.processing is Processing.SUCCEEDED and enr.problems == ()
    assert [u["text"] for u in src_primary["utterances"]] == [left, "middle.", "Please subscribe."]
    src_mid, src_sub = src_primary["utterances"][1], src_primary["utterances"][2]
    src_marker = [fl for fl in src_primary["review_flags"] if fl["reason"].startswith("marker-phrase:")]
    assert [fl["utterance_id"] for fl in src_marker] == [src_sub["id"]]

    def check_exports(bundle, label, reading, expected_cues, preserved_uid):
        header, rows = read_projection(bundle)
        utts = tuple(row for row in rows if isinstance(row, Utterance))
        assert [u["text"] for u in reading["utterances"]] == expected_cues
        assert projection_text(header, utts) == "An example telling you what it thinks middle. Please subscribe."
        if mode == "partial":
            boundary, = header.options["chunk_text_overlap"]["boundaries"]
            assert boundary["merged"] and boundary["reason"] == "partial-timed-overlap"
            assert boundary["owner"] == "chunk-1" and boundary["retained_left_units"] == 3
            assert boundary["removed_right_prefix"] == "telling you what "
            assert boundary["source_overlap"]["normalized_units"] == ["telling", "you", "what", "it", "thinks"]
        flags = [fl for fl in reading["review_flags"] if fl["reason"].startswith("marker-phrase:")]
        assert [fl["utterance_id"] for fl in flags] == [preserved_uid]
        for fmt in ("srt", "vtt"):
            dest = root / f"{label}.{fmt}"
            convert(bundle, format=fmt, output=dest)
            assert verify_conversion(bundle, dest) == ()
            body = dest.read_text()
            blocks = [block.splitlines() for block in body.strip().split("\n\n") if " --> " in block]
            assert [block[2] for block in blocks] == expected_cues
            if fmt == "vtt":
                assert [block[0] for block in blocks] == [u["id"] for u in reading["utterances"]]
                assert preserved_uid in [block[0] for block in blocks]
                assert f'"utterance_id":"{preserved_uid}"' in body

    if mode == "partial":
        check_exports(enr_bundle, mode, primary,
                      ["An example telling you what", "it thinks middle.", "Please subscribe."], src_sub["id"])
        enr_mid, enr_sub = primary["utterances"][1], primary["utterances"][2]
        assert enr_mid["id"] != src_mid["id"]
        assert enr_mid["source_unit"]["source_utterance_ids"] == [src_mid["id"]]
        assert enr_mid["layers"]["text"] == src_mid["layers"]["text"]
        assert enr_mid["layers"]["timing"] == src_mid["layers"]["timing"]
        assert enr_sub["id"] == src_sub["id"]
        assert enr_sub["source_unit"] == src_sub["source_unit"]
        assert "source_utterance_ids" not in enr_sub["source_unit"]
        assert enr_sub["layers"]["text"] == src_sub["layers"]["text"]
        assert enr_sub["layers"]["timing"] == src_sub["layers"]["timing"]
        return

    check_exports(enr_bundle, f"{mode}-1", primary,
                  ["An example telling you what", "it thinks", "middle.", "Please subscribe."], src_sub["id"])
    enr_rec, enr_mid, enr_sub = primary["utterances"][1], primary["utterances"][2], primary["utterances"][3]
    assert enr_rec["source_unit"]["source_utterance_ids"] == []
    assert enr_mid["id"] == src_mid["id"] and enr_sub["id"] == src_sub["id"]
    for src_u, enr_u in ((src_mid, enr_mid), (src_sub, enr_sub)):
        assert enr_u["source_unit"] == src_u["source_unit"]
        assert enr_u["layers"]["text"] == src_u["layers"]["text"]
        assert enr_u["layers"]["timing"] == src_u["layers"]["timing"]

    phase["step"] = 2
    policy = ProviderPolicy(resolve(), as_of=OBSERVED_ON, credentials={"openai": True}, paths=LocalPaths())

    def fake_worker(request_path, output_path, **options):
        assets = verify_model(options["model_digest"], paths=policy.paths)
        return transformer_worker.run_worker(
            request_path, output_path, engine="qwen3-align", device="cpu", compute_type="float32",
            model_path=Path(assets["path"]), model_manifest_digest=options["model_digest"],
            hub_cache=root / "align-cache",
        )

    src_before, enr1_before = tree(src_bundle), tree(enr_bundle)
    with JobStore(root / "jobs-step2") as store:
        step2_dir = root / "bundle-step2"
        out2 = enrich(
            enr_bundle, align=True, language="en", profile="cpu", store=store, policy=policy,
            runner=TransportTools(duration=15), worker=fake_worker, bundle_dir=step2_dir,
        )
    assert tree(src_bundle) == src_before
    assert tree(enr_bundle) == enr1_before
    assert out2.status.processing is Processing.SUCCEEDED and out2.problems == ()
    doc2 = view(step2_dir)
    primary2 = next(r for r in doc2["readings"] if r["id"] == doc2["primary_reading_id"])
    check_exports(step2_dir, f"{mode}-2", primary2,
                  ["An example", "telling you what it thinks", "middle.", "Please subscribe."], src_sub["id"])
    assert primary2["utterances"][1]["source_unit"]["source_utterance_ids"] == [enr_rec["id"]]
    assert primary2["utterances"][2]["id"] == src_mid["id"]
    assert primary2["utterances"][3]["id"] == src_sub["id"]
