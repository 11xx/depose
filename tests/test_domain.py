import pytest

from ai_transcribe.domain import (
    Classification, ContextCurrency, CostEstimate, Coverage, CoverageState,
    ErrorCode, EvidenceManifest, IdKind, OpaqueId, Problem, Producer,
    ProviderEnvelope, Processing, Receipt, ReferenceIntegrity, RegionLabel, ResultKind, ReviewFlag,
    SampleClock, SchemaError, Selection, Sha256, SpeechMap, SpeechRegion, Status,
    TimingOrigin, TranscriptHeader, TranscriptWord, Utterance, json_bytes,
)

PRODUCER = Producer("example-engine", "1", "example-revision", False)


def test_identity_and_digest_are_separate():
    first, second = OpaqueId.mint(IdKind.JOB), OpaqueId.mint(IdKind.JOB)
    assert first != second
    assert OpaqueId.parse(str(first)) == first
    assert Sha256.of(b"example") == Sha256.of(b"example")
    with pytest.raises(ValueError):
        OpaqueId.parse(str(Sha256.of(b"example")))
    with pytest.raises(TypeError):
        OpaqueId("job-example")


@pytest.mark.parametrize("utterance,coverage", [(False, False), (True, True)])
def test_review_requires_exactly_one_subject(utterance, coverage):
    with pytest.raises(ValueError):
        ReviewFlag(OpaqueId.mint(IdKind.RECORD), OpaqueId.mint(IdKind.RECORD) if utterance else None,
                   PRODUCER, "example review", (), coverage_id=OpaqueId.mint(IdKind.RECORD) if coverage else None)


def test_all_status_axes_survive_round_trip():
    status = Status(Processing.SUCCEEDED, ResultKind.SUCCESSFUL_EMPTY,
                    ReferenceIntegrity.ERASED, ContextCurrency.STALE)
    assert Status.from_bytes(status.to_bytes()) == status
    assert set(status.to_dict()) == {"processing", "result_kind", "reference_integrity", "context_currency"}


@pytest.mark.parametrize("code", list(ErrorCode))
def test_closed_errors_carry_recovery(code):
    problem = Problem.make(code, "Example problem", field="files[0]",
                           arguments={"engine": "example-engine"}, remaining_capabilities=("read",))
    assert Problem.from_bytes(problem.to_bytes()) == problem
    if code is ErrorCode.BUNDLE_INVALID:
        assert problem.field and not problem.recovery
    else:
        assert problem.recovery[0].operation
        assert problem.recovery[0].arguments
    if code is ErrorCode.ROUTE_EXHAUSTED:
        assert problem.recovery[0].arguments["capabilities"] == ["read"]
    alternatives = {
        ErrorCode.COST_CEILING_EXCEEDED: ("submit", "local runtime install"),
        ErrorCode.COST_UNVERIFIABLE: ("model list", "local runtime install"),
        ErrorCode.REGIONS_UNAVAILABLE: ("local runtime register", "submit"),
        ErrorCode.LOCAL_RESOURCES_UNAVAILABLE: ("submit", "manual"),
        ErrorCode.LANGUAGE_UNSUPPORTED: ("submit", "enrich"),
        ErrorCode.ALIGNMENT_FAILED: ("submit", "local model verify", "local runtime status"),
        ErrorCode.ALIGNMENT_UNAVAILABLE: ("enrich", "local model verify", "local runtime status"),
    }
    if code in alternatives:
        assert tuple(item.operation for item in problem.recovery) == alternatives[code]


def test_unknown_errors_and_invalid_bundle_recovery_are_refused():
    problem = Problem.make(ErrorCode.BUNDLE_INVALID, "Invalid", field="schema")
    value = problem.to_dict()
    value["code"] = "unknown-error"
    with pytest.raises(SchemaError):
        Problem.from_dict(value)
    with pytest.raises(ValueError):
        Problem.make(ErrorCode.BUNDLE_INVALID, "Invalid")


def test_manifest_and_provider_round_trip():
    job = OpaqueId.mint(IdKind.JOB)
    manifest = EvidenceManifest(OpaqueId.mint(IdKind.BUNDLE), job, PRODUCER, Status())
    assert EvidenceManifest.from_bytes(manifest.to_bytes()) == manifest
    receipt = Receipt(OpaqueId.mint(IdKind.RECEIPT), job, "example-key", Sha256.of(b"request"))
    envelope = ProviderEnvelope("submit", job, receipt, Status())
    assert ProviderEnvelope.from_bytes(envelope.to_bytes()) == envelope
    with pytest.raises(SchemaError):
        EvidenceManifest.from_dict({**manifest.to_dict(), "schema": "ai-transcribe-evidence/99"})


@pytest.mark.parametrize("change", [{"unexpected": 1}, {"files": "files"}, {"status": {"processing": "empty"}}])
def test_invalid_manifest_fields_are_named(change):
    manifest = EvidenceManifest(OpaqueId.mint(IdKind.BUNDLE), OpaqueId.mint(IdKind.JOB), PRODUCER, Status())
    with pytest.raises(SchemaError) as exc:
        EvidenceManifest.from_dict({**manifest.to_dict(), **change})
    assert exc.value.field.startswith("$.")


@pytest.mark.parametrize("body", [b'{"a":1,"a":2}', b'{"a":NaN}', b'\xff'])
def test_nonstandard_json_is_rejected(body):
    with pytest.raises(SchemaError):
        ProviderEnvelope.from_bytes(body)


def test_canonical_json_bytes_preserve_wire_digests():
    assert json_bytes({"z": "olá", "a": [1, 2]}) == b'{"a":[1,2],"z":"ol\xc3\xa1"}\n'


def test_multilabel_map_and_selection_are_independent():
    labels = (RegionLabel("speech", PRODUCER, 0.8), RegionLabel("music", PRODUCER, 0.9),
              RegionLabel("singing", PRODUCER, 0.7))
    region = SpeechRegion(OpaqueId.mint(IdKind.RECORD), 0, 60, Classification.UNCLASSIFIED,
                          Selection.SELECTED, "full-duration selection", labels)
    speech_map = SpeechMap(OpaqueId.mint(IdKind.SEGMENTATION), 60, PRODUCER, (), (region,))
    assert SpeechMap.from_bytes(speech_map.to_bytes()) == speech_map
    legacy = speech_map.to_dict()
    legacy.pop("options")
    assert SpeechMap.from_dict(legacy).options == {}
    with pytest.raises(ValueError, match="set"):
        SpeechRegion(region.id, 0, 60, region.classification, region.selection, "example", labels + labels)
    with pytest.raises(ValueError, match="whole duration"):
        SpeechMap(speech_map.id, 61, PRODUCER, (), (region,))


def test_transcript_header_and_record_shapes():
    header = TranscriptHeader(OpaqueId.mint(IdKind.PROJECTION), OpaqueId.mint(IdKind.JOB), PRODUCER,
                              (), OpaqueId.mint(IdKind.SEGMENTATION), OpaqueId.mint(IdKind.PLAN), {})
    word = TranscriptWord("Example", 1, 2, TimingOrigin.ENGINE)
    utterance = Utterance(OpaqueId.mint(IdKind.RECORD), "Example", 1, 2, TimingOrigin.ENGINE, (), (), (word,))
    coverage = Coverage(OpaqueId.mint(IdKind.RECORD), 0, 1, CoverageState.TRANSCRIBED_EMPTY, (), "silence")
    for record in (header, utterance, coverage):
        assert type(record).from_bytes(record.to_bytes()) == record
    current = TranscriptHeader.from_dict({**header.to_dict(), "schema": "ai-transcribe-transcript/2"})
    assert TranscriptHeader.from_bytes(current.to_bytes()) == current
    with pytest.raises(ValueError):
        TranscriptWord("Example", None, None, TimingOrigin.ENGINE)
    with pytest.raises(ValueError):
        CostEstimate(60, None, float("nan"))


def test_excessively_nested_json_is_a_typed_schema_problem():
    with pytest.raises(SchemaError):
        ProviderEnvelope.from_bytes(b'[' * 1100 + b'0' + b']' * 1100)


def test_sample_clock_math_and_wire_contract():
    clock = SampleClock(-0.25, 1 / 16000)
    assert clock.source_time(0) == -0.25
    assert clock.source_time(4000) == 0
    assert SampleClock.from_bytes(clock.to_bytes()) == clock
    for offset, rate in ((float("nan"), 1), (0, 0), (0, float("inf"))):
        with pytest.raises(ValueError):
            SampleClock(offset, rate)
    with pytest.raises(ValueError):
        clock.source_time(-1)


def test_chunk_plan_rejects_impossible_geometry_and_preserves_exact_caps():
    from dataclasses import replace
    from ai_transcribe.domain import ChunkPlan, EngineLimits, IdKind, OpaqueId, PlanInterval, Producer, SampleClock, Sha256

    producer = Producer("fixture", "1")
    region, other = (OpaqueId.mint(IdKind.RECORD) for _ in range(2))
    parent = PlanInterval("parent", region, 1, 3, 0.5, 3.5)
    head = PlanInterval("head", region, 1, 2, 0.5, 2.5, parent.id)
    tail = PlanInterval("tail", region, 2, 3, 1.5, 3.5, parent.id)
    plan = ChunkPlan(OpaqueId.mint(IdKind.PLAN), OpaqueId.mint(IdKind.SEGMENTATION), producer, (), {},
                     EngineLimits(producer, max_input_samples=4), Sha256.of(b"source"),
                     2, 7, SampleClock(-1, 0.5), (head, tail), (parent,))
    assert ChunkPlan.from_dict(plan.to_dict()) == plan
    empty = replace(plan, chunks=(), parents=(), sample_rate=1, samples=1)
    assert empty.chunks == () and empty.sample_rate == empty.samples == 1

    invalid_reference = ({"sample_rate": 2.0}, {"samples": 7.0}, {"sample_rate": 0}, {"samples": 0})
    for changes in invalid_reference:
        with pytest.raises(ValueError, match="positive reference rate and sample count"):
            replace(empty, **changes)

    for changes, reason in (
        ({"chunks": (head, replace(tail, id=head.id))}, "IDs must be unique"),
        ({"chunks": (tail, head)}, "ordered and non-overlapping"),
        ({"parents": (replace(parent, parent_id="another"),)}, "parents must be root intervals"),
        ({"parents": ()}, "requires its recorded parent"),
        ({"samples": 6}, "exceeds reference samples"),
        ({"chunks": (replace(head, core_start=1.1), tail)}, "bounds must lie on reference samples"),
        ({"engine_limits": EngineLimits(producer, max_input_samples=3)}, "exceeds recorded engine limits"),
        ({"chunks": (replace(head, region_id=other), tail)}, "without changing its region"),
        ({"chunks": (replace(head, core_start=1.5), tail)}, "without changing its region"),
        ({"chunks": (replace(head, input_start=0), tail), "engine_limits": EngineLimits(producer)},
         "without changing its region"),
        ({"chunks": (replace(head, input_end=4), tail), "samples": 8, "engine_limits": EngineLimits(producer)},
         "without changing its region"),
        ({"chunks": (head,)}, "cover their recorded parent"),
        ({"chunks": ()}, "cover their recorded parent"),
    ):
        with pytest.raises(ValueError, match=reason):
            replace(plan, **changes)


def test_worker_chunk_serializes_only_its_identifier_and_input_core_bounds():
    from ai_transcribe.domain import IdKind, OpaqueId, PlanInterval

    region = OpaqueId.mint(IdKind.RECORD)
    interval = PlanInterval("chunk-1.2", region, 2, 4, 1, 5, "chunk-1")
    assert interval.worker_chunk() == {
        "id": "chunk-1.2", "core_start": 2, "core_end": 4, "input_start": 1, "input_end": 5,
    }


def test_wire_decoder_keeps_types_closed_and_reports_the_first_field():
    from dataclasses import dataclass, field
    from typing import Literal
    from ai_transcribe.domain import SchemaError, Wire

    @dataclass
    class Channel(Wire):
        kind: Literal[1]
        position: float
        active: bool

    @dataclass
    class Recording(Wire):
        channel: Channel
        labels: tuple[str, ...]
        counters: dict[str, int]
        note: str | None
        defaults: dict[str, str] = field(default_factory=dict)

    valid = {"channel": {"kind": 1, "position": 2, "active": True},
             "labels": ["example"], "counters": {"attempts": 1}, "note": None}
    decoded = Recording.from_dict(valid)
    assert decoded == Recording(Channel(1, 2.0, True), ("example",), {"attempts": 1}, None)
    assert type(decoded.channel.position) is float
    assert Recording.from_bytes(decoded.to_bytes()) == decoded
    assert Recording.from_dict({**valid, "note": "qualified"}).note == "qualified"

    def reject(value, path, cause):
        with pytest.raises((SchemaError, TypeError, AttributeError)) as refusal:
            Recording.from_dict(value)
        error = refusal.value
        assert type(error) is SchemaError
        assert error.field == path and error.reason.startswith(cause)

    for value, path, cause in (
        ({**valid, "other": True}, "$.other", "unknown field"),
        ({k: v for k, v in valid.items() if k != "labels"}, "$.labels", "required field"),
        ({**valid, "labels": ("example",)}, "$.labels", "expected array"),
        ({**valid, "labels": [1]}, "$.labels[0]", "expected str"),
        ({**valid, "counters": []}, "$.counters", "expected object"),
        ({**valid, "counters": {1: 2}}, "$.counters", "expected object"),
        ({**valid, "counters": {"attempts": True}}, "$.counters.attempts", "expected int"),
        ({**valid, "note": []}, "$.note", "value has an incompatible type"),
        ({**valid, "channel": []}, "$.channel", "expected object"),
    ):
        reject(value, path, cause)

    for field_name, value, cause in (
        ("kind", True, "unsupported discriminator"),
        ("kind", 2, "unsupported discriminator"),
        ("position", True, "expected finite number"),
        ("position", float("inf"), "expected finite number"),
        ("position", float("nan"), "expected finite number"),
        ("active", 1, "expected bool"),
    ):
        reject({**valid, "channel": {**valid["channel"], field_name: value}}, "$.channel." + field_name, cause)


def test_timing_records_keep_distinct_reference_and_source_clock_contracts():
    from dataclasses import replace
    from ai_transcribe.domain import EngineLimits, PlanInterval

    producer = Producer("fixture", "1")
    segment = OpaqueId.mint(IdKind.SEGMENTATION)
    region = OpaqueId.mint(IdKind.RECORD)
    record = OpaqueId.mint(IdKind.RECORD)
    model = EngineLimits(producer, max_input_seconds=0.5, max_input_samples=1)
    assert EngineLimits.from_bytes(model.to_bytes()) == model
    assert EngineLimits(producer).max_input_seconds is None
    for field, values, reason in (
        ("max_input_seconds", (float("inf"), float("nan"), 0, -0.5), "duration limit"),
        ("max_input_samples", (True, 1.0, 0, -1), "sample limit"),
    ):
        for value in values:
            with pytest.raises(ValueError, match=reason):
                replace(model, **{field: value})

    bounds = PlanInterval("window", region, 0, 2, 0, 2)
    assert PlanInterval.from_bytes(bounds.to_bytes()) == bounds
    for edits, reason in (
        ({"id": ""}, "ordered core"),
        ({"input_start": -.5}, "ordered core"),
        ({"input_start": float("nan")}, "ordered core"),
        ({"input_end": float("inf")}, "ordered core"),
        ({"input_end": float("nan")}, "ordered core"),
        ({"input_end": 1}, "ordered core"),
        ({"core_start": -.5}, "invalid interval"),
        ({"core_start": float("nan")}, "invalid interval"),
        ({"core_end": float("inf")}, "invalid interval"),
        ({"core_end": float("nan")}, "invalid interval"),
        ({"core_end": 0}, "invalid interval"),
    ):
        with pytest.raises(ValueError, match=reason):
            replace(bounds, **edits)

    def window(left, right):
        return SpeechRegion(region, left, right, Classification.UNKNOWN, Selection.SELECTED, "fixture")

    assert SpeechMap(segment, 0, producer, (), ()).duration == 0
    for duration in (-1, float("inf"), float("nan")):
        with pytest.raises(ValueError, match="invalid duration"):
            SpeechMap(segment, duration, producer, (), ())
    with pytest.raises(ValueError, match="without overlaps"):
        SpeechMap(segment, 2, producer, (), (window(1, 2),))

    for value in (0, 1):
        label = RegionLabel("vocal", producer, value)
        assert label.score == value
    for text, score in (("", .5), ("vocal", -.5), ("vocal", 1.5), ("vocal", float("nan")), ("vocal", float("inf"))):
        with pytest.raises(ValueError, match="label requires"):
            RegionLabel(text, producer, score)

    untimed, engine = TimingOrigin.UNTIMED, TimingOrigin.ENGINE
    assert TranscriptWord("before origin", -1, -1, engine).start == -1
    assert TranscriptWord("untimed", None, None, untimed).end is None
    for origin, spans, reason in (
        (untimed, ((0, None), (None, 0)), "untimed text has no interval"),
        (engine, ((0, None), (None, 0)), "timed text requires an interval"),
        (engine, ((float("nan"), 1), (0, float("nan")), (float("-inf"), 0),
                  (0, float("inf")), (1, 0)), "invalid source-time"),
    ):
        for left, right in spans:
            with pytest.raises((TypeError, ValueError)) as refusal:
                TranscriptWord("example", left, right, origin)
            assert type(refusal.value) is ValueError and reason in str(refusal.value)

    coverage = Coverage(record, -1, 0, CoverageState.NOT_ATTEMPTED, (), "fixture")
    assert Coverage.from_bytes(coverage.to_bytes()) == coverage
    with pytest.raises(ValueError, match="expected coverage"):
        replace(coverage, kind="utterance")
    for left, right in ((0, 0), (1, 0), (float("nan"), 0), (0, float("nan")), (0, float("inf"))):
        with pytest.raises(ValueError, match="invalid source-time"):
            replace(coverage, start=left, end=right)


def test_scope_of_compact_wire_decoding_preserves_historical_and_unqualified_documents():
    from ai_transcribe.compact import pack
    from ai_transcribe.domain import EvidenceRecord, IdKind, OpaqueId, Producer, SchemaError, Status, TranscriptHeader

    job = OpaqueId.mint(IdKind.JOB)
    producer = Producer("example", "1")
    units = {"example": {"window": "c0", "fragment_indices": [1, 2]}}
    encoded = pack(units, threshold=1)
    assert encoded != units
    header = TranscriptHeader(OpaqueId.mint(IdKind.PROJECTION), job, producer, (),
                              OpaqueId.mint(IdKind.SEGMENTATION), OpaqueId.mint(IdKind.PLAN), {})
    base = header.to_dict()
    historical = {**base, "schema": "ai-transcribe-transcript/1", "options": {"source_units": encoded}}
    qualified = {**historical, "schema": "ai-transcribe-transcript/2"}
    assert TranscriptHeader.from_dict(historical).options["source_units"] == encoded
    assert TranscriptHeader.from_dict(qualified).options["source_units"] == units
    for bad, field in (([], "$"), ({**qualified, "options": ["source_units"]}, "$.options")):
        with pytest.raises((SchemaError, AttributeError, TypeError)) as refusal:
            TranscriptHeader.from_dict(bad)
        assert type(refusal.value) is SchemaError and refusal.value.field == field

    record = EvidenceRecord(OpaqueId.mint(IdKind.RECORD), "ordinary", producer, {}, Status(), (), {})
    for kind in ("ordinary", "layer-selection", "region-attribution"):
        alternate = {**record.to_dict(), "kind": kind, "data": encoded}
        assert EvidenceRecord.from_dict(alternate).data == (encoded if kind == "ordinary" else units)
    with pytest.raises((SchemaError, AttributeError)) as refusal:
        EvidenceRecord.from_dict([])
    assert type(refusal.value) is SchemaError and refusal.value.field == "$"


def test_speech_map_compaction_binds_labels_to_the_exact_parent_and_shared_fields():
    from dataclasses import replace

    source = str(OpaqueId.mint(IdKind.SEGMENTATION))
    segmentation = SpeechMap(OpaqueId.mint(IdKind.SEGMENTATION), 0, PRODUCER, (), (),
                            {"source_segmentation_id": source, "custom": "metadata"})
    assert segmentation.to_dict()["options"] == {"source_segmentation_id": source, "custom": "metadata"}
    shared = {"label_regions": [{"start": 0, "end": 1}], "active_labels": ["speech"], "disagreements": []}
    independent = replace(segmentation, options=shared)
    assert independent.to_dict()["options"] == shared
    qualified = replace(segmentation, options={**segmentation.options, **shared})
    assert qualified.to_dict()["options"] == {**segmentation.options, "label_regions_reference": {
        "path": f"records/{source}.json", "sha256": str(Sha256.of(json_bytes(shared))), "fields": list(shared),
    }}
    assert qualified.options == {**segmentation.options, **shared}


def test_primitive_wire_refusals_keep_the_declared_field_and_exact_boundary():
    from ai_transcribe.domain import Artifact, Receipt, Recovery

    job = OpaqueId.mint(IdKind.JOB)
    digest = Sha256.of(b"fixture")
    assert Artifact("files/example", digest, 0, "example").bytes == 0
    assert CostEstimate(0, 0, 0, 0).estimated_usd == 0
    assert SampleClock(-.5, .25).source_time(2) == 0

    def refuse(create, phrase):
        with pytest.raises((ValueError, TypeError)) as error:
            create()
        assert type(error.value) is ValueError and phrase in str(error.value)

    for malformed in (None, True, 1, str(job).encode()):
        refuse(lambda: OpaqueId.parse(malformed), "invalid opaque identifier")
    for malformed in (None, True, 1, str(digest).encode()):
        refuse(lambda: Sha256.parse(malformed), "invalid SHA-256 digest")
    refuse(lambda: Artifact("files/example", digest, -1, "example"), "negative byte length")
    for values in ((-1, 0, 0, 0), (0, -.5, 0, 0), (0, 0, -1, 0), (0, 0, 0, -1), (0, 0, float("inf"), 0)):
        refuse(lambda: CostEstimate(*values), "finite and nonnegative")
    for sample in (-1, .25, True, "2"):
        refuse(lambda: SampleClock(-.5, .25).source_time(sample), "nonnegative integer")
    refuse(lambda: Problem(ErrorCode.INVALID_REQUEST, "fixture", "field", ()), "errors require a recovery operation")
    refuse(lambda: Problem(ErrorCode.BUNDLE_INVALID, "fixture", "field", (Recovery("submit", {}),)),
           "bundle-invalid requires a field and has no retry")
    receipt = Receipt(OpaqueId.mint(IdKind.RECEIPT), job, "submit", digest)
    assert ProviderEnvelope("submit", job, receipt=receipt).receipt == receipt
    refuse(lambda: ProviderEnvelope("submit", job, schema="future"), "unsupported provider schema")
    refuse(lambda: ProviderEnvelope("submit", OpaqueId.mint(IdKind.BUNDLE)), "expected job identifier")
    refuse(lambda: ProviderEnvelope("submit", OpaqueId.mint(IdKind.JOB), receipt=receipt),
           "receipt and envelope job identifiers differ")


def test_retained_wire_documents_pack_only_their_declared_schema_fields():
    from dataclasses import replace

    from ai_transcribe.domain import ChunkPlan, EngineLimits, EvidenceRecord

    identifier = OpaqueId.mint(IdKind.RECORD)
    payload = {"literal": "retained " * 8192}
    for kind in ("layer-selection", "region-attribution", "example"):
        record = EvidenceRecord(identifier, kind, PRODUCER, {}, Status(), (), payload)
        wire = record.to_dict()["data"]
        if kind == "example":
            assert wire == payload
        else:
            assert "encoding" in wire and wire.get("sha256") == str(Sha256.of(json_bytes(payload)))
        assert EvidenceRecord.from_bytes(record.to_bytes()) == record

    header = TranscriptHeader(OpaqueId.mint(IdKind.PROJECTION), OpaqueId.mint(IdKind.JOB), PRODUCER, (),
                              OpaqueId.mint(IdKind.SEGMENTATION), OpaqueId.mint(IdKind.PLAN), {"source_units": payload})
    for schema in ("ai-transcribe-transcript/1", "ai-transcribe-transcript/2"):
        document = replace(header, schema=schema)
        units = document.to_dict()["options"]["source_units"]
        if schema.endswith("/2"):
            assert units.get("sha256") == str(Sha256.of(json_bytes(payload)))
        else:
            assert units == payload
        assert TranscriptHeader.from_bytes(document.to_bytes()) == document
    for invalid in ({"schema": "ai-transcribe-transcript/3"}, {"kind": "coverage"}):
        with pytest.raises(ValueError, match="unsupported transcript header"):
            replace(header, **invalid)
    with pytest.raises(ValueError, match="unsupported evidence schema"):
        EvidenceManifest(OpaqueId.mint(IdKind.BUNDLE), header.job_id, PRODUCER, Status(), schema="unknown")
    with pytest.raises(ValueError, match="expected utterance"):
        Utterance(identifier, "Valid text", 0, 1, TimingOrigin.ENGINE, (), (), kind="review-flag")
    with pytest.raises(ValueError, match="expected review flag"):
        ReviewFlag(identifier, identifier, PRODUCER, "Valid reason", (), kind="coverage")
    with pytest.raises(SchemaError, match="invalid JSON") as duplicate:
        Status.from_bytes(b'{"processing":"not-run","processing":"failed"}')
    assert str(duplicate.value.__cause__) == "duplicate JSON key"

    try:
        tiny = ChunkPlan(OpaqueId.mint(IdKind.PLAN), header.segmentation_id, PRODUCER, (), {}, EngineLimits(PRODUCER),
                         Sha256.of(b"one sample"), 1, 1, SampleClock(0, 1), ())
    except ValueError as error:
        pytest.fail(f"A positive one-hertz plan did not retain its exact sample clock: {error}")
    assert tiny.sample_rate == tiny.samples == 1
