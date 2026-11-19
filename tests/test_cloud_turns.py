import json
from dataclasses import replace
from pathlib import Path
import pytest
from ai_transcribe.evidence import read_bytes
from support.catalog import OPENROUTER_MAI_2
from ai_transcribe.cloud import HTTPResponse, OpenRouterEngine
from ai_transcribe.cloud_turns import regroup
from ai_transcribe.domain import Classification, Processing
from ai_transcribe.evidence import verify_bundle
from support.media_stages import FakeTools
from support.project import end, fixture, projection, start
from support.provider_surface import records
from support.cloud_turns import DEFAULTS, FIXTURES, response
from ai_transcribe.provider import provide
from support.provider_surface import summary
from support.cloud_turns import ConfirmedMai


def speech_windows():
    plan, speech_map = fixture([Classification.SPEECH, Classification.SPEECH])
    regions = tuple(replace(r, start=i * 20, end=(i + 1) * 20) for i, r in enumerate(speech_map.regions))
    speech_map = replace(speech_map, duration=40, regions=regions)
    chunks = tuple(replace(c, core_start=i * 20, core_end=(i + 1) * 20,
                           input_start=max(0, i * 20 - 1), input_end=min(40, (i + 1) * 20 + 1))
                   for i, c in enumerate(plan.chunks))
    return replace(plan, samples=4000, chunks=chunks), speech_map


def cloud_rows(interval, raw):
    native = OpenRouterEngine(None).native(OPENROUTER_MAI_2, raw, interval, {})
    return [start(interval), *[{"record": "segment", "chunk": {"id": interval.id}, "native": n}
                              for n in native], end(interval)]


def test_alignment_merge_preserves_restored_regrouped_window_order():
    from ai_transcribe.project import merge_timing

    plan, speech_map = speech_windows()
    left, right = plan.chunks
    rows = [*cloud_rows(left, {"text": "Previous window."}), *cloud_rows(right, response())]
    source = projection(plan, speech_map, rows)
    raw = projection(plan, speech_map, rows, text_ownership=False)
    aligned = {"record": "segment", "chunk": {"id": left.id}, "native": {
        "text": "Previous window.", "words": [{"word": "Previous", "start": 19.5, "end": 19.6},
                                               {"word": "window.", "start": 19.6, "end": 19.7}],
        "timing_origin": "aligned", "word_joiner": " "}}
    candidate = projection(plan, speech_map, [start(left), aligned, end(left), *rows[3:]], text_ownership=False)
    merged = merge_timing(source, candidate, raw_source=raw, plan=plan, aligned_windows=(left.id,))
    assert [u.text for u in merged.utterances] == [u.text for u in source.utterances]
    assert merged.utterances[0].timing_origin.value == "aligned"
    assert all((u.start, u.end) == (25, 45) for u in merged.utterances[1:])


def test_unqualified_regrouping_spans_cannot_create_vocal_gaps_or_overlap_reviews():
    plan, speech_map = speech_windows()
    raw = response()
    raw["segments"] = raw["segments"][:9]
    rows = [row for interval in plan.chunks for row in cloud_rows(interval, raw)]
    result = projection(plan, speech_map, rows)
    assert len(result.utterances) == 4
    assert [(u.start, u.end) for u in result.utterances] == [(5, 25), (5, 25), (25, 45), (25, 45)]
    assert result.coverage == ()
    assert not any(f.reason.startswith(("empty-output-in-vocal-region", "unresolved-overlap")) for f in result.flags)
    units = result.header.options["source_units"]
    assert all("provider_span_input_seconds" in units[str(u.id)] for u in result.utterances)


@pytest.mark.landing_cases("True")
@pytest.mark.parametrize("diarize", [False, True])
def test_chunk_local_ids_are_hidden_or_explicitly_scoped(context, diarize):
    request, policy, store = context
    request = request.with_values({"routing.model": f"openrouter:{OPENROUTER_MAI_2.model}",
                                   "features.speakers": "require" if diarize else "off", "audio.chunk_seconds": 60})
    body = read_bytes(FIXTURES / "alternating-speakers.json")
    calls = []
    def transport(payload):
        calls.append(json.loads(payload.body))
        return HTTPResponse(200, body)
    result = provide(request, store=store, policy=policy, runner=FakeTools(duration=20), http_transport=transport)
    assert result.status.processing is Processing.SUCCEEDED, result.to_dict()
    assert calls[0]["provider"]["options"] == {"azure": {"diarization": {"enabled": True}}}
    directory = Path(request["output.bundle_dir"])
    request_record = next(r for r in records(directory) if r.kind == "cloud-request")
    assembly = request_record.data["text_assembly"]
    assert len(assembly["groups"]) == 2
    assert request_record.data["timing"]["status"] == "degraded"
    assert request_record.data["timing"]["reason"] == "missing-reported-provider"
    data = summary(directory)
    rows = [json.loads(line) for line in read_bytes(directory / data["projection"]["file"]).splitlines()]
    utterances = [r for r in rows if r["kind"] == "utterance"]
    assert [u["text"] for u in utterances[:2]] == ["欢迎来到声音工坊。", "声音工坊。"]
    assert all(u["timing_origin"] == "chunk-only" and not u["words"] for u in utterances)
    assert all((u["start"], u["end"]) == (0, 20) for u in utterances)
    assert all(u["speaker"] is None for u in utterances) and "speaker_scope" not in rows[0]["options"]
    speakers = request_record.data.get("speakers")
    assert speakers["forwarded"] == {"wire": {"azure": {"diarization": {"enabled": True}}},
                                     "purpose": "speakers" if diarize else "text-assembly", "identity": "unconfirmed"}
    assert speakers["requested"] == ("require" if diarize else False) and not speakers["exposed"]
    layer = next(r for r in records(directory) if r.kind == "evidence-layers").data["layers"]["speakers"]
    assert layer["state"] == ("unavailable" if diarize else "not-requested")
    if diarize:
        assert layer["reason"] == "unconfirmed-supplier-identity" and result.status.result_kind.value == "partial"
    units = rows[0]["options"]["source_units"]
    assert units[utterances[0]["id"]]["text_timing_basis"] == "chunk-core"
    assert units[utterances[0]["id"]]["provider_span_input_seconds"] == {"start": .2, "end": 6.539}
    assert verify_bundle(directory) == ()


def test_automatic_diarization_reports_chunk_local_speakers(context, tmp_path, capsys):
    from ai_transcribe.everyday import _cost, _route_report, render

    request, policy, store = context
    request = request.with_values({"routing.backend": "openrouter", "features.speakers": "require"})
    transport = ConfirmedMai(read_bytes(FIXTURES / "alternating-speakers.json"))
    result = provide(request, store=store, policy=policy, runner=FakeTools(duration=20), http_transport=transport)
    assert result.status.processing is Processing.SUCCEEDED, result.to_dict()
    assert len(transport.calls) == 1 and transport.calls[0]["model"] == OPENROUTER_MAI_2.model
    directory = Path(request["output.bundle_dir"])
    retained = records(directory)
    report = _route_report(retained)
    assert report["final_routes"] == ["openrouter:microsoft/mai-transcribe-2"]
    assert report["speaker_scope"] == "chunk-local"
    legacy = [replace(r, data={k: v for k, v in r.data.items() if k != "speaker_scope"})
              if r.kind == "inference" else r for r in retained]
    assert _route_report(legacy)["speaker_scope"] == "chunk-local"
    _cost(retained, reused=False)
    assert "Speaker labels: chunk-local" in capsys.readouterr().err
    render(directory, tmp_path / "exports")
    usage = json.loads(read_bytes(tmp_path / "exports/usage.json"))
    assert usage["route_report"]["speaker_scope"] == "chunk-local"
    assert verify_bundle(directory) == ()


@pytest.mark.parametrize("change", [
    lambda s: s[1].update(speaker=2),
    lambda s: s[1].update(start=8, end=8.1),
    lambda s: s[2].update(end=s[2]["start"] + 1),
    lambda s: s[0].update(text="A complete sentence."),
    lambda s: s[2].update(speaker=None),
    lambda s: s[2].update(start=float("nan")),
])
def test_ambiguous_or_nonoverlapping_short_exchanges_keep_boundaries(change):
    raw = response()
    raw["segments"] = raw["segments"][:4]
    change(raw["segments"])
    plan, _ = fixture()
    interval = replace(plan.chunks[0], core_end=20, input_end=20)
    turns, evidence = regroup(raw, interval, DEFAULTS)
    assert len(turns) == 4 and evidence["groups"] == []


def test_regroup_retains_exact_spacing_between_provider_fragments():
    from types import SimpleNamespace
    from ai_transcribe.cloud_turns import regroup

    chunk = SimpleNamespace(id="c1", input_start=10, input_end=11)
    limits = {"regroup_max_gap_seconds": 0.5, "regroup_max_fragment_seconds": 0.5}
    for head, tail, expected in (
        ("first", "line", "first line"), ("first ", "line", "first line"),
        ("first", " line", "first line"), ("中文", "目录", "中文目录"),
        ("版：", "目录", "版：目录"), ("词", ", zero", "词, zero"),
        ("词", "zero", "词 zero"), ("zero", "词", "zero 词"),
    ):
        segments = [{"text": text, "speaker": index % 2, "start": index / 8, "end": (index + 1) / 8}
                    for index, text in enumerate((head, "other", tail, "speaker"))]
        turns, evidence = regroup({"segments": segments}, chunk, limits)
        assert [item["text"] for item in turns] == [expected, "other speaker"]
        assert [item["fragment_indices"] for item in turns] == [[0, 2], [1, 3]]
        assert evidence["groups"][0]["source_indices"] == [0, 1, 2, 3]


def test_speaker_scope_preserves_only_valid_chunk_local_labels():
    from types import SimpleNamespace
    from ai_transcribe.cloud_turns import speaker_label

    chunk = SimpleNamespace(id="c1")
    for candidate, enabled in ((None, True), (False, True), ("  ", True), (7, False)):
        item = {"speaker": "unscoped", "text": "example"}
        speaker_label(item, candidate, chunk, enabled=enabled)
        assert item == {"text": "example"}
    for candidate in (0, "A"):
        item = {}
        speaker_label(item, candidate, chunk, enabled=True)
        assert item == {"speaker": f"chunk c1 speaker {candidate}", "speaker_id": candidate, "speaker_scope": "chunk-local"}


def test_turn_assembly_preserves_qualified_rows_and_limits_provider_spans_to_regrouped_turns():
    from types import SimpleNamespace
    from ai_transcribe.cloud_turns import assemble
    from ai_transcribe.domain import TimingOrigin

    chunk = SimpleNamespace(id="c1", input_start=10, input_end=11)
    limits = {"regroup_max_gap_seconds": 0.5, "regroup_max_fragment_seconds": 0.5}
    segments = [{"text": text, "speaker": index % 2, "start": index / 8, "end": (index + 1) / 8}
                for index, text in enumerate(("first", "other", "line", "speaker"))]
    chunk_only = SimpleNamespace(basis=TimingOrigin.CHUNK_ONLY)
    result, evidence = assemble({"segments": segments}, chunk, [], chunk_only, limits, diarization=True)
    assert evidence.get("input_segments") == 4
    assert [turn.get("provider_span_input_seconds") for turn in result] == [
        {"start": 0, "end": 0.375}, {"start": 0.125, "end": 0.5},
    ]
    singleton, _ = assemble({"segments": segments[:1]}, chunk, [], chunk_only, limits)
    assert singleton and "provider_span_input_seconds" not in singleton[0]
    timed = SimpleNamespace(basis=TimingOrigin.CLOUD_SEGMENT)
    rows = [{"text": "qualified", "_source_index": 0, "start": 0.125, "end": 0.25}]
    result, evidence = assemble({"segments": segments}, chunk, rows, timed, limits, diarization=True)
    assert result == [{"text": "qualified", "_source_index": 0, "start": 0.125, "end": 0.25,
                       "speaker": "chunk c1 speaker 0", "speaker_scope": "chunk-local", "speaker_id": 0}]
    assert evidence["reason"] == "qualified-timing-keeps-provider-segments"
