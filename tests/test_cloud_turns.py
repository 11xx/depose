import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from ai_transcribe.evidence import read_bytes
from ai_transcribe import cli
from ai_transcribe.catalog.presets import OPENROUTER_MAI_2
from ai_transcribe.cloud import HTTPResponse, OpenAIEngine, OpenRouterEngine
from ai_transcribe.cloud_timing import normalize, structured_request
from ai_transcribe.cloud_turns import DEFAULTS, assemble, policy, regroup
from ai_transcribe.domain import Classification, ErrorCode, Processing
from ai_transcribe.evidence import verify_bundle
from ai_transcribe.provider import provide, run
from ai_transcribe.settings import settings_path
from ai_transcribe.surface import ProvideRequest
from test_cloud_timing import qualified
from test_media_stages import FakeTools
from test_project import end, fixture, projection, start
from test_provider_surface import context, records, summary

FIXTURES = Path(__file__).parent / "fixtures/cloud"


class ConfirmedMai:
    """Serves one recorded MAI body and confirms each generation as the qualified Azure supplier."""

    def __init__(self, body):
        self.body, self.calls = body, []

    def __call__(self, payload):
        self.calls.append(json.loads(payload.body))
        return HTTPResponse(200, self.body, headers={"x-generation-id": "gen-example"})

    def generation(self, identifier, *, timeout):
        return HTTPResponse(200, json.dumps({"data": {"id": identifier, "api_type": "stt",
            "model": "microsoft/mai-transcribe-2-20260903", "provider_name": "Azure"}}).encode())


def response(name="alternating-speakers"):
    return json.loads(read_bytes(FIXTURES / f"{name}.json"))


def chunk():
    plan, _ = fixture()
    return replace(plan.chunks[0], core_end=20, input_end=20)


def test_synthetic_alternating_runs_regroup_without_changing_normal_turns():
    raw = response()
    turns, evidence = regroup(raw, chunk(), DEFAULTS)
    assert [s["text"] for s in turns] == ["欢迎来到声音工坊。", "声音工坊。", "下一题？", "请各位继续讨论。",
                                         "我先说红绿叶。", "蓝色天空。"]
    assert [(s["start"], s["end"]) for s in turns[:2]] == [(.2, 6.539), (2.24, 6.1)]
    assert turns[0]["fragment_indices"] == [0, 2, 4, 6, 8]
    assert turns[1]["fragment_indices"] == [1, 3, 5, 7]
    assert evidence["speaker_scope"] == "chunk-local" and len(evidence["groups"]) == 2
    assert [i for group in evidence["groups"] for i in group["source_indices"]] == [*range(9), *range(11, 17)]


def test_absent_speakers_preserve_every_provider_fragment_and_line():
    raw = response("alternating-lines")
    turns, evidence = regroup(raw, chunk(), DEFAULTS)
    assert [s["text"] for s in turns] == raw["text"].splitlines()
    assert evidence["groups"] == []
    raw.pop("segments")
    assert [s["text"] for s in regroup(raw, chunk(), DEFAULTS)[0]] == raw["text"].splitlines()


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
    turns, evidence = regroup(raw, chunk(), DEFAULTS)
    assert len(turns) == 4 and evidence["groups"] == []


def test_same_speaker_and_single_interruption_are_not_overlap_runs():
    for speakers in ((0, 0, 0, 0), (0, 1, 0)):
        raw = response()
        raw["segments"] = raw["segments"][:len(speakers)]
        for item, speaker in zip(raw["segments"], speakers):
            item["speaker"] = speaker
        turns, evidence = regroup(raw, chunk(), DEFAULTS)
        assert len(turns) == len(speakers) and evidence["groups"] == []


@pytest.mark.parametrize("diarize", [False, True])
def test_chunk_local_ids_are_hidden_or_explicitly_scoped(context, diarize):
    request, policy, store = context
    request = replace(request, engine="openrouter", model=OPENROUTER_MAI_2.model, diarization=diarize,
                      region_seconds=60)
    body = read_bytes(FIXTURES / "alternating-speakers.json")
    calls = []
    def transport(payload):
        calls.append(json.loads(payload.body))
        return HTTPResponse(200, body)
    result = provide(request, store=store, policy=policy, runner=FakeTools(duration=20), http_transport=transport)
    assert result.status.processing is Processing.SUCCEEDED, result.to_dict()
    assert calls[0]["provider"]["options"] == {"azure": {"diarization": {"enabled": True}}}
    directory = Path(request.bundle_dir)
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
    request = replace(request, backend="openrouter", diarization=True)
    transport = ConfirmedMai(read_bytes(FIXTURES / "alternating-speakers.json"))
    result = provide(request, store=store, policy=policy, runner=FakeTools(duration=20), http_transport=transport)
    assert result.status.processing is Processing.SUCCEEDED, result.to_dict()
    assert len(transport.calls) == 1 and transport.calls[0]["model"] == OPENROUTER_MAI_2.model
    directory = Path(request.bundle_dir)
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


def test_identical_provider_ids_in_two_chunks_have_distinct_labels():
    plan, speech_map = fixture()
    rows = []
    for interval in plan.chunks:
        raw = {"text": "Example.", "segments": [{"text": "Example.", "speaker": 0}]}
        native, timing = normalize(OPENROUTER_MAI_2, raw, interval, identity=raw)
        native, _ = assemble(raw, interval, native, timing, DEFAULTS, diarization=True)
        rows.extend([start(interval), *[{"record": "segment", "chunk": {"id": interval.id}, "native": n}
                                      for n in native], end(interval)])
    result = projection(plan, speech_map, rows)
    assert [u.speaker for u in result.utterances] == ["chunk c0 speaker 0", "chunk c1 speaker 0"]


@pytest.mark.parametrize("diarize", [False, True])
def test_direct_openai_speaker_ids_obey_explicit_chunk_scope(diarize):
    plan, speech_map = fixture()
    rows = []
    context = SimpleNamespace(speakers="require" if diarize else None)
    for interval in plan.chunks:
        raw = {"segments": [{"text": "Example.", "speaker": "A", "start": .1, "end": .5}]}
        native = OpenAIEngine(None).native(None, raw, interval, {}, context)
        rows.extend([start(interval), *[{"record": "segment", "chunk": {"id": interval.id}, "native": n}
                                       for n in native], end(interval)])
    result = projection(plan, speech_map, rows)
    assert [u.speaker for u in result.utterances] == (["chunk c0 speaker A", "chunk c1 speaker A"]
                                                    if diarize else [None, None])
    assert (result.header.options.get("speaker_scope") == "chunk-local") is diarize


def test_settings_and_request_override_are_frozen_and_affect_reuse(context):
    request, _, _ = context
    path = settings_path()
    path.parent.mkdir(parents=True)
    path.write_text("[cloud]\nmai_diarization = false\nregroup_max_gap_seconds = 1.5\n")
    frozen = request.to_dict()
    assert frozen["cloud_text"]["mai_diarization"] is False
    assert frozen["cloud_text"]["regroup_max_gap_seconds"] == 1.5
    path.write_text("[cloud]\nmai_diarization = true\n")
    retained = ProvideRequest.from_dict(frozen)
    assert retained.to_dict()["cloud_text"] == frozen["cloud_text"]
    assert retained.reuse_dict() != request.reuse_dict()
    assert structured_request(OPENROUTER_MAI_2, mai_diarization=False)["provider"]["options"] == {
        "azure": {}}
    assert cli._parse_args(["/srv/media/example.wav", "--no-mai-diarization"]).mai_diarization is False
    assert cli._parse_args(["/srv/media/example.wav", "--mai-diarization"]).mai_diarization is True


@pytest.mark.parametrize("option", [{"mai_diarization": "yes"}, {"regroup_max_gap_seconds": -1},
                                    {"regroup_max_fragment_seconds": float("nan")}, {"unknown": True}])
def test_text_policy_rejects_invalid_options(option):
    with pytest.raises(ValueError):
        policy(option)


def test_explicit_diarization_enables_speakers_over_disabled_default(context):
    request, policy, store = context
    request = replace(request, engine="openrouter", model=OPENROUTER_MAI_2.model, diarization=True,
                      cloud_text={"mai_diarization": False})
    calls = []
    def transport(payload):
        calls.append(json.loads(payload.body))
        return HTTPResponse(200, read_bytes(FIXTURES / "alternating-speakers.json"))
    result = provide(request, store=store, policy=policy, runner=FakeTools(duration=20), http_transport=transport)
    assert result.status.processing is Processing.SUCCEEDED
    assert calls[0]["provider"]["options"]["azure"]["diarization"]["enabled"] is True


def test_disabled_default_retains_lines_and_records_actual_forwarded_options(context):
    request, policy, store = context
    request = replace(request, engine="openrouter", model=OPENROUTER_MAI_2.model,
                      cloud_text={"mai_diarization": False})
    result = provide(request, store=store, policy=policy, runner=FakeTools(duration=20),
                     http_transport=lambda r: HTTPResponse(200, read_bytes(FIXTURES / "alternating-lines.json")))
    assert result.status.processing is Processing.SUCCEEDED
    directory = Path(request.bundle_dir)
    retained = next(r for r in records(directory) if r.kind == "cloud-request")
    assert retained.data["provider_options"] == {"azure": {}}
    assert retained.data["timing"]["provider_options"] == retained.data["provider_options"]
    assert retained.data["text_assembly"]["groups"] == []
    data = summary(directory)
    rows = [json.loads(line) for line in read_bytes(directory / data["projection"]["file"]).splitlines()]
    assert [r["text"] for r in rows if r["kind"] == "utterance"] == response("alternating-lines")["text"].splitlines()
    assert verify_bundle(directory) == ()


@pytest.mark.parametrize("features,partial", [(None, True), ({"speakers": "optional"}, False)])
def test_missing_requested_speakers_keep_the_text_and_fail_only_their_layer(context, features, partial):
    # Rejects an attempt failure for an omitted speaker layer, or a partial job when speakers were optional.
    request, policy, store = context
    request = replace(request, engine="openrouter", model=OPENROUTER_MAI_2.model, diarization=features is None,
                      features=features)
    result = provide(request, store=store, policy=policy, runner=FakeTools(duration=20),
                     http_transport=ConfirmedMai(read_bytes(FIXTURES / "alternating-lines.json")))
    assert result.status.processing is Processing.SUCCEEDED, result.to_dict()
    assert result.status.result_kind.value == ("partial" if partial else "nonempty")
    directory = Path(request.bundle_dir)
    rows = [json.loads(line) for line in read_bytes(directory / summary(directory)["projection"]["file"]).splitlines()]
    assert [r["text"] for r in rows if r["kind"] == "utterance"] == response("alternating-lines")["text"].splitlines()
    layer = next(r for r in records(directory) if r.kind == "evidence-layers").data["layers"]["speakers"]
    assert layer == {"state": "failed", "requested": "require" if partial else "optional", "scope": "chunk",
                     "reason": "provider-omitted-requested-speakers", "chunks": {"omitted": [layer["chunks"]["omitted"][0]]}}
    assert verify_bundle(directory) == ()


def test_confirmed_supplier_exposes_requested_speakers(context):
    # Rejects requested labels withheld after the generation lookup confirms the qualified supplier.
    request, policy, store = context
    request = replace(request, engine="openrouter", model=OPENROUTER_MAI_2.model, diarization=True)
    result = provide(request, store=store, policy=policy, runner=FakeTools(duration=20),
                     http_transport=ConfirmedMai(read_bytes(FIXTURES / "alternating-speakers.json")))
    assert result.status.processing is Processing.SUCCEEDED and result.status.result_kind.value == "nonempty"
    directory = Path(request.bundle_dir)
    rows = [json.loads(line) for line in read_bytes(directory / summary(directory)["projection"]["file"]).splitlines()]
    utterances = [r for r in rows if r["kind"] == "utterance"]
    assert utterances and all(u["speaker"].startswith("chunk ") for u in utterances)
    assert rows[0]["options"]["speaker_scope"] == "chunk-local"
    enriched = next(r for r in records(directory) if r.kind == "cloud-generation-inference").data["requests"][0]
    assert enriched["speakers"]["forwarded"]["identity"] == "confirmed" and enriched["speakers"]["exposed"]
    layer = next(r for r in records(directory) if r.kind == "evidence-layers").data["layers"]["speakers"]
    assert layer["state"] == "available" and layer["requested"] == "require"
    assert verify_bundle(directory) == ()


def test_chunk_overlap_ownership_uses_regrouped_text_and_preserves_other_speaker():
    plan, speech_map = fixture()
    left, right = plan.chunks
    raw = {"segments": [{"speaker": speaker, "text": text, "start": start, "end": end}
                        for speaker, text, start, end in [
                            (0, "First phrase", .1, .3), (1, "Shared boundary", .4, .5),
                            (0, "speaker ends.", .6, .8), (1, "has four tokens", .9, 1)]]}
    other = {"text": "Shared boundary\nhas four tokens\nNext example"}
    rows = []
    for interval, response in ((left, raw), (right, other)):
        native = OpenRouterEngine(None).native(OPENROUTER_MAI_2, response, interval, {})
        rows.extend([start(interval), *[{"record": "segment", "chunk": {"id": interval.id}, "native": n}
                                       for n in native], end(interval)])
    result = projection(plan, speech_map, rows)
    assert [u.text for u in result.utterances] == ["First phrase speaker ends.",
                                                 "Shared boundary has four tokens", "Next example"]
    boundary = result.header.options["chunk_text_overlap"]["boundaries"][0]
    assert boundary["merged"] and boundary["removed_right_prefix"] == "Shared boundary has four tokens "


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


@pytest.mark.parametrize("blank", ["", " \t"])
def test_qualified_blank_segments_do_not_shift_speaker_labels(blank):
    plan, speech_map = fixture()
    interval = plan.chunks[0]
    raw = {"text": "First.\nSecond.", "model": OPENROUTER_MAI_2.model, "provider": "Azure",
           "segments": [{"text": "First.", "speaker": 0, "start": .1, "end": .5},
                        {"text": blank, "speaker": 9, "start": .5, "end": .6},
                        {"text": "Second.", "speaker": 1, "start": .6, "end": .9}]}
    native, timing = normalize(qualified(("segment",)), raw, interval, identity=raw)
    assert timing.status == "accepted"
    assert [n["_source_index"] for n in native] == [0, 2]
    native, _ = assemble(raw, interval, native, timing, DEFAULTS, diarization=True)
    result = projection(plan, speech_map, [start(interval), *[
        {"record": "segment", "chunk": {"id": interval.id}, "native": n} for n in native], end(interval)])
    assert [(u.text, u.speaker) for u in result.utterances] == [
        ("First.", "chunk c0 speaker 0"), ("Second.", "chunk c0 speaker 1")]
    assert [result.header.options["source_units"][str(u.id)]["segment_index"]
            for u in result.utterances] == [0, 2]


def test_resumed_legacy_submission_omits_diarization_and_marks_frozen_compatibility(context):
    request, policy, store = context
    legacy = replace(request, engine="openrouter", model=OPENROUTER_MAI_2.model).to_dict()
    legacy.pop("cloud_text")
    legacy.pop("cloud_text_frozen")
    submitted = store.submit(legacy)
    path = settings_path()
    path.parent.mkdir(parents=True)
    path.write_text("[cloud]\nmai_diarization = true\nregroup_max_gap_seconds = 8.0\n")
    calls = []
    def transport(payload):
        calls.append(json.loads(payload.body))
        return HTTPResponse(200, read_bytes(FIXTURES / "alternating-lines.json"))
    result = run(submitted.job_id, store=store, policy=policy, runner=FakeTools(duration=20), http_transport=transport)
    assert result.status.processing is Processing.SUCCEEDED, result.to_dict()
    assert calls[0]["provider"]["options"] == {"azure": {}}
    snapshot = store.job_status(submitted.job_id)
    assert snapshot.submission.request == legacy
    effective = snapshot.attempts[0].request
    assert effective["cloud_text"] == {**DEFAULTS, "mai_diarization": False}
    assert effective["cloud_text_frozen"] and effective["cloud_text_legacy"]
    directory = Path(request.bundle_dir)
    retained = next(r for r in records(directory) if r.kind == "cloud-request")
    assert retained.data["cloud_text_legacy"] is True
    assert retained.data["timing"]["provider_options"] == {"azure": {}}
    assert run(submitted.job_id, store=store, policy=policy,
               http_transport=lambda r: pytest.fail("resumed completed job dispatched")) == result
    assert verify_bundle(directory) == ()


def test_frozen_legacy_policy_is_explicit_and_never_reloads_default_diarization(context):
    request, _, _ = context
    legacy = replace(request, cloud_text_frozen=True).to_dict()
    assert legacy["cloud_text"]["mai_diarization"] is False and legacy["cloud_text_legacy"] is True
    assert ProvideRequest.from_dict(legacy).to_dict() == legacy
    with pytest.raises(ValueError, match="cloud_text_legacy"):
        replace(request, cloud_text_legacy=True, cloud_text=DEFAULTS)
