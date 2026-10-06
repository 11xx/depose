import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from ai_transcribe import cli
from ai_transcribe.catalog.presets import OPENROUTER_MAI_2
from ai_transcribe.cloud import HTTPResponse, OpenAIEngine, OpenRouterEngine
from ai_transcribe.cloud_timing import normalize, structured_request
from ai_transcribe.cloud_turns import DEFAULTS, assemble, policy, regroup
from ai_transcribe.domain import ErrorCode, Processing
from ai_transcribe.evidence import verify_bundle
from ai_transcribe.provider import provide
from ai_transcribe.settings import settings_path
from ai_transcribe.surface import ProvideRequest
from test_media_stages import FakeTools
from test_project import end, fixture, projection, start
from test_provider_surface import context, records, summary

FIXTURES = Path(__file__).parent / "fixtures/cloud"


def response(name="alternating-speakers"):
    return json.loads((FIXTURES / f"{name}.json").read_bytes())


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
    body = (FIXTURES / "alternating-speakers.json").read_bytes()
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
    assert request_record.data["timing"]["status"] == "unqualified"
    data = summary(directory)
    rows = [json.loads(line) for line in (directory / data["projection"]["file"]).read_bytes().splitlines()]
    utterances = [r for r in rows if r["kind"] == "utterance"]
    assert [u["text"] for u in utterances[:2]] == ["欢迎来到声音工坊。", "声音工坊。"]
    assert all(u["timing_origin"] == "chunk-only" and not u["words"] for u in utterances)
    assert (utterances[0]["start"], utterances[0]["end"]) == (.2, 6.539)
    assert all((u["speaker"] is not None) == diarize for u in utterances)
    if diarize:
        assert rows[0]["options"]["speaker_scope"] == "chunk-local"
        assert all(u["speaker"].startswith("chunk ") for u in utterances)
    else:
        assert "speaker_scope" not in rows[0]["options"]
    units = rows[0]["options"]["source_units"]
    assert units[utterances[0]["id"]]["text_timing_basis"] == "unqualified-provider-regrouping-span"
    assert verify_bundle(directory) == ()


def test_identical_provider_ids_in_two_chunks_have_distinct_labels():
    plan, speech_map = fixture()
    rows = []
    for interval in plan.chunks:
        raw = {"text": "Example.", "segments": [{"text": "Example.", "speaker": 0}]}
        native, timing = normalize(OPENROUTER_MAI_2, raw, interval)
        native, _ = assemble(raw, interval, native, timing, DEFAULTS, diarization=True)
        rows.extend([start(interval), *[{"record": "segment", "chunk": {"id": interval.id}, "native": n}
                                      for n in native], end(interval)])
    result = projection(plan, speech_map, rows)
    assert [u.speaker for u in result.utterances] == ["chunk c0 speaker 0", "chunk c1 speaker 0"]


@pytest.mark.parametrize("diarize", [False, True])
def test_direct_openai_speaker_ids_obey_explicit_chunk_scope(diarize):
    plan, speech_map = fixture()
    rows = []
    context = SimpleNamespace(diarization=diarize)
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
        "azure": {"diarization": {"enabled": False}}}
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
        return HTTPResponse(200, (FIXTURES / "alternating-speakers.json").read_bytes())
    result = provide(request, store=store, policy=policy, runner=FakeTools(duration=20), http_transport=transport)
    assert result.status.processing is Processing.SUCCEEDED
    assert calls[0]["provider"]["options"]["azure"]["diarization"]["enabled"] is True


def test_disabled_default_retains_lines_and_records_actual_forwarded_options(context):
    request, policy, store = context
    request = replace(request, engine="openrouter", model=OPENROUTER_MAI_2.model,
                      cloud_text={"mai_diarization": False})
    result = provide(request, store=store, policy=policy, runner=FakeTools(duration=20),
                     http_transport=lambda r: HTTPResponse(200, (FIXTURES / "alternating-lines.json").read_bytes()))
    assert result.status.processing is Processing.SUCCEEDED
    directory = Path(request.bundle_dir)
    retained = next(r for r in records(directory) if r.kind == "cloud-request")
    assert retained.data["provider_options"] == {"azure": {"diarization": {"enabled": False}}}
    assert retained.data["timing"]["provider_options"] == retained.data["provider_options"]
    assert retained.data["text_assembly"]["groups"] == []
    data = summary(directory)
    rows = [json.loads(line) for line in (directory / data["projection"]["file"]).read_bytes().splitlines()]
    assert [r["text"] for r in rows if r["kind"] == "utterance"] == response("alternating-lines")["text"].splitlines()
    assert verify_bundle(directory) == ()


def test_requested_speakers_cannot_succeed_when_provider_omits_ids(context):
    request, policy, store = context
    request = replace(request, engine="openrouter", model=OPENROUTER_MAI_2.model, diarization=True)
    result = provide(request, store=store, policy=policy, runner=FakeTools(duration=20),
                     http_transport=lambda r: HTTPResponse(200, (FIXTURES / "alternating-lines.json").read_bytes()))
    assert result.status.processing is Processing.FAILED
    assert ErrorCode.INVALID_REQUEST in {p.code for p in result.problems}
    assert verify_bundle(Path(request.bundle_dir)) == ()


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
