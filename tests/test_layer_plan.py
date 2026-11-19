import io
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from ai_transcribe import catalog, commands, engine, evidence_cli
from ai_transcribe.cloud import HTTPResponse
from ai_transcribe.domain import IdKind, OpaqueId, Sha256, TimingOrigin, TranscriptWord
from ai_transcribe.evidence import verify_bundle
from ai_transcribe.layer_evidence import relate_speakers
from ai_transcribe.provider import provide
from ai_transcribe.request import Request
from support.catalog import OPENAI_SPEAKERS
from support.media_stages import FakeTools
from support.provider_surface import records

TEXT = "openrouter:example/steady"
WORDS = "openrouter:elevenlabs/scribe-v2"
SPEAKERS = "openai:example-speakers"
MAI = "openrouter:microsoft/mai-transcribe-2"


@pytest.fixture
def layer_context(context, monkeypatch):
    request, policy, store = context
    rows = tuple(replace(row, usd_per_1000min=3) if row == OPENAI_SPEAKERS else row
                 for row in catalog.cloud_candidates())
    view = catalog.CatalogView(rows)
    monkeypatch.setattr(catalog, "read_view", lambda: view)
    return request.with_values({"routing.prefer": "cloud"}), replace(policy, as_of="2026-10-12"), store


class TranscriptTransport:
    def __init__(self, directory=None):
        self.directory = directory
        self.routes = []

    def __call__(self, payload):
        if self.directory:
            assert any(r.kind == "layer-plan" for r in records(self.directory)), "decision must precede uploads"
        if payload.content_type.startswith("multipart/"):
            self.routes.append(SPEAKERS)
            assert b"diarized_json" in payload.body
            response = {"text": "Speaker reading", "model": "example-speakers-2026",
                        "segments": [{"text": "Speaker reading", "speaker": "A", "start": .1, "end": .9}]}
            return HTTPResponse(200, json.dumps(response).encode())
        body = json.loads(payload.body)
        route = f"openrouter:{body['model']}"
        self.routes.append(route)
        if route == WORDS:
            response = {"text": "Words", "segments": [{"text": "Words", "start": .2, "end": .4}],
                        "words": [{"word": "Words", "start": .2, "end": .4, "confidence": .84}]}
            return HTTPResponse(200, json.dumps(response).encode(), headers={"x-generation-id": "gen-words-1"})
        return HTTPResponse(200, b'{"text":"Plain reading"}')

    def generation(self, identifier, *, timeout):
        return HTTPResponse(200, json.dumps({"data": {"id": identifier, "api_type": "stt",
            "model": "elevenlabs/scribe-v2-20260929", "provider_name": "ElevenLabs"}}).encode())


def test_plan_and_dispatch_preserve_independent_readings(layer_context, capsysbinary):
    """Three pinned suppliers dispatch once each; labels may join but confidence cannot cross readings."""
    request, policy, store = layer_context
    request = request.with_values({"layers": {"text": f"require@{TEXT}", "speakers": f"require@{SPEAKERS}",
                                                "confidence": "require", "events": "prefer"}})
    runner = FakeTools(duration=1)
    dry = engine.plan(request, policy=policy, runner=runner)
    assert dry.status == "planned", dry.to_dict()
    decision = dry.plan["layer_plan"]
    assert decision["passes"][0]["route"] == TEXT
    assert {p["route"] for p in decision["passes"][1:]} == {WORDS, SPEAKERS}
    assert decision["layers"]["events"]["decision"] == "omitted"
    assert decision["layers"]["confidence"]["reading"] == WORDS
    assert decision["layers"]["confidence"]["binding"] == "own-reading"
    assert dry.cost.estimated_usd > sum(p["estimated_usd"] for p in decision["passes"][:2])

    directory = Path(request["output.bundle_dir"])
    transport = TranscriptTransport(directory)
    result = provide(request, policy=policy, store=store, runner=runner, http_transport=transport)
    assert result.status.result_kind.value == "nonempty", result.to_dict()
    assert transport.routes == [p["route"] for p in decision["passes"]]
    by_kind = {r.kind: r for r in records(directory)}
    assert by_kind["layer-plan"].data == decision
    observed = by_kind["layer-observations"].data
    readings = {r["route"]: r["projection_id"] for r in observed["readings"]}
    assert len(set(readings.values())) == 3
    sidecar = by_kind["word-observations"].data
    assert sidecar["projection_id"] == readings[WORDS]
    assert [word["confidence"]["value"] for word in sidecar["words"]] == [.84]
    speakers = observed["joins"]["speakers"]
    assert speakers["claims"][0]["reported_model"] == "example-speakers-2026"
    assert speakers["targets"][readings[WORDS]]["units"][0]["state"] == "assigned-provider-claim"
    assert speakers["targets"][readings[TEXT]]["units"][0]["state"] == "untimed"
    assert verify_bundle(directory) == ()
    digest = result.data["manifest_sha256"]
    pin = ["--manifest-sha256", digest]
    assert evidence_cli.main(["view", str(directory), *pin]) == 0
    view = json.loads(capsysbinary.readouterr().out)
    assert view["bundle"]["manifest_sha256"] == digest
    assert view["primary_reading_id"] == readings[TEXT]
    assert set(readings.values()) <= {row["id"] for row in view["readings"]}
    for kind in ("layer-plan", "layer-observations"):
        member, = view[kind.replace("-", "_")]
        assert member["path"] == f"records/{by_kind[kind].id}.json"
        assert evidence_cli.main(["read", str(directory), member["path"], *pin]) == 0
        body = capsysbinary.readouterr().out
        assert (str(Sha256.of(body)), len(body)) == (member["sha256"], member["bytes"])
        assert json.loads(body) == by_kind[kind].to_dict()


def test_legacy_also_adds_to_natural_primary(layer_context):
    """The ordinary primary survives an additive route in dry run and dispatch."""
    request, policy, store = layer_context
    runner = FakeTools(duration=1)
    assert engine.plan(request, policy=policy, runner=runner).route == MAI
    request = request.with_values({"layers": {"text": "require"}})
    # A duplicate of the natural primary alone must not generate another pass.
    duplicate = request.with_values({"routing.also": [MAI, MAI]})
    plan = engine.plan(duplicate, policy=policy, runner=runner)
    assert [entry["route"] for entry in plan.plan["layer_plan"]["passes"]] == [MAI]
    words = request.with_values({"layers": {"words": "require", "confidence": "require"}})
    assert engine.plan(words, policy=policy, runner=runner).route == WORDS
    plan = engine.plan(words.with_values({"routing.also": [WORDS]}), policy=policy, runner=runner)
    assert [entry["route"] for entry in plan.plan["layer_plan"]["passes"]] == [WORDS]
    # An extra reading that does not include the natural primary remains additive.
    request = request.with_values({"routing.also": [TEXT, TEXT]})
    plan = engine.plan(request, policy=policy, runner=runner)
    transport = TranscriptTransport()
    outcome = engine.execute(request, policy=policy, store=store, runner=runner, http_transport=transport)
    result = engine.result("run", outcome)
    assert (plan.route, result.route, transport.routes) == (MAI, MAI, [MAI, TEXT])
    assert result.status == "succeeded" and result.text == "Plain reading"
    assert result.duration_seconds == 1 and result.cost.estimated_usd == plan.cost.estimated_usd
    assert result.plan["layer_plan"] == plan.plan["layer_plan"]


@pytest.mark.parametrize("changes,status,field", [
    ({"layers": {"speakers": "require@openrouter:example/advertised"}}, "refused", "layers.speakers"),
    ({"layers": {"events": "require"}}, "refused", "layers.events"),
    ({"layers": {"text": f"require@{TEXT}", "speakers": f"require@{SPEAKERS}"}, "cloud.max_cost_usd": .00009},
     "unavailable", "cost-ceiling-exceeded"),
    ({"layers": {"text": f"require@{TEXT}"}, "readings": [TEXT]}, "refused", "readings"),
    ({"readings": 999}, "refused", "readings"),
])
def test_layer_plan_refuses_before_upload(layer_context, changes, status, field):
    request, policy, store = layer_context
    request = request.with_values(changes)
    runner = FakeTools(duration=1)
    result = engine.plan(request, policy=policy, runner=runner)
    assert result.status == status, result.to_dict()
    assert any(p.field == field or p.code.value == field for p in result.problems)
    calls = []
    execution = provide(request, policy=policy, store=store, runner=runner, http_transport=calls.append)
    assert execution.problems and not calls, execution.to_dict()


def test_count_and_named_readings_and_fewer_passes(layer_context):
    request, policy, _ = layer_context
    runner = FakeTools(duration=1)

    def chosen(changes):
        plan = engine.plan(request.with_values(changes), policy=policy, runner=runner)
        assert plan.status == "planned", plan.to_dict()
        return [p["route"] for p in plan.plan["layer_plan"]["passes"]]

    assert chosen({"layers": {"words": "require", "confidence": "require", "events": "optional"}}) == [WORDS]
    assert chosen({"layers": {"speakers": "require", "segments": "require"}}) == [MAI]
    assert len(set(chosen({"readings": 2}))) == 3
    assert chosen({"routing.model": TEXT, "readings": [WORDS, SPEAKERS]}) == [TEXT, WORDS, SPEAKERS]


def test_fields_across_stdin_flags_setup_and_historical_request(layer_context, tmp_path, monkeypatch, capsys):
    request, policy, _ = layer_context
    historical = request.stored()
    assert "layers" not in historical["request"] and "readings" not in historical["request"]
    assert Request.from_stored(historical).digest() == request.digest()
    config = tmp_path / "config"
    (config / "ai-transcribe").mkdir(parents=True)
    (config / "ai-transcribe" / "settings.toml").write_text(
        '[setups.layered.layers]\nevents = "optional"\n[setups.layered.routing]\nprefer = "cloud"\n')
    monkeypatch.setenv("XDG_CONFIG_HOME", str(config))
    document = io.StringIO(json.dumps({"source": {"location": request["source.location"]},
                                       "layers": {"text": {"route": TEXT}}, "regions": {"mode": "off"}}))
    code = commands.plan_command(["--setup", "layered", "--request", "-", "--readings", "1",
                                  "--layer", f"confidence=require@{WORDS}", "--json"],
                                 stdin=document, policy=policy, runner=FakeTools(duration=1))
    data = json.loads(capsys.readouterr().out)
    assert code == 0, data
    decision = data["plan"]["layer_plan"]
    assert [p["route"] for p in decision["passes"]] == [TEXT, WORDS]
    assert decision["layers"]["events"]["mode"] == "optional"


def test_speaker_join_rejects_mismatched_clock_and_abstains_on_overlap():
    from ai_transcribe.domain import SampleClock

    source = SimpleNamespace(reference_sha256=Sha256.of(b"one"), clock=SampleClock(0, .01), samples=100,
                             sample_rate=100, chunks=(SimpleNamespace(id="chunk-1", core_start=0, core_end=1),))
    bad = SimpleNamespace(**{**vars(source), "clock": SampleClock(1, .01)})
    target = SimpleNamespace(utterances=[SimpleNamespace(id=OpaqueId.mint(IdKind.RECORD), words=(),
        start=.1, end=.4, timing_origin=TimingOrigin.CLOUD_SEGMENT)])
    claims = [{"samples": (10, 50), "window": "chunk-1", "label": "x"},
              {"samples": (20, 30), "window": "chunk-1", "label": "y"}]
    assert relate_speakers(source, claims, bad, target)["reason"] == "reference-audio-or-clock-mismatch"
    assert relate_speakers(source, claims, source, target)["units"][0]["state"] == "overlap"
    utterance = target.utterances[0]
    target.header = SimpleNamespace(options={"source_units": {str(utterance.id): {"window": "chunk-1"}}})
    utterance.words = (TranscriptWord("coarse", .1, .4, TimingOrigin.CHUNK_ONLY),)
    unit, = relate_speakers(source, claims[:1], source, target)["units"]
    assert (unit["state"], unit["samples"], unit.get("chunk_associations")) == ("untimed", None, [0])


def test_verified_content_can_change_route_order(layer_context, tmp_path, monkeypatch):
    from ai_transcribe.catalog.rows import ContentPreference
    from ai_transcribe.evidence import read_bytes
    from support.provider_list import install_assets
    from support.provider_surface import fake_worker

    request, policy, store = layer_context
    install_assets(policy, tmp_path, profile="cpu")
    prior = request.with_values({"routing.model": "local:faster-whisper:cpu:large-v3",
                                 "layers": {"language": "require"}})
    runner = FakeTools(duration=1)
    result = provide(prior, policy=policy, store=store, runner=runner, worker=fake_worker)
    assert result.status.result_kind.value == "nonempty", result.to_dict()
    directory = Path(prior["output.bundle_dir"])
    member = directory / "manifest.json"
    original = read_bytes(member)
    reformatted = json.dumps(json.loads(original), indent=2).encode() + b"\n"
    member.write_bytes(reformatted)
    manifest_digest = str(Sha256.of(reformatted))
    rows = [replace(row, content_preferences=(ContentPreference("synthetic comparison", "2026-10-11", language="en"),))
            if f"{row.backend}:{row.model}" == TEXT else row for row in catalog.read_view().rows]
    monkeypatch.setattr(catalog, "read_view", lambda: catalog.CatalogView(tuple(rows)))
    draft = request.with_values({"layers": {"text": "require"}})
    assert engine.plan(draft, policy=policy, runner=runner).route == MAI
    informed = draft.with_values({"source.observations": str(directory),
                                  "source.observations_sha256": manifest_digest})
    plan = engine.plan(informed, policy=policy, runner=runner)
    assert plan.route == TEXT, plan.to_dict()
    content = plan.plan["layer_plan"]["content"]
    assert content["observations"]["language"]["value"] == "en"
    assert plan.plan["layer_plan"]["passes"][0]["content_preferences"][0]["source"] == "synthetic comparison"
    stale = engine.plan(informed.with_values({"source.observations_sha256": str(Sha256.of(original))}),
                        policy=policy, runner=runner)
    assert stale.route == MAI
    assert stale.plan["layer_plan"]["content"]["reason"] == "manifest-digest-mismatch"
    Path(request["source.location"]).write_bytes(b"different synthetic source")
    unbound = engine.plan(informed, policy=policy, runner=runner)
    assert unbound.route == MAI
    assert unbound.plan["layer_plan"]["content"]["reason"] == "source-byte-identity-mismatch"


@pytest.mark.landing_cases("none")
@pytest.mark.parametrize("retention", ["none", "receipt"])
def test_private_layer_readings_are_returned_without_storing_content(layer_context, tmp_path, monkeypatch, retention):
    request, policy, _ = layer_context
    state = tmp_path / "private-state"
    monkeypatch.setenv("XDG_STATE_HOME", str(state))
    request = request.with_values({"output.bundle_dir": None, "output.retention": retention,
                                   "layers": {"text": f"require@{TEXT}", "confidence": f"require@{WORDS}"}})
    transport = TranscriptTransport()
    outcome = engine.execute(request, policy=policy, runner=FakeTools(duration=1), http_transport=transport)
    result = engine.result("run", outcome)
    assert result.status == "succeeded", result.to_dict()
    assert result.text == "Plain reading" and result.bundle is None
    observations = result.to_dict()["layer_observations"]
    assert {r["route"]: r["utterances"][0]["text"] for r in observations["readings"]} == {
        TEXT: "Plain reading", WORDS: "Words"}
    main, words = observations["readings"]
    assert "word_observations" not in main
    assert words["word_observations"]["projection_id"] == words["projection_id"]
    if retention == "none":
        assert not state.exists()
    else:
        stored = (state / "ai-transcribe" / "usage.jsonl").read_text()
        assert all(text not in stored for text in ("Plain reading", "Words", "layer_observations"))
    assert not Path(layer_context[0]["output.bundle_dir"]).exists()


def test_required_regions_are_observed_before_cloud_dispatch(layer_context, tmp_path):
    from support.phonotope import executable

    request, policy, store = layer_context
    executable(tmp_path, policy.paths, "energy")
    request = request.with_values({"regions.mode": "observe",
                                   "layers": {"text": f"require@{TEXT}", "regions": "require@phonotope"}})
    runner = FakeTools(duration=1)
    dry = engine.plan(request, policy=policy, runner=runner)
    assert dry.status == "planned", dry.to_dict()
    assert dry.plan["layer_plan"]["auxiliary_passes"] == [
        {"kind": "classify-regions", "route": "local:phonotope", "estimated_usd": 0}]
    directory = Path(request["output.bundle_dir"])
    calls = []

    def transport(payload):
        assert any(r.kind == "segmentation" and r.options.get("schema") == "phonotope-regions/1" for r in records(directory))
        calls.append(payload)
        return HTTPResponse(200, b'{"text":"An observed reading"}')

    result = provide(request, policy=policy, store=store, runner=runner, http_transport=transport)
    assert result.status.result_kind.value == "nonempty", result.to_dict()
    assert len(calls) == 1 and verify_bundle(directory) == ()
    region = next(r for r in records(directory) if r.kind == "layer-observations").data["layers"]["regions"]
    assert (region["supplier"], region["state"]) == ("phonotope", "available")


def test_live_price_recheck_uses_spend_from_previous_readings(layer_context, monkeypatch):
    request, policy, store = layer_context
    request = request.with_values({"layers": {"text": f"require@{TEXT}"}, "readings": [SPEAKERS],
                                   "cloud.max_cost_usd": .00011})
    runner = FakeTools(duration=1)
    assert engine.plan(request, policy=policy, runner=runner).status == "planned"
    calls = []

    def transport(payload):
        calls.append(payload)
        # The new quote is below the whole ceiling, but above what remains.
        rows = tuple(replace(row, usd_per_1000min=4.2) if row.model == "example-speakers" else row
                     for row in catalog.read_view().rows)
        monkeypatch.setattr(catalog, "read_view", lambda: catalog.CatalogView(rows))
        return HTTPResponse(200, b'{"text":"First reading"}')

    execution = provide(request, policy=policy, store=store, runner=runner, http_transport=transport)
    assert len(calls) == 1
    assert any(p.code.value == "cost-ceiling-exceeded" for p in execution.problems), execution.to_dict()


def test_exact_reading_keeps_explicit_route_admission(layer_context):
    """An automatic-selection warning cannot silently discard an exact reading pin."""
    request, policy, _ = layer_context
    route = "openrouter:example/needs-hint"
    pinned = request.with_values({"layers": {"text": f"require@{route}"}})
    result = engine.plan(pinned, policy=policy, runner=FakeTools(duration=1))
    assert result.status == "planned" and result.route == route, result.to_dict()


@pytest.mark.landing_cases("True")
@pytest.mark.parametrize("failed_load", [True, False])
def test_private_layer_reading_names_only_verified_loaded_model(layer_context, tmp_path, failed_load):
    """A failed load must not label the reading with the model the caller requested."""
    from support.provider_list import install_assets
    from support.provider_surface import fake_worker, load_failure_worker

    request, policy, _ = layer_context
    install_assets(policy, tmp_path, profile="cpu")
    request = request.with_values({"output.retention": "none", "output.bundle_dir": None,
                                   "routing.model": "local:faster-whisper:cpu:large-v3",
                                   "routing.fallback": False, "layers": {"text": "require"}})
    worker = load_failure_worker("model load failed") if failed_load else fake_worker
    outcome = engine.execute(request, policy=policy, runner=FakeTools(duration=1), worker=worker)
    result = engine.result("run", outcome)
    reading, = result.layer_observations["readings"]
    if failed_load:
        assert (result.status, result.reported_model, reading["reported_models"]) == ("unavailable", None, [])
    else:
        assert (result.status, result.reported_model, reading["reported_models"]) == (
            "succeeded", "large-v3", ["large-v3"])
