import json
from dataclasses import replace
from pathlib import Path

import pytest

from ai_transcribe import catalog, cli
from ai_transcribe.catalog.presets import OPENROUTER_MAI_2
from ai_transcribe.domain import ErrorCode, Processing, ProviderFailure
from ai_transcribe.evidence import read_bytes
from ai_transcribe.feature_requests import arguments
from ai_transcribe.provider import ProviderBounds, ProviderQuery, provide, provider_list
from ai_transcribe.resolution import PlanRequest, RoutePlan, resolve_plan
from ai_transcribe.surface import ProvideRequest, _request
from test_everyday import command
from test_media_stages import FakeTools
from test_provider_list import install_assets, policy
from test_cloud_turns import ConfirmedMai
from test_provider_surface import context, records, summary

FIXTURES = Path(__file__).parent / "fixtures/cloud"
BASE = ("example.wav", "example-bundle")


def routes(response):
    return [entry.route.id for entry in RoutePlan.from_dict(response.data).routes]


def test_diarize_and_speakers_store_the_same_request():
    # Rejects a `--speakers` request stored apart from `--diarize`, which would plan or reuse differently.
    legacy = ProvideRequest(*BASE, diarization=True)
    for features in ({"speakers": "require"}, {"speakers": {"mode": "require"}}, {"speakers": {}}):
        assert ProvideRequest(*BASE, features=features).to_bytes() == legacy.to_bytes()
    flags = cli._parse_args(["example.wav", "--speakers"])
    assert ProvideRequest(*BASE, diarization=flags.diarize, **arguments(flags)).to_bytes() == legacy.to_bytes()
    assert ProviderQuery(60, features={"speakers": "require"}) == ProviderQuery(60, diarization=True)
    bounded = ProvideRequest(*BASE, features={"speakers": {"max_speakers": 2}})
    assert bounded.diarization and bounded.features == {"speakers": {"max_speakers": 2}}
    assert ProvideRequest.from_bytes(bounded.to_bytes()).to_bytes() == bounded.to_bytes()


@pytest.mark.parametrize("argv,expected", [
    (["--speakers", "prefer"], {"speakers": {"mode": "prefer"}}),
    (["--sound-events", "--word-confidence", "optional"],
     {"sound_events": {"mode": "require"}, "word_confidence": {"mode": "optional"}}),
    (["--seed", "42@optional", "--text-policy", "verbatim"],
     {"seed": {"mode": "optional", "value": 42}, "text_policy": {"mode": "require", "value": "verbatim"}}),
    (["--diarize", "--max-speakers", "2"], {"speakers": {"max_speakers": 2}}),
    (["--feature", "speakers@optional", "--feature", "seed=7"],
     {"seed": {"mode": "require", "value": 7}, "speakers": {"mode": "optional"}}),
])
def test_feature_flags_expand_into_the_canonical_request(argv, expected):
    flags = cli._parse_args(["example.wav", *argv])
    request = ProvideRequest(*BASE, diarization=flags.diarize, **arguments(flags))
    assert request.features == expected and list(request.features) == sorted(request.features)


@pytest.mark.parametrize("argv", [
    ["--max-speakers", "2"], ["--diarize", "--speakers", "optional"], ["--seed", "1", "--feature", "seed=2"],
    ["--text-policy", "clean", "--sound-events", "optional"], ["--text-policy", "loud"], ["--seed", "-1"],
    ["--feature", "seed"], ["--feature", "events"], ["--feature", "speakers.max_speakers=0@prefer"],
])
def test_malformed_or_conflicting_feature_requests_are_invalid(argv):
    flags = cli._parse_args(["example.wav", *argv])
    with pytest.raises(ValueError):
        ProvideRequest(*BASE, diarization=flags.diarize, **arguments(flags))


@pytest.mark.parametrize("prefer", ["local", "cloud"])
def test_prefer_reorders_within_a_kind_and_never_crosses_kinds(policy, tmp_path, prefer):
    # Rejects a preferred feature that is ignored, or that moves a cloud route ahead of local.
    install_assets(policy, tmp_path)
    plain = routes(resolve_plan(PlanRequest(ProviderQuery(60), preset="cheap", prefer=prefer), policy))
    preferred = routes(resolve_plan(PlanRequest(ProviderQuery(60, features={"speakers": "prefer"}), preset="cheap",
                                                prefer=prefer), policy))
    local = [route for route in plain if route.startswith("local:")]
    cloud = [route for route in plain if not route.startswith("local:")]
    mai = "openrouter:microsoft/mai-transcribe-2"
    reordered = [mai, *(route for route in cloud if route != mai)]
    assert cloud[0] != mai and local
    assert preferred == (local + reordered if prefer == "local" else reordered + local)


def test_optional_keeps_route_order_and_changes_the_scope_digest(policy, tmp_path):
    # Rejects an optional feature that reorders or filters routes, or that leaves no trace in the plan scope.
    install_assets(policy, tmp_path)
    plain = RoutePlan.from_dict(resolve_plan(PlanRequest(ProviderQuery(60), preset="cheap"), policy).data)
    optional = RoutePlan.from_dict(resolve_plan(PlanRequest(ProviderQuery(60, features={"speakers": "optional"}),
                                                            preset="cheap"), policy).data)
    assert [e.route.id for e in optional.routes] == [e.route.id for e in plain.routes]
    assert [e.route.id for e in plain.routes][1] != "openrouter:microsoft/mai-transcribe-2"
    assert optional.scope_sha256 != plain.scope_sha256
    decisions = {e.route.id: e.features["speakers"] for e in optional.routes}
    assert decisions["openrouter:microsoft/mai-transcribe-2"] == {"mode": "optional", "decision": "apply"}
    assert decisions["openai:gpt-4o-mini-transcribe-2025-12-15"] == {"mode": "optional", "decision": "unsupported"}
    assert all(e.route.unsupported_features is None for e in optional.routes)


@pytest.mark.parametrize("options,flag", [
    ({"engine": "openrouter", "model": "elevenlabs/scribe-v2-medical", "features": {"text_policy": {"value": "clean"}}},
     "--text-policy"),
    ({"also": ["openrouter:elevenlabs/scribe-v2"], "features": {"sound_events": "require"}}, "--sound-events"),
    ({"use_case": "evidence", "features": {"seed": {"value": 7}}}, "--seed"),
    ({"engine": "openrouter", "model": OPENROUTER_MAI_2.model, "features": {"word_confidence": "require"}},
     "--word-confidence"),
    ({"engine": "openrouter", "model": OPENROUTER_MAI_2.model, "diarization": True,
      "features": {"speakers": {"max_speakers": 2}}}, "--max-speakers"),
])
def test_explicit_routes_refuse_required_features_they_cannot_honor(options, flag):
    # Rejects an explicit, extra or designated route that would run without a required feature.
    with pytest.raises(ProviderFailure) as refused:
        _request({"source": BASE[0], "bundle_dir": BASE[1], **options})
    assert refused.value.problem.code is ErrorCode.INVALID_REQUEST and f"cannot honor {flag}" in refused.value.problem.message


def test_unsupported_required_feature_is_typed_before_acquisition(command, capsys):
    argv, _, _, _, tools, calls = command
    assert cli.main([*argv, "--model", "openrouter:elevenlabs/scribe-v2-medical", "--text-policy", "clean"]) == 2
    assert "cannot honor --text-policy" in capsys.readouterr().err
    assert not tools.argv and not calls["worker"] and not calls["http"]


def test_required_feature_without_an_applying_route_exhausts_presets(policy):
    response = resolve_plan(PlanRequest(ProviderQuery(60, features={"sound_events": "require"}), prefer="cloud"),
                            policy)
    resolved = RoutePlan.from_dict(response.data)
    assert not resolved.routes and response.problems[0].code is ErrorCode.ROUTE_EXHAUSTED
    scribe = next(e.route for e in resolved.skipped if e.route.id == "openrouter:elevenlabs/scribe-v2")
    assert "feature-unsupported" in scribe.reasons and scribe.unsupported_features == ("sound_events",)


@pytest.mark.parametrize("prefer", ["local", "cloud"])
def test_word_confidence_selects_scribe_or_local_faster_whisper(policy, tmp_path, prefer):
    # Rejects a word-confidence request that refuses every route, or that plans a route without native confidence.
    install_assets(policy, tmp_path)
    policy = replace(policy, as_of="2026-10-12")
    planned = routes(resolve_plan(PlanRequest(ProviderQuery(60, features={"word_confidence": "require"}),
                                              prefer=prefer), policy))
    assert planned[0].startswith("local:faster-whisper:" if prefer == "local" else "openrouter:elevenlabs/scribe-v2")
    assert all(route.startswith(("local:faster-whisper:", "openrouter:elevenlabs/scribe-v2")) for route in planned)
    assert any(route.startswith("openrouter:") for route in planned) and any(r.startswith("local:") for r in planned)
    explicit = _request({"source": BASE[0], "bundle_dir": BASE[1], "engine": "faster-whisper", "model": "large-v3",
                         "features": {"word_confidence": "require"}})
    assert explicit.features == {"word_confidence": {"mode": "require"}}


@pytest.mark.parametrize("restriction", [
    {"offline": True}, {"require_zdr": True}, {"max_cost_usd": .000001}, {"credentials": {"openai": True}}])
def test_policy_still_excludes_a_preferred_feature_route(policy, monkeypatch, restriction):
    mai = replace(OPENROUTER_MAI_2, zdr=False)
    monkeypatch.setattr(catalog, "PRESETS", {name: replace(preset, candidates=tuple(
        mai if row.model == mai.model else row for row in preset.candidates)) for name, preset in catalog.PRESETS.items()})
    query = ProviderQuery(600, features={"speakers": "prefer"})
    assert routes(resolve_plan(PlanRequest(query, prefer="cloud"), policy))[0] == "openrouter:" + mai.model
    assert "openrouter:" + mai.model not in routes(resolve_plan(PlanRequest(query, prefer="cloud"),
                                                                replace(policy, **restriction)))
    assert "openrouter:" + mai.model not in routes(resolve_plan(PlanRequest(query, backend="openai"), policy))


def test_requests_without_features_keep_their_encodings(policy, tmp_path):
    install_assets(policy, tmp_path)
    assert "features" not in ProvideRequest(*BASE).to_dict()
    assert "features" not in ProviderQuery(600).to_dict()
    listed = provider_list(ProviderQuery(600), policy, bounds=ProviderBounds(100))
    assert all("unsupported_features" not in row and all(check["dimension"] != "features" for check in row["checks"])
               for row in listed.data["routes"])
    plan = resolve_plan(PlanRequest(ProviderQuery(600)), policy).data
    assert "features" not in plan["request"]["query"] and all("features" not in e for e in plan["routes"])


@pytest.mark.parametrize("fixture,labelled", [("alternating-speakers", True), ("alternating-lines", False)])
@pytest.mark.parametrize("mode", ["optional", "prefer"])
def test_requested_speakers_are_exposed_and_their_absence_keeps_the_text(context, fixture, labelled, mode):
    # Rejects requested speakers left hidden on a capable route, or a missing label failing the transcript.
    request, policy, store = context
    request = replace(request, engine="openrouter", model=OPENROUTER_MAI_2.model, features={"speakers": mode})
    result = provide(request, store=store, policy=policy, runner=FakeTools(duration=20),
                     http_transport=ConfirmedMai(read_bytes(FIXTURES / f"{fixture}.json")))
    assert result.status.processing is Processing.SUCCEEDED, result.to_dict()
    directory = Path(request.bundle_dir)
    data = summary(directory)
    rows = [json.loads(line) for line in read_bytes(directory / data["projection"]["file"]).splitlines()]
    utterances = [r for r in rows if r["kind"] == "utterance"]
    assert utterances and all((u["speaker"] is not None) == labelled for u in utterances)
    assert (rows[0]["options"].get("speaker_scope") == "chunk-local") is labelled
    layers = next(r for r in records(directory) if r.kind == "evidence-layers").data["layers"]
    assert layers["speakers"]["state"] == ("available" if labelled else "failed")
    assert layers["speakers"]["requested"] == mode and result.status.result_kind.value == "nonempty"
