import json
from dataclasses import replace
from pathlib import Path
import pytest
from support.catalog import OPENROUTER_MAI_2
from ai_transcribe.domain import Processing
from ai_transcribe.evidence import read_bytes
from ai_transcribe.provider import provide
from support.media_stages import FakeTools
from support.cloud_turns import ConfirmedMai
from support.provider_surface import records, summary
import support

FIXTURES = support.FIXTURES / "cloud"
from ai_transcribe import cli
from ai_transcribe.domain import ErrorCode, ProviderFailure
from ai_transcribe.commands import parse, request_parser
from ai_transcribe.feature_requests import requested
from ai_transcribe.provider import ProviderBounds, provider_list
from ai_transcribe.request import flag_values
from ai_transcribe.resolution import RoutePlan, resolve_plan
from ai_transcribe.setups import resolve
from ai_transcribe.surface import admit
from support.provider_list import install_assets
from support.feature_requests import routes


@pytest.mark.parametrize("fixture,labelled", [("alternating-speakers", True), ("alternating-lines", False)])
@pytest.mark.parametrize("mode", ["optional", "prefer"])
def test_requested_speakers_are_exposed_and_their_absence_keeps_the_text(context, fixture, labelled, mode):
    # Rejects requested speakers left hidden on a capable route, or a missing label failing the transcript.
    request, policy, store = context
    request = request.with_values({"routing.model": f"openrouter:{OPENROUTER_MAI_2.model}", "features.speakers": mode})
    result = provide(request, store=store, policy=policy, runner=FakeTools(duration=20),
                     http_transport=ConfirmedMai(read_bytes(FIXTURES / f"{fixture}.json")))
    assert result.status.processing is Processing.SUCCEEDED, result.to_dict()
    directory = Path(request["output.bundle_dir"])
    data = summary(directory)
    rows = [json.loads(line) for line in read_bytes(directory / data["projection"]["file"]).splitlines()]
    utterances = [r for r in rows if r["kind"] == "utterance"]
    assert utterances and all((u["speaker"] is not None) == labelled for u in utterances)
    assert (rows[0]["options"].get("speaker_scope") == "chunk-local") is labelled
    layers = next(r for r in records(directory) if r.kind == "evidence-layers").data["layers"]
    assert layers["speakers"]["state"] == ("available" if labelled else "failed")
    assert layers["speakers"]["requested"] == mode and result.status.result_kind.value == "nonempty"


def flags(argv):
    """The request a command line's flags resolve to."""
    return resolve(call=flag_values(parse(request_parser("example", "example"), ["example.wav", *argv])))


@pytest.mark.parametrize("argv,expected,diarization", [
    (["--speakers"], None, True),
    (["--speakers", "--max-speakers", "2"], {"speakers": {"max_speakers": 2}}, True),
    (["--speakers", "prefer"], {"speakers": {"mode": "prefer"}}, False),
    (["--sound-events", "require", "--word-confidence", "optional"],
     {"sound_events": {"mode": "require"}, "word_confidence": {"mode": "optional"}}, False),
    (["--seed", "42", "--set", "features.seed_mode=optional", "--text-policy", "verbatim"],
     {"seed": {"mode": "optional", "value": 42}, "text_policy": {"mode": "require", "value": "verbatim"}}, False),
])
def test_feature_flags_expand_into_the_canonical_request(argv, expected, diarization):
    arguments = parse(request_parser("example", "example"), ["example.wav", *argv])
    from ai_transcribe.request import assignments
    request = resolve(call={**flag_values(arguments), **assignments(arguments.set)})
    features, required_speakers = requested(request)
    assert (features, required_speakers) == (expected, diarization)
    assert features is None or list(features) == sorted(features)


@pytest.mark.parametrize("argv", [
    ["--max-speakers", "2"], ["--text-policy", "clean", "--sound-events", "optional"], ["--text-policy", "loud"],
    ["--seed", "-1"], ["--speakers", "--max-speakers", "0"],
])
def test_malformed_or_conflicting_feature_requests_are_invalid(argv):
    with pytest.raises(ProviderFailure) as refused:
        flags(argv)
    assert refused.value.problem.code is ErrorCode.INVALID_REQUEST


def test_optional_keeps_route_order_and_changes_the_scope_digest(policy, tmp_path):
    # Rejects an optional feature that reorders or filters routes, or that leaves no trace in the plan scope.
    install_assets(policy, tmp_path)
    plain = RoutePlan.from_dict(resolve_plan(policy.with_values({"routing.preset": "cheap"}), 60).data)
    optional = RoutePlan.from_dict(resolve_plan(policy.with_values({"features.speakers": "optional", "routing.preset": "cheap"}), 60).data)
    assert [e.route.id for e in optional.routes] == [e.route.id for e in plain.routes]
    assert [e.route.id for e in plain.routes][1] != "openrouter:microsoft/mai-transcribe-2"
    assert optional.scope_sha256 != plain.scope_sha256
    decisions = {e.route.id: e.features["speakers"] for e in optional.routes}
    assert decisions["openrouter:microsoft/mai-transcribe-2"] == {"mode": "optional", "decision": "apply"}
    assert decisions["openai:example-mini"] == {"mode": "optional", "decision": "unsupported"}
    assert all(e.route.unsupported_features is None for e in optional.routes)


@pytest.mark.parametrize("values,flag", [
    ({"routing.model": "openrouter:elevenlabs/scribe-v2-medical", "features.text_policy": "clean"}, "--text-policy"),
    ({"routing.also": ("openrouter:elevenlabs/scribe-v2",), "features.sound_events": "require"}, "--sound-events"),
    ({"routing.for": "evidence", "features.seed": 7}, "--seed"),
    ({"routing.model": f"openrouter:{OPENROUTER_MAI_2.model}", "features.word_confidence": "require"}, "--word-confidence"),
    ({"routing.model": f"openrouter:{OPENROUTER_MAI_2.model}", "features.speakers": "require", "features.max_speakers": 2},
     "--max-speakers"),
])
def test_explicit_routes_refuse_required_features_they_cannot_honor(values, flag):
    # Rejects an explicit, extra or designated route that would run without a required feature.
    with pytest.raises(ProviderFailure) as refused:
        admit(resolve(call={"source.location": "example.wav", **values}))
    assert refused.value.problem.code is ErrorCode.INVALID_REQUEST and f"cannot honor {flag}" in refused.value.problem.message


def test_unsupported_required_feature_is_typed_before_acquisition(command, capsys):
    argv, _, _, _, tools, calls = command
    assert cli.main([*argv, "--model", "openrouter:elevenlabs/scribe-v2-medical", "--text-policy", "clean"]) == 2
    assert "cannot honor --text-policy" in capsys.readouterr().err
    assert not tools.argv and not calls["worker"] and not calls["http"]


@pytest.mark.parametrize("prefer", ["local", "cloud"])
def test_word_confidence_selects_scribe_or_local_faster_whisper(policy, tmp_path, prefer):
    # Rejects a word-confidence request that refuses every route, or that plans a route without native confidence.
    install_assets(policy, tmp_path)
    policy = replace(policy, as_of="2026-10-12")
    planned = routes(resolve_plan(policy.with_values({"features.word_confidence": "require", "routing.prefer": prefer}), 60))
    assert planned[0].startswith("local:faster-whisper:" if prefer == "local" else "openrouter:elevenlabs/scribe-v2")
    assert all(route.startswith(("local:faster-whisper:", "openrouter:elevenlabs/scribe-v2")) for route in planned)
    assert any(route.startswith("openrouter:") for route in planned) and any(r.startswith("local:") for r in planned)
    assert admit(resolve(call={"source.location": "example.wav", "routing.model": "faster-whisper:large-v3",
                               "features.word_confidence": "require"}))


def test_a_request_without_features_leaves_none_in_a_listing_or_a_plan(policy, tmp_path):
    install_assets(policy, tmp_path)
    listed = provider_list(policy, 600, bounds=ProviderBounds(100))
    assert all("unsupported_features" not in row and all(check["dimension"] != "features" for check in row["checks"])
               for row in listed.data["routes"])
    plan = resolve_plan(policy, 600).data
    assert all("features" not in e for e in plan["routes"])
