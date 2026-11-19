from dataclasses import replace
import json
from pathlib import Path
import pytest
from ai_transcribe import catalog
from ai_transcribe.domain import ErrorCode, Processing
from ai_transcribe.evidence import read_bytes
from ai_transcribe.provider import provide
from ai_transcribe.resolution import resolve_plan
from support import FIXTURES
from support.catalog import OPENROUTER_MAI_2
from support.cloud_turns import ConfirmedMai
from support.media_stages import FakeTools
from support.provider_list import install_assets
from support.provider_surface import records, summary
from support.feature_requests import routes
from ai_transcribe.resolution import RoutePlan


@pytest.mark.parametrize("prefer", ["local", "cloud"])
def test_prefer_reorders_within_a_kind_and_never_crosses_kinds(policy, tmp_path, prefer):
    # Rejects a preferred feature that is ignored, or that moves a cloud route ahead of local.
    install_assets(policy, tmp_path)
    plain = routes(resolve_plan(policy.with_values({"routing.preset": "cheap", "routing.prefer": prefer}), 60))
    preferred = routes(resolve_plan(policy.with_values({"features.speakers": "prefer", "routing.preset": "cheap", "routing.prefer": prefer}), 60))
    local = [route for route in plain if route.startswith("local:")]
    cloud = [route for route in plain if not route.startswith("local:")]
    mai = "openrouter:microsoft/mai-transcribe-2"
    reordered = [mai, *(route for route in cloud if route != mai)]
    assert cloud[0] != mai and local
    assert preferred == (local + reordered if prefer == "local" else reordered + local)


@pytest.mark.parametrize("restriction", [
    {"routing.offline": True}, {"routing.zdr": True}, {"cloud.max_cost_usd": .000001}, {"credentials": {"openai": True}}])
def test_policy_still_excludes_a_preferred_feature_route(policy, monkeypatch, restriction):
    mai = replace(OPENROUTER_MAI_2, zdr=False)
    monkeypatch.setattr(catalog, "PRESETS", {name: replace(preset, candidates=tuple(
        mai if row.model == mai.model else row for row in preset.candidates)) for name, preset in catalog.PRESETS.items()})
    preferring = policy.with_values({"features.speakers": "prefer", "routing.prefer": "cloud"})
    restricted = replace(preferring, **restriction) if "credentials" in restriction else preferring.with_values(restriction)
    assert routes(resolve_plan(preferring, 600))[0] == "openrouter:" + mai.model
    assert "openrouter:" + mai.model not in routes(resolve_plan(restricted, 600))
    assert "openrouter:" + mai.model not in routes(resolve_plan(preferring.with_values({"routing.backend": "openai"}), 600))


def test_required_feature_without_an_applying_route_exhausts_presets(policy):
    response = resolve_plan(policy.with_values({"features.sound_events": "require", "routing.prefer": "cloud"}), 60)
    resolved = RoutePlan.from_dict(response.data)
    assert not resolved.routes and response.problems[0].code is ErrorCode.ROUTE_EXHAUSTED
    scribe = next(e.route for e in resolved.skipped if e.route.id == "openrouter:elevenlabs/scribe-v2")
    assert "feature-unsupported" in scribe.reasons and scribe.unsupported_features == ("sound_events",)


@pytest.mark.landing_cases("optional-alternating-speakers-True")
@pytest.mark.parametrize("fixture,labelled", [("alternating-speakers", True), ("alternating-lines", False)])
@pytest.mark.parametrize("mode", ["optional", "prefer"])
def test_requested_speakers_are_exposed_and_their_absence_keeps_the_text(context, fixture, labelled, mode):
    # Rejects requested speakers left hidden on a capable route, or a missing label failing the transcript.
    request, policy, store = context
    request = request.with_values({"routing.model": f"openrouter:{OPENROUTER_MAI_2.model}", "features.speakers": mode})
    result = provide(request, store=store, policy=policy, runner=FakeTools(duration=20),
                     http_transport=ConfirmedMai(read_bytes(FIXTURES / "cloud" / f"{fixture}.json")))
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
