import json
from dataclasses import replace
from pathlib import Path

import pytest

from ai_transcribe import cli
from ai_transcribe.catalog.presets import OPENROUTER_MAI_2
from ai_transcribe.domain import Processing, ProviderFailure, Sha256, json_bytes
from ai_transcribe.everyday import _saved_signature, _signature
from ai_transcribe.evidence import read_bytes
from ai_transcribe.feature_requests import arguments as feature_arguments
from ai_transcribe.provider import ProviderPolicy, ProviderQuery, run
from ai_transcribe.resolution import PlanRequest, RoutePlan, resolve_plan
from ai_transcribe.settings import DEFAULTS, effective_policy, settings_path
from ai_transcribe.surface import ProvideRequest, _request, submit
from ai_transcribe.jobs import JobStore
from test_cloud_turns import ConfirmedMai
from test_media_stages import FakeTools
from test_provider_list import install_assets, policy
from test_provider_surface import context, records

FIXTURES = Path(__file__).parent / "fixtures/cloud"
BASE = ("/srv/media/example.webm", "/srv/bundles/example")


def configure(text):
    path = settings_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


def test_absent_and_partial_settings_preserve_defaults():
    assert effective_policy().values == DEFAULTS
    assert set(effective_policy().sources.values()) == {"default"}
    configure('[routing]\nprefer = "cloud"\n[cloud]\nmax_cost_usd = 0.05\n')
    policy = ProviderPolicy()
    assert policy.prefer == "cloud" and policy.max_cost_usd == .05 and policy.fallback
    assert policy.scope()["routing_policy"]["prefer"] == {"value": "cloud", "source": "settings"}
    assert policy.scope()["routing_policy"]["fallback"]["source"] == "default"


@pytest.mark.parametrize("text,key", [
    ('[other]\nx = 1', 'other'), ('[routing]\nx = 1', 'routing.x'),
    ('routing = "cloud"', 'routing'), ('[routing]\nprefer = "remote"', 'routing.prefer'),
    ('[routing]\nfallback = 1', 'routing.fallback'), ('[cloud]\nmax_cost_usd = -1', 'cloud.max_cost_usd'),
    ('[cloud]\nmax_cost_usd = nan', 'cloud.max_cost_usd'), ('[cloud]\nmax_cost_usd = inf', 'cloud.max_cost_usd'),
    ('[cloud]\nmax_cost_usd = true', 'cloud.max_cost_usd'),
    *[(f'[cloud]\ngeneration_lookup_max_seconds = {value}', 'cloud.generation_lookup_max_seconds')
      for value in ('-1', '21', 'nan', 'inf', 'true', '"20"')],
    ('[local]\ngpu_memory_margin_mb = 1.5', 'local.gpu_memory_margin_mb'),
    ('[local]\ngpu_memory_margin_mb = -1', 'local.gpu_memory_margin_mb'),
    ('[local]\ngpu_memory_margin_mb = false', 'local.gpu_memory_margin_mb'),
])
def test_invalid_settings_name_file_and_key(text, key):
    path = configure(text)
    with pytest.raises(ValueError) as caught:
        ProviderPolicy()
    assert str(path) in str(caught.value) and key in str(caught.value)


def test_request_overrides_and_replace_provenance():
    configure('[routing]\nprefer = "cloud"\nfallback = false\n[cloud]\nmax_cost_usd = 0.01')
    policy = ProviderPolicy(prefer="local", fallback=True, max_cost_usd=.3, gpu_memory_margin_mb=0)
    assert policy.scope()["routing_policy"] == {key: {"value": value, "source": "request"}
                                                for key, value in dict(prefer="local", fallback=True,
                                                max_cost_usd=.3, gpu_memory_margin_mb=0).items()}
    assert replace(ProviderPolicy(), max_cost_usd=.7).policy_sources["max_cost_usd"] == {"value": .7, "source": "request"}


def test_settings_view_and_flag_ceiling(capsys):
    configure('[routing]\nprefer = "cloud"\n[cloud]\nmax_cost_usd = 0.02')
    assert cli.main(["settings", "--json"]) == 0
    policy = json.loads(capsys.readouterr().out)["data"]["policy"]
    assert policy["max_cost_usd"] == {"value": .02, "source": "settings"}
    assert cli.main(["settings", "--max-cost", ".5", "--prefer", "local", "--no-fallback"]) == 0
    policy = json.loads(capsys.readouterr().out)["data"]["policy"]
    assert policy["max_cost_usd"] == {"value": .5, "source": "request"}
    assert policy["fallback"] == {"value": False, "source": "request"}
    assert cli._parse_args(["/srv/media/example.webm"]).max_cost is None


def test_submission_freezes_policy_and_reuse_changes_with_settings(tmp_path):
    configure('[routing]\nprefer = "cloud"\n[cloud]\nmax_cost_usd = 0.02')
    request = ProvideRequest("/srv/media/example.webm", str(tmp_path / "bundle"))
    with JobStore(tmp_path / "jobs") as store:
        first = submit(request, store=store)
        frozen = store.job_status(first.job_id).submission.request
        assert frozen["prefer"] == "cloud" and frozen["max_cost_usd"] == .02
        assert frozen["policy_sources"]["prefer"]["source"] == "settings"
        configure('[routing]\nprefer = "local"')
        second = submit(request, store=store)
        assert first.data["request_sha256"] != second.data["request_sha256"]
        replay = submit(frozen, store=store)
        assert replay.data["request_sha256"] == first.data["request_sha256"]


def test_bad_settings_refuse_before_job_submission(tmp_path):
    configure('[routing]\nprefer = "unknown"')
    with JobStore(tmp_path / "jobs") as store, pytest.raises(ProviderFailure) as caught:
        submit(ProvideRequest("/srv/media/example.webm", str(tmp_path / "bundle")), store=store)
    assert "routing.prefer" in caught.value.problem.message


def test_affirmative_fallback_overrides_disabled_settings(capsys):
    configure("[routing]\nfallback = false\n")
    assert cli.main(["settings", "--fallback", "--json"]) == 0
    value = json.loads(capsys.readouterr().out)["data"]["policy"]["fallback"]
    assert value == {"value": True, "source": "request"}
    assert cli._parse_args(["/srv/media/example.webm"]).fallback is None
    assert cli._parse_args(["/srv/media/example.webm", "--fallback"]).fallback is True
    assert cli.main(["settings", "--fallback", "--no-fallback"]) == 2


def test_generation_lookup_setting_is_visible_and_frozen(tmp_path, capsys):
    from ai_transcribe.cloud_retry import policy
    assert policy()["generation_lookup_max_seconds"] == 20
    configure('[cloud]\ngeneration_lookup_max_seconds = 1.5\n')
    assert cli.main(["settings", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["data"]["cloud_retry"]["generation_lookup_max_seconds"] == 1.5
    request = ProvideRequest("/srv/media/example.webm", str(tmp_path / "bundle"))
    frozen = request.to_dict()
    configure('[cloud]\ngeneration_lookup_max_seconds = 0\n')
    assert ProvideRequest.from_dict(frozen).to_dict()["cloud_retry"]["generation_lookup_max_seconds"] == 1.5
    assert request.to_dict()["cloud_retry"]["generation_lookup_max_seconds"] == 0
    assert request.reuse_dict() == ProvideRequest.from_dict(frozen).reuse_dict()


@pytest.mark.parametrize("text,key", [
    ('[features]\nspeakers = "require"', "features.speakers"), ('[features]\nspeakers = "maybe"', "features.speakers"),
    ('[features]\nword_confidence = true', "features.word_confidence"), ('[features]\nevents = "off"', "features.events"),
    ('[features]\ntext_policy = "prefer"', "features.text_policy"), ('features = "prefer"', "features"),
])
def test_feature_settings_refuse_require_and_unknown_values(tmp_path, text, key):
    # Rejects a settings file that requires a feature, so that every job refuses, or one whose typo is ignored.
    path = configure(text)
    with JobStore(tmp_path / "jobs") as store, pytest.raises(ProviderFailure) as caught:
        submit(ProvideRequest(*BASE), store=store)
    assert str(path) in caught.value.problem.message and key in caught.value.problem.message


def test_feature_settings_freeze_into_submissions_and_yield_to_requests(tmp_path):
    # Rejects a settings default that outranks the request or survives its off, and a submitted job that
    # follows a later settings change.
    configure('[features]\nspeakers = "prefer"\nsound_events = "prefer"\nword_confidence = "optional"\n')
    flags = cli._parse_args([BASE[0], "--word-confidence", "off", "--sound-events", "optional"])
    request = ProvideRequest(*BASE, **feature_arguments(flags))
    with JobStore(tmp_path / "jobs") as store:
        first = submit(request, store=store)
        frozen = store.job_status(first.job_id).submission.request
        assert frozen["features"] == {"sound_events": {"mode": "optional"}, "speakers": {"mode": "prefer"}}
        assert frozen["feature_sources"] == {
            "seed": {"mode": "off", "source": "default"}, "sound_events": {"mode": "optional", "source": "request"},
            "speakers": {"mode": "prefer", "source": "settings"}, "text_policy": {"mode": "off", "source": "default"},
            "word_confidence": {"mode": "off", "source": "request"}}
        diarized = ProvideRequest(*BASE, diarization=True, features={"text_policy": {"value": "clean"}}).to_dict()
        assert "speakers" not in diarized["features"] and "sound_events" not in diarized["features"]
        assert diarized["feature_sources"]["speakers"] == {"mode": "require", "source": "request"}
        assert diarized["feature_sources"]["sound_events"] == {"mode": "off", "source": "request"}
        configure("")
        assert ProvideRequest.from_dict(frozen).to_dict() == frozen
        assert submit(frozen, store=store).data["request_sha256"] == first.data["request_sha256"]
        assert request.to_dict()["features"] == {"sound_events": {"mode": "optional"}}
    withdrawn = ProvideRequest(*BASE, features={"speakers": "off"})
    assert withdrawn.reuse_dict() == ProvideRequest(*BASE).reuse_dict()
    assert withdrawn.to_dict()["cloud_text"]["mai_diarization"] is True
    for argv in (["--speakers", "off", "--max-speakers", "2"], ["--diarize", "--speakers", "off"],
                 ["--feature", "text_policy=clean@off"]):
        flags = cli._parse_args([BASE[0], *argv])
        with pytest.raises(ValueError):
            ProvideRequest(*BASE, diarization=flags.diarize, **feature_arguments(flags))


def test_stored_request_without_feature_sources_keeps_no_defaults_and_its_digest(context):
    # Rejects current settings defaults reaching a job stored without feature provenance, and a rewritten submission.
    request, policy, store = context
    legacy = replace(request, engine="openrouter", model=OPENROUTER_MAI_2.model).to_dict()
    del legacy["feature_sources"]
    submitted = store.submit(legacy)
    configure('[features]\nspeakers = "prefer"\n')
    result = run(submitted.job_id, store=store, policy=policy, runner=FakeTools(duration=20),
                 http_transport=ConfirmedMai(read_bytes(FIXTURES / "alternating-speakers.json")))
    assert result.status.processing is Processing.SUCCEEDED, result.to_dict()
    snapshot = store.job_status(submitted.job_id)
    assert snapshot.submission.request == legacy
    assert snapshot.submission.request_sha256 == submitted.request_sha256 == Sha256.of(json_bytes(legacy))
    effective = snapshot.attempts[0].request
    assert "features" not in effective
    assert effective["feature_sources"]["speakers"] == {"mode": "off", "source": "default"}
    layers = next(r for r in records(Path(request.bundle_dir)) if r.kind == "evidence-layers").data["layers"]
    assert layers["speakers"] == {"state": "not-requested", "requested": False}


def test_reuse_compares_resolved_features_and_keeps_stored_jobs_reusable(tmp_path):
    # Rejects a reuse identity that changes for jobs stored without feature provenance, that tells a default
    # from the same request mode, or that reads current settings into a stored request.
    source = tmp_path / "example.webm"
    source.write_bytes(b"example media")
    request = ProvideRequest(str(source), str(tmp_path / "bundle"))
    legacy = request.to_dict()
    del legacy["feature_sources"]
    assert "feature_sources" not in request.reuse_dict()
    assert _saved_signature(legacy) == _signature(_request(request))
    configure('[features]\nword_confidence = "optional"\n')
    defaulted = _request(request)
    assert _saved_signature(legacy) != _signature(defaulted)
    assert _signature(defaulted) == _signature(_request(replace(request, features={"word_confidence": "optional"})))


@pytest.mark.parametrize("prefer", ["local", "cloud"])
def test_settings_prefer_reorders_as_a_request_prefer_and_never_refuses(policy, tmp_path, prefer):
    # Rejects a settings preference that leaves routes in place, orders them unlike the same request mode,
    # or refuses a job whose route cannot apply the feature.
    install_assets(policy, tmp_path)
    def planned(request):
        query = ProviderQuery(60, features=_request(request).features)
        return [e.route.id for e in RoutePlan.from_dict(
            resolve_plan(PlanRequest(query, preset="cheap", prefer=prefer), policy).data).routes]
    plain, explicit = planned(ProvideRequest(*BASE)), planned(ProvideRequest(*BASE, features={"speakers": "prefer"}))
    configure('[features]\nspeakers = "prefer"\n')
    assert planned(ProvideRequest(*BASE)) == explicit != plain
    for options in ({"engine": "openai", "model": "gpt-transcribe"}, {"use_case": "technical"}, {"timing": "word"}):
        assert _request(ProvideRequest(*BASE, **options)).features == {"speakers": {"mode": "prefer"}}
    with pytest.raises(ProviderFailure):
        _request({"source": BASE[0], "bundle_dir": BASE[1], "engine": "openai", "model": "gpt-transcribe",
                  "diarization": True})


def test_settings_view_reports_feature_defaults_with_provenance(capsys):
    configure('[features]\nword_confidence = "optional"\nsound_events = "off"\n')
    assert cli.main(["settings", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["data"]["features"] == {
        "sound_events": {"mode": "off", "source": "settings"}, "speakers": {"mode": "off", "source": "default"},
        "word_confidence": {"mode": "optional", "source": "settings"}}
