import json
from dataclasses import replace

import pytest

from ai_transcribe import cli
from ai_transcribe.domain import ProviderFailure
from ai_transcribe.provider import ProviderPolicy
from ai_transcribe.settings import DEFAULTS, effective_policy, settings_path
from ai_transcribe.surface import ProvideRequest, submit
from ai_transcribe.jobs import JobStore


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
