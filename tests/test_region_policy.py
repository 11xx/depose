import json
from dataclasses import replace

import pytest

from ai_transcribe.cli import main, _parse_args
from ai_transcribe.domain import ProviderFailure
from ai_transcribe.jobs import JobStore
from ai_transcribe.region_policy import RegionPolicy, effective_region_policies, policy_values
from ai_transcribe.settings import read_settings, settings_path
from ai_transcribe.surface import ProvideRequest, submit


def configure(text):
    path = settings_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


def test_route_defaults_and_operator_requirement():
    policies = effective_region_policies()
    assert policy_values(policies["cohere-transcribe"]) == RegionPolicy(mode="gate")
    assert policy_values(policies["faster-whisper"]) == RegionPolicy()
    assert policy_values(policies["cloud"]) == RegionPolicy()
    configure('[regions.cohere-transcribe]\nrequires_regions = true\n')
    policies = effective_region_policies()
    assert policies["cohere-transcribe"]["requires_regions"] == {"value": True, "source": "settings"}
    assert not policy_values(policies["cloud"]).requires_regions


def test_common_family_and_request_precedence():
    configure('[regions]\nvocal_threshold = 0.12\n[regions.cloud]\nmode = "off"\n')
    policies = effective_region_policies(region_mode="observe", region_options={"bridge_seconds": 3})
    assert all(p["mode"] == {"value": "observe", "source": "request"} for p in policies.values())
    assert all(p["vocal_threshold"] == {"value": .12, "source": "settings"} for p in policies.values())
    assert all(p["bridge_seconds"] == {"value": 3, "source": "request"} for p in policies.values())


def test_submission_freezes_all_route_policies_and_fingerprint(tmp_path):
    configure('[regions.cohere-transcribe]\nrequires_regions = true')
    request = ProvideRequest("/srv/media/example.wav", str(tmp_path / "bundle"))
    with JobStore(tmp_path / "jobs") as store:
        first = submit(request, store=store)
        frozen = store.job_status(first.job_id).submission.request
        configure('[regions]\nmode = "off"')
        second = submit(request, store=store)
        replay = submit(frozen, store=store)
        assert second.data["request_sha256"] != first.data["request_sha256"]
        assert replay.data["request_sha256"] == first.data["request_sha256"]
        changed = ProvideRequest.from_dict(frozen)
        assert replace(changed, requires_regions=False).to_dict()["region_policy_sources"]["cohere-transcribe"][
            "requires_regions"] == {"value": False, "source": "request"}


@pytest.mark.parametrize("text", [
    '[regions]\nmode = "speech-only"', '[regions]\nvocal_threshold = nan',
    '[regions]\nvocal_threshold = true', '[regions]\nvocal_threshold = 2',
    '[regions]\nmin_skip_seconds = 0', '[regions]\nbridge_seconds = -1',
    '[regions]\nprovider = "../provider"', '[regions]\nrequires_regions = "true"',
    '[regions]\nunknown = 1', '[regions.unknown]\nmode = "off"',
    '[regions]\nmode = "off"\nrequires_regions = true',
])
def test_invalid_region_settings_are_identified(text):
    path = configure(text)
    with pytest.raises(ValueError, match="regions") as caught:
        read_settings()
    assert str(path) in str(caught.value)


def test_invalid_request_and_forged_provenance_refuse_before_submission(tmp_path):
    with pytest.raises(ValueError):
        ProvideRequest("/srv/media/example.wav", str(tmp_path / "bundle"), region_options={"threshold": .2})
    value = ProvideRequest("/srv/media/example.wav", str(tmp_path / "bundle")).to_dict()
    value["region_policy_sources"]["cloud"]["mode"]["source"] = "guessed"
    with JobStore(tmp_path / "jobs") as store, pytest.raises(ProviderFailure):
        submit(value, store=store)


def test_settings_and_everyday_cli(capsys):
    assert main(["settings", "--regions", "gate", "--requires-regions", "--region-vocal-threshold", ".1"]) == 0
    policies = json.loads(capsys.readouterr().out)["data"]["regions"]
    assert policy_values(policies["cloud"]) == RegionPolicy(mode="gate", requires_regions=True, vocal_threshold=.1)
    args = _parse_args(["/srv/media/example.wav", "--regions", "off", "--no-requires-regions"])
    assert args.region_mode == "off" and args.requires_regions is False
