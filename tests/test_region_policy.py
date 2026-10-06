import json
from copy import deepcopy
from dataclasses import replace

import pytest

from ai_transcribe.cli import main, _parse_args
from ai_transcribe.domain import ProviderFailure
from ai_transcribe.jobs import JobStore
from ai_transcribe.region_policy import RegionPolicy, effective_region_policies, policy_values, route_region_policy
from ai_transcribe.local.assets import LocalPaths
from ai_transcribe.settings import read_settings, settings_path
from ai_transcribe.surface import ProvideRequest, submit


def configure(text):
    path = settings_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


def test_route_defaults_and_operator_requirement():
    policies = effective_region_policies()
    assert policy_values(policies["cohere-transcribe"]) == RegionPolicy()
    assert policy_values(policies["faster-whisper"]) == RegionPolicy()
    assert policy_values(policies["cloud"]) == RegionPolicy()
    for policy in policies.values():
        for key, value in {"vocal_threshold": .20, "min_skip_seconds": 30, "bridge_seconds": 2,
                           "padding_seconds": 1}.items():
            assert policy[key] == {"value": value, "source": "default", "qualification": {
                "project": "phonotope", "document": "docs/qualification.md", "revision": "23345f3"}}
    configure('[regions.cohere-transcribe]\nmode = "gate"\nrequires_regions = true\n')
    policies = effective_region_policies()
    assert policies["cohere-transcribe"]["mode"] == {"value": "gate", "source": "settings"}
    assert policies["cohere-transcribe"]["requires_regions"] == {"value": True, "source": "settings"}
    assert not policy_values(policies["cloud"]).requires_regions


def test_default_modes_require_a_registration_and_keep_requested_provenance(tmp_path):
    paths = LocalPaths(data=tmp_path / "data", cache=tmp_path / "cache", config=tmp_path / "config")
    policies = effective_region_policies()
    for engine in ("faster-whisper", "cohere-transcribe", "cloud"):
        effective = route_region_policy(policies, engine, paths=paths)
        assert effective["mode"] == {"value": "off", "source": "default: no region provider registered"}
        assert policies[engine]["mode"] == {"value": "observe", "source": "default"}
    paths.executables.mkdir(parents=True)
    registration = paths.executables / "phonotope.json"
    registration.write_text("{}")
    for engine in ("faster-whisper", "cohere-transcribe", "cloud"):
        assert route_region_policy(policies, engine, paths=paths) == policies[engine]
        assert route_region_policy(policies, engine, paths=paths)["mode"] == {"value": "observe", "source": "default"}
    registration.unlink()
    registration.symlink_to(paths.executables / "missing.json")
    assert route_region_policy(policies, "cloud", paths=paths) == policies["cloud"]


def test_explicit_mode_equal_to_a_frozen_default_still_counts_as_requested(tmp_path):
    request = ProvideRequest("/srv/media/example.wav", str(tmp_path / "bundle")).to_dict()
    request["region_mode"] = "observe"
    with JobStore(tmp_path / "jobs") as store:
        submitted = submit(request, store=store)
        policies = store.job_status(submitted.job_id).submission.request["region_policy_sources"]
        assert all(p["mode"] == {"value": "observe", "source": "request"} for p in policies.values())


def test_common_family_and_request_precedence():
    configure('[regions]\nvocal_threshold = 0.12\n[regions.cloud]\nmode = "off"\n')
    policies = effective_region_policies(region_mode="observe", region_options={"bridge_seconds": 3})
    assert all(p["mode"] == {"value": "observe", "source": "request"} for p in policies.values())
    assert all(p["vocal_threshold"] == {"value": .12, "source": "settings"} for p in policies.values())
    assert all(p["bridge_seconds"] == {"value": 3, "source": "request"} for p in policies.values())


def test_qualification_provenance_is_frozen_and_overrides_keep_their_own_source():
    frozen = effective_region_policies()
    configure('[regions]\nvocal_threshold = 0.1\n')
    assert effective_region_policies(sources=frozen) == frozen
    overridden = effective_region_policies(sources=frozen, region_options={"vocal_threshold": .1})
    assert all(p["vocal_threshold"] == {"value": .1, "source": "request"} for p in overridden.values())
    configure('[regions]\nvocal_threshold = 0.20\n')
    assert all(p["vocal_threshold"] == {"value": .20, "source": "settings"}
               for p in effective_region_policies().values())
    assert all(p["min_skip_seconds"] == {"value": 30, "source": "request"}
               for p in effective_region_policies(region_options={"min_skip_seconds": 30}).values())


def test_older_frozen_defaults_do_not_acquire_qualification_provenance():
    frozen = deepcopy(effective_region_policies())
    for policy in frozen.values():
        for item in policy.values():
            item.pop("qualification", None)
        policy["vocal_threshold"]["value"] = .15
        policy["min_skip_seconds"]["value"] = 10
    frozen["cohere-transcribe"]["mode"]["value"] = "gate"
    assert effective_region_policies(sources=frozen) == frozen


@pytest.mark.parametrize("key,qualification", [("mode", {"project": "phonotope", "document": "docs/qualification.md", "revision": "23345f3"}),
    ("vocal_threshold", None), ("vocal_threshold", {}),
    ("vocal_threshold", {"project": "phonotope", "document": "docs/qualification.md", "revision": 23345})])
def test_invalid_qualification_provenance_refuses(key, qualification):
    frozen = effective_region_policies()
    frozen["cloud"][key]["qualification"] = qualification
    with pytest.raises(ValueError, match="qualification provenance"):
        effective_region_policies(sources=frozen)


@pytest.mark.parametrize("key,value", [("vocal_threshold", .15), ("min_skip_seconds", 10),
                                     ("bridge_seconds", 3), ("padding_seconds", 0)])
def test_qualification_provenance_requires_the_revision_qualified_value(key, value):
    frozen = effective_region_policies()
    frozen["cloud"][key]["value"] = value
    with pytest.raises(ValueError, match="qualification provenance"):
        effective_region_policies(sources=frozen)


@pytest.mark.parametrize("key,value", [("project", "example"), ("document", "docs/example.md"),
                                     ("revision", "abcdef0")])
def test_unknown_qualification_source_refuses(key, value):
    frozen = effective_region_policies()
    frozen["cloud"]["vocal_threshold"]["qualification"][key] = value
    with pytest.raises(ValueError, match="qualification provenance"):
        effective_region_policies(sources=frozen)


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
