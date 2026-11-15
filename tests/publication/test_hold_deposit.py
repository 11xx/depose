import json
import shutil
import subprocess
from dataclasses import replace
from pathlib import Path

import pytest

from ai_transcribe.cloud import HTTPResponse
from ai_transcribe.custody import deposit_bundle
from ai_transcribe.domain import Processing, ProviderFailure
from ai_transcribe.everyday import _records
from ai_transcribe.evidence import verify_bundle
from ai_transcribe.settings import settings_path
from support.media_stages import FakeTools
from support.hold_deposit import ARCHIVE_ID, HoldCLI
from support.hold_deposit import transcribe
from support.hold_deposit import custody_record


@pytest.fixture(autouse=True)
def custody_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))


@pytest.mark.parametrize("availability", ["unconfigured", "missing-root", "missing-cli", "timeout", "storage"])
def test_keep_falls_back_locally_when_hold_unavailable(context, tmp_path, availability):
    cli = HoldCLI(tmp_path / "hold")
    config = cli.config
    if availability == "unconfigured":
        config = {}
    elif availability == "missing-root":
        config = {**config, "root": str(tmp_path / "absent")}
    elif availability == "missing-cli":
        def missing(*a, **k):
            raise FileNotFoundError("mediahold")
        cli = missing
    elif availability == "timeout":
        def timeout(*a, **k):
            raise subprocess.TimeoutExpired("mediahold", 30)
        cli = timeout
    else:
        cli.exit = ("deposit", 6)
    result = transcribe(context, cli=cli, custody=config, retain_source=True, tools=FakeTools(codec="aac", duration=1))
    assert result.status.processing is Processing.SUCCEEDED
    assert result.data["source_custody"]["disposition"] == "retained-locally"
    assert result.data["source_custody"]["reason"]
    manifest, _ = _records(Path(context[0].bundle_dir))
    assert {"acquired-media", "retained-audio"} <= {a.role for a in manifest.files}


def test_hold_failure_after_admission_refuses_without_local_source(context, tmp_path):
    cli = HoldCLI(tmp_path / "hold")
    cli.exit = ("deposit", 6)
    result = transcribe(context, cli=cli, custody=cli.config, keep_source_in_hold=True)
    assert result.status.processing is Processing.FAILED
    assert "Source hold failed" in result.problems[0].message
    manifest, records = _records(Path(context[0].bundle_dir))
    assert not {"acquired-media", "retained-audio"} & {a.role for a in manifest.files}
    assert not any(r.kind == "preparation" for r in records)


def test_cli_hold_only_refuses_before_url_metadata_or_acquisition(tmp_path, monkeypatch, capsys):
    from ai_transcribe.cli import main
    monkeypatch.setattr("ai_transcribe.everyday.inspect_source", lambda *a, **k: pytest.fail("inspected source before hold admission"))
    assert main(["https://www.example.com/watch/example", "--keep-source-in-hold", "--output-dir", str(tmp_path / "output")]) == 2
    assert "before acquisition" in capsys.readouterr().err
    assert not (tmp_path / "output").exists()


@pytest.mark.parametrize("only_hold", [False, True])
def test_held_nonopus_preserves_prepared_audio_only_for_keep_fallback_policy(context, tmp_path, only_hold):
    cli = HoldCLI(tmp_path / "hold")
    result = transcribe(context, cli=cli, custody=cli.config, retain_source=True,
                        keep_source_in_hold=only_hold, tools=FakeTools(codec="aac", duration=1))
    assert result.status.processing is Processing.SUCCEEDED
    manifest, records = _records(Path(context[0].bundle_dir))
    assert "acquired-media" not in {a.role for a in manifest.files}
    assert ("retained-audio" in {a.role for a in manifest.files}) is not only_hold
    assert next(r for r in records if r.kind == "preparation").options["retain_source"] is not only_hold


def test_custody_configuration_and_keep_default_are_frozen_on_submission(context, tmp_path):
    from ai_transcribe.provider import submit, run
    cli = HoldCLI(tmp_path / "hold")
    request, policy, store = context
    settings = settings_path()
    settings.parent.mkdir(parents=True)
    settings.write_text(f'[custody]\nretain_source = true\ncustodian = "mediahold"\nroot = "{cli.root}"\narchive_id = "{ARCHIVE_ID}"\n')
    submitted = submit(replace(request, engine="openai", model="gpt-transcribe"), store=store)
    snapshot = store.job_status(submitted.job_id).submission.request
    assert snapshot["custody"] == {**cli.config, "retain_source": True}
    assert snapshot["retain_source"] is True
    settings.write_text('[custody]\nretain_source = false\n')
    result = run(submitted.job_id, store=store, policy=policy, runner=FakeTools(duration=1), custodian_runner=cli,
                 http_transport=lambda request: HTTPResponse(200, b'{"text":"Example"}'))
    assert result.status.processing is Processing.SUCCEEDED
    assert result.data["source_custody"]["disposition"] == "held"


def test_keep_flags_are_mutually_exclusive():
    from ai_transcribe.cli import _parse_args
    with pytest.raises(ProviderFailure):
        _parse_args(["/srv/media/source.webm", "--keep-source", "--keep-source-in-hold"])


@pytest.mark.parametrize("duration,expected", [("12.5", 12.5), ("0", 0.0), ("N/A", None), (None, None)])
def test_ffprobe_shaped_deposit_validates_against_mediahold_schema(context, tmp_path, monkeypatch, duration, expected):
    import sys
    monkeypatch.setattr(sys, "dont_write_bytecode", True)
    schema = pytest.importorskip("mediahold.schema")
    class ProbeTools(FakeTools):
        def __call__(self, argv):
            result = super().__call__(argv)
            if argv[0] == "ffprobe" and argv[1] != "-version":
                value = json.loads(result.stdout)
                value["streams"][0]["duration"] = duration
                return subprocess.CompletedProcess(
                    argv, result.returncode, json.dumps(value).encode(), result.stderr)
            return result
    cli = HoldCLI(tmp_path / "hold")
    result = transcribe(context, cli=cli, custody=cli.config, retain_source=True, tools=ProbeTools(duration=1))
    assert result.status.processing is Processing.SUCCEEDED
    request = next(request for verb, request in cli.calls if verb == "deposit")
    assert request["deposit"][0]["artifacts"][0]["streams"][0]["duration"] == expected
    assert schema.validate("request", request) == request


def test_verification_ignores_unrelated_unavailable_holding(context, tmp_path):
    cli = HoldCLI(tmp_path / "hold")
    def unrelated(value):
        value["ok"] = False
        value["issues"] = [{"code": "missing", "locator": "example/unrelated.webm"}]
        value["holdings"].append({**value["holdings"][0], "locator": "example/unrelated.webm", "availability": "missing"})
        return value
    cli.change_verification = unrelated
    result = transcribe(context, cli=cli, custody=cli.config, retain_source=True)
    assert result.status.processing is Processing.SUCCEEDED
    assert result.data["source_custody"]["disposition"] == "held"


@pytest.mark.parametrize("suffix,expected", [("abcdefghijkl", "abcdefghijkl"), ("abcdefghijklm", "bin")])
def test_source_extensions_follow_mediahold_portable_limit(suffix, expected):
    from ai_transcribe.acquire import _extension
    assert _extension(Path("/srv/media/source." + suffix)) == expected


def test_deposit_replay_survives_bundle_relocation(context, tmp_path):
    assert transcribe(context, retain_source=True).status.processing is Processing.SUCCEEDED
    directory = Path(context[0].bundle_dir)
    cli = HoldCLI(tmp_path / "hold")
    first = deposit_bundle(directory, custody=cli.config, custodian_runner=cli)
    from ai_transcribe.custody import unregister_attachment
    unregister_attachment(first.job_id, first.data["bundle_dir"], confirm=True)
    moved = tmp_path / "relocated-evidence"
    shutil.copytree(directory, moved)
    shutil.rmtree(directory)
    Path(context[0].source).unlink()
    result = deposit_bundle(moved, custody=cli.config, custodian_runner=cli)
    assert result.status.processing is Processing.SUCCEEDED
    requests = [request for verb, request in cli.calls if verb == "deposit"]
    assert requests[0] == requests[1]
    assert len(cli.receipts) == 1


def test_bundle_deposit_failure_preserves_reacquired_download(context, tmp_path):
    tools = FakeTools(duration=1)
    assert transcribe(context, source="https://www.example.com/watch/example", info_json=None, tools=tools).status.processing is Processing.SUCCEEDED
    cli = HoldCLI(tmp_path / "hold")
    cli.exit = ("deposit", 5)
    result = deposit_bundle(context[0].bundle_dir, custody=cli.config, custodian_runner=cli, runner=tools)
    assert result.status.processing is Processing.FAILED
    data = result.data["source_custody"]
    assert data["hold_state"] == "indeterminate"
    assert Path(data["recovery_source"]).read_bytes() == tools.download_bytes
    assert custody_record(Path(result.data["bundle_dir"])).data == data
    assert verify_bundle(Path(result.data["bundle_dir"])) == ()


@pytest.mark.parametrize("retained", [False, True])
def test_thin_deposit_is_registered_against_immutable_job(context, tmp_path, retained):
    from ai_transcribe.provider import job_result
    original = transcribe(context, retain_source=retained)
    directory = Path(context[0].bundle_dir)
    before = context[2].job_status(original.job_id)
    cli = HoldCLI(tmp_path / "hold")
    deposited = deposit_bundle(directory, custody=cli.config, custodian_runner=cli, store=context[2])
    thin, records = _records(Path(deposited.data["bundle_dir"]))
    assert len(thin.files) == len(thin.records) == 1
    assert thin.files[0].role == "source-manifest" and not thin.projections
    assert not {"acquired-media", "retained-audio", "reference-pcm"} & {a.role for a in thin.files}
    assert records[0].data["source_bundle"]["manifest_sha256"] == original.data["manifest_sha256"]
    assert context[2].job_status(original.job_id) == before
    found = job_result(original.job_id, store=context[2])
    assert found.data["bundle_dir"] == str(directory)
    assert found.data["source_custody"]["disposition"] == "held"
    assert found.data["custody_evidence"][0]["bundle_dir"] == deposited.data["bundle_dir"]
    from ai_transcribe.jobs import JobStore
    with JobStore(context[2].directory, create=False) as reopened:
        assert job_result(original.job_id, store=reopened).data["custody_evidence"] == found.data["custody_evidence"]


def test_changed_thin_evidence_is_a_warning_and_not_transcript_corruption(context, tmp_path):
    from ai_transcribe.provider import job_result, enrich
    from ai_transcribe.domain import ReferenceIntegrity
    original = transcribe(context)
    cli = HoldCLI(tmp_path / "hold")
    deposited = deposit_bundle(context[0].bundle_dir, custody=cli.config, custodian_runner=cli, store=context[2])
    directory = Path(deposited.data["bundle_dir"])
    (directory / "manifest.json").write_bytes(b"changed manifest")
    found = job_result(original.job_id, store=context[2])
    assert found.status.reference_integrity is ReferenceIntegrity.INTACT and not found.problems
    assert found.data["custody_warnings"] and not found.data["custody_evidence"]
    submitted = enrich(original.job_id, identify_language=True, wait=False, store=context[2], policy=context[1])
    assert submitted.data["custody_warnings"]
    assert "custody_evidence" not in context[2].job_status(submitted.job_id).submission.request


def test_cached_local_retention_retries_available_hold_after_storage_refusal(context, tmp_path):
    assert transcribe(context).status.processing is Processing.SUCCEEDED
    cli = HoldCLI(tmp_path / "hold")
    cli.exit = ("deposit", 6)
    first = deposit_bundle(context[0].bundle_dir, custody=cli.config, custodian_runner=cli, store=context[2], only_hold=False)
    assert first.data["source_custody"]["disposition"] == "retained-locally"
    second = deposit_bundle(context[0].bundle_dir, custody=cli.config, custodian_runner=cli, store=context[2], only_hold=False)
    assert not second.data.get("reused")
    assert second.data["source_custody"]["disposition"] == "retained-locally"
    assert len([v for v, _ in cli.calls if v == "deposit"]) == 2


def test_bad_current_hold_does_not_satisfy_cached_keep(context, tmp_path):
    assert transcribe(context).status.processing is Processing.SUCCEEDED
    cli = HoldCLI(tmp_path / "hold")
    first = deposit_bundle(context[0].bundle_dir, custody=cli.config, custodian_runner=cli, store=context[2])
    (cli.root / first.data["source_custody"]["holding"]["locator"]).write_bytes(b"corrupt holding")
    result = deposit_bundle(context[0].bundle_dir, custody=cli.config, custodian_runner=cli, store=context[2], only_hold=False)
    assert not result.data.get("reused")
    assert result.data["source_custody"]["disposition"] == "retained-locally"


@pytest.mark.parametrize("held", [False, True])
def test_store_unregister_resolves_registered_aliases_and_requires_confirmation(context, tmp_path, held):
    from ai_transcribe.jobs import CustodyLocation
    assert transcribe(context).status.processing is Processing.SUCCEEDED
    cli = HoldCLI(tmp_path / "hold")
    deposited = deposit_bundle(context[0].bundle_dir, custody=cli.config if held else {},
                              custodian_runner=cli, store=context[2], only_hold=held)
    directory = Path(deposited.data["bundle_dir"])
    alias = tmp_path / "attachment-alias"
    alias.symlink_to(directory, target_is_directory=True)
    location = CustodyLocation.from_dict(deposited.data["custody_evidence"])
    context[2].register_custody(deposited.job_id, replace(location, bundle_dir=str(alias)))
    registrations = context[2].custody_locations(deposited.job_id)
    with pytest.raises(ProviderFailure, match="requires --confirm"):
        context[2].unregister_custody(deposited.job_id, str(alias))
    assert context[2].custody_locations(deposited.job_id) == registrations
    assert context[2].unregister_custody(deposited.job_id, str(directory), confirm=True) == 2
    assert context[2].custody_locations(deposited.job_id) == ()
    assert verify_bundle(directory) == ()


@pytest.mark.parametrize("kind", ["missing", "invalid", "failed"])
def test_unregister_cli_allows_unavailable_or_failed_attachments_without_confirmation(context, tmp_path, capsys, kind):
    from ai_transcribe.cli import main
    assert transcribe(context).status.processing is Processing.SUCCEEDED
    cli = HoldCLI(tmp_path / "hold")
    if kind == "failed":
        cli.exit = ("deposit", 5)
    deposited = deposit_bundle(context[0].bundle_dir, custody=cli.config, custodian_runner=cli)
    directory = Path(deposited.data["bundle_dir"])
    if kind == "missing":
        shutil.rmtree(directory)
    elif kind == "invalid":
        (directory / "manifest.json").write_bytes(b"invalid manifest")
    before = {p.relative_to(directory): p.read_bytes() for p in directory.rglob("*") if p.is_file()}
    assert main(["custody", "unregister", str(deposited.job_id), str(directory)]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["operation"] == "custody unregister" and result["data"]["unregistered"] == 1
    assert before == {p.relative_to(directory): p.read_bytes() for p in directory.rglob("*") if p.is_file()}


@pytest.mark.parametrize("args", [[], ["invalid-job", "/srv/media/evidence"], ["--unknown"]])
def test_unregister_cli_labels_parse_and_identity_errors(capsys, args):
    from ai_transcribe.cli import main
    assert main(["custody", "unregister", *args]) != 0
    result = json.loads(capsys.readouterr().out)
    assert result["operation"] == "custody unregister" and result["status"]["processing"] == "failed"


def test_unregister_cli_matches_unresolvable_paths_by_spelling_and_labels_errors(context, tmp_path, capsys):
    from ai_transcribe.cli import main
    original = transcribe(context)
    assert original.status.processing is Processing.SUCCEEDED
    path = tmp_path / "loop"
    path.symlink_to(path)
    assert main(["custody", "unregister", str(original.job_id), str(path)]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["operation"] == "custody unregister"
    assert result["data"] == {"unregistered": 0, "bundle_dir": str(path)}
    assert main(["custody", "unregister", "job-invalid", str(path)]) != 0
    result = json.loads(capsys.readouterr().out)
    assert result["operation"] == "custody unregister" and result["status"]["processing"] == "failed"


