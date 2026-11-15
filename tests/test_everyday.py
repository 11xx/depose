import pytest
from ai_transcribe.evidence import read_bytes
from ai_transcribe import cli, everyday
from ai_transcribe.domain import EvidenceManifest, OpaqueId, Sha256
from ai_transcribe.evidence import verify_bundle
from support.provider_list import install_assets
from support.everyday import current, transcript
import json
from ai_transcribe.inputs import output_directory
from concurrent.futures import ThreadPoolExecutor


def test_cost_refusal_keeps_evidence_without_remote_dispatch(command, capsys):
    argv, _, _, _, tools, calls = command
    tools.duration = 600
    assert cli.main([*argv, "--model", "gpt-transcribe", "--max-cost", "0.01"]) == 4
    path, stderr = transcript(capsys)
    assert "cost-ceiling-exceeded" in stderr and not calls["http"]
    _, bundle = current(path.parent)
    assert verify_bundle(bundle) == ()


def test_auth_and_preset_commands_do_not_acquire(command, capsys, monkeypatch):
    _, _, _, _, tools, calls = command
    monkeypatch.setattr(cli, "try_resolve_api_key", lambda *args: None)
    assert cli.main(["--check-auth"]) == 1
    assert "openai: missing" in capsys.readouterr().out
    assert cli.main(["--backend", "local", "--check-auth"]) == 0
    assert cli.main(["--list-presets"]) == 0
    assert "PRESETS" in capsys.readouterr().out
    assert not tools.argv and not calls["http"]


def test_cached_corrupt_bundle_refuses_without_new_inference(command, tmp_path, capsys):
    argv, _, policy, _, tools, calls = command
    install_assets(policy, tmp_path, profile="cpu")
    assert cli.main(argv) == 0
    path, _ = transcript(capsys)
    _, bundle = current(path.parent)
    artifact = next(a for a in EvidenceManifest.from_bytes(read_bytes(bundle / "manifest.json")).files
                    if a.role == "worker-output")
    (bundle / artifact.path).write_bytes(b"corrupt")
    assert cli.main(argv) == 1
    assert "bundle-invalid" in capsys.readouterr().err
    assert len(calls["worker"]) == 1 and not calls["http"]


def test_source_lookup_never_reads_uncontained_record_artifacts(tmp_path, monkeypatch):
    from ai_transcribe.domain import Artifact, ErrorCode, EvidenceManifest, IdKind, Producer, ProviderFailure, Status
    manifest = EvidenceManifest(OpaqueId.mint(IdKind.BUNDLE), OpaqueId.mint(IdKind.JOB), Producer("example", "1"),
                                Status(), records=(Artifact("records/../../outside.json", Sha256.of(b"example"), 7, "record"),))
    monkeypatch.setattr(everyday.disk, "open_directory", lambda *args, **kwargs: pytest.fail("uncontained path was opened"))
    with pytest.raises(ProviderFailure) as failure:
        everyday._artifact_bytes(tmp_path, manifest, manifest.records[0].path)
    assert failure.value.problem.code is ErrorCode.BUNDLE_INVALID


def test_concurrent_identical_commands_execute_one_job(command, tmp_path):
    argv, _, policy, _, tools, calls = command
    install_assets(policy, tmp_path, profile="cpu")
    args = cli._parse_args(argv)
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda _: cli.run_everyday(args), range(2)))
    assert results == [0, 0] and len(calls["worker"]) == 1


def test_unattempted_submission_resumes_safely_from_output_index(command, tmp_path, capsys):
    argv, _, policy, store, tools, calls = command
    install_assets(policy, tmp_path, profile="cpu")
    from ai_transcribe.inputs import inspect_source
    from ai_transcribe.provider import submit
    args = cli._parse_args(argv)
    source, info, metadata = inspect_source(args.source, args.info_json, tools)
    directory = output_directory(args.output_dir, metadata)
    bundle = directory / "runs" / "run-example" / "evidence"
    request = everyday._request(args, source, info, bundle)
    submitted = submit(request, store=store)
    entry = {"job_id":str(submitted.job_id), "bundle":"runs/run-example/evidence",
             "request_sha256":everyday._signature(request)}
    bundle.parent.mkdir(parents=True)
    (directory / "current.json").write_text(json.dumps(entry))
    assert cli.main(argv) == 0
    path, _ = transcript(capsys)
    assert current(path.parent)[0]["job_id"] == str(submitted.job_id)
    assert len(calls["worker"]) == 1 and verify_bundle(bundle) == ()
