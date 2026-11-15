from concurrent.futures import ThreadPoolExecutor
import json
import pytest
from ai_transcribe.evidence import read_bytes
from ai_transcribe import cli, everyday
from ai_transcribe.convert import verify_conversion
from ai_transcribe.domain import EvidenceManifest, OpaqueId, Processing, Sha256
from ai_transcribe.evidence import verify_bundle
from ai_transcribe.inputs import output_directory
from support.provider_list import install_assets
from support.everyday import current, transcript


def test_everyday_local_cli_writes_verified_familiar_exports(command, tmp_path, capsys):
    argv, request, policy, store, tools, calls = command
    install_assets(policy, tmp_path, profile="cpu")
    assert cli.main(argv) == 0
    path, stderr = transcript(capsys)
    assert path.name == "transcript.md" and "$0.000000" in stderr
    assert calls["worker"] and not calls["http"]
    entry, bundle = current(path.parent)
    assert store.job_status(OpaqueId.parse(entry["job_id"])).status.processing is Processing.SUCCEEDED
    assert verify_bundle(bundle) == ()
    assert path.parent.name.endswith("[example-video]") and path.parent.parent.name == "example.invalid"
    expected = ("transcript.md", "segments.jsonl", "transcript-large-v3.md", "segments-large-v3.jsonl")
    for name in expected:
        assert (path.parent / name).exists()
        assert verify_conversion(bundle, path.parent / name) == ()
    assert read_bytes(path) == read_bytes(path.parent / "transcript-large-v3.md")
    assert read_bytes(path.parent / "segments.jsonl") == read_bytes(path.parent / "segments-large-v3.jsonl")
    assert json.loads(read_bytes(path.parent / "meta.json"))["title"] == "Example"
    usage = json.loads(read_bytes(path.parent / "usage.json"))
    assert usage["actual_cost_usd"] == 0 and usage["job_id"] == entry["job_id"]
    assert not (path.parent / "transcript.diff.md").exists()
    assert not (path.parent / "transcript.bundle.json").exists()


def test_cost_refusal_keeps_evidence_without_remote_dispatch(command, capsys):
    argv, _, _, _, tools, calls = command
    tools.duration = 600
    assert cli.main([*argv, "--model", "gpt-transcribe", "--max-cost", "0.01"]) == 4
    path, stderr = transcript(capsys)
    assert "cost-ceiling-exceeded" in stderr and not calls["http"]
    _, bundle = current(path.parent)
    assert verify_bundle(bundle) == ()


def test_concurrent_identical_commands_execute_one_job(command, tmp_path):
    argv, _, policy, _, tools, calls = command
    install_assets(policy, tmp_path, profile="cpu")
    args = cli._parse_args(argv)
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda _: cli.run_everyday(args), range(2)))
    assert results == [0, 0] and len(calls["worker"]) == 1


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


def test_source_lookup_never_reads_uncontained_record_artifacts(tmp_path, monkeypatch):
    from ai_transcribe.domain import Artifact, ErrorCode, EvidenceManifest, IdKind, OpaqueId, Producer, ProviderFailure, Status
    manifest = EvidenceManifest(OpaqueId.mint(IdKind.BUNDLE), OpaqueId.mint(IdKind.JOB), Producer("example", "1"),
                                Status(), records=(Artifact("records/../../outside.json", Sha256.of(b"example"), 7, "record"),))
    monkeypatch.setattr(everyday.disk, "open_directory", lambda *args, **kwargs: pytest.fail("uncontained path was opened"))
    with pytest.raises(ProviderFailure) as failure:
        everyday._artifact_bytes(tmp_path, manifest, manifest.records[0].path)
    assert failure.value.problem.code is ErrorCode.BUNDLE_INVALID


