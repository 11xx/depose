from dataclasses import replace
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import io
import json
import re
import sys

import httpx
import pytest

from ai_transcribe.evidence import read_bytes
from ai_transcribe import cli, everyday
from ai_transcribe.cloud import HTTPResponse
from ai_transcribe.convert import verify_conversion
from ai_transcribe.surface import ProvideRequest
from ai_transcribe.domain import EvidenceManifest, OpaqueId, Processing, Sha256
from ai_transcribe.evidence import verify_bundle
from ai_transcribe.inputs import output_directory
from test_media_stages import FakeTools
from test_provider_list import install_assets
from test_provider_surface import context, fake_worker, records


@pytest.fixture
def command(context, tmp_path, monkeypatch):
    request, policy, store = context
    calls = {"worker": [], "http": []}
    tools = FakeTools(duration=1)
    def worker(*args, **options):
        calls["worker"].append(options)
        return fake_worker(*args, **options)
    def transport(payload):
        calls["http"].append(payload)
        return HTTPResponse(200, b'{"text":"A different example","usage":{"cost":0.001}}')
    def execute(args):
        return everyday.run(args, store=store, policy=policy, runner=tools, worker=worker, http_transport=transport)
    monkeypatch.setattr(cli, "run_everyday", execute)
    argv = [request.source, "--output-dir", str(tmp_path / "output")]
    return argv, request, policy, store, tools, calls


def current(path):
    entry = json.loads(read_bytes(path / "current.json"))
    return entry, path / entry["bundle"]


def tree(path):
    return {str(p.relative_to(path)): p.read_bytes() for p in path.rglob("*") if p.is_file()}


def transcript(capsys):
    captured = capsys.readouterr()
    return Path(captured.out.strip().splitlines()[-1]), captured.err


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


def test_local_worker_that_exits_without_output_reports_its_typed_problem(context, tmp_path, monkeypatch, capsys):
    # Rejects a render that derives suppliers from the failed pass's missing route and ends in a traceback.
    request, policy, store = context
    install_assets(policy, tmp_path, profile="cpu")
    monkeypatch.setattr(cli, "run_everyday", lambda args: everyday.run(
        args, store=store, policy=policy, runner=FakeTools(duration=1), worker=lambda *args, **options: 1))
    assert cli.main([request.source, "--output-dir", str(tmp_path / "output"), "--backend", "local"]) == 4
    assert "ai-transcribe: worker-start-failed: Local worker produced no start evidence" in capsys.readouterr().err


def test_everyday_also_renders_recorded_diff_and_shared_lineage(command, tmp_path, capsys):
    argv, request, policy, store, tools, calls = command
    tools.duration = 121
    install_assets(policy, tmp_path, profile="cpu")
    assert cli.main([*argv, "--also", "openai:gpt-transcribe"]) == 0
    path, stderr = transcript(capsys)
    _, bundle = current(path.parent)
    inventory = next(r for r in records(bundle) if r.kind == "transcription-passes")
    passes = inventory.data["passes"]
    assert len(passes) == 2 and len({p["source_plan_id"] for p in passes}) == 1
    assert len({p["segmentation_id"] for p in passes}) == 1
    assert len(calls["worker"]) == 1 and len(calls["http"]) == 2
    assert "$0.002000" in stderr
    diff = path.parent / "transcript.diff.md"
    assert "word agreement" in read_bytes(diff).decode("utf-8") and "different" in read_bytes(diff).decode("utf-8")
    assert verify_conversion(bundle, diff) == ()
    assert (path.parent / "transcript-gpt-transcribe.md").exists()
    assert (path.parent / "segments-gpt-transcribe.jsonl").exists()


def test_reuse_rerender_and_force_keep_old_jobs_and_exports(command, tmp_path, capsys, monkeypatch):
    argv, request, policy, store, tools, calls = command
    install_assets(policy, tmp_path, profile="cpu")
    assert cli.main(argv) == 0
    path, _ = transcript(capsys)
    first, first_bundle = current(path.parent)
    retained = tree(first_bundle.parent)
    path.unlink()
    assert cli.main(argv) == 0
    path, stderr = transcript(capsys)
    assert "Task cost: $0 (reused job)" in stderr and len(calls["worker"]) == 1
    tools.argv.clear()
    before = read_bytes(path)
    for output in path.parent.glob("transcript*.md"):
        output.unlink()
    monkeypatch.setattr(everyday, "try_resolve_api_key", lambda *args: pytest.fail("render resolved credentials"))
    assert cli.main(["--render-only", str(path.parent)]) == 0
    assert transcript(capsys)[0] == path
    assert read_bytes(path) == before and not tools.argv and len(calls["worker"]) == 1
    assert cli.main([*argv, "--force"]) == 0
    path, _ = transcript(capsys)
    second, second_bundle = current(path.parent)
    assert second["job_id"] != first["job_id"] and second_bundle != first_bundle
    assert verify_bundle(first_bundle) == verify_bundle(second_bundle) == ()
    assert all((first_bundle.parent / name).read_bytes() == body for name, body in retained.items())
    assert len(calls["worker"]) == 2


def test_later_runs_add_exports_without_clobbering_the_primary(command, tmp_path, capsys):
    """A later run adds its own per-pass files; transcript.md stays the first run's until --primary."""
    argv, request, policy, store, tools, calls = command
    install_assets(policy, tmp_path, profile="cpu")
    assert cli.main(argv) == 0
    path, _ = transcript(capsys)
    directory = path.parent
    primary, usage = read_bytes(path), read_bytes(directory / "usage.json")
    local = read_bytes(directory / "transcript-large-v3.md")
    assert cli.main([*argv, "--model", "openai:gpt-transcribe"]) == 0
    added, _ = transcript(capsys)
    assert added == directory / "transcript-gpt-transcribe.md" and b"different" in read_bytes(added)
    assert read_bytes(path) == primary and read_bytes(directory / "usage.json") == usage
    assert read_bytes(directory / "transcript-large-v3.md") == local
    assert cli.main([*argv, "--force"]) == 0
    repeated, _ = transcript(capsys)
    _, bundle = current(directory)
    assert repeated.name == f"transcript-large-v3-{bundle.parent.name[4:12]}.md"
    assert read_bytes(directory / "transcript-large-v3.md") == local and read_bytes(path) == primary
    assert cli.main([*argv, "--model", "openai:gpt-transcribe", "--primary"]) == 0
    assert transcript(capsys)[0] == path and b"different" in read_bytes(path)
    index = json.loads(read_bytes(directory / "exports.json"))
    for name in index["files"]:
        (directory / name).unlink()
    assert cli.main(["--render-only", str(directory)]) == 0
    assert transcript(capsys)[0] == path and b"different" in read_bytes(path)
    assert all((directory / name).exists() for name in index["files"])
    assert read_bytes(directory / "transcript-large-v3.md") == local


def test_cloud_fallback_uses_mock_http_and_reports_job_cost(command, capsys, monkeypatch):
    argv, request, policy, store, tools, calls = command
    requests = []
    monkeypatch.setenv("AI_TRANSCRIBE_OPENROUTER_API_KEY", "example-test-key")
    from ai_transcribe.cloud import HTTPTransport
    monkeypatch.setattr("ai_transcribe.surface.HTTPTransport", HTTPTransport)
    real_client = httpx.Client
    def handler(request):
        requests.append(request)
        assert request.headers["Authorization"] == "Bearer example-test-key"
        assert json.loads(request.content)["model"] == "microsoft/mai-transcribe-2"
        return httpx.Response(200, stream=httpx.ByteStream(b'{"text":"HTTP example","usage":{"cost":0.003}}'))
    monkeypatch.setattr(httpx, "Client", lambda **kwargs: real_client(transport=httpx.MockTransport(handler), **kwargs))
    monkeypatch.setattr(cli, "run_everyday", lambda args: everyday.run(args, store=store, policy=policy, runner=tools,
                                                                    worker=fake_worker))
    assert cli.main(argv) == 0
    path, stderr = transcript(capsys)
    _, bundle = current(path.parent)
    manifest = EvidenceManifest.from_bytes(read_bytes(bundle / "manifest.json"))
    assert len(requests) == 1 and "$0.003000" in stderr
    assert manifest.fallbacks[0].reason.code.value == "engine-not-installed"
    assert verify_conversion(bundle, path) == ()


class TerminalStream(io.StringIO):
    def isatty(self):
        return True


PROGRESS = ("Phase:", "Chunk ")
CHUNKED_CLOUD = ["--model", "openai:gpt-transcribe", "--chunk-seconds", "2"]


def test_terminal_stderr_shows_each_phase_and_cloud_chunk_as_it_starts(command, capsys, monkeypatch):
    """A terminal sees phases and chunk n/N with its route live, not silence until the summary."""
    argv, _, policy, store, tools, _ = command
    tools.duration = 5
    stream, at_request = TerminalStream(), []
    def transport(payload):
        at_request.append(stream.getvalue().splitlines()[-1])
        return HTTPResponse(200, b'{"text":"A different example","usage":{"cost":0.001}}')
    monkeypatch.setattr(cli, "run_everyday", lambda args: everyday.run(args, store=store, policy=policy, runner=tools,
                                                                    worker=fake_worker, http_transport=transport))
    monkeypatch.setattr(sys, "stderr", stream)
    assert cli.main([*argv, *CHUNKED_CLOUD]) == 0
    route = "openai:gpt-transcribe"
    assert at_request == [f"Chunk 1/2: {route}", f"Chunk 2/2: {route}"]
    lines = stream.getvalue().splitlines()
    assert [line for line in lines if line.startswith(PROGRESS)] == ["Phase: acquire", "Phase: prepare",
        f"Phase: transcribe {route}", *at_request, "Phase: reconcile", "Phase: publish", "Phase: export"]
    assert lines.index("Phase: export") < next(i for i, line in enumerate(lines) if line.startswith("Routes tried:"))


def test_redirected_stderr_adds_nothing_and_stdout_matches_a_terminal_run(command, tmp_path, capsys, monkeypatch):
    """Progress is terminal-only stderr: redirected stderr and stdout never carry it."""
    argv, _, _, _, tools, _ = command
    tools.duration = 5
    runs = []
    for name, stream in (("terminal", TerminalStream()), ("redirected", io.StringIO())):
        root = tmp_path / name
        with monkeypatch.context() as patched:
            patched.setattr(sys, "stderr", stream)
            assert cli.main([argv[0], "--output-dir", str(root), *CHUNKED_CLOUD]) == 0
        out = capsys.readouterr().out
        runs.append((out.replace(str(root), "ROOT"), re.sub(r"job-[0-9a-f]+", "JOB", stream.getvalue()).splitlines(),
                     read_bytes(Path(out.splitlines()[-1]))))
    (terminal_out, terminal_err, terminal_md), (redirected_out, redirected_err, redirected_md) = runs
    assert redirected_out == terminal_out and redirected_md == terminal_md
    assert any(line.startswith(PROGRESS) for line in terminal_err)
    assert redirected_err == [line for line in terminal_err if not line.startswith(PROGRESS)]


def test_failing_progress_output_leaves_the_job_outcome_unchanged(command, capsys, monkeypatch):
    """A progress write that raises must not fail the job or the export."""
    argv, _, _, _, tools, _ = command
    tools.duration = 5
    def broken(phase, **detail):
        raise OSError("terminal closed")
    monkeypatch.setattr(everyday, "_progress", broken)
    monkeypatch.setattr(sys, "stderr", TerminalStream())
    assert cli.main([*argv, *CHUNKED_CLOUD]) == 0
    path, _ = transcript(capsys)
    _, bundle = current(path.parent)
    manifest = EvidenceManifest.from_bytes(read_bytes(bundle / "manifest.json"))
    assert manifest.status.processing is Processing.SUCCEEDED and verify_bundle(bundle) == ()


@pytest.mark.parametrize("flags", [["--prompt", "Example"], ["--keyword", "TERM"],
    ["--language", "en", "--language", "pt"]])
def test_unsupported_explicit_flags_are_typed_before_acquisition(command, flags, capsys):
    argv, _, _, _, tools, calls = command
    assert cli.main([*argv, "--model", "openrouter:microsoft/mai-transcribe-2", *flags]) == 2
    assert "invalid-request" in capsys.readouterr().err
    assert not tools.argv and not calls["worker"] and not calls["http"]


def test_cost_refusal_keeps_evidence_without_remote_dispatch(command, capsys):
    argv, _, _, _, tools, calls = command
    tools.duration = 600
    assert cli.main([*argv, "--model", "gpt-transcribe", "--max-cost", "0.01"]) == 4
    path, stderr = transcript(capsys)
    assert "cost-ceiling-exceeded" in stderr and not calls["http"]
    _, bundle = current(path.parent)
    assert verify_bundle(bundle) == ()


def test_use_case_runs_its_designated_cloud_model_instead_of_the_local_route(command, tmp_path, capsys):
    # Rejects `--for tech` that still transcribes with the eligible local route first.
    argv, _, policy, store, tools, calls = command
    install_assets(policy, tmp_path, profile="cpu")
    assert cli.main([*argv, "--preset", "cheap", "--for", "tech"]) == 0
    path, _ = transcript(capsys)
    assert calls["http"] and not calls["worker"]
    entry, bundle = current(path.parent)
    request = store.job_status(OpaqueId.parse(entry["job_id"])).submission.request
    assert request["use_case"] == "technical" and request["preset"] is None
    plan = next(r for r in records(bundle) if r.kind == "route-plan").data
    assert [route["route"]["id"] for route in plan["routes"]] == ["openrouter:microsoft/mai-transcribe-2"]


def test_use_case_refusals_are_typed_and_never_substitute(command, tmp_path, capsys):
    # Rejects a `--for` request served by another model when its designated model is refused.
    argv, _, policy, _, tools, calls = command
    install_assets(policy, tmp_path, profile="cpu")
    assert cli.main([*argv, "--for", "tech", "--model", "openai:gpt-transcribe"]) == 2
    assert "invalid-request" in capsys.readouterr().err and not tools.argv
    tools.duration = 600
    assert cli.main([*argv, "--for", "tech", "--max-cost", "0.01"]) == 4
    _, stderr = transcript(capsys)
    assert "cost-ceiling-exceeded" in stderr and not calls["http"] and not calls["worker"]


def test_use_case_job_stored_with_a_preset_is_not_reused(command, monkeypatch, capsys):
    # Rejects reusing a job whose stored request ranked the use case inside the default preset.
    argv, _, _, _, _, calls = command
    original = everyday._request
    with monkeypatch.context() as legacy:
        legacy.setattr(everyday, "_request", lambda args, *rest: replace(original(args, *rest), preset=args.preset))
        assert cli.main([*argv, "--for", "tech"]) == 0
    first, _ = current(transcript(capsys)[0].parent)
    assert cli.main([*argv, "--for", "tech"]) == 0
    path, stderr = transcript(capsys)
    assert current(path.parent)[0]["job_id"] != first["job_id"] and "reused job" not in stderr
    assert len(calls["http"]) == 2


def test_saved_request_that_no_longer_validates_is_not_reusable(command, monkeypatch, capsys):
    # Rejects a rerun that fails because the directory's prior job no longer validates.
    argv, _, _, _, _, calls = command
    assert cli.main([*argv, "--for", "readable", "--keyword", "TERM"]) == 0
    first, _ = current(transcript(capsys)[0].parent)
    from ai_transcribe import catalog
    monkeypatch.setattr(catalog, "use_case_route", lambda use_case: "openrouter:microsoft/mai-transcribe-2")
    assert cli.main([*argv, "--model", "openai:gpt-transcribe", "--keyword", "TERM"]) == 0
    path, stderr = transcript(capsys)
    assert current(path.parent)[0]["job_id"] != first["job_id"] and len(calls["http"]) == 2


def test_v1_directory_and_render_input_are_untouched(command, capsys):
    argv, request, _, _, tools, calls = command
    base = Path(argv[-1])
    metadata = json.loads(read_bytes(Path(request.info_json)))
    metadata["timestamp"] = Path(request.source).stat().st_mtime
    directory = output_directory(base, metadata)
    directory.mkdir(parents=True)
    (directory / "transcript.bundle.json").write_bytes(b"do not parse")
    (directory / "transcript.md").write_bytes(b"original")
    before = tree(directory)
    assert cli.main([*argv, "--force"]) == 1
    assert tree(directory) == before and not tools.argv and not calls["worker"] and not calls["http"]
    assert "publication-conflict" in capsys.readouterr().err
    assert cli.main(["--render-only", str(directory / "transcript.bundle.json")]) == 2
    assert tree(directory) == before


def test_keep_temp_media_retains_pcm_without_keeping_source(command, tmp_path, capsys):
    argv, _, policy, _, tools, _ = command
    tools.codec = "aac"
    install_assets(policy, tmp_path, profile="cpu")
    assert cli.main([*argv, "--keep-temp-media"]) == 0
    path, _ = transcript(capsys)
    _, bundle = current(path.parent)
    manifest = EvidenceManifest.from_bytes(read_bytes(bundle / "manifest.json"))
    assert "reference-pcm" in {a.role for a in manifest.files}
    assert not {"acquired-media", "retained-audio"} & {a.role for a in manifest.files}


def test_default_non_opus_input_cites_prepared_and_observed_source_digest(command, tmp_path, capsys):
    argv, request, policy, _, tools, _ = command
    tools.codec = "aac"
    install_assets(policy, tmp_path, profile="cpu")
    assert cli.main(argv) == 0
    path, _ = transcript(capsys)
    _, bundle = current(path.parent)
    manifest = EvidenceManifest.from_bytes(read_bytes(bundle / "manifest.json"))
    assert "acquired-media" not in {a.role for a in manifest.files}
    assert "reference-pcm" not in {a.role for a in manifest.files}
    assert "retained-audio" not in {a.role for a in manifest.files}
    acquired = next(r for r in records(bundle) if r.kind == "acquisition")
    assert acquired.data["observation"]["content"]["sha256"] == str(Sha256.of(read_bytes(Path(request.source))))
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


def test_url_acquisition_identity_is_retained_without_native_audio(command, capsys, monkeypatch):
    argv, request, policy, store, _, calls = command
    from test_media_stages import audio_format
    metadata = {"id": "VIDEO_ID", "title": "Example recording", "upload_date": "20260102",
                "uploader": "Example channel", "webpage_url": "https://example.invalid/watch/VIDEO_ID"}
    class URLTools(FakeTools):
        def __call__(self, argv):
            result = super().__call__(argv)
            if argv[0] == "yt-dlp" and "--dump-single-json" in argv:
                result.stdout = json.dumps({**metadata, "formats": self.formats}).encode()
            return result
    tools = URLTools(duration=1)
    tools.actual_override = metadata
    monkeypatch.setattr(cli, "run_everyday", lambda args: everyday.run(args, store=store, policy=policy, runner=tools,
        worker=fake_worker, http_transport=lambda payload: HTTPResponse(200, b'{"text":"URL example"}')))
    assert cli.main([metadata["webpage_url"], *argv[1:]]) == 0
    path, _ = transcript(capsys)
    assert path.parent.name == "Example channel __ 2026-01-02 __ Example recording [VIDEO_ID]"
    _, bundle = current(path.parent)
    manifest = EvidenceManifest.from_bytes(read_bytes(bundle / "manifest.json"))
    assert not {"retained-audio", "acquired-media"} & {a.role for a in manifest.files}
    acquired = next(r for r in records(bundle) if r.kind == "acquisition")
    assert acquired.data["observation"]["content"]["sha256"] == str(Sha256.of(tools.download_bytes))
    assert len([args for args in tools.argv if "--write-info-json" in args]) == 1
    assert verify_bundle(bundle) == ()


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


def test_everyday_subprocess_runs_owned_fake_engine_and_exports_without_gpu(tmp_path, command_timeout):
    import subprocess
    import sys
    from test_provider_surface import subprocess_assets
    env, source, info = subprocess_assets(tmp_path, False)
    command = [sys.executable, "-m", "ai_transcribe", str(source), "--info-json", str(info),
               "--model", "faster-whisper:large-v3", "--profile", "cpu", "--offline"]
    result = subprocess.run(command, env=env, capture_output=True, timeout=command_timeout)
    assert result.returncode == 0, result.stderr.decode()
    path = Path(result.stdout.decode().strip())
    _, bundle = current(path.parent)
    assert "Example" in read_bytes(path).decode("utf-8") and b"Task cost: $0.000000" in result.stderr
    assert verify_bundle(bundle) == verify_conversion(bundle, path) == ()
    rerender = subprocess.run([sys.executable, "-m", "ai_transcribe", "--render-only", str(bundle / "manifest.json")],
                             env=env, capture_output=True, timeout=command_timeout)
    assert rerender.returncode == 0 and rerender.stdout == result.stdout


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


def test_default_root_avoids_v1_directories_and_preserves_explicit_root(command, tmp_path, capsys, monkeypatch):
    argv, request, policy, _, tools, calls = command
    install_assets(policy, tmp_path, profile="cpu")
    data = tmp_path / "xdg-data"
    monkeypatch.setenv("XDG_DATA_HOME", str(data))
    metadata = json.loads(read_bytes(Path(request.info_json)))
    metadata["timestamp"] = Path(request.source).stat().st_mtime
    old_directory = output_directory(data / "ai-transcribe", metadata)
    old_directory.mkdir(parents=True)
    (old_directory / "transcript.bundle.json").write_bytes(b"unread v1 bundle")
    (old_directory / "transcript.md").write_bytes(b"retained v1 transcript")
    original = tree(old_directory)
    assert cli.main([request.source]) == 0
    path, _ = transcript(capsys)
    assert path.parent == output_directory(data / "ai-transcribe" / "transcripts", metadata)
    assert tree(old_directory) == original
    assert len(calls["worker"]) == 1 and not calls["http"]
    assert cli.main([request.source, "--render-only"]) == 0
    assert transcript(capsys)[0] == path
    assert tree(old_directory) == original and len(calls["worker"]) == 1
    assert cli.main(argv) == 0
    explicit_path, _ = transcript(capsys)
    assert explicit_path.parent == output_directory(Path(argv[-1]), metadata)
    assert tree(old_directory) == original


def test_default_root_uses_xdg_data_fallback(monkeypatch):
    monkeypatch.delenv("XDG_DATA_HOME", raising=False)
    assert cli._parse_args([]).output_dir.expanduser() == Path.home() / ".local/share/ai-transcribe/transcripts"


@pytest.mark.parametrize("source_form", ["media", "file-uri", "info-json", "explicit-info", "deleted-media"])
def test_render_only_original_local_source_is_offline(command, tmp_path, capsys, monkeypatch, source_form):
    import socket
    import subprocess
    argv, request, policy, _, tools, calls = command
    install_assets(policy, tmp_path, profile="cpu")
    assert cli.main(argv) == 0
    path, _ = transcript(capsys)
    expected = read_bytes(path)
    source = request.source
    options = []
    if source_form == "file-uri":
        source = Path(source).as_uri()
    elif source_form == "info-json":
        source = request.info_json
    elif source_form == "explicit-info":
        options = ["--info-json", request.info_json]
    elif source_form == "deleted-media":
        Path(source).unlink()
    tools.argv.clear()
    path.unlink()
    def forbidden(*args, **kwargs):
        pytest.fail("render-only reached an external operation")
    monkeypatch.setattr(socket, "socket", forbidden)
    monkeypatch.setattr(subprocess, "Popen", forbidden)
    monkeypatch.setattr(everyday, "try_resolve_api_key", forbidden)
    monkeypatch.setattr(everyday, "JobStore", forbidden)
    assert cli.main([source, "--render-only", *argv[1:], *options]) == 0
    rendered, stderr = transcript(capsys)
    assert rendered == path and read_bytes(rendered) == expected
    assert "Task cost: $0" in stderr
    assert not tools.argv and len(calls["worker"]) == 1 and not calls["http"]


def test_render_only_local_path_hash_is_independent_of_media_presence(command, tmp_path, capsys):
    argv, _, policy, _, tools, calls = command
    install_assets(policy, tmp_path, profile="cpu")
    source = tmp_path / "without-sidecar.webm"
    source.write_bytes(b"example")
    assert cli.main([str(source), *argv[1:]]) == 0
    path, _ = transcript(capsys)
    source.unlink()
    tools.argv.clear()
    assert cli.main([str(source), "--render-only", *argv[1:]]) == 0
    assert transcript(capsys)[0] == path
    assert not tools.argv and len(calls["worker"]) == 1


@pytest.mark.parametrize("source", ["https://www.youtube.com/watch?v=VIDEO_ID&t=10", "https://youtu.be/VIDEO_ID",
                                      "https://www.youtube.com/shorts/VIDEO_ID", "https://example.invalid/player?clip=EXAMPLE"])
def test_render_only_url_restores_files_without_network(command, capsys, monkeypatch, source):
    import socket
    import subprocess
    argv, _, policy, store, _, _ = command
    metadata = {"id":"VIDEO_ID", "title":"Example", "uploader":"Example channel", "upload_date":"20260102",
                "webpage_url":"https://example.invalid/canonical/VIDEO_ID"}
    original = "https://example.invalid/player?clip=EXAMPLE"
    class URLTools(FakeTools):
        def __call__(self, args):
            result = super().__call__(args)
            if args[0] == "yt-dlp" and "--dump-single-json" in args:
                result.stdout = json.dumps({**metadata, "formats":self.formats}).encode()
            return result
    tools = URLTools(duration=1)
    tools.actual_override = metadata
    monkeypatch.setattr(cli, "run_everyday", lambda args: everyday.run(args, store=store, policy=policy, runner=tools,
        worker=fake_worker, http_transport=lambda payload: HTTPResponse(200, b'{"text":"Example"}')))
    assert cli.main([original, *argv[1:]]) == 0
    path, _ = transcript(capsys)
    expected = read_bytes(path)
    path.unlink()
    tools.argv.clear()
    def forbidden(*args, **kwargs):
        pytest.fail("render-only reached the network, credentials or a subprocess")
    monkeypatch.setattr(socket, "socket", forbidden)
    monkeypatch.setattr(subprocess, "Popen", forbidden)
    monkeypatch.setattr(everyday, "try_resolve_api_key", forbidden)
    monkeypatch.setattr(everyday, "JobStore", forbidden)
    assert cli.main([source, "--render-only", *argv[1:]]) == 0
    rendered, stderr = transcript(capsys)
    assert rendered == path and read_bytes(path) == expected and "Task cost: $0" in stderr
    assert not tools.argv


def test_render_only_source_reports_ambiguous_and_missing_candidates(command, tmp_path, capsys, monkeypatch):
    import shutil
    from ai_transcribe.domain import ErrorCode, ProviderFailure
    argv, request, policy, _, tools, calls = command
    install_assets(policy, tmp_path, profile="cpu")
    assert cli.main(argv) == 0
    path, _ = transcript(capsys)
    root = Path(argv[-1])
    duplicate = path.parent.with_name("Another title [example-video]")
    shutil.copytree(path.parent, duplicate)
    before = tree(root)
    tools.argv.clear()
    with pytest.raises(ProviderFailure) as failure:
        everyday._resolve_render_source(request.source, root, None)
    problem = failure.value.problem
    assert problem.code is ErrorCode.INVALID_REQUEST
    assert problem.recovery[0].operation == "render-only"
    assert set(problem.recovery[0].arguments["candidates"]) == {str(path.parent), str(duplicate)}
    assert cli.main([request.source, "--render-only", *argv[1:]]) == 2
    stderr = capsys.readouterr().err
    assert "invalid-request" in stderr and str(path.parent) in stderr and str(duplicate) in stderr
    assert cli.main(["https://youtu.be/MISSING_ID", "--render-only", *argv[1:]]) == 2
    stderr = capsys.readouterr().err
    assert "Candidates: none" in stderr and str(path.parent) in stderr and str(duplicate) in stderr
    assert tree(root) == before and not tools.argv and len(calls["worker"]) == 1


def test_render_only_missing_root_creates_no_storage(command, tmp_path, capsys):
    _, _, _, _, tools, calls = command
    root = tmp_path / "missing-output"
    assert cli.main(["https://youtu.be/MISSING_ID", "--render-only", "--output-dir", str(root)]) == 2
    assert "invalid-request" in capsys.readouterr().err
    assert not root.exists() and not tools.argv and not calls["worker"] and not calls["http"]


def test_source_lookup_never_reads_uncontained_record_artifacts(tmp_path, monkeypatch):
    from ai_transcribe.domain import Artifact, ErrorCode, EvidenceManifest, IdKind, OpaqueId, Producer, ProviderFailure, Status
    manifest = EvidenceManifest(OpaqueId.mint(IdKind.BUNDLE), OpaqueId.mint(IdKind.JOB), Producer("example", "1"),
                                Status(), records=(Artifact("records/../../outside.json", Sha256.of(b"example"), 7, "record"),))
    monkeypatch.setattr(everyday.disk, "open_directory", lambda *args, **kwargs: pytest.fail("uncontained path was opened"))
    with pytest.raises(ProviderFailure) as failure:
        everyday._artifact_bytes(tmp_path, manifest, manifest.records[0].path)
    assert failure.value.problem.code is ErrorCode.BUNDLE_INVALID


def test_everyday_reports_retries_fallback_exact_cost_and_reuse(context, tmp_path, monkeypatch, capsys):
    from ai_transcribe import catalog
    request, policy, store = context
    models = ("microsoft/mai-transcribe-2", "mistralai/voxtral-mini-transcribe")
    rows = tuple(next(row for row in catalog.cloud_candidates() if row.model == model) for model in models)
    monkeypatch.setattr(catalog, "PRESETS", {**catalog.PRESETS,
        "balanced": replace(catalog.PRESETS["balanced"], candidates=rows)})
    monkeypatch.setattr("ai_transcribe.cloud.time.sleep", lambda _: None)
    calls = []
    def transport(payload):
        model = json.loads(payload.body)["model"]
        calls.append(model)
        if model == models[0]:
            return HTTPResponse(429, b'{"error":{"message":"unavailable"}}', headers={"Retry-After": "2"})
        return HTTPResponse(200, b'{"text":"Example", "usage":{"cost":0.000123456789}}')
    def execute(args):
        return everyday.run(args, store=store, policy=policy, runner=FakeTools(duration=1), http_transport=transport)
    monkeypatch.setattr(cli, "run_everyday", execute)
    argv = [request.source, "--output-dir", str(tmp_path / "output"), "--prefer", "cloud", "--no-fallback",
            "--cloud-retry-rate-limit-max-attempts", "3", "--cloud-pacing-max-interval-seconds", "0"]
    assert cli.main(argv) == 0
    path, stderr = transcript(capsys)
    assert calls == [models[0]] * 3 + [models[1]]
    assert f"Routes tried: openrouter:{models[0]} -> openrouter:{models[1]}" in stderr
    assert f"Final routes: openrouter:{models[1]}" in stderr
    assert "Cloud retries: 2; recorded waits: 4s" in stderr and "2s (retry-after)" in stderr
    assert "Reported cost subtotal: $0.000123456789 (incomplete)" in stderr and "3 failed requests assumed unbilled; reservations retained" in stderr
    usage = json.loads(read_bytes(path.parent / "usage.json"))
    report = usage["route_report"]
    assert report["routes_tried"] == [f"openrouter:{model}" for model in models]
    assert report["final_routes"] == [f"openrouter:{models[1]}"]
    assert report["retry_count"] == 2 and report["wait_seconds"] == 4
    assert report["actual_cost_usd"] is usage["total_cost"] is None
    assert report["reported_cost_subtotal_usd"] == .000123456789
    assert report["reserved_unconfirmed_cost_usd"] > 0
    assert len(report["waits"]) == 2 and report["waits"][0]["chunk"] == "chunk-1"
    _, bundle = current(path.parent)
    assert verify_bundle(bundle) == ()
    assert cli.main(argv) == 0
    _, stderr = transcript(capsys)
    assert len(calls) == 4
    assert "Recorded job cost: unavailable" in stderr and "Task cost: $0 (reused job)" in stderr
    assert "Cloud retries: 2; recorded waits: 4s" in stderr


def test_everyday_reports_unknown_cost_without_presenting_estimate_as_reported(context, tmp_path, monkeypatch, capsys):
    request, policy, store = context
    def execute(args):
        return everyday.run(args, store=store, policy=policy, runner=FakeTools(duration=1),
                            http_transport=lambda _: HTTPResponse(200, b'{"text":"Example"}'))
    monkeypatch.setattr(cli, "run_everyday", execute)
    assert cli.main([request.source, "--output-dir", str(tmp_path / "output"), "--model", "openai:gpt-transcribe"]) == 0
    path, stderr = transcript(capsys)
    assert "reported cost unavailable" in stderr
    report = json.loads(read_bytes(path.parent / "usage.json"))["route_report"]
    assert report["actual_cost_usd"] is None and report["retry_count"] == 0
    assert report["routes_tried"] == report["final_routes"] == ["openai:gpt-transcribe"]



def test_everyday_reports_known_subtotal_when_a_chunk_cost_is_missing(context, tmp_path, monkeypatch, capsys):
    request, policy, store = context
    calls = []
    def transport(payload):
        calls.append(payload)
        return HTTPResponse(200, b'{"text":"Example", "usage":{"cost":0.000123456789}}' if len(calls) == 1 else b'{"text":"Example"}')
    def execute(args):
        return everyday.run(args, store=store, policy=policy, runner=FakeTools(duration=121), http_transport=transport)
    monkeypatch.setattr(cli, "run_everyday", execute)
    assert cli.main([request.source, "--output-dir", str(tmp_path / "output"), "--model", "openai:gpt-transcribe"]) == 0
    path, stderr = transcript(capsys)
    assert len(calls) == 2
    assert "Reported cost subtotal: $0.000123456789 (incomplete)" in stderr
    assert "reported cost unavailable" in stderr
    report = json.loads(read_bytes(path.parent / "usage.json"))["route_report"]
    assert report["reported_cost_subtotal_usd"] == .000123456789 and report["actual_cost_usd"] is None


def test_retry_settings_and_flags_preserve_job_reuse(command, capsys):
    from ai_transcribe.settings import settings_path
    argv, request, policy, store, tools, calls = command
    path = settings_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('[cloud]\nretry_max_attempts = 2\nretry_job_max_wait_seconds = 12')
    args = [*argv, "--model", "openai:gpt-transcribe"]
    assert cli.main(args) == 0
    output, _ = transcript(capsys)
    first, _ = current(output.parent)
    frozen = store.job_status(OpaqueId.parse(first["job_id"])).submission.request
    assert frozen["cloud_retry"]["retry_max_attempts"] == 2
    path.write_text('[cloud]\nretry_max_attempts = 4\nretry_job_max_wait_seconds = 6')
    assert cli.main([*args, "--cloud-retry-max-attempts", "5", "--cloud-retry-job-max-wait-seconds", "3"]) == 0
    output, stderr = transcript(capsys)
    assert current(output.parent)[0]["job_id"] == first["job_id"] and len(calls["http"]) == 1
    assert "Task cost: $0 (reused job)" in stderr
    assert store.job_status(OpaqueId.parse(first["job_id"])).submission.request == frozen


@pytest.mark.parametrize("change_source", [False, True])
def test_retry_aware_signature_from_existing_job_is_reused(command, monkeypatch, capsys, change_source):
    from ai_transcribe import cloud_retry
    argv, request, policy, store, tools, calls = command
    args = [*argv, "--model", "openai:gpt-transcribe"]
    original = everyday._signature
    defaults = cloud_retry.DEFAULTS
    with monkeypatch.context() as legacy:
        legacy.setattr(cloud_retry, "DEFAULTS", {key: value for key, value in defaults.items() if key != "retry_job_max_wait_seconds"})
        legacy.setattr(everyday, "_signature", lambda request: everyday._signature_value(request.to_dict()))
        assert cli.main(args) == 0
    output, _ = transcript(capsys)
    first, _ = current(output.parent)
    frozen = store.job_status(OpaqueId.parse(first["job_id"])).submission.request
    assert "retry_job_max_wait_seconds" not in frozen["cloud_retry"]
    assert first["request_sha256"] != original(ProvideRequest.from_dict(frozen))
    if change_source:
        Path(request.source).write_bytes(b"Different example container")
    assert cli.main([*args, "--cloud-retry-max-attempts", "1"]) == 0
    output, stderr = transcript(capsys)
    if change_source:
        assert current(output.parent)[0]["job_id"] != first["job_id"] and len(calls["http"]) == 2
    else:
        assert current(output.parent)[0]["job_id"] == first["job_id"] and len(calls["http"]) == 1
        assert "Task cost: $0 (reused job)" in stderr


@pytest.mark.parametrize("changed", [False, True])
def test_request_submits_when_recorded_job_is_missing(command, tmp_path, monkeypatch, capsys, changed):
    from ai_transcribe.jobs import JobStore
    argv, request, policy, store, tools, calls = command
    args = [*argv, "--model", "openai:gpt-transcribe"]
    assert cli.main(args) == 0
    output, _ = transcript(capsys)
    first, first_bundle = current(output.parent)
    retained = tree(first_bundle.parent)
    with JobStore(tmp_path / "fresh-jobs") as fresh_store:
        monkeypatch.setattr(cli, "run_everyday", lambda args: everyday.run(args, store=fresh_store,
            policy=policy, runner=tools, http_transport=lambda payload: HTTPResponse(200, b'{"text":"Example"}')))
        assert cli.main([*args, *(["--chunk-seconds", "2"] if changed else [])]) == 0
        output, stderr = transcript(capsys)
        second, second_bundle = current(output.parent)
        assert second["job_id"] != first["job_id"] and second_bundle != first_bundle
        assert fresh_store.job_status(OpaqueId.parse(second["job_id"])).status.processing is Processing.SUCCEEDED
    assert "reused job" not in stderr
    assert verify_bundle(first_bundle) == verify_bundle(second_bundle) == ()
    assert tree(first_bundle.parent) == retained


def test_signature_lookup_preserves_other_store_failures(command, monkeypatch, capsys):
    from ai_transcribe.domain import ErrorCode, Problem, ProviderFailure
    argv, request, policy, store, tools, calls = command
    args = [*argv, "--model", "openai:gpt-transcribe"]
    assert cli.main(args) == 0
    output, _ = transcript(capsys)
    first, _ = current(output.parent)
    def fail(_):
        raise ProviderFailure(Problem.make(ErrorCode.INVALID_REQUEST, "Example store failure"))
    monkeypatch.setattr(store, "job_status", fail)
    assert cli.main([*args, "--chunk-seconds", "2"]) != 0
    assert "Example store failure" in capsys.readouterr().err
    assert current(output.parent)[0] == first and len(calls["http"]) == 1


@pytest.mark.parametrize("http_status", [429, 503])
def test_retry_wait_interrupt_preserves_cancelled_job_and_exports(context, tmp_path, monkeypatch, capsys, http_status):
    request, policy, store = context
    calls = []
    def transport(payload):
        calls.append(payload)
        return HTTPResponse(http_status, b'{"error":{}}', headers={"retry-after": "2"})
    def interrupt(_):
        raise KeyboardInterrupt
    monkeypatch.setattr("ai_transcribe.cloud.time.sleep", interrupt)
    def execute(args):
        return everyday.run(args, store=store, policy=policy, runner=FakeTools(duration=1), http_transport=transport)
    monkeypatch.setattr(cli, "run_everyday", execute)
    assert cli.main([request.source, "--output-dir", str(tmp_path / "output"), "--model", "openrouter:microsoft/mai-transcribe-2"]) != 0
    output, stderr = transcript(capsys)
    entry, bundle = current(output.parent)
    assert len(calls) == 1 and store.job_status(OpaqueId.parse(entry["job_id"])).status.processing is Processing.CANCELLED
    evidence = records(bundle)
    inference = next(r for r in evidence if r.kind == "inference")
    assert inference.status.processing is Processing.CANCELLED
    attempt = next(r for r in evidence if r.kind == "cloud-request")
    assert attempt.status.processing is Processing.CANCELLED
    assert attempt.data["wait_state"] == "cancelled" and not attempt.data["retry_scheduled"]
    assert attempt.data["status"] == "cancelled" and attempt.data["problems"] == []
    dispatch = next(a for a in store.job_status(OpaqueId.parse(entry["job_id"])).attempts
                    if str(a.id) == attempt.data["attempt_id"])
    assert dispatch.outcome.status.processing is Processing.UNAVAILABLE
    assert attempt.data["dispatch_failure"] == {
        "status": dispatch.outcome.status.processing.value,
        "problems": [p.to_dict() for p in dispatch.outcome.problems]}
    assert attempt.data["http_status"] == http_status
    assert dispatch.outcome.problems[0].recovery[0].arguments["http_status"] == http_status
    assert inference.data["requests"][0]["dispatch_failure"] == attempt.data["dispatch_failure"]
    report = json.loads(read_bytes(output.parent / "usage.json"))["route_report"]
    assert report["cancelled"] and report["waits"][0]["state"] == "cancelled"
    assert report["routes_tried"] == ["openrouter:microsoft/mai-transcribe-2"]
    assert report["retry_count"] == 0 and report["reserved_unconfirmed_cost_usd"] > 0
    assert "Job cancelled" in stderr and "; cancelled" in stderr
    assert verify_bundle(bundle) == ()


@pytest.mark.parametrize("configured,flag,expected", [(False, "--keep-source", True),
    (True, "--no-keep-source", False), (True, None, True)])
def test_source_retention_setting_and_flags_are_recorded(command, tmp_path, capsys, configured, flag, expected):
    from ai_transcribe.settings import settings_path
    argv, _, policy, _, tools, _ = command
    tools.codec = "aac"
    settings = settings_path()
    settings.parent.mkdir(parents=True)
    settings.write_text(f"[custody]\nretain_source = {str(configured).lower()}\n")
    install_assets(policy, tmp_path, profile="cpu")
    assert cli.main([*argv, *([flag] if flag else [])]) == 0
    path, _ = transcript(capsys)
    _, bundle = current(path.parent)
    manifest = EvidenceManifest.from_bytes(read_bytes(bundle / "manifest.json"))
    assert ("acquired-media" in {a.role for a in manifest.files}) is expected
    assert ("retained-audio" in {a.role for a in manifest.files}) is expected
    evidence = records(bundle)
    assert next(r for r in evidence if r.kind == "acquisition").options["retain_source"] is expected
    assert next(r for r in evidence if r.kind == "preparation").options["retain_source"] is expected


def test_request_retention_policy_changes_start_distinct_cloud_jobs(command, capsys):
    argv, _, _, store, _, calls = command
    selected = [*argv, "--model", "openai:gpt-transcribe"]
    assert cli.main(selected) == 0
    path, _ = transcript(capsys)
    digest, _ = current(path.parent)
    assert cli.main([*selected, "--request-retention", "full"]) == 0
    path, _ = transcript(capsys)
    full, bundle = current(path.parent)
    assert full["job_id"] != digest["job_id"]
    assert len(calls["http"]) == 2
    assert store.job_status(OpaqueId.parse(full["job_id"])).submission.request["request_retention"] == "full"
    assert cli.main([*selected, "--request-retention", "full"]) == 0
    transcript(capsys)
    assert current(path.parent)[0]["job_id"] == full["job_id"]
    assert len(calls["http"]) == 2
    assert verify_bundle(bundle) == ()


@pytest.mark.parametrize("legacy", ["none", "retention", "missing-retention"])
def test_keep_flag_changes_reuse_the_job_without_another_paid_request(command, capsys, monkeypatch, legacy):
    argv, request, policy, store, tools, calls = command
    args = [*argv, "--model", "openai:gpt-transcribe"]
    if legacy != "none":
        with monkeypatch.context() as previous:
            def signature(request):
                value = request.to_dict()
                value.pop("cloud_retry", None)
                value.pop("cloud_retry_frozen", None)
                value.pop("custody", None)
                value.pop("keep_source_in_hold", None)
                if legacy == "missing-retention":
                    value.pop("retain_source", None)
                return everyday._signature_value(value, include_custody=True)
            previous.setattr(everyday, "_signature", signature)
            assert cli.main(args) == 0
    else:
        assert cli.main(args) == 0
    output, _ = transcript(capsys)
    first, bundle = current(output.parent)
    saved = store.job_status(OpaqueId.parse(first["job_id"]))
    before = tree(bundle)
    assert cli.main([*args, "--keep-source"]) == 0
    output, report = transcript(capsys)
    assert current(output.parent)[0]["job_id"] == first["job_id"]
    assert len(calls["http"]) == 1 and "Task cost: $0 (reused job)" in report
    assert "Source: retained-locally" in report
    assert store.job_status(OpaqueId.parse(first["job_id"])) == saved
    assert tree(bundle) == before
    assert cli.main([*args, "--no-keep-source"]) == 0
    output, _ = transcript(capsys)
    assert current(output.parent)[0]["job_id"] == first["job_id"] and len(calls["http"]) == 1


def test_pcm_retention_change_reuses_job_and_retains_only_reference_pcm(command, capsys):
    argv, _, _, store, _, calls = command
    args = [*argv, "--model", "openai:gpt-transcribe"]
    assert cli.main(args) == 0
    output, _ = transcript(capsys)
    first, _ = current(output.parent)
    assert cli.main([*args, "--keep-temp-media"]) == 0
    output, report = transcript(capsys)
    assert current(output.parent)[0]["job_id"] == first["job_id"] and len(calls["http"]) == 1
    result = everyday.job_result(first["job_id"], store=store)
    from ai_transcribe.everyday import _records
    manifest, _ = _records(Path(result.data["custody_evidence"][-1]["bundle_dir"]))
    assert "reference-pcm" in {a.role for a in manifest.files}
    assert not {"acquired-media", "retained-audio"} & {a.role for a in manifest.files}
    assert "Task cost: $0 (reused job)" in report


def test_hold_only_flag_change_reuses_job_and_registers_custody(command, tmp_path, monkeypatch, capsys):
    from test_hold_deposit import HoldCLI
    from ai_transcribe.settings import settings_path
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    argv, _, _, store, _, calls = command
    args = [*argv, "--model", "openai:gpt-transcribe"]
    assert cli.main(args) == 0
    output, _ = transcript(capsys)
    first, _ = current(output.parent)
    hold = HoldCLI(tmp_path / "hold")
    settings_path().parent.mkdir(parents=True, exist_ok=True)
    settings_path().write_text(f'[custody]\ncustodian = "mediahold"\nroot = "{hold.root}"\narchive_id = "{hold.config["archive_id"]}"\n')
    monkeypatch.setattr("ai_transcribe.mediahold.subprocess.run", hold)
    assert cli.main([*args, "--keep-source-in-hold"]) == 0
    output, report = transcript(capsys)
    assert current(output.parent)[0]["job_id"] == first["job_id"] and len(calls["http"]) == 1
    assert "Source: held" in report and "Task cost: $0 (reused job)" in report
    assert everyday.job_result(first["job_id"], store=store).data["source_custody"]["disposition"] == "held"


@pytest.mark.parametrize("kind", ["deleted", "failed"])
def test_optional_custody_failure_warns_without_breaking_paid_job_reuse(command, tmp_path, monkeypatch, capsys, kind):
    from test_hold_deposit import HoldCLI
    from ai_transcribe.custody import deposit_bundle, unregister_attachment
    from ai_transcribe.domain import ReferenceIntegrity
    argv, _, _, store, _, calls = command
    args = [*argv, "--model", "openai:gpt-transcribe"]
    assert cli.main(args) == 0
    output, _ = transcript(capsys)
    first, bundle = current(output.parent)
    before = store.job_status(OpaqueId.parse(first["job_id"]))
    hold = HoldCLI(tmp_path / "hold")
    if kind == "failed":
        hold.exit = ("deposit", 5)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    deposited = deposit_bundle(bundle, custody=hold.config, custodian_runner=hold, store=store)
    directory = Path(deposited.data["bundle_dir"])
    if kind == "deleted":
        import shutil
        shutil.rmtree(directory)
    found = everyday.job_result(first["job_id"], store=store)
    assert found.status.reference_integrity is ReferenceIntegrity.INTACT and not found.problems
    assert found.data["custody_warnings"] and found.data["custody_evidence"] == []
    assert cli.main(args) == 0
    output, report = transcript(capsys)
    assert "Custody warning:" in report and "Task cost: $0 (reused job)" in report
    assert current(output.parent)[0]["job_id"] == first["job_id"] and len(calls["http"]) == 1
    assert store.job_status(OpaqueId.parse(first["job_id"])) == before
    assert unregister_attachment(first["job_id"], directory, store=store).data["unregistered"] == 1
    assert not everyday.job_result(first["job_id"], store=store).data["custody_warnings"]


def test_pcm_only_refusal_exits_nonzero_without_repeating_inference(command, monkeypatch, capsys):
    argv, _, _, store, tools, calls = command
    tools.codec = "aac"
    args = [*argv, "--model", "openai:gpt-transcribe"]
    assert cli.main(args) == 0
    output, _ = transcript(capsys)
    first, bundle = current(output.parent)
    before = tree(bundle)
    saved = store.job_status(OpaqueId.parse(first["job_id"]))
    def drift(argv):
        result = tools(argv)
        if argv[0] == "ffmpeg" and "libopus" in argv:
            Path(argv[-1]).write_bytes(b"different encoder bytes")
        return result
    monkeypatch.setattr(cli, "run_everyday", lambda args: everyday.run(args, store=store,
        policy=command[2], runner=drift, http_transport=lambda payload: pytest.fail("keep must reuse inference")))
    assert cli.main([*args, "--keep-temp-media"]) != 0
    _, report = transcript(capsys)
    assert "PCM retention failed" in report and "Task cost: $0 (reused job)" in report
    assert len(calls["http"]) == 1 and store.job_status(OpaqueId.parse(first["job_id"])) == saved
    assert tree(bundle) == before


def test_repeated_keep_reports_satisfied_attachment_without_copy_or_inference(command, capsys):
    argv, _, _, store, _, calls = command
    args = [*argv, "--model", "openai:gpt-transcribe"]
    assert cli.main(args) == 0
    output, _ = transcript(capsys)
    first, _ = current(output.parent)
    assert cli.main([*args, "--keep-source"]) == 0
    transcript(capsys)
    registered = store.custody_locations(OpaqueId.parse(first["job_id"]))
    assert cli.main([*args, "--keep-source"]) == 0
    _, report = transcript(capsys)
    assert "Source custody already satisfied" in report
    assert len(calls["http"]) == 1 and store.custody_locations(OpaqueId.parse(first["job_id"])) == registered
