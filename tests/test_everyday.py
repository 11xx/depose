from dataclasses import replace
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import json

import httpx
import pytest

from ai_transcribe import cli, everyday
from ai_transcribe.cloud import HTTPResponse
from ai_transcribe.convert import verify_conversion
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
    entry = json.loads((path / "current.json").read_bytes())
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
    assert path.read_bytes() == (path.parent / "transcript-large-v3.md").read_bytes()
    assert (path.parent / "segments.jsonl").read_bytes() == (path.parent / "segments-large-v3.jsonl").read_bytes()
    assert json.loads((path.parent / "meta.json").read_bytes())["title"] == "Example"
    usage = json.loads((path.parent / "usage.json").read_bytes())
    assert usage["actual_cost_usd"] == 0 and usage["job_id"] == entry["job_id"]
    assert not (path.parent / "transcript.diff.md").exists()
    assert not (path.parent / "transcript.bundle.json").exists()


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
    assert "word agreement" in diff.read_text() and "different" in diff.read_text()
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
    before = path.read_bytes()
    for output in path.parent.glob("transcript*.md"):
        output.unlink()
    monkeypatch.setattr(everyday, "try_resolve_api_key", lambda *args: pytest.fail("render resolved credentials"))
    assert cli.main(["--render-only", str(path.parent)]) == 0
    assert transcript(capsys)[0] == path
    assert path.read_bytes() == before and not tools.argv and len(calls["worker"]) == 1
    assert cli.main([*argv, "--force"]) == 0
    path, _ = transcript(capsys)
    second, second_bundle = current(path.parent)
    assert second["job_id"] != first["job_id"] and second_bundle != first_bundle
    assert verify_bundle(first_bundle) == verify_bundle(second_bundle) == ()
    assert all((first_bundle.parent / name).read_bytes() == body for name, body in retained.items())
    assert len(calls["worker"]) == 2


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
    manifest = EvidenceManifest.from_bytes((bundle / "manifest.json").read_bytes())
    assert len(requests) == 1 and "$0.003000" in stderr
    assert manifest.fallbacks[0].reason.code.value == "engine-not-installed"
    assert verify_conversion(bundle, path) == ()


@pytest.mark.parametrize("flags", [["--prompt", "Example"], ["--keyword", "TERM"],
    ["--language", "en", "--language", "pt"], ["--diarize"], ["--timestamps", "word"]])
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


def test_v1_directory_and_render_input_are_untouched(command, capsys):
    argv, request, _, _, tools, calls = command
    base = Path(argv[-1])
    metadata = json.loads(Path(request.info_json).read_bytes())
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


def test_keep_temp_media_retains_pcm_and_source(command, tmp_path, capsys):
    argv, _, policy, _, tools, _ = command
    tools.codec = "aac"
    install_assets(policy, tmp_path, profile="cpu")
    assert cli.main([*argv, "--keep-temp-media"]) == 0
    path, _ = transcript(capsys)
    _, bundle = current(path.parent)
    manifest = EvidenceManifest.from_bytes((bundle / "manifest.json").read_bytes())
    assert {"reference-pcm", "acquired-media", "retained-audio"} <= {a.role for a in manifest.files}


def test_default_non_opus_input_retains_transcode_and_observed_source_digest(command, tmp_path, capsys):
    argv, request, policy, _, tools, _ = command
    tools.codec = "aac"
    install_assets(policy, tmp_path, profile="cpu")
    assert cli.main(argv) == 0
    path, _ = transcript(capsys)
    _, bundle = current(path.parent)
    manifest = EvidenceManifest.from_bytes((bundle / "manifest.json").read_bytes())
    assert "acquired-media" not in {a.role for a in manifest.files}
    assert "reference-pcm" not in {a.role for a in manifest.files}
    acquired = next(r for r in records(bundle) if r.kind == "acquisition")
    assert acquired.data["observation"]["content"]["sha256"] == str(Sha256.of(Path(request.source).read_bytes()))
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


def test_url_acquisition_identity_and_native_audio_are_retained(command, capsys, monkeypatch):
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
    manifest = EvidenceManifest.from_bytes((bundle / "manifest.json").read_bytes())
    audio = next(a for a in manifest.files if a.role == "retained-audio")
    assert (bundle / audio.path).read_bytes() == tools.download_bytes
    assert len([args for args in tools.argv if "--write-info-json" in args]) == 1
    assert verify_bundle(bundle) == ()


def test_cached_corrupt_bundle_refuses_without_new_inference(command, tmp_path, capsys):
    argv, _, policy, _, tools, calls = command
    install_assets(policy, tmp_path, profile="cpu")
    assert cli.main(argv) == 0
    path, _ = transcript(capsys)
    _, bundle = current(path.parent)
    artifact = next(a for a in EvidenceManifest.from_bytes((bundle / "manifest.json").read_bytes()).files
                    if a.role == "worker-output")
    (bundle / artifact.path).write_bytes(b"corrupt")
    assert cli.main(argv) == 1
    assert "bundle-invalid" in capsys.readouterr().err
    assert len(calls["worker"]) == 1 and not calls["http"]


def test_everyday_subprocess_runs_owned_fake_engine_and_exports_without_gpu(tmp_path):
    import subprocess
    import sys
    from test_provider_surface import subprocess_assets
    env, source, info = subprocess_assets(tmp_path, False)
    command = [sys.executable, "-m", "ai_transcribe", str(source), "--info-json", str(info),
               "--model", "faster-whisper:large-v3", "--profile", "cpu", "--offline"]
    result = subprocess.run(command, env=env, capture_output=True, timeout=15)
    assert result.returncode == 0, result.stderr.decode()
    path = Path(result.stdout.decode().strip())
    _, bundle = current(path.parent)
    assert "Example" in path.read_text() and b"Task cost: $0.000000" in result.stderr
    assert verify_bundle(bundle) == verify_conversion(bundle, path) == ()
    rerender = subprocess.run([sys.executable, "-m", "ai_transcribe", "--render-only", str(bundle / "manifest.json")],
                             env=env, capture_output=True, timeout=15)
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
    metadata = json.loads(Path(request.info_json).read_bytes())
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
    assert cli.main(argv) == 0
    explicit_path, _ = transcript(capsys)
    assert explicit_path.parent == output_directory(Path(argv[-1]), metadata)
    assert tree(old_directory) == original


def test_default_root_uses_xdg_data_fallback(monkeypatch):
    monkeypatch.delenv("XDG_DATA_HOME", raising=False)
    assert cli._parse_args([]).output_dir.expanduser() == Path.home() / ".local/share/ai-transcribe/transcripts"
