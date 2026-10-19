import json
import shutil
import subprocess
from dataclasses import replace
from pathlib import Path

import pytest

from ai_transcribe.acquire import acquire_local, acquire_url
from ai_transcribe.custody import reference_audio, resolve_source, validate_settings
from ai_transcribe.domain import EvidenceRecord, ProviderFailure, Sha256
from ai_transcribe.evidence import read_bytes, verify_bundle
from ai_transcribe.prepare import prepare_audio
from ai_transcribe.settings import read_settings, settings_path
from ai_transcribe.surface import ProvideRequest, submit
from ai_transcribe.jobs import JobStore
from test_evidence import writer
from test_media_stages import FakeTools
from test_provider_surface import context

CONFIG = {"custodian": "mediahold", "root": "/srv/media/archive",
          "archive_id": "00000000-0000-0000-0000-000000000001"}


def records(output):
    return [EvidenceRecord.from_bytes(read_bytes(output.directory / item.path)) for item in output.manifest.records]


def acquisition(output, source, *, retain=False):
    acquired = acquire_local(source, output, retain_source=retain, runner=FakeTools(duration=1))
    return next(r for r in records(output) if r.kind == "acquisition")


def test_resolver_prefers_bundle_then_caller_and_never_invokes_unconfigured_custodian(tmp_path):
    source = tmp_path / "source.webm"
    source.write_bytes(b"original")
    work = tmp_path / "work"
    work.mkdir()
    with writer(tmp_path / "bundle") as output:
        acquired = acquisition(output, source, retain=True)
        source.unlink()
        output.finish()
        resolved = resolve_source(output.directory, output.manifest, acquired, work,
            source_path="/srv/media/missing.webm", custody=CONFIG,
            custodian_runner=lambda *a, **k: pytest.fail("retained source consulted custodian"))
        assert resolved.read_bytes() == b"original"
    source.write_bytes(b"original")
    with writer(tmp_path / "cited") as output:
        acquired = acquisition(output, source)
        caller = tmp_path / "caller.webm"
        source.rename(caller)
        output.finish()
        assert resolve_source(output.directory, output.manifest, acquired, work, source_path=caller,
            custody=CONFIG, custodian_runner=lambda *a, **k: pytest.fail("caller consulted custodian")) == caller
        assert verify_bundle(output.directory) == ()


def test_mediahold_contract_and_digest_filter_precede_local_path(tmp_path):
    source, held = tmp_path / "source.webm", tmp_path / "held.webm"
    source.write_bytes(b"original")
    held.write_bytes(b"original")
    with writer(tmp_path / "bundle") as output:
        acquired = acquisition(output, source)
        def invoke(argv, **options):
            assert argv == ["mediahold", "resolve", "--root", CONFIG["root"], "--request", "-", "--json"]
            request = json.loads(options["input"])
            assert request == {"schema": "mediahold.request/1", "expected_archive_id": CONFIG["archive_id"],
                "caller_id": "ai-transcribe", "operation_key": "resolve:" + str(Sha256.of(b"original")),
                "subjects": [acquired.data["custody_subject"]], "profile": None,
                "requirements": ["media"], "bounds": {}}
            artifacts = [{"sha256": str(Sha256.of(b"original")), "size": 8,
                "holding": {"kind": "external", "locator": str(held)}}]
            return subprocess.CompletedProcess(argv, 0, json.dumps({"schema": "mediahold.result/1", "ok": True,
                "result": {"schema": "mediahold.resolve/1", "items": [{"subject": request["subjects"][0],
                    "found": True, "captures": [{"artifacts": artifacts}]}]}}).encode(), b"")
        assert resolve_source(output.directory, output.manifest, acquired, tmp_path,
                              custody=CONFIG, custodian_runner=invoke) == held
        held.write_bytes(b"revision")
        assert resolve_source(output.directory, output.manifest, acquired, tmp_path,
                              custody=CONFIG, custodian_runner=invoke) == source


def test_missing_custodian_and_wrong_candidates_refuse_with_identity_and_attempts(tmp_path):
    source, caller = tmp_path / "source.webm", tmp_path / "caller.webm"
    source.write_bytes(b"original")
    caller.write_bytes(b"other revision")
    with writer(tmp_path / "bundle") as output:
        acquired = acquisition(output, source)
        source.write_bytes(b"revision")
        def missing(*args, **kwargs):
            raise FileNotFoundError("mediahold is not installed")
        with pytest.raises(ProviderFailure) as caught:
            resolve_source(output.directory, output.manifest, acquired, tmp_path, source_path=caller,
                           custody=CONFIG, custodian_runner=missing)
        diagnostic = json.loads(caught.value.problem.message.split(": ", 1)[1])
        assert diagnostic["identity"] == acquired.data["observation"]["content"]
        assert [a["origin"] for a in diagnostic["tried"]] == ["caller", "mediahold", "recorded-local"]
        assert all("actual" in a for a in (diagnostic["tried"][0], diagnostic["tried"][2]))


@pytest.mark.parametrize("changed", [False, True])
def test_reacquisition_pins_recorded_format_and_refuses_url_revision(tmp_path, changed):
    tools = FakeTools(duration=1)
    with writer(tmp_path / "bundle") as output:
        acquire_url("https://www.example.com/watch/example", output, work_directory=tmp_path, runner=tools)
        acquired = next(r for r in records(output) if r.kind == "acquisition")
        tools.argv.clear()
        if changed:
            tools.download_bytes = b"different revision"
        if changed:
            with pytest.raises(ProviderFailure, match="recorded-url"):
                resolve_source(output.directory, output.manifest, acquired, tmp_path, runner=tools)
        else:
            assert resolve_source(output.directory, output.manifest, acquired, tmp_path,
                                  runner=tools).read_bytes() == tools.download_bytes
        assert len(tools.argv) == 1
        assert tools.argv[0][tools.argv[0].index("-f") + 1] == acquired.data["format_id"]
        assert "--dump-single-json" not in tools.argv[0]


@pytest.mark.parametrize("codec", ["opus", "aac", "opus-video"])
def test_real_reference_reproduction_without_retained_media(tmp_path, command_timeout, codec):
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("FFmpeg required")
    source = tmp_path / ("source.wav" if codec == "aac" else "source.mkv")
    argv = ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=frequency=440:duration=0.25"]
    if codec == "opus-video":
        argv += ["-f", "lavfi", "-i", "color=size=16x16:rate=10:duration=0.25", "-c:v", "ffv1"]
    argv += ["-c:a", "pcm_s16le" if codec == "aac" else "libopus", str(source)]
    subprocess.run(argv, capture_output=True, check=True, timeout=command_timeout)
    with writer(tmp_path / "bundle") as output:
        acquired = acquire_local(source, output)
        with prepare_audio(acquired, output, work_directory=tmp_path, retain_audio=False) as prepared:
            expected = prepared.content
        output.finish()
        assert not {"acquired-media", "retained-audio", "reference-pcm"} & {a.role for a in output.manifest.files}
        preparation = next(r for r in records(output) if r.kind == "preparation")
        work = tmp_path / "replay"
        work.mkdir()
        result = reference_audio(output.directory, output.manifest, records(output), preparation, work)
        assert str(Sha256.of(result.read_bytes())) == str(expected.sha256)
        assert verify_bundle(output.directory) == ()


@pytest.mark.parametrize("value", [{"retain_source": 1}, {"custodian": "other"},
    {**CONFIG, "root": "relative"}, {**CONFIG, "archive_id": "invalid"}, {"unknown": True}])
def test_invalid_custody_settings(value):
    with pytest.raises(ValueError, match="custody"):
        validate_settings(value)


def test_retention_setting_and_explicit_override_freeze_in_job(tmp_path):
    settings = settings_path()
    settings.parent.mkdir(parents=True)
    settings.write_text('[custody]\nretain_source = true\n')
    assert read_settings()["custody"]["retain_source"] is True
    request = ProvideRequest("/srv/media/source.webm", str(tmp_path / "bundle"))
    with JobStore(tmp_path / "jobs") as store:
        first = submit(request, store=store, operation_key="frozen")
        saved = store.job_status(first.job_id).submission.request
        assert saved["retain_source"] is True
        settings.write_text('[custody]\nretain_source = false\n')
        assert submit(saved, store=store, operation_key="frozen").job_id == first.job_id
        assert store.job_status(submit(replace(request, retain_source=False), store=store).job_id).submission.request["retain_source"] is False


def test_historical_snapshot_omitted_retention_stays_frozen_when_settings_change(tmp_path):
    snapshot = ProvideRequest("/srv/media/source.webm", str(tmp_path / "bundle")).to_dict()
    del snapshot["retain_source"]
    with JobStore(tmp_path / "jobs") as store:
        receipt = store.submit(snapshot, operation_key="historical")
        settings = settings_path()
        settings.parent.mkdir(parents=True)
        settings.write_text('[custody]\nretain_source = true\n')
        replay = submit(snapshot, store=store, operation_key="historical")
        assert replay.job_id == receipt.job_id
        assert store.job_status(replay.job_id).submission.request == snapshot
        assert ProvideRequest.from_dict(snapshot).to_dict() == snapshot


def test_running_historical_snapshot_retains_prepared_audio_after_settings_change(context):
    from ai_transcribe.cloud import HTTPResponse
    from ai_transcribe.provider import run
    from ai_transcribe.domain import Processing
    from test_provider_surface import records as bundle_records

    request, policy, store = context
    snapshot = replace(request, engine="openai", model="gpt-transcribe").to_dict()
    del snapshot["retain_source"]
    receipt = store.submit(snapshot, operation_key="historical-run")
    settings = settings_path()
    settings.parent.mkdir(parents=True)
    settings.write_text('[custody]\nretain_source = true\n')
    result = run(receipt.job_id, store=store, policy=policy, runner=FakeTools(duration=1),
                 http_transport=lambda payload: HTTPResponse(200, b'{"text":"Example"}'))
    assert result.status.processing is Processing.SUCCEEDED
    evidence = bundle_records(Path(request.bundle_dir))
    assert next(r for r in evidence if r.kind == "acquisition").options["retain_source"] is False
    assert next(r for r in evidence if r.kind == "preparation").options["retain_source"] is True
    from ai_transcribe.everyday import _records
    manifest, _ = _records(Path(request.bundle_dir))
    assert any(a.role == "retained-audio" for a in manifest.files)


def test_nonidentical_reencode_refusal_names_recorded_encoder(tmp_path):
    from ai_transcribe.custody import prepared_input

    source = tmp_path / "source.wav"
    source.write_bytes(b"original")
    tools = FakeTools(duration=1, codec="aac")
    with writer(tmp_path / "bundle") as output:
        acquired = acquire_local(source, output, runner=tools)
        with prepare_audio(acquired, output, work_directory=tmp_path, runner=tools):
            pass
        evidence = records(output)
        preparation = next(r for r in evidence if r.kind == "preparation")
        rendition = next(r for r in evidence if r.kind == "retained-audio")
        work = tmp_path / "reencode"
        work.mkdir()
        def different(argv, **options):
            result = tools(argv, **options)
            if argv[0] == "ffmpeg" and "libopus" in argv:
                Path(argv[-1]).write_bytes(b"different encoder output")
            return result
        with pytest.raises(ProviderFailure, match="Prepared media differs") as caught:
            prepared_input(output.directory, output.manifest, evidence, preparation, work, runner=different)
        diagnostic = json.loads(caught.value.problem.message.split(": ", 1)[1])
        assert diagnostic["encoder"] == rendition.producer.to_dict()
