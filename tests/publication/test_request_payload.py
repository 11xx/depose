from dataclasses import replace
from pathlib import Path

import pytest

from ai_transcribe.domain import ProviderFailure
from ai_transcribe.request_payload import reconstruct_request
from ai_transcribe.evidence import verify_bundle, read_bytes


def test_retention_policy_changes_reuse_identity_and_keeps_default_compatibility(context):
    from ai_transcribe.surface import ProvideRequest
    request = context[0]
    legacy = request.to_dict()
    del legacy["request_retention"]
    restored = ProvideRequest.from_dict(legacy)
    assert restored.request_retention == "digest"
    assert request.reuse_dict() == restored.reuse_dict()
    assert request.reuse_dict() != replace(request, request_retention="full").reuse_dict()
    with pytest.raises(ValueError, match="request_retention"):
        replace(request, request_retention="invalid")


@pytest.mark.parametrize("mode", ["digest", "full"])
def test_both_cli_entry_points_forward_retention(context, monkeypatch, capsys, mode):
    from ai_transcribe import cli, everyday, provider_cli
    from ai_transcribe.domain import ProviderEnvelope, Processing, Status

    request = context[0]
    args = cli._parse_args([request.source, "--request-retention", mode])
    assert everyday._request(args, request.source, None, Path(request.bundle_dir)).request_retention == mode
    calls = []
    def provide(value, **options):
        calls.append(value)
        return ProviderEnvelope("provide", status=Status(Processing.SUCCEEDED))
    monkeypatch.setattr(provider_cli, "provide", provide)
    assert provider_cli.main(["provide", request.source, "--bundle-dir", request.bundle_dir,
                              "--request-retention", mode]) == 0
    assert calls[0].request_retention == mode


def test_ogg_serial_restoration_preserves_packets_and_valid_checksums(tmp_path, command_timeout):
    import shutil
    import subprocess
    from ai_transcribe import ogg_serial

    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("FFmpeg required")
    first, second = tmp_path / "first.ogg", tmp_path / "second.ogg"
    argv = ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=frequency=440:duration=2",
            "-c:a", "libopus"]
    for path in (first, second):
        subprocess.run([*argv, str(path)], check=True, timeout=command_timeout)
    audio = first.read_bytes()
    changed = ogg_serial.restore(audio, (ogg_serial.serial(audio) + 1) & 0xFFFFFFFF)
    second.write_bytes(changed)
    subprocess.run(["ffmpeg", "-v", "error", "-i", str(second), "-f", "null", "-"],
                   capture_output=True, check=True, timeout=command_timeout)
    assert ogg_serial.restore(changed, ogg_serial.serial(audio)) == audio
    assert ogg_serial.restore(second.read_bytes(), ogg_serial.serial(audio)) == audio
    assert ogg_serial.restore(audio, ogg_serial.serial(audio)) == audio


@pytest.mark.parametrize("retain_source", [False, True])
def test_recipe_regenerates_from_moved_source_or_retained_bundle(context, tmp_path, retain_source):
    from dataclasses import replace
    from pathlib import Path
    from ai_transcribe.cloud import HTTPResponse
    from ai_transcribe.provider import provide
    from ai_transcribe.domain import EvidenceManifest
    from support.media_stages import FakeTools

    request, policy, store = context
    payloads = []
    def transport(payload):
        payloads.append(payload.body)
        return HTTPResponse(200, b'{"text":"Example transcript"}')
    provide(replace(request, engine="openai", model="gpt-transcribe", retain_source=retain_source),
        store=store, policy=policy, runner=FakeTools(duration=1), http_transport=transport)
    directory = Path(request.bundle_dir)
    moved = tmp_path / "moved.webm"
    Path(request.source).rename(moved)
    manifest = EvidenceManifest.from_bytes(read_bytes(directory / "manifest.json"))
    artifact = next(a for a in manifest.files if a.role == "http-request-recipe")
    assert reconstruct_request(directory, artifact.path, source_path=moved, runner=FakeTools(duration=1)) == payloads[0]
    if retain_source:
        moved.unlink()
        assert reconstruct_request(directory, artifact.path, runner=FakeTools(duration=1)) == payloads[0]
    else:
        moved.write_bytes(b"different revision")
        with pytest.raises(ProviderFailure, match="Source resolution refused"):
            reconstruct_request(directory, artifact.path, source_path=moved, runner=FakeTools(duration=1))
    assert verify_bundle(directory) == ()
