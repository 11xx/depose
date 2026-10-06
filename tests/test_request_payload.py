import base64
import json

import pytest

from ai_transcribe.cloud import _multipart
from ai_transcribe.domain import IdKind, OpaqueId, Sha256, ProviderFailure, json_bytes
from ai_transcribe.request_payload import assemble, recipe, validate, reconstruct_request
from ai_transcribe.evidence import EvidenceWriter, verify_bundle, read_bytes
from test_evidence import writer
from test_provider_surface import context


def plan_path():
    return f"records/{OpaqueId.mint(IdKind.PLAN)}.json"


@pytest.mark.parametrize("backend", ["json", "multipart"])
def test_recipe_preserves_exact_wire_and_contains_no_audio(backend):
    audio = bytes(range(256)) * 100
    if backend == "json":
        encoded = base64.b64encode(audio).decode()
        body = ('{ "model": "example", "input_audio": {"data": "' + encoded +
                '", "format": "ogg"}, "prompt": "Example" }\n').encode()
        content_type = "application/json"
    else:
        request = _multipart("example", "json", audio, "ogg", languages=("en",), prompt="Example")
        body, content_type = request.body, request.content_type
    saved = recipe(body, content_type, plan=plan_path(), chunk_id="chunk-1", audio=audio)
    assert assemble(saved, audio) == body
    assert saved["payload_sha256"] == str(Sha256.of(body))
    assert saved["payload_bytes"] == len(body)
    assert audio not in json_bytes(saved) and base64.b64encode(audio) not in json_bytes(saved)
    with pytest.raises(ProviderFailure):
        assemble(saved, b"changed")
    saved["payload_sha256"] = "0" * 64
    with pytest.raises(ProviderFailure):
        assemble(saved, audio)


def test_recipe_validation_checks_skeleton_and_wire_length():
    body = json_bytes({"input_audio": {"data": "AA==", "format": "ogg"}})
    saved = recipe(body, "application/json", plan=plan_path(), chunk_id="chunk-1")
    saved["skeleton"]["input_audio"]["data"]["bytes"] += 1
    with pytest.raises(ValueError):
        validate(saved)
    saved = recipe(body, "application/json", plan=plan_path(), chunk_id="chunk-1")
    saved["wire"]["prefix"] += " "
    with pytest.raises(ValueError):
        validate(saved)


def test_literal_historical_request_reconstruction_is_byte_preserving(tmp_path):
    with writer(tmp_path / "bundle") as output:
        ref = output.add_bytes(b'{"input_audio":{"data":"AA=="}}', extension="bin", role="http-request-body")
        output.finish()
    assert verify_bundle(output.directory) == ()
    assert reconstruct_request(output.directory, ref.path) == b'{"input_audio":{"data":"AA=="}}'


def test_ogg_serial_restoration_preserves_packets_and_valid_checksums(tmp_path):
    import shutil
    import subprocess
    from ai_transcribe import ogg_serial

    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("FFmpeg required")
    first, second = tmp_path / "first.ogg", tmp_path / "second.ogg"
    argv = ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=frequency=440:duration=2",
            "-c:a", "libopus"]
    for path in (first, second):
        subprocess.run([*argv, str(path)], check=True)
    audio = first.read_bytes()
    changed = ogg_serial.restore(audio, (ogg_serial.serial(audio) + 1) & 0xFFFFFFFF)
    second.write_bytes(changed)
    subprocess.run(["ffmpeg", "-v", "error", "-i", str(second), "-f", "null", "-"],
                   capture_output=True, check=True)
    assert ogg_serial.restore(changed, ogg_serial.serial(audio)) == audio
    assert ogg_serial.restore(second.read_bytes(), ogg_serial.serial(audio)) == audio
    assert ogg_serial.restore(audio, ogg_serial.serial(audio)) == audio


@pytest.mark.parametrize("retain_source", [False, True])
def test_recipe_regenerates_from_moved_source_or_retained_bundle(context, tmp_path, retain_source):
    from dataclasses import replace
    from pathlib import Path
    from ai_transcribe.cloud import HTTPResponse
    from ai_transcribe.provider import provide
    from ai_transcribe.request_payload import reconstruct_snapshot
    from ai_transcribe.domain import EvidenceManifest
    from test_media_stages import FakeTools

    request, policy, store = context
    payloads = []
    def transport(payload):
        payloads.append(payload.body)
        return HTTPResponse(200, b'{"text":"Example transcript"}')
    result = provide(replace(request, engine="openai", model="gpt-transcribe", retain_source=retain_source),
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
