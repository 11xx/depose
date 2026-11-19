import base64
import pytest
from ai_transcribe import ogg_serial
from ai_transcribe.cloud import _multipart
from ai_transcribe.domain import IdKind, OpaqueId, Sha256, ProviderFailure, json_bytes
from ai_transcribe.request_payload import assemble, recipe, validate, reconstruct_request
from ai_transcribe.evidence import verify_bundle
from support.evidence import writer
import json
from pathlib import Path
from ai_transcribe.evidence import read_bytes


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


@pytest.mark.parametrize(("length", "serial"), [(26, None), (27, 7)])
def test_recipe_only_retains_serial_for_a_complete_ogg_header(length, serial):
    audio = b"OggS\0" + bytes(9) + (7).to_bytes(4, "little") + bytes(length - 18)
    body = json_bytes({"input_audio": {"data": base64.b64encode(audio).decode(), "format": "ogg"}})
    saved = recipe(body, "application/json", plan=plan_path(), chunk_id="chunk-1")
    assert saved["regeneration"].get("ogg_serial") == serial
    assert assemble(saved, audio) == body


def test_regenerated_ogg_recovers_exact_request_bytes():
    # Two pages with the same packet boundaries and different stream serials.
    # The final page has no segments and ends at the fixed header boundary.
    recorded = bytes.fromhex(
        "4f676753000200000000000000007856341200000000e3080a7f0203026162636465"
        "4f676753000400000000000000007856341201000000d700c64d00"
    )
    regenerated = bytes.fromhex(
        "4f67675300020000000000000000f0debc9a00000000ebe8c3100203026162636465"
        "4f67675300040000000000000000f0debc9a010000004d1c32c500"
    )
    body = json_bytes({"input_audio": {"data": base64.b64encode(recorded).decode(), "format": "ogg"}})
    saved = recipe(body, "application/json", plan=plan_path(), chunk_id="chunk-1")
    restored = ogg_serial.restore(regenerated, saved["regeneration"]["ogg_serial"])
    assert restored == recorded
    assert assemble(saved, restored) == body


def test_regenerated_ogg_refuses_invalid_pages():
    header = b"OggS\0" + bytes(21)
    wrong_format = b"RIFF\0" + bytes(22)
    body = json_bytes({"input_audio": {"data": base64.b64encode(wrong_format).decode(), "format": "ogg"}})
    saved = recipe(body, "application/json", plan=plan_path(), chunk_id="chunk-1")
    assert "ogg_serial" not in saved["regeneration"]

    for audio, reason in (
        (wrong_format, "Invalid regenerated Ogg page"),
        (header, "Invalid regenerated Ogg page"),
        (header + b"\x01", "Truncated regenerated Ogg page"),
        (header + b"\x01\x02x", "Truncated regenerated Ogg page"),
    ):
        with pytest.raises(ValueError, match=reason):
            ogg_serial.restore(audio, 7)


def test_literal_historical_request_reconstruction_is_byte_preserving(tmp_path):
    with writer(tmp_path / "bundle") as output:
        ref = output.add_bytes(b'{"input_audio":{"data":"AA=="}}', extension="bin", role="http-request-body")
        output.finish()
    assert verify_bundle(output.directory) == ()
    assert reconstruct_request(output.directory, ref.path) == b'{"input_audio":{"data":"AA=="}}'


@pytest.mark.landing_cases("openai:gpt-transcribe-full")
@pytest.mark.parametrize("mode", ["digest", "full"])
@pytest.mark.parametrize("route", ["openai:gpt-transcribe", "openrouter:microsoft/mai-transcribe-2"])
def test_caller_retention_is_recorded_without_embedding_job_store_audio(context, route, mode):
    from ai_transcribe.cloud import HTTPResponse
    from ai_transcribe.provider import provide
    from ai_transcribe.request_payload import reconstruct_snapshot
    from ai_transcribe.domain import Processing
    from support.cloud import TransportTools
    from support.provider_surface import records

    request, policy, store = context
    engine, model = route.split(":", 1)
    request = request.with_values({"routing.model": f"{engine}:{model}", "evidence.requests": mode})
    bodies = []
    def transport(value):
        bodies.append(value.body)
        return HTTPResponse(200, b'{"text":"Example"}')
    result = provide(request, store=store, policy=policy, runner=TransportTools(duration=1),
                     http_transport=transport)
    assert result.status.processing is Processing.SUCCEEDED
    directory = Path(request["output.bundle_dir"])
    snapshot = store.job_status(result.job_id)
    assert snapshot.submission.request["request"]["evidence"]["requests"] == mode
    policy_record, = [r.data for r in records(directory) if r.kind == "request-retention"]
    assert policy_record["mode"] == mode
    assert policy_record["job_store_payload_storage"] == "artifact-reference"
    retained, = [r.data for r in records(directory) if r.kind == "cloud-request"]
    assert retained["request_retention"] == mode
    request_artifact = retained["request"]["path"]
    manifest = json.loads(read_bytes(directory / "manifest.json"))
    artifacts = [a for a in manifest["files"] if a["role"].startswith("http-request-")]
    assert len(artifacts) == 1
    artifact, = artifacts
    assert artifact["path"] == request_artifact
    assert artifact["role"] == ("http-request-body" if mode == "full" else "http-request-recipe")
    child, = [a for a in snapshot.attempts if a.route == route]
    assert "payload_base64" not in child.request
    assert "payload_recipe" not in child.request
    assert bodies[0] not in json_bytes(child.request)
    if mode == "full":
        Path(request["source.location"]).unlink()
        assert read_bytes(directory / request_artifact) == bodies[0]
        assert reconstruct_request(directory, request_artifact) == bodies[0]
        assert reconstruct_snapshot(directory, child.request) == bodies[0]
    else:
        saved = json.loads(read_bytes(directory / request_artifact))
        assert saved["payload_sha256"] == str(Sha256.of(bodies[0]))
        assert saved["payload_bytes"] == len(bodies[0])
    assert verify_bundle(directory) == ()


def test_audio_free_recipe_preserves_the_exact_wire_and_all_retained_fields():
    from ai_transcribe.request_payload import recipe

    plan = plan_path()
    audio = b"\x01\x02"
    encoded = "AQI="
    prefix = b'{"input_audio":{"data":"'
    suffix = b'","format":"wav"},"model":"example"}'
    body = prefix + encoded.encode() + suffix
    digest = {"sha256": str(Sha256.of(audio)), "bytes": len(audio)}
    assert recipe(body, "application/json", plan=plan, chunk_id="fixture") == {
        "schema": "ai-transcribe-http-request/1", "payload_sha256": str(Sha256.of(body)),
        "payload_bytes": len(body), "content_type": "application/json",
        "skeleton": {"input_audio": {"data": digest, "format": "wav"}, "model": "example"},
        "wire": {"prefix": prefix.decode(), "suffix": suffix.decode(), "audio_encoding": "base64"},
        "audio": digest, "regeneration": {"plan": {"path": plan}, "chunk_id": "fixture"},
    }

    multipart = _multipart("example", "json", audio, "wav", languages=("en",), prompt="Fixture")
    before, marker, after = multipart.body.partition(audio)
    assert marker == audio
    assert recipe(multipart.body, multipart.content_type, plan=plan, chunk_id="fixture") == {
        "schema": "ai-transcribe-http-request/1", "payload_sha256": str(Sha256.of(multipart.body)),
        "payload_bytes": len(multipart.body), "content_type": multipart.content_type,
        "skeleton": {"multipart": True, "audio": digest},
        "wire": {"prefix": before.decode(), "suffix": after.decode(), "audio_encoding": "binary"},
        "audio": digest, "regeneration": {"plan": {"path": plan}, "chunk_id": "fixture"},
    }
    stream = b"OggS\0" + bytes(9) + (0xFFFFFFFF).to_bytes(4, "little") + bytes(9)
    ogg = prefix + base64.b64encode(stream) + suffix
    assert recipe(ogg, "application/json", plan=plan, chunk_id="fixture")["regeneration"].get("ogg_serial") == 0xFFFFFFFF

    duplicate = json_bytes({"input_audio": {"data": encoded}, "prompt": encoded})
    for wire_body, content_type, provided, message in (
        (body, "application/json", b"mismatch", "audio differs"),
        (duplicate, "application/json", None, "one wire representation"),
        (multipart.body, multipart.content_type, b"mismatch", "audio differs"),
        (multipart.body[:-1] + b"x", multipart.content_type, audio, "terminator differs"),
        (b"plain", "text/plain", audio, "Unsupported retained request content type"),
    ):
        with pytest.raises((ValueError, IndexError, UnboundLocalError)) as refusal:
            recipe(wire_body, content_type, plan=plan, chunk_id="fixture", audio=provided)
        assert type(refusal.value) is ValueError and message in str(refusal.value)


def test_recipe_validation_refuses_invalid_typed_members_before_assembly():
    from copy import deepcopy
    from ai_transcribe.request_payload import assemble, recipe, validate

    plan = plan_path()
    audio = b"ab"
    body = json_bytes({"input_audio": {"data": "YWI=", "format": "wav"}, "model": "example"})
    original = recipe(body, "application/json", plan=plan, chunk_id="fixture")
    multipart = _multipart("example", "json", audio, "wav")
    binary = recipe(multipart.body, multipart.content_type, plan=plan, chunk_id="fixture")
    assert validate(original) == original
    assert validate(binary) == binary
    one = recipe(json_bytes({"input_audio": {"data": "YQ=="}}), "application/json", plan=plan, chunk_id="fixture")
    assert validate(one) == one
    for serial in (0, 0xFFFFFFFF):
        value = deepcopy(original)
        value["regeneration"]["ogg_serial"] = serial
        assert validate(value) == value
    for serial in (True, 0.0, -1, 0x100000000):
        value = deepcopy(original)
        value["regeneration"]["ogg_serial"] = serial
        with pytest.raises(ValueError, match="Invalid retained Ogg stream serial"):
            validate(value)
    for raw in ([], {**original, "schema": "wrong"}):
        with pytest.raises((ValueError, AttributeError, TypeError)) as refusal:
            validate(raw)
        assert type(refusal.value) is ValueError and "Unsupported retained HTTP recipe" in str(refusal.value)

    for length in (False, 0, -1, 2.0):
        value = deepcopy(original)
        value["audio"]["bytes"] = length
        if length in (0, -1):
            value["payload_bytes"] -= 4
        value["skeleton"]["input_audio"]["data"] = value["audio"].copy()
        with pytest.raises((ValueError, TypeError)) as refusal:
            validate(value)
        assert type(refusal.value) is ValueError and "Invalid request audio length" in str(refusal.value)

    for member, key, changed, message in (
        ("wire", "audio_encoding", "plain", "Invalid request audio encoding"),
        ("regeneration", "chunk_id", 42, "Invalid request chunk identity"),
        ("skeleton", "model", "altered", "skeleton differs"),
        ("skeleton", "input_audio", {"data": {"sha256": "0" * 64, "bytes": 2}, "format": "wav"},
         "placeholder differs"),
    ):
        value = deepcopy(original)
        value[member][key] = changed
        with pytest.raises(ValueError, match=message):
            validate(value)
    wrong = deepcopy(binary)
    wrong["skeleton"]["multipart"] = False
    with pytest.raises(ValueError, match="Multipart audio placeholder differs"):
        validate(wrong)

    for replacement, length in ((b"zz", 2), (audio, 1)):
        value = deepcopy(original)
        value["audio"]["bytes"] = length
        value["skeleton"]["input_audio"]["data"] = value["audio"].copy()
        with pytest.raises(ProviderFailure) as bad_audio:
            assemble(value, replacement)
        assert "Regenerated upload audio differs" in bad_audio.value.problem.message


def test_request_regeneration_checks_exact_transport_adaptation_and_codec_arguments(tmp_path, monkeypatch):
    from subprocess import CompletedProcess
    from ai_transcribe import custody
    from ai_transcribe.domain import EvidenceRecord, Reference
    from ai_transcribe.request_payload import regenerate, reconstruct_snapshot
    from support.evidence import PRODUCER

    encoded = bytes.fromhex("4f676753000200000000000000007856341200000000e3080a7f0203026162636465")
    recoded = bytes.fromhex("4f67675300020000000000000000f0debc9a00000000ebe8c3100203026162636465")
    source = tmp_path / "original.wav"
    source.write_bytes(b"synthetic reference")
    ref_sha = str(Sha256.of(source.read_bytes()))
    wrong = str(Sha256.of(b"unrelated reference"))
    expected = {"interval": {"id": "c1"}, "format": "ogg", "audio_sha256": str(Sha256.of(encoded)),
                "bytes": len(encoded), "filters": "atrim=start_sample=0:end_sample=2",
                "bitexact": True, "codec_args": ["-c:a", "libopus"]}
    body = json_bytes({"input_audio": {"data": base64.b64encode(encoded).decode(), "format": "ogg"}})
    identifier = OpaqueId.mint(IdKind.PLAN)
    plan = Reference(f"records/{identifier}.json")
    saved = recipe(body, "application/json", plan=plan.path, chunk_id="c1")
    selected = None
    calls = []

    def bundle(label, adaptation, *, preparation=True, literal=False):
        directory = tmp_path / label
        nonlocal selected
        with writer(directory) as output:
            output.add_record(EvidenceRecord(OpaqueId.mint(IdKind.RECORD), "preparation", PRODUCER, {}, output.manifest.status,
                                              (), {"output": {"sha256": wrong}}))
            if preparation:
                selected = OpaqueId.mint(IdKind.RECORD)
                output.add_record(EvidenceRecord(selected, "preparation", PRODUCER, {}, output.manifest.status,
                                                  (), {"output": {"sha256": ref_sha}}))
            data = {"plan": {"reference_sha256": ref_sha}, "adaptations": [adaptation] if adaptation else []}
            output.add_record(EvidenceRecord(identifier, "transport-plan", PRODUCER, {}, output.manifest.status, (), data))
            if literal:
                output.add_bytes(b"other request", extension="bin", role="http-request-body")
                output.add_bytes(body, extension="json", role="unrelated-content")
            output.finish()
        return directory

    def reference(directory, manifest, records, preparation, scratch, *, runner, source_path, custody):
        assert preparation.id == selected and preparation.data["output"]["sha256"] == ref_sha
        assert preparation in records and manifest.id and source_path == source
        assert custody == {"retain_source": True} and scratch.parent == directory.parent
        assert runner is transcode
        return source

    def transcode(argv):
        calls.append(argv)
        assert argv[:-1] == [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-n", "-i", str(source),
            "-map", "0:a:0", "-vn", "-map_metadata", "-1", "-af", expected["filters"],
            "-bitexact", "-flags:a", "+bitexact", "-c:a", "libopus",
        ]
        Path(argv[-1]).write_bytes(recoded)
        return CompletedProcess(argv, 0, b"", b"")

    monkeypatch.setattr(custody, "reference_audio", reference)
    options = {"runner": transcode, "source_path": source, "custody": {"retain_source": True}}
    clean = bundle("valid", expected, literal=True)
    try:
        recreated = regenerate(clean, saved, **options)
    except ProviderFailure as error:
        pytest.fail(f"A qualified transport adaptation did not recreate its exact request bytes: {error}")
    assert recreated == body
    assert len(calls) == 1 and not Path(calls[-1][-1]).parent.exists()
    snapshot = {"payload_sha256": str(Sha256.of(body)), "payload_bytes": len(body), "payload_recipe": saved}
    try:
        restored = reconstruct_snapshot(clean, snapshot, **options)
    except (ProviderFailure, KeyError, TypeError) as error:
        pytest.fail(f"A qualified legacy snapshot did not recover its exact request bytes: {error}")
    assert restored == body
    assert len(calls) == 2

    adaptations = (None, {**expected, "audio_sha256": wrong}, {**expected, "bytes": len(encoded) + 1})
    for index, changed in enumerate(adaptations):
        directory = bundle(f"invalid-{index}", changed)
        with pytest.raises((ProviderFailure, AttributeError, KeyError, TypeError)) as caught:
            regenerate(directory, saved, **options)
        assert type(caught.value) is ProviderFailure
        assert caught.value.problem.field == "request"
        assert caught.value.problem.message == "Request recipe differs from its transport adaptation"
    directory = bundle("unrelated-preparation", expected, preparation=False)
    with pytest.raises((ProviderFailure, AttributeError, TypeError)) as caught:
        regenerate(directory, saved, **options)
    assert type(caught.value) is ProviderFailure
    assert caught.value.problem.message == "Request plan has no matching preparation record"
    assert len(calls) == 2


def test_snapshot_reconstruction_checks_legacy_digest_and_length_independently(tmp_path):
    from ai_transcribe.request_payload import reconstruct_snapshot

    directory = tmp_path / "snapshot"
    raw = b'{"synthetic":"historical request"}'
    expected = {"payload_sha256": str(Sha256.of(raw)), "payload_bytes": len(raw)}
    with writer(directory) as output:
        unrelated = output.add_bytes(b"other", extension="bin", role="http-request-body")
        retained = output.add_bytes(raw, extension="bin", role="http-request-body")
        output.finish()
    payload = base64.b64encode(raw).decode("ascii")
    try:
        restored = reconstruct_snapshot(tmp_path / "unavailable-bundle", {**expected, "payload_base64": payload})
    except (OSError, ProviderFailure, KeyError, TypeError) as error:
        pytest.fail(f"A qualified legacy snapshot did not recover its exact request bytes: {error}")
    assert restored == raw
    assert reconstruct_snapshot(directory, {**expected, "payload_artifact": retained.to_dict()}) == raw
    assert reconstruct_snapshot(directory, expected) == raw
    for snapshot in ({**expected, "payload_sha256": str(Sha256.of(b"x" * len(raw))),
                      "payload_artifact": retained.to_dict()},
                     {**expected, "payload_bytes": len(raw) + 1, "payload_artifact": retained.to_dict()},
                     {**expected, "payload_artifact": unrelated.to_dict()}):
        with pytest.raises(ProviderFailure, match="Snapshot payload differs from its retained digest or length"):
            reconstruct_snapshot(directory, snapshot)


def test_request_reconstruction_requires_an_inventoried_http_role(tmp_path):
    from ai_transcribe.domain import ErrorCode, ProviderFailure
    from ai_transcribe.request_payload import reconstruct_request
    from support.evidence import writer

    bundle = tmp_path / "bundle"
    with writer(bundle) as output:
        wire = output.add_bytes(b"original body", extension="bin", role="http-request-body")
        wrong = output.add_bytes(b"other content", extension="bin", role="synthetic")
        output.finish()
    assert reconstruct_request(bundle, wire.path) == b"original body"
    for path in (wrong.path, "files/absent.bin"):
        with pytest.raises((AttributeError, ProviderFailure)) as refusal:
            reconstruct_request(bundle, path)
        assert isinstance(refusal.value, ProviderFailure)
        assert refusal.value.problem.code is ErrorCode.INVALID_REQUEST
        assert refusal.value.problem.field == "request"
        assert "inventoried HTTP request artifact" in refusal.value.problem.message
