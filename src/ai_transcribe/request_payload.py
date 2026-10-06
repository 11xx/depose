"""Audio-free HTTP skeletons and checked, offline payload reconstruction."""
from __future__ import annotations

import base64
import json
import tempfile
from pathlib import Path

from .domain import Sha256
from . import ogg_serial
from .stage_tools import invalid, run, subprocess_runner

SCHEMA = "ai-transcribe-http-request/1"


def recipe(body, content_type, *, plan, chunk_id, audio=None):
    if content_type == "application/json":
        skeleton = json.loads(body)
        encoded = skeleton["input_audio"]["data"].encode("ascii")
        decoded = base64.b64decode(encoded, validate=True)
        if audio is not None and decoded != audio:
            raise ValueError("Request audio differs from the transport encoding")
        audio = decoded
        if body.count(encoded) != 1:
            raise ValueError("Request audio must have one wire representation")
        start = body.index(encoded)
        end = start + len(encoded)
        encoding = "base64"
        skeleton["input_audio"]["data"] = {"sha256": str(Sha256.of(audio)), "bytes": len(audio)}
    elif content_type.startswith("multipart/form-data; boundary="):
        boundary = content_type.split("boundary=", 1)[1].encode("ascii")
        marker = b'Content-Disposition: form-data; name="file"; filename="audio.'
        start = body.index(b"\r\n\r\n", body.index(marker)) + 4
        suffix = b"\r\n--" + boundary + b"--\r\n"
        if not body.endswith(suffix):
            raise ValueError("Request multipart terminator differs")
        end = len(body) - len(suffix)
        decoded = body[start:end]
        if audio is not None and decoded != audio:
            raise ValueError("Request audio differs from the transport encoding")
        audio = decoded
        encoding = "binary"
        skeleton = {"multipart": True, "audio": {"sha256": str(Sha256.of(audio)), "bytes": len(audio)}}
    else:
        raise ValueError("Unsupported retained request content type")
    regeneration = {"plan": {"path": plan}, "chunk_id": chunk_id}
    serial = ogg_serial.serial(audio)
    if serial is not None:
        regeneration["ogg_serial"] = serial
    return {"schema": SCHEMA, "payload_sha256": str(Sha256.of(body)), "payload_bytes": len(body),
            "content_type": content_type, "skeleton": skeleton,
            "wire": {"prefix": body[:start].decode("utf-8"), "suffix": body[end:].decode("utf-8"),
                     "audio_encoding": encoding},
            "audio": {"sha256": str(Sha256.of(audio)), "bytes": len(audio)},
            "regeneration": regeneration}


def validate(value):
    if not isinstance(value, dict) or value.get("schema") != SCHEMA:
        raise ValueError("Unsupported retained HTTP recipe")
    Sha256.parse(value["payload_sha256"])
    Sha256.parse(value["audio"]["sha256"])
    length = value["audio"]["bytes"]
    if type(length) is not int or length <= 0:
        raise ValueError("Invalid request audio length")
    wire = value["wire"]
    encoding = wire["audio_encoding"]
    if encoding not in ("base64", "binary"):
        raise ValueError("Invalid request audio encoding")
    payload_length = length if encoding == "binary" else 4 * ((length + 2) // 3)
    if len(wire["prefix"].encode()) + payload_length + len(wire["suffix"].encode()) != value["payload_bytes"]:
        raise ValueError("Request wire length differs from the payload length")
    from .domain import Reference
    Reference.from_dict(value["regeneration"]["plan"])
    serial = value["regeneration"].get("ogg_serial")
    if serial is not None and (type(serial) is not int or not 0 <= serial <= 0xFFFFFFFF):
        raise ValueError("Invalid retained Ogg stream serial")
    if not isinstance(value["regeneration"]["chunk_id"], str):
        raise ValueError("Invalid request chunk identity")
    if encoding == "base64":
        skeleton = value["skeleton"]
        if skeleton["input_audio"]["data"] != value["audio"]:
            raise ValueError("Request audio placeholder differs")
        empty = json.loads(wire["prefix"] + wire["suffix"])
        empty["input_audio"]["data"] = value["audio"]
        if empty != skeleton:
            raise ValueError("Request skeleton differs from the wire template")
    elif value["skeleton"] != {"multipart": True, "audio": value["audio"]}:
        raise ValueError("Multipart audio placeholder differs")
    return value


def assemble(value, audio):
    validate(value)
    if str(Sha256.of(audio)) != value["audio"]["sha256"] or len(audio) != value["audio"]["bytes"]:
        raise invalid("request", "Regenerated upload audio differs from its retained digest or length")
    wire = value["wire"]
    encoded = base64.b64encode(audio) if wire["audio_encoding"] == "base64" else audio
    body = wire["prefix"].encode() + encoded + wire["suffix"].encode()
    if str(Sha256.of(body)) != value["payload_sha256"] or len(body) != value["payload_bytes"]:
        raise invalid("request", "Reconstructed HTTP payload differs from its retained digest or length")
    return body


def regenerate(directory, value, *, runner=subprocess_runner):
    from .domain import EvidenceRecord
    from .everyday import _artifact_bytes, _records
    from .prepare import _ffmpeg

    validate(value)
    directory = Path(directory)
    manifest, records = _records(directory)
    plan_path = value["regeneration"]["plan"]["path"]
    plan = EvidenceRecord.from_bytes(_artifact_bytes(directory, manifest, plan_path))
    adaptation = next((a for a in plan.data["adaptations"]
                       if a["interval"]["id"] == value["regeneration"]["chunk_id"]), None)
    if (adaptation is None or adaptation["audio_sha256"] != value["audio"]["sha256"]
            or adaptation["bytes"] != value["audio"]["bytes"]):
        raise invalid("request", "Request recipe differs from its transport adaptation")
    preparation = next((r for r in records if r.kind == "preparation"
                        and r.data["output"]["sha256"] == plan.data["plan"]["reference_sha256"]), None)
    if preparation is None:
        raise invalid("request", "Request plan has no matching preparation record")
    with tempfile.TemporaryDirectory(prefix=".request-", dir=directory.absolute().parent) as work:
        work = Path(work)
        data = preparation.data
        reference = work / "reference.wav"
        if data.get("pcm"):
            reference.write_bytes(_artifact_bytes(directory, manifest, data["pcm"]["path"]))
        else:
            retained = next((a for a in manifest.files if str(a.sha256) == data["input"]["sha256"]), None)
            if retained is None:
                raise invalid("request", "Request preparation has no retained source audio")
            source = work / ("retained." + Path(retained.path).suffix.lstrip("."))
            source.write_bytes(_artifact_bytes(directory, manifest, retained.path))
            run(runner, _ffmpeg(source, reference, preparation.options["filters"],
                               ["-c:a", "pcm_s16le", "-ar", "16000", "-ac", "1"]))
        if str(Sha256.of(reference.read_bytes())) != data["output"]["sha256"]:
            raise invalid("request", "Regenerated reference PCM differs from its retained digest")
        output = work / ("upload." + adaptation["format"])
        flags = ["-bitexact", "-flags:a", "+bitexact"] if adaptation.get("bitexact") else []
        run(runner, ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-n", "-i", str(reference),
                     "-map", "0:a:0", "-vn", "-map_metadata", "-1", "-af", adaptation["filters"],
                     *flags, *adaptation["codec_args"], str(output)])
        audio = output.read_bytes()
        serial = value["regeneration"].get("ogg_serial")
        if serial is not None:
            audio = ogg_serial.restore(audio, serial)
        return assemble(value, audio)


def reconstruct_request(directory, path, *, runner=subprocess_runner):
    from .everyday import _artifact_bytes, _records

    manifest, _ = _records(Path(directory))
    artifact = next((a for a in manifest.files if a.path == path), None)
    if artifact is None or artifact.role not in ("http-request-body", "http-request-recipe"):
        raise invalid("request", "Expected an inventoried HTTP request artifact")
    body = _artifact_bytes(Path(directory), manifest, path)
    return regenerate(directory, json.loads(body), runner=runner) if artifact.role == "http-request-recipe" else body


def reconstruct_snapshot(directory, snapshot, *, runner=subprocess_runner):
    if "payload_base64" in snapshot:
        body = base64.b64decode(snapshot["payload_base64"], validate=True)
    elif snapshot.get("payload_artifact"):
        body = reconstruct_request(directory, snapshot["payload_artifact"]["path"], runner=runner)
    else:
        from .everyday import _artifact_bytes, _records
        manifest, _ = _records(Path(directory))
        literal = next((a for a in manifest.files if a.role == "http-request-body"
                        and str(a.sha256) == snapshot["payload_sha256"]), None)
        body = (_artifact_bytes(Path(directory), manifest, literal.path) if literal else
                regenerate(directory, snapshot["payload_recipe"], runner=runner))
    if str(Sha256.of(body)) != snapshot["payload_sha256"] or len(body) != snapshot.get("payload_bytes", len(body)):
        raise invalid("request", "Snapshot payload differs from its retained digest or length")
    return body
