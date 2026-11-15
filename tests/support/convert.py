import json
import shutil
import pytest
from ai_transcribe.evidence import read_bytes
from ai_transcribe.domain import Sha256, json_bytes
from ai_transcribe.evidence import verify_bundle
import support


FIXTURE = support.FIXTURES / "conversion"


TIMED = "projection-00000000000000000000000000000004"


OUTPUTS = {"md": "transcript.md", "vtt": "transcript.vtt", "srt": "transcript.srt",
           "segments-jsonl": "segments.jsonl"}


@pytest.fixture
def bundle(tmp_path):
    directory = tmp_path / "bundle"
    shutil.copytree(FIXTURE / "bundle", directory)
    assert verify_bundle(directory) == ()
    return directory


def rewrite_projection(bundle, projection, transform):
    path = bundle / f"projections/{projection}.jsonl"
    rows = list(map(json.loads, read_bytes(path).splitlines()))
    transform(rows)
    body = b"".join(json_bytes(row) for row in rows)
    path.write_bytes(body)
    manifest_path = bundle / "manifest.json"
    manifest = json.loads(read_bytes(manifest_path))
    artifact = next(row for row in manifest["projections"] if row["path"] == f"projections/{projection}.jsonl")
    artifact.update(sha256=str(Sha256.of(body)), bytes=len(body))
    manifest_path.write_bytes(json_bytes(manifest))
    assert verify_bundle(bundle) == ()
