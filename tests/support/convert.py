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


UNTIMED = "projection-00000000000000000000000000000005"


def chunk_turns(rows):
    first = rows[2]
    first.update(text="First turn", speaker="A",
                 labels=[{**rows[1]["labels"][0], "label": "singing"}])
    second = {**first, "id": "record-0000000000000000000000000000000c", "text": "Second turn", "speaker": "B"}
    rows.insert(3, second)
    template = next(r for r in rows if r["kind"] == "review-flag")
    template.update(utterance_id=second["id"], reason="marker-phrase: specific text")
    rows.extend({**template, "id": f"record-{index:032x}", "utterance_id": u["id"],
                 "reason": "region-conflict: speech; observations disagree"}
                for index, u in enumerate((first, second), 64))
    rows[0]["options"]["source_units"] = {u["id"]: {"window": "chunk-1"} for u in (first, second)}


def snapshot(directory):
    return {str(path.relative_to(directory)): path.read_bytes()
            for path in directory.rglob("*") if path.is_file()}
