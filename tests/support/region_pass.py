from ai_transcribe.evidence import read_bytes
import json
from dataclasses import replace


from ai_transcribe.domain import (TranscriptHeader)
from ai_transcribe.local.executable import register_executable
from support.provider_surface import records
from ai_transcribe.pipeline.effects import publish_bytes
from support.regions import region_map_stage


class FakeAdapter:
    def __init__(self, cells, *, failure=None, mutate=False):
        self.cells, self.failure, self.mutate = cells, failure, mutate
        self.calls = []

    def observe(self, reference, executable, *, work_directory, options):
        plans = [r for r in records(work_directory.parent / "bundle") if r.kind == "pass-plan"
                 and r.data["kind"] == "classify-regions"]
        assert len(plans) == 1
        assert plans[0].data["reference_pcm"]["sha256"] == str(reference.content.sha256)
        assert plans[0].data["clock"] == reference.clock.to_dict()
        assert plans[0].data["provider"]["executable"] == executable.identity
        assert all("sha256" in item and "bytes" in item for item in plans[0].data["inputs"])
        assert options == {"device": "cpu", "threads": 1}
        raw = executable.run([]).stdout
        self.calls.append(raw)
        output = yield from publish_bytes(raw, extension="txt", role="region-provider-output")
        if self.failure:
            raise self.failure
        if self.mutate:
            reference.path.write_bytes(b"changed reference")
        track_path = work_directory / "fixture-vocal.track"
        speech_map = yield from region_map_stage(reference, self.cells, keep_track=True, track_path=track_path)
        return replace(speech_map, references=(*speech_map.references, output)), track_path


def register(policy, tmp_path):
    binary = tmp_path / "example-detector"
    binary.write_text('#!/bin/sh\nprintf "example-detector 1\\n"\n')
    binary.chmod(0o755)
    register_executable("phonotope", binary, paths=policy.paths)
    return binary


def projections(directory):
    results = []
    for path in (directory / "projections").glob("*.jsonl"):
        rows = [json.loads(line) for line in read_bytes(path).decode("utf-8").splitlines()]
        results.append((TranscriptHeader.from_dict(rows[0]), rows[1:]))
    return results
