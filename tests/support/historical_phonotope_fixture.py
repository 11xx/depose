"""Retained v1 evidence with rule-free projection options."""
from dataclasses import replace
import json
from pathlib import Path

from support.phonotope_fixture import bundle, canonical, digest, summary


def historical_bundle(directory, descriptor, mode="music"):
    bundle(directory, descriptor, mode)
    evidence = json.loads((directory / "evidence.json").read_bytes())
    for item in evidence["passes"]:
        values = item["options"]["values"]
        if item["options"]["kind"] == "energy":
            del values["rule"]
        else:
            for cls in values["classes"]:
                del cls["hysteresis"]["rule"]
    for segment in evidence["segments"]:
        del segment["hysteresis"]["rule"]
    body = canonical(evidence)
    (directory / "evidence.json").write_bytes(body)
    partition = json.loads((directory / "partition.json").read_bytes())
    partition["evidence_sha256"] = digest(body)
    (directory / "partition.json").write_bytes(canonical(partition))
    manifest = json.loads((directory / "manifest.json").read_bytes())
    for member in manifest["files"]:
        body = (directory / member["path"]).read_bytes()
        member.update(sha256=digest(body), bytes=len(body))
    (directory / "manifest.json").write_bytes(canonical(manifest))


class HistoricalAdapter:
    def observe(self, reference, executable, *, work_directory, options):
        from ai_transcribe.phonotope import EVIDENCE, _map, retained_document

        directory = Path(work_directory) / "historical"
        historical_bundle(directory, {"pcm_sha256": str(reference.content.sha256), "samples": reference.samples,
            "sample_rate": reference.sample_rate, "format": "s16le-mono", "clock": reference.clock.to_dict()})
        evidence, state = retained_document((directory / "evidence.json").read_bytes(), EVIDENCE)
        assert state == "historical"
        manifest = json.loads((directory / "manifest.json").read_bytes())
        from ai_transcribe.pipeline.effects import publish_file
        retained = {}
        for member in manifest["files"]:
            ref = yield from publish_file(directory / member["path"],
                extension="track" if member["role"] == "track" else "json", role="phonotope-" + member["role"])
            retained[member["path"]] = ref.to_dict()
        manifest_ref = yield from publish_file(directory / "manifest.json", extension="json", role="phonotope-manifest")
        from ai_transcribe.domain import Reference
        refs = tuple(Reference.from_dict(r) for r in retained.values())
        result = _map({name: directory / name for name in retained}, evidence,
                      reference, (*refs, manifest_ref), track_references=retained)
        vocal = result.options.get("vocal_evidence")
        return replace(result, options={**result.options, "bundle": {
            "manifest": manifest_ref.to_dict(), "files": retained, **summary(directory)}}), directory / vocal["track"]["path"] if vocal else None

    def classify(self, reference, executable, *, work_directory, options, writer):
        from ai_transcribe.pipeline.retention import retain
        result, _ = retain(writer, self.observe(reference, executable, work_directory=work_directory, options=options))
        return result
