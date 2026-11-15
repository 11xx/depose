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
    def classify(self, reference, executable, *, work_directory, options, writer):
        from ai_transcribe.phonotope import EVIDENCE, _map, retained_document

        directory = Path(work_directory) / "historical"
        historical_bundle(directory, {"pcm_sha256": str(reference.content.sha256), "samples": reference.samples,
            "sample_rate": reference.sample_rate, "format": "s16le-mono", "clock": reference.clock.to_dict()})
        evidence, state = retained_document((directory / "evidence.json").read_bytes(), EVIDENCE)
        assert state == "historical"
        manifest = json.loads((directory / "manifest.json").read_bytes())
        retained = {m["path"]: writer.add_file(directory / m["path"],
            extension="track" if m["role"] == "track" else "json", role="phonotope-" + m["role"]).to_dict()
            for m in manifest["files"]}
        manifest_ref = writer.add_file(directory / "manifest.json", extension="json", role="phonotope-manifest")
        from ai_transcribe.domain import Reference
        refs = tuple(Reference.from_dict(r) for r in retained.values())
        result = _map({name: writer.directory / r["path"] for name, r in retained.items()}, evidence,
                      reference, (*refs, manifest_ref), track_references=retained)
        return replace(result, options={**result.options, "bundle": {
            "manifest": manifest_ref.to_dict(), "files": retained, **summary(directory)}})
