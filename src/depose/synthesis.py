"""External synthesis contributions over digest-bound transcript readings."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from .domain import (EvidenceRecord, IdKind, OpaqueId, Producer, Reference, Sha256, Wire,
                     require_kind)
from .evidence import EvidenceWriter, inspect_bundle
from .stage_tools import invalid, published, record

PRODUCER = Producer("ai-transcribe.synthesis", "1")


@dataclass(frozen=True)
class ReadingReference(Wire):
    id: OpaqueId
    sha256: Sha256

    def __post_init__(self):
        require_kind(self.id, IdKind.PROJECTION)


@dataclass(frozen=True)
class Synthesis(Wire):
    producer: str
    readings: tuple[ReadingReference, ...]
    text: str
    schema: Literal["ai-transcribe-synthesis/1"]

    def __post_init__(self):
        if not self.producer.strip() or not self.text.strip():
            raise ValueError("Synthesis requires a named producer and nonempty text")
        if not self.readings or len({reading.id for reading in self.readings}) != len(self.readings):
            raise ValueError("Synthesis requires one or more distinct reading references")


def reading_references(manifest, synthesis):
    artifacts = {artifact.path: artifact for artifact in manifest.projections}
    references = []
    for reading in synthesis.readings:
        path = f"projections/{reading.id}.jsonl"
        if path not in artifacts or artifacts[path].sha256 != reading.sha256:
            raise ValueError("Synthesis reading ID or digest differs from the source manifest")
        references.append(Reference(path))
    return tuple(references)


def publish_synthesis(source: Path, destination: Path, synthesis: Synthesis):
    """Copy the verified source and append the synthesis in a separate manifest-last bundle."""
    from .enrich import _copy_source

    source = source.expanduser().absolute()
    destination = destination.expanduser().absolute()
    if destination.resolve().is_relative_to(source.resolve()):
        raise invalid("output", "Synthesis storage must be outside the source bundle")
    body, manifest = inspect_bundle(source)
    references = reading_references(manifest, synthesis)
    digest = Sha256.of(body)
    with EvidenceWriter(destination, job_id=manifest.job_id, producer=PRODUCER, status=manifest.status) as writer:
        _copy_source(source, manifest, writer)
        source_ref = published(writer.add_bytes(body, extension="json", role="source-manifest"), "source")
        synthesis_ref = record(writer, EvidenceRecord(OpaqueId.mint(IdKind.RECORD), "transcript-synthesis",
            PRODUCER, {}, manifest.status, (source_ref, *references), {
                "source": {"bundle_id": str(manifest.id), "job_id": str(manifest.job_id),
                           "manifest_sha256": str(digest), "manifest": source_ref.to_dict()},
                "synthesis": synthesis.to_dict(),
            }))
        finished = writer.finish()

    return {"bundle": {"path": str(destination), "bundle_id": str(finished.id), "job_id": str(finished.job_id),
                       "manifest_sha256": str(Sha256.of(finished.to_bytes()))},
            "record": synthesis_ref.to_dict()}
