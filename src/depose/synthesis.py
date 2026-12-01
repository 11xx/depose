"""External synthesis contributions over digest-bound transcript readings."""
from __future__ import annotations

import math
import os
from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Any, Literal

from . import _archive as archive
from . import _durability as disk
from .domain import (Artifact, EvidenceManifest, EvidenceRecord, IdKind, OpaqueId, Producer,
                     Reference, Sha256, Wire, json_bytes, require_kind)
from .evidence import EvidenceWriter, inspect_bundle
from .stage_tools import invalid, published, record

PRODUCER = Producer("ai-transcribe.synthesis", "1")
SYNTHESIS_SCHEMA_V1 = "ai-transcribe-synthesis/1"
SYNTHESIS_SCHEMA_V2 = "ai-transcribe-synthesis/2"
SYNTHESIS_EXPORT_SCHEMA = "ai-transcribe-synthesis-export/1"
SYNTHESIS_DESCRIPTOR_SCHEMA = "ai-transcribe-synthesis-descriptor/1"
SYNTHESIS_FORMATS = ("md", "vtt", "srt", "segments-jsonl")


def parse_producer_coordinate(value: str) -> tuple[str, str, str]:
    """Parse and validate a canonical `harness:model#effort` synthesis producer coordinate."""
    if not isinstance(value, str) or not value:
        raise ValueError("Synthesis producer must be a nonempty harness:model#effort coordinate")
    if any(ch.isspace() or ord(ch) < 32 for ch in value):
        raise ValueError("Synthesis producer must be a single whitespace-free harness:model#effort coordinate")
    colon = value.find(":")
    hash_pos = value.rfind("#")
    if colon <= 0 or hash_pos <= colon + 1 or hash_pos >= len(value) - 1:
        raise ValueError("Synthesis producer must have the form harness:model#effort")
    harness = value[:colon]
    model = value[colon + 1:hash_pos]
    effort = value[hash_pos + 1:]
    if ":" in harness or "#" in harness or "#" in model or ":" in effort or "#" in effort:
        raise ValueError("Synthesis producer must have the form harness:model#effort")
    if any(part.lower() == "unknown" for part in (harness, model, effort)):
        raise ValueError("Synthesis producer coordinates must not use 'unknown' placeholders")
    return harness, model, effort


@dataclass(frozen=True)
class SynthesisSegment(Wire):
    start: float
    end: float
    text: str

    def __post_init__(self):
        if (isinstance(self.start, bool) or isinstance(self.end, bool)
                or not math.isfinite(self.start) or not math.isfinite(self.end)
                or self.start < 0.0 or self.end < self.start):
            raise ValueError("Synthesis segment requires finite ordered non-negative start and end seconds")
        if not self.text.strip():
            raise ValueError("Synthesis segment requires nonempty text")


@dataclass(frozen=True)
class ReadingReference(Wire):
    id: OpaqueId
    sha256: Sha256
    bundle_id: OpaqueId | None = None
    manifest_sha256: Sha256 | None = None

    def __post_init__(self):
        require_kind(self.id, IdKind.PROJECTION)
        if self.bundle_id is not None:
            require_kind(self.bundle_id, IdKind.BUNDLE)
        if (self.bundle_id is None) != (self.manifest_sha256 is None):
            raise ValueError("Reading reference must specify both bundle_id and manifest_sha256, or neither")

    def to_dict(self):
        value = super().to_dict()
        if self.bundle_id is None:
            value.pop("bundle_id", None)
            value.pop("manifest_sha256", None)
        return value


@dataclass(frozen=True)
class Synthesis(Wire):
    producer: str
    readings: tuple[ReadingReference, ...]
    text: str
    schema: Literal["ai-transcribe-synthesis/1", "ai-transcribe-synthesis/2"]
    harness: str | None = None
    model: str | None = None
    effort: str | None = None
    authoritative: bool | None = None
    no_speech: bool = False
    segments: tuple[SynthesisSegment, ...] = ()
    notes: str | None = None

    @staticmethod
    def _wire_input(value):
        if not isinstance(value, dict) or value.get("schema") != SYNTHESIS_SCHEMA_V2:
            return value
        data = dict(value)
        if "producer" not in data and all(isinstance(data.get(k), str) for k in ("harness", "model", "effort")):
            data["producer"] = f"{data['harness']}:{data['model']}#{data['effort']}"
        if isinstance(data.get("producer"), str):
            try:
                harness, model, effort = parse_producer_coordinate(data["producer"])
            except ValueError:
                pass
            else:
                if data.get("harness") is None:
                    data["harness"] = harness
                if data.get("model") is None:
                    data["model"] = model
                if data.get("effort") is None:
                    data["effort"] = effort
        if data.get("authoritative") is None:
            data["authoritative"] = True
        if data.get("no_speech") is True and "text" not in data:
            data["text"] = ""
        return data

    def __post_init__(self):
        if not self.producer.strip():
            raise ValueError("Synthesis requires a named producer")
        if not isinstance(self.no_speech, bool):
            raise ValueError("Synthesis no_speech flag must be a boolean")
        if not self.readings:
            raise ValueError("Synthesis requires one or more distinct reading references")
        keys = [(reading.bundle_id, reading.id) for reading in self.readings]
        if len(set(keys)) != len(keys):
            raise ValueError("Synthesis requires one or more distinct reading references")
        if self.schema == SYNTHESIS_SCHEMA_V1:
            if not self.text.strip():
                raise ValueError("Synthesis requires a named producer and nonempty text")
            if (self.harness is not None or self.model is not None or self.effort is not None
                    or self.authoritative is not None or self.no_speech or self.segments
                    or self.notes is not None or any(r.bundle_id is not None for r in self.readings)):
                raise ValueError("ai-transcribe-synthesis/1 does not support v2 synthesis fields")
            return
        harness, model, effort = parse_producer_coordinate(self.producer)
        if (self.harness, self.model, self.effort) != (harness, model, effort):
            raise ValueError("Synthesis harness, model, and effort must match producer harness:model#effort")
        if not isinstance(self.authoritative, bool):
            raise ValueError("Synthesis authoritative flag must be a boolean")
        if self.no_speech:
            if self.text.strip() or self.segments:
                raise ValueError("No-speech synthesis must have empty text and no segments")
            if self.notes is None or not self.notes.strip():
                raise ValueError("No-speech synthesis requires nonempty reconciliation notes")
        else:
            if not self.text.strip():
                raise ValueError("Synthesis requires a named producer and nonempty text")
        for previous, current in zip(self.segments, self.segments[1:]):
            if current.start < previous.start:
                raise ValueError("Synthesis segments must have non-decreasing start times")
        if self.notes is not None and not self.notes.strip():
            raise ValueError("Synthesis notes must be nonempty when supplied")

    def to_dict(self):
        value = super().to_dict()
        value["readings"] = [reading.to_dict() for reading in self.readings]
        for optional in ("harness", "model", "effort", "authoritative", "notes"):
            if value.get(optional) is None:
                value.pop(optional, None)
        if not self.no_speech:
            value.pop("no_speech", None)
        if not self.segments:
            value.pop("segments", None)
        return value


def reading_references(manifest, synthesis):
    artifacts = {artifact.path: artifact for artifact in manifest.projections}
    references = []
    for reading in synthesis.readings:
        if reading.bundle_id is not None and reading.bundle_id != manifest.id:
            raise ValueError("Synthesis reading references a different bundle")
        path = f"projections/{reading.id}.jsonl"
        if path not in artifacts or artifacts[path].sha256 != reading.sha256:
            raise ValueError("Synthesis reading ID or digest differs from the source manifest")
        references.append(Reference(path))
    return tuple(references)


def _acquisition_record(records: list[EvidenceRecord]) -> tuple[EvidenceRecord, Sha256]:
    acquisitions = [item for item in records if item.kind == "acquisition"]
    if len(acquisitions) != 1:
        raise ValueError("Cross-bundle synthesis requires exactly one acquisition record per source bundle")
    acquisition = acquisitions[0]
    try:
        content_sha = Sha256.parse(acquisition.data["observation"]["content"]["sha256"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("Source acquisition lacks a verified input audio SHA-256") from exc
    return acquisition, content_sha


def _read_bundle_file(root: int, path: str, expected_artifact: Artifact, *, max_bytes: int | None = None) -> bytes:
    folder_name, filename = path.split("/", 1)
    folder = os.open(folder_name, disk._DIRECTORY_FLAGS, dir_fd=root)
    try:
        limit = expected_artifact.bytes if max_bytes is None else min(expected_artifact.bytes, max_bytes)
        body = archive.read_regular(folder, filename, limit=limit)
    finally:
        os.close(folder)
    if len(body) != expected_artifact.bytes or Sha256.of(body) != expected_artifact.sha256:
        raise ValueError(f"Retained artifact digest or length differs: {path}")
    return body


def publish_synthesis(source: Path, destination: Path, synthesis: Synthesis, *,
                      extra_sources: tuple[Path, ...] = ()):
    """Copy the verified source and append the synthesis in a separate manifest-last bundle."""
    from .enrich import _copy_source

    source = source.expanduser().absolute()
    destination = destination.expanduser().absolute()
    extra_paths = tuple(Path(path).expanduser().absolute() for path in extra_sources)
    resolved_dest = destination.resolve()
    for candidate in (source, *extra_paths):
        if resolved_dest.is_relative_to(candidate.resolve()):
            raise invalid("output", "Synthesis storage must be outside every source bundle")

    primary_records: list[EvidenceRecord] = []
    body, manifest = inspect_bundle(source, records=primary_records)
    digest = Sha256.of(body)

    if not extra_paths:
        for reading in synthesis.readings:
            if reading.bundle_id is not None and (
                    reading.bundle_id != manifest.id or reading.manifest_sha256 != digest):
                raise ValueError("Synthesis reading bundle or manifest digest differs from the source bundle")
        references = reading_references(manifest, synthesis)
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

    if synthesis.schema != SYNTHESIS_SCHEMA_V2:
        raise ValueError("Cross-bundle synthesis requires ai-transcribe-synthesis/2")
    _, primary_audio_sha = _acquisition_record(primary_records)

    extras_by_id: dict[OpaqueId, dict[str, Any]] = {}
    extra_order: list[OpaqueId] = []
    for extra_path in extra_paths:
        erecords: list[EvidenceRecord] = []
        ebody, emanifest = inspect_bundle(extra_path, records=erecords)
        edigest = Sha256.of(ebody)
        if emanifest.id == manifest.id or emanifest.id in extras_by_id:
            raise ValueError("Extra source bundles must have distinct bundle IDs from the primary source")
        eacq, eaudio_sha = _acquisition_record(erecords)
        if eaudio_sha != primary_audio_sha:
            raise ValueError("Source bundles must share the same verified input audio SHA-256")
        extras_by_id[emanifest.id] = {
            "path": extra_path,
            "body": ebody,
            "manifest": emanifest,
            "digest": edigest,
            "acquisition": eacq,
            "projections": {a.path: a for a in emanifest.projections},
            "readings": [],
        }
        extra_order.append(emanifest.id)

    primary_projections = {a.path: a for a in manifest.projections}
    planned_readings: list[tuple[str, Any]] = []
    for reading in synthesis.readings:
        proj_path = f"projections/{reading.id}.jsonl"
        if reading.bundle_id is None or reading.bundle_id == manifest.id:
            if reading.manifest_sha256 is not None and reading.manifest_sha256 != digest:
                raise ValueError("Synthesis reading manifest digest differs from the primary source bundle")
            if proj_path not in primary_projections or primary_projections[proj_path].sha256 != reading.sha256:
                raise ValueError("Synthesis reading ID or digest differs from the source manifest")
            planned_readings.append(("primary", Reference(proj_path)))
        else:
            extra = extras_by_id.get(reading.bundle_id)
            if extra is None:
                raise ValueError(f"Synthesis reading references unprovided source bundle {reading.bundle_id}")
            if reading.manifest_sha256 != extra["digest"]:
                raise ValueError("Synthesis reading manifest digest differs from the extra source bundle")
            if proj_path not in extra["projections"] or extra["projections"][proj_path].sha256 != reading.sha256:
                raise ValueError("Synthesis reading ID or digest differs from the extra source manifest")
            raw_proj = archive.read_bytes(extra["path"] / proj_path)
            if Sha256.of(raw_proj) != reading.sha256:
                raise ValueError("Extra source projection bytes differ from recorded digest")
            extra["readings"].append((reading, raw_proj))
            planned_readings.append(("extra", (reading.bundle_id, reading.id)))

    for bid in extra_order:
        if not extras_by_id[bid]["readings"]:
            raise ValueError(f"Extra source bundle {bid} has no readings referenced by synthesis")

    with EvidenceWriter(destination, job_id=manifest.job_id, producer=PRODUCER, status=manifest.status) as writer:
        _copy_source(source, manifest, writer)
        source_ref = published(writer.add_bytes(body, extension="json", role="source-manifest"), "source")
        extra_records_data = []
        extra_header_refs: list[Reference] = []
        external_reading_refs: dict[tuple[OpaqueId, OpaqueId], Reference] = {}
        for bid in extra_order:
            extra = extras_by_id[bid]
            emanifest_ref = published(writer.add_bytes(extra["body"], extension="json", role="source-manifest"), "extra")
            eacq_path = f"records/{extra['acquisition'].id}.json"
            eacq_bytes = archive.read_bytes(extra["path"] / eacq_path)
            eacq_ref = published(writer.add_bytes(eacq_bytes, extension="json", role="source-acquisition"), "extra")
            extra_header_refs.extend((emanifest_ref, eacq_ref))
            bound_readings = []
            for reading, raw_proj in extra["readings"]:
                er_ref = published(writer.add_bytes(raw_proj, extension="jsonl", role="external-reading"), "extra")
                external_reading_refs[(bid, reading.id)] = er_ref
                bound_readings.append({
                    "id": str(reading.id),
                    "sha256": str(reading.sha256),
                    "path": er_ref.path,
                })
            extra_records_data.append({
                "bundle_id": str(extra["manifest"].id),
                "job_id": str(extra["manifest"].job_id),
                "manifest_sha256": str(extra["digest"]),
                "manifest": emanifest_ref.to_dict(),
                "acquisition_id": str(extra["acquisition"].id),
                "acquisition": eacq_ref.to_dict(),
                "readings": bound_readings,
            })

        bound_reading_refs = tuple(
            ref if kind == "primary" else external_reading_refs[ref]
            for kind, ref in planned_readings
        )
        all_refs = tuple(dict.fromkeys((source_ref, *extra_header_refs, *bound_reading_refs)))
        synthesis_ref = record(writer, EvidenceRecord(OpaqueId.mint(IdKind.RECORD), "transcript-synthesis",
            PRODUCER, {}, manifest.status, all_refs, {
                "source": {"bundle_id": str(manifest.id), "job_id": str(manifest.job_id),
                           "manifest_sha256": str(digest), "manifest": source_ref.to_dict()},
                "extra_sources": extra_records_data,
                "synthesis": synthesis.to_dict(),
            }))
        finished = writer.finish()

    return {"bundle": {"path": str(destination), "bundle_id": str(finished.id), "job_id": str(finished.job_id),
                       "manifest_sha256": str(Sha256.of(finished.to_bytes()))},
            "record": synthesis_ref.to_dict()}


def verify_synthesis_record(root: int, manifest: EvidenceManifest, record: EvidenceRecord,
                            entries: dict[str, tuple[Artifact, str]],
                            contribution_source) -> None:
    """Verify a transcript-synthesis record against the bundle closure (single or cross-bundle)."""
    synthesis = Synthesis.from_dict(record.data["synthesis"])
    source, _, source_ref = contribution_source(root, record, entries)
    if source.job_id != manifest.job_id or source.id == manifest.id:
        raise ValueError("Synthesis must identify a separate source bundle for the same job")
    source_digest = Sha256.parse(record.data["source"]["manifest_sha256"])

    extra_sources = record.data.get("extra_sources")
    if not extra_sources:
        for reading in synthesis.readings:
            if reading.bundle_id is not None and (
                    reading.bundle_id != source.id or reading.manifest_sha256 != source_digest):
                raise ValueError("Synthesis reading bundle or manifest digest differs from the source bundle")
        if (source_ref, *reading_references(source, synthesis)) != record.references:
            raise ValueError("Synthesis readings must be bound closure references")
        return

    if synthesis.schema != SYNTHESIS_SCHEMA_V2:
        raise ValueError("Cross-bundle synthesis requires ai-transcribe-synthesis/2")
    if not isinstance(extra_sources, list):
        raise ValueError("extra_sources must be a list")

    # Verify primary bundle's acquisition audio SHA-256 directly from the verified closure.
    primary_acquisitions = []
    for artifact in source.records:
        if artifact.role == "acquisition":
            body = _read_bundle_file(root, artifact.path, entries[artifact.path][0])
            primary_acquisitions.append(EvidenceRecord.from_bytes(body))
    _, primary_audio_sha = _acquisition_record(primary_acquisitions)

    verified_extras: dict[OpaqueId, dict[str, Any]] = {}
    extra_header_refs: list[Reference] = []
    for entry in extra_sources:
        if not isinstance(entry, dict):
            raise ValueError("Invalid extra source entry")
        mref = Reference.from_dict(entry["manifest"])
        aref = Reference.from_dict(entry["acquisition"])
        if mref.path not in entries or not mref.path.startswith("files/"):
            raise ValueError("Extra source manifest must be an inventoried file")
        if aref.path not in entries or not aref.path.startswith("files/"):
            raise ValueError("Extra source acquisition must be an inventoried file")
        martifact = entries[mref.path][0]
        mbody = _read_bundle_file(root, mref.path, martifact, max_bytes=archive.MANIFEST_MAX_BYTES)
        if str(martifact.sha256) != entry["manifest_sha256"]:
            raise ValueError("Extra source manifest digest differs")
        emanifest = EvidenceManifest.from_bytes(mbody)
        if str(emanifest.id) != entry["bundle_id"] or str(emanifest.job_id) != entry["job_id"]:
            raise ValueError("Extra source manifest identities differ")
        if emanifest.id in (source.id, manifest.id) or emanifest.id in verified_extras:
            raise ValueError("Extra source bundle ID must be unique and distinct from primary source")

        aartifact = entries[aref.path][0]
        abody = _read_bundle_file(root, aref.path, aartifact)
        eacq = EvidenceRecord.from_bytes(abody)
        if eacq.kind != "acquisition" or str(eacq.id) != entry["acquisition_id"]:
            raise ValueError("Extra source acquisition record identity differs")
        expected_acq_path = f"records/{eacq.id}.json"
        erecords_by_path = {a.path: a for a in emanifest.records}
        if expected_acq_path not in erecords_by_path or erecords_by_path[expected_acq_path].sha256 != aartifact.sha256:
            raise ValueError("Extra source acquisition is not bound by its source manifest")
        _, eaudio_sha = _acquisition_record([eacq])
        if eaudio_sha != primary_audio_sha:
            raise ValueError("Extra source bundle audio SHA-256 differs from primary source")

        eproj_by_path = {a.path: a for a in emanifest.projections}
        bound_readings: dict[OpaqueId, tuple[Sha256, Reference]] = {}
        for item in entry["readings"]:
            rid = OpaqueId.parse(item["id"])
            require_kind(rid, IdKind.PROJECTION)
            rsha = Sha256.parse(item["sha256"])
            rpath = item["path"]
            if rpath not in entries or not rpath.startswith("files/"):
                raise ValueError("Extra source reading must be an inventoried file")
            rartifact = entries[rpath][0]
            if rartifact.sha256 != rsha:
                raise ValueError("Extra source reading file digest differs")
            orig_proj = eproj_by_path.get(f"projections/{rid}.jsonl")
            if orig_proj is None or orig_proj.sha256 != rsha:
                raise ValueError("Synthesis reading ID or digest differs from the extra source manifest")
            bound_readings[rid] = (rsha, Reference(rpath))

        verified_extras[emanifest.id] = {
            "digest": martifact.sha256,
            "readings": bound_readings,
        }
        extra_header_refs.extend((mref, aref))

    primary_projs = {a.path: a for a in source.projections}
    reading_refs: list[Reference] = []
    for reading in synthesis.readings:
        if reading.bundle_id is None or reading.bundle_id == source.id:
            if reading.manifest_sha256 is not None and reading.manifest_sha256 != source_digest:
                raise ValueError("Synthesis reading manifest digest differs from the primary source")
            path = f"projections/{reading.id}.jsonl"
            if path not in primary_projs or primary_projs[path].sha256 != reading.sha256:
                raise ValueError("Synthesis reading ID or digest differs from the source manifest")
            reading_refs.append(Reference(path))
        else:
            extra = verified_extras.get(reading.bundle_id)
            if extra is None or reading.manifest_sha256 != extra["digest"]:
                raise ValueError("Synthesis reading references an unverified source bundle")
            bound = extra["readings"].get(reading.id)
            if bound is None or bound[0] != reading.sha256:
                raise ValueError("Synthesis reading ID or digest differs from the extra source manifest")
            reading_refs.append(bound[1])

    expected_refs = tuple(dict.fromkeys((source_ref, *extra_header_refs, *reading_refs)))
    if expected_refs != record.references:
        raise ValueError("Synthesis readings must be bound closure references")


def select_synthesis(records: list[EvidenceRecord], selector: str | None = None) -> tuple[EvidenceRecord, Synthesis]:
    """Select an explicit synthesis record ID or the latest authoritative synthesis."""
    syntheses = [item for item in records if item.kind == "transcript-synthesis"]
    if not syntheses:
        raise invalid("synthesis", "Bundle contains no transcript-synthesis records")
    if selector is None or selector == "authoritative":
        for item in reversed(syntheses):
            parsed = Synthesis.from_dict(item.data["synthesis"])
            if parsed.authoritative is True:
                return item, parsed
        raise invalid("synthesis", "Bundle contains no authoritative transcript-synthesis record")
    try:
        wanted = OpaqueId.parse(selector)
        require_kind(wanted, IdKind.RECORD)
    except ValueError as exc:
        raise invalid("synthesis", "Expected 'authoritative' or a synthesis record ID") from exc
    for item in syntheses:
        if item.id == wanted:
            return item, Synthesis.from_dict(item.data["synthesis"])
    raise invalid("synthesis", f"Synthesis record {selector} is absent from the verified bundle")


def _format_hms(seconds: float) -> str:
    whole = int(Decimal(str(seconds)).quantize(Decimal("1"), rounding=ROUND_HALF_UP))
    hours, rem = divmod(whole, 3600)
    minutes, secs = divmod(rem, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def _format_cue_time(seconds: float, *, sep: str) -> str:
    ms = int((Decimal(str(seconds)) * Decimal(1000)).quantize(Decimal("1"), rounding=ROUND_HALF_UP))
    total_secs, millis = divmod(ms, 1000)
    hours, rem = divmod(total_secs, 3600)
    minutes, secs = divmod(rem, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}{sep}{millis:03d}"


def render_synthesis(synthesis: Synthesis, synthesis_id: str, fmt: str, *,
                     bundle_id: str, manifest_sha256: str) -> bytes:
    """Deterministically render a verified synthesis to md, vtt, srt, or segments-jsonl."""
    if fmt == "jsonl":
        fmt = "segments-jsonl"
    if fmt not in SYNTHESIS_FORMATS:
        raise invalid("format", f"Unsupported synthesis export format: {fmt}")
    if fmt in ("vtt", "srt") and not synthesis.segments and not synthesis.no_speech:
        raise invalid("format", f"Timed synthesis segments are required for {fmt} export")

    if fmt == "md":
        lines = ["# Authoritative Transcript Synthesis" if synthesis.authoritative else "# Transcript Synthesis", ""]
        lines.append(f"- Producer: `{synthesis.producer}`")
        if synthesis.harness and synthesis.model and synthesis.effort:
            lines.append(f"- Coordinate: harness=`{synthesis.harness}`, model=`{synthesis.model}`, effort=`{synthesis.effort}`")
        lines.append(f"- Synthesis record: `{synthesis_id}`")
        lines.append(f"- Bundle: `{bundle_id}` (`sha256:{manifest_sha256}`)")
        if synthesis.no_speech:
            lines.append("- Result: `no-speech`")
        readings_list = ", ".join(
            f"`{r.id}` (`{str(r.sha256)[:12]}`)" for r in synthesis.readings
        )
        lines.append(f"- Source readings: {readings_list}")
        if synthesis.notes:
            lines.append(f"- Notes: {synthesis.notes.strip()}")
        lines.append("")
        if synthesis.no_speech:
            return ("\n".join(lines)).encode("utf-8")
        if synthesis.segments:
            for seg in synthesis.segments:
                lines.append(f"**[{_format_hms(seg.start)}–{_format_hms(seg.end)}]** {seg.text.strip()}")
                lines.append("")
        else:
            lines.append(synthesis.text.strip())
            lines.append("")
        return ("\n".join(lines)).encode("utf-8")

    if fmt == "vtt":
        note_parts = [f"synthesis={synthesis_id}", f"producer={synthesis.producer}"]
        if synthesis.no_speech:
            note_parts.append("no_speech=true")
        note_parts.append(f"manifest_sha256={manifest_sha256}")
        lines = [
            "WEBVTT",
            "",
            "NOTE " + " ".join(note_parts),
            "",
        ]
        for seg in synthesis.segments:
            lines.append(f"{_format_cue_time(seg.start, sep='.')} --> {_format_cue_time(seg.end, sep='.')}")
            lines.append(seg.text.strip())
            lines.append("")
        return ("\n".join(lines)).encode("utf-8")

    if fmt == "srt":
        lines = []
        for idx, seg in enumerate(synthesis.segments, 1):
            lines.append(str(idx))
            lines.append(f"{_format_cue_time(seg.start, sep=',')} --> {_format_cue_time(seg.end, sep=',')}")
            lines.append(seg.text.strip())
            lines.append("")
        return ("\n".join(lines)).encode("utf-8")

    # segments-jsonl
    header = {
        "kind": "header",
        "schema": SYNTHESIS_EXPORT_SCHEMA,
        "bundle_id": bundle_id,
        "manifest_sha256": manifest_sha256,
        "synthesis_id": synthesis_id,
        "producer": synthesis.producer,
        **({"harness": synthesis.harness, "model": synthesis.model, "effort": synthesis.effort}
           if synthesis.harness else {}),
        "authoritative": bool(synthesis.authoritative),
        **({"no_speech": True} if synthesis.no_speech else {}),
        "readings": [r.to_dict() for r in synthesis.readings],
        **({"notes": synthesis.notes} if synthesis.notes else {}),
    }
    rows = [json_bytes(header)]
    if synthesis.no_speech:
        return b"".join(rows)
    if synthesis.segments:
        for idx, seg in enumerate(synthesis.segments):
            rows.append(json_bytes({
                "kind": "segment",
                "index": idx,
                "start": seg.start,
                "end": seg.end,
                "text": seg.text.strip(),
            }))
    else:
        rows.append(json_bytes({"kind": "document", "text": synthesis.text.strip()}))
    return b"".join(rows)


def export_synthesis(bundle: Path, *, selector: str | None = None, format: str, output: Path) -> dict[str, Any]:
    """Verify bundle closure, render the selected synthesis, and publish output plus descriptor."""
    from .convert import _publish, descriptor_path

    records: list[EvidenceRecord] = []
    manifest_bytes, manifest = inspect_bundle(bundle, records=records)
    manifest_sha256 = str(Sha256.of(manifest_bytes))
    rec, synthesis = select_synthesis(records, selector)
    body = render_synthesis(synthesis, str(rec.id), format, bundle_id=str(manifest.id), manifest_sha256=manifest_sha256)
    output = Path(output)
    descriptor = {
        "schema": SYNTHESIS_DESCRIPTOR_SCHEMA,
        "source": {
            "bundle_id": str(manifest.id),
            "job_id": str(manifest.job_id),
            "manifest_sha256": manifest_sha256,
            "synthesis_id": str(rec.id),
            "producer": synthesis.producer,
            **({"harness": synthesis.harness, "model": synthesis.model, "effort": synthesis.effort}
               if synthesis.harness else {}),
            "authoritative": bool(synthesis.authoritative),
            "readings": [r.to_dict() for r in synthesis.readings],
        },
        "converter": {"name": f"depose.synthesis.export.{format}", "version": "1"},
        "output": Artifact(output.name, Sha256.of(body), len(body), format).to_dict(),
    }

    class _DescriptorBytes:
        def to_bytes(self):
            return json_bytes(descriptor)

    _publish(bundle, output, body, _DescriptorBytes())
    return {**descriptor, "descriptor_path": str(descriptor_path(output))}
