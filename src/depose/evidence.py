"""Manifest-last publication and logical-byte evidence closure verification."""
from __future__ import annotations

import hashlib
import fcntl
import json
import os
import re
import stat
import struct
from collections.abc import Iterable
from dataclasses import replace
from pathlib import Path

from . import _durability as disk
from . import _archive as archive
from ._archive import compress_bundle, read_bytes
from .settings import resolve_existing_prefix, resolve_strict
from .domain import (
    Artifact, Coverage, ErrorCode, EvidenceManifest, EvidenceRecord, Gap, IdKind,
    OpaqueId, Problem, Producer, ProviderFailure, Reference, ReferenceIntegrity,
    ReviewFlag, SchemaError, Sha256, Status, TranscriptHeader, Utterance,
)


class EvidenceWriter:
    def __init__(self, directory: Path, *, job_id: OpaqueId, producer: Producer,
                 status: Status = Status()):
        self.directory = Path(directory)
        self.manifest = EvidenceManifest(OpaqueId.mint(IdKind.BUNDLE), job_id, producer, status)
        self._closed = False
        self._parent = disk.open_directory(resolve_existing_prefix(self.directory.absolute().parent), create=True)
        self._root = None
        self._folders = {}
        try:
            self._root = disk.child_directory(self._parent, self.directory.name)
            try:
                fcntl.flock(self._root, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise disk._conflict("bundle") from exc
            if os.listdir(self._root):
                raise disk._conflict("bundle")
            for folder in ("files", "records", "projections"):
                self._folders[folder] = disk.child_directory(self._root, folder)
        except BaseException:
            self.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def close(self):
        if not self._closed:
            for descriptor in self._folders.values():
                os.close(descriptor)
            if self._root is not None:
                os.close(self._root)
            os.close(self._parent)
            self._closed = True

    def add_bytes(self, data: bytes, *, extension: str, role: str) -> Reference | None:
        return self.add_chunks((data,), extension=extension, role=role)

    def add_chunks(self, chunks: Iterable[bytes], *, extension: str, role: str) -> Reference | None:
        if not re.fullmatch(r"[a-z0-9]{1,16}", extension):
            raise ValueError("extension must be 1..16 lowercase letters or digits")
        return self._publish("files", lambda digest: f"sha256-{digest}.{extension}", chunks,
                             role, gap_path=f"files/unavailable-{OpaqueId.mint(IdKind.RECORD)}.{extension}")

    def add_file(self, source: Path, *, extension: str, role: str) -> Reference | None:
        def chunks():
            path = resolve_strict(Path(source))
            parent = disk.open_directory(path.parent)
            try:
                with os.fdopen(disk.open_regular(parent, path.name), "rb") as handle:
                    yield from archive.logical_chunks(handle)
            finally:
                os.close(parent)
        return self.add_chunks(chunks(), extension=extension, role=role)

    def add_record(self, record: EvidenceRecord) -> Reference | None:
        return self.add_record_bytes(record.to_bytes())

    def add_record_bytes(self, data: bytes) -> Reference | None:
        record = EvidenceRecord.from_bytes(data)
        return self._publish("records", lambda digest: f"{record.id}.json", (data,), record.kind,
                             gap_path=f"records/{record.id}.json")

    def add_projection(self, header: TranscriptHeader,
                       records: Iterable[Utterance | Coverage | ReviewFlag]) -> Reference | None:
        from .attribution import publish, share_references
        records = tuple(records)
        header, records = publish(self, header, records)
        header, records = share_references(header, records)
        if header.job_id != self.manifest.job_id:
            raise ValueError("projection job does not match publication")
        def chunks():
            yield header.to_bytes()
            for record in records:
                yield record.to_bytes()
        return self._publish("projections", lambda digest: f"{header.id}.jsonl", chunks(), "transcript",
                             gap_path=f"projections/{header.id}.jsonl")

    def add_projection_bytes(self, identifier: OpaqueId, data: bytes) -> Reference | None:
        header, _ = _projection(data)
        if header.id != identifier or header.job_id != self.manifest.job_id:
            raise ValueError("projection identity does not match publication")
        return self._publish("projections", lambda digest: f"{identifier}.jsonl", (data,), "transcript",
                             gap_path=f"projections/{identifier}.jsonl")

    def _publish(self, folder, name, chunks, role, *, gap_path):
        if self._closed:
            raise ValueError("writer is closed")
        try:
            target, digest, length = disk.publish_chunks(self._parent, self._folders[folder], name, chunks)
        except ProviderFailure:
            raise
        except disk.SourceFailure as exc:
            cause = exc.__cause__
            if not isinstance(cause, (OSError, ValueError, TypeError)):
                raise cause from exc
            raise ProviderFailure(Problem.make(ErrorCode.INVALID_REQUEST, "Artifact source could not supply valid bytes",
                                               field=gap_path, arguments={"path": gap_path})) from exc
        except OSError:
            problem = Problem.make(ErrorCode.STORAGE_FAILURE, "Artifact could not be published",
                                   field=gap_path, arguments={"path": gap_path})
            self.manifest = replace(self.manifest, gaps=(*self.manifest.gaps, Gap(gap_path, problem)))
            return None
        path = f"{folder}/{target}"
        inventory = getattr(self.manifest, folder)
        artifact = Artifact(path, digest, length, role)
        if any(item.path == path for item in inventory):
            return Reference(path)
        self.manifest = replace(self.manifest, **{folder: (*inventory, artifact)})
        return Reference(path)

    def finish(self) -> EvidenceManifest:
        if self._closed:
            raise ValueError("writer is closed")
        integrity = ReferenceIntegrity.MISSING if self.manifest.gaps else ReferenceIntegrity.INTACT
        self.manifest = replace(self.manifest, status=replace(self.manifest.status, reference_integrity=integrity))
        problems = _verify(self._root, self.manifest, require_manifest=False)
        if problems:
            raise ProviderFailure(problems[0])
        for descriptor in self._folders.values():
            os.fsync(descriptor)
        os.fsync(self._root)
        disk.publish_chunks(self._parent, self._root, lambda digest: "manifest.json", (self.manifest.to_bytes(),))
        try:
            archive.compress_closure(self._parent, self._root, self.manifest)
        except Exception as exc:
            problems = _verify(self._root, self.manifest, require_manifest=True)
            if problems:
                raise ProviderFailure(problems[0]) from exc
            archive.record_compression_failure(self._parent, self.directory.name, self.manifest, exc)
        self.close()
        return self.manifest


def _projection(data: bytes):
    from .domain import _decode_trusted_json, _invalid_constant, _unique_object

    lines = data.splitlines()
    if not lines:
        raise SchemaError("header", "missing transcript header")
    header = TranscriptHeader.from_bytes(lines[0])
    rows = []
    types = {"utterance": Utterance, "coverage": Coverage, "review-flag": ReviewFlag}
    for index, line in enumerate(lines[1:], 1):
        try:
            raw = json.loads(line, object_pairs_hook=_unique_object, parse_constant=_invalid_constant)
            if not isinstance(raw, dict):
                raise ValueError("expected object")
            record_type = types[raw.get("kind")]
            rows.append(_decode_trusted_json(record_type, raw, "$"))
        except (ValueError, KeyError, AttributeError, TypeError, UnicodeError, RecursionError) as exc:
            if isinstance(exc, SchemaError):
                raise SchemaError(f"line[{index}]{exc.field}", exc.reason) from exc
            raise SchemaError(f"line[{index}].kind", "invalid transcript record") from exc
    return header, rows


def _invalid(field: str, reason: str) -> Problem:
    return Problem.make(ErrorCode.BUNDLE_INVALID, reason, field=field)


def verify_bundle(directory: Path, *, phonotope_contracts: dict | None = None) -> tuple[Problem, ...]:
    """Return closure problems without trusting paths or following symlinks."""
    _, _, problems = _verified_bundle(directory, phonotope_contracts=phonotope_contracts)
    return problems


def _verified_bundle(directory: Path, *, phonotope_contracts: dict | None = None):
    """Return the manifest and digest from the same read used to verify closure."""
    try:
        root = archive.open_bundle(directory)
    except OSError:
        return None, None, (_invalid("$", "Bundle root is missing or is not a contained directory"),)
    try:
        try:
            body = archive.read_manifest(root)
            manifest = EvidenceManifest.from_bytes(body)
        except SchemaError as exc:
            return None, None, (_invalid(f"manifest{exc.field}", exc.reason),)
        except OSError:
            return None, None, (_invalid("manifest.json", "Manifest is missing, unreadable or exceeds the logical size limit"),)
        problems = _verify(root, manifest, require_manifest=True, phonotope_contracts=phonotope_contracts)
        return manifest, Sha256.of(body) if not problems else None, problems
    finally:
        os.close(root)


def inspect_bundle(directory, *, records=None, projections=None, member=None, manifest_sha256=None):
    """Return the verified logical manifest and optionally capture decoded evidence or one member."""
    try:
        root = archive.open_bundle(Path(directory))
        try:
            body = archive.read_manifest(root)
            manifest = EvidenceManifest.from_bytes(body)
            if manifest_sha256 is not None and Sha256.of(body) != manifest_sha256:
                raise ProviderFailure(_invalid("manifest.json", "Manifest differs from the requested digest"))
            problems = _verify(root, manifest, require_manifest=True, records=records,
                               projections=projections, member=member)
            if problems:
                raise ProviderFailure(problems[0])
            if archive.read_manifest(root) != body:
                raise ProviderFailure(_invalid("manifest.json", "Manifest changed during inspection"))
            if member is not None:
                path, stream = member
                if path == "manifest.json":
                    stream.write(body)
                elif not any(item.path == path for item in (*manifest.files, *manifest.records, *manifest.projections)):
                    raise ProviderFailure(Problem.make(ErrorCode.INVALID_REQUEST,
                        "Read requires an inventoried logical member", field="member"))
            return body, manifest
        finally:
            os.close(root)
    except SchemaError as exc:
        raise ProviderFailure(_invalid(f"manifest{exc.field}", exc.reason)) from exc
    except OSError as exc:
        raise ProviderFailure(_invalid("$", "Bundle is missing, changed or could not be inspected")) from exc


def primary_projection(records):
    contribution = next((r for r in reversed(records) if r.kind == "contribution"), None)
    if contribution:
        return contribution.data["projection"]["id"]
    inventory = next((r for r in records if r.kind == "transcription-passes"), None)
    if inventory:
        return inventory.options.get("primary_projection_id")
    summary = next((r for r in records if r.kind == "transcription-summary"), None)
    if summary and summary.data and isinstance(summary.data.get("projection"), dict):
        return summary.data["projection"].get("id")
    return None


def _artifact_path(path: str, folder: str) -> bool:
    if folder == "files":
        return bool(re.fullmatch(r"files/sha256-[0-9a-f]{64}\.[a-z0-9]{1,16}", path))
    suffix = ".jsonl" if folder == "projections" else ".json"
    parts = path.split("/")
    if len(parts) != 2 or parts[0] != folder or not parts[1].endswith(suffix):
        return False
    try:
        identifier = OpaqueId.parse(parts[1][:-len(suffix)])
        return folder != "projections" or identifier.kind is IdKind.PROJECTION
    except ValueError:
        return False


def _gap_path(path: str) -> bool:
    parts = path.split("/")
    return len(parts) == 2 and parts[0] in ("files", "records", "projections") and bool(
        re.fullmatch(r"[a-zA-Z0-9_.-]+", parts[1])
    ) and parts[1] not in (".", "..")


def _verify(root: int, manifest: EvidenceManifest, *, require_manifest: bool, phonotope_contracts: dict | None = None,
            projections: dict | None = None, records: list | None = None, member=None) -> tuple[Problem, ...]:
    from .local.assets import LocalError
    from .phonotope import EVIDENCE, MANIFEST, PARTITION, retained_document

    phonotope_shapes = {"phonotope-evidence": EVIDENCE, "phonotope-manifest": MANIFEST,
                        "phonotope-partition": PARTITION}
    problems, entries, gaps, contents = [], {}, set(), {}
    decoded = {} if projections is None else projections
    decoded.clear()
    catalogue_cache: dict = {}

    def projection(path):
        if path not in decoded:
            from .attribution import hydrate
            from .word_observations import verify as verify_observations
            header, rows = _projection(contents[path])
            try:
                rows = hydrate(header, rows, contents.__getitem__, catalogue_cache=catalogue_cache)
            except (ValueError, KeyError, TypeError) as exc:
                raise SchemaError("header.region_attribution", str(exc)) from exc
            try:
                verify_observations(header, rows, contents.__getitem__)
            except (ValueError, KeyError, TypeError) as exc:
                raise SchemaError("header.word_observations", str(exc)) from exc
            decoded[path] = header, rows
        return decoded[path]

    folders = {}
    for folder in ("files", "records", "projections"):
        for index, artifact in enumerate(getattr(manifest, folder)):
            field = f"{folder}[{index}]"
            if not _artifact_path(artifact.path, folder):
                problems.append(_invalid(f"{field}.path", "Invalid contained artifact path"))
                continue
            if artifact.path in entries:
                problems.append(_invalid(f"{field}.path", "Duplicate artifact path"))
                continue
            if folder == "files" and artifact.path.split("/")[1].split(".")[0] != f"sha256-{artifact.sha256}":
                problems.append(_invalid(f"{field}.sha256", "File name and digest differ"))
            entries[artifact.path] = (artifact, field)
    for index, gap in enumerate(manifest.gaps):
        if not _gap_path(gap.path) or gap.path in entries or gap.path in gaps:
            problems.append(_invalid(f"gaps[{index}].path", "Invalid, duplicate or inventoried gap"))
        gaps.add(gap.path)
    try:
        for name in os.listdir(root):
            if name not in ("files", "records", "projections") and not (name == "manifest.json" and require_manifest):
                problems.append(_invalid(name, "Uninventoried bundle member"))
        for folder in ("files", "records", "projections"):
            try:
                folders[folder] = os.open(folder, disk._DIRECTORY_FLAGS, dir_fd=root)
            except OSError:
                problems.append(_invalid(folder, "Artifact directory is missing or is not a directory"))
                continue
            for name in os.listdir(folders[folder]):
                path = f"{folder}/{name}"
                if path not in entries:
                    problems.append(_invalid(path, "Uninventoried bundle member"))
                mode = os.stat(name, dir_fd=folders[folder], follow_symlinks=False).st_mode
                if not stat.S_ISREG(mode):
                    problems.append(_invalid(path, "Artifact is not a regular file"))
        for path, (artifact, field) in entries.items():
            folder, name = path.split("/")
            if folder not in folders:
                continue
            try:
                descriptor = disk.open_regular(folders[folder], name)
                capture = member[1] if member is not None and path == member[0] else None
                with os.fdopen(descriptor, "rb") as source:
                    digest, length = hashlib.sha256(), 0
                    body = bytearray() if folder != "files" or artifact.role in (*phonotope_shapes, "http-request-recipe") else None
                    for block in archive.logical_chunks(source, limit=artifact.bytes):
                        digest.update(block)
                        length += len(block)
                        if capture is not None:
                            capture.write(block)
                        if body is not None and (folder != "files" or length <= 64 * 1024 * 1024):
                            body.extend(block)
                if length != artifact.bytes:
                    problems.append(_invalid(f"{field}.bytes", "Artifact length differs"))
                if digest.hexdigest() != str(artifact.sha256):
                    problems.append(_invalid(f"{field}.sha256", "Artifact digest differs"))
                if artifact.role in phonotope_shapes:
                    try:
                        if length > 64 * 1024 * 1024:
                            raise ValueError("phonotope contract mismatch: document exceeds contract limit")
                        _, contract = retained_document(bytes(body), phonotope_shapes[artifact.role])
                        if phonotope_contracts is not None and artifact.role == "phonotope-evidence":
                            phonotope_contracts[path] = contract
                        contents[path] = bytes(body)
                    except LocalError as exc:
                        problems.append(_invalid(path, exc.detail))
                    except (ValueError, TypeError, UnicodeError) as exc:
                        problems.append(_invalid(path, f"Retained phonotope contract mismatch: {exc}"))
                elif artifact.role == "http-request-recipe":
                    from .request_payload import validate
                    try:
                        value = validate(json.loads(body))
                        _check_reference(value["regeneration"]["plan"]["path"], path + ".plan", entries, gaps, problems)
                    except (ValueError, KeyError, TypeError, UnicodeError) as exc:
                        problems.append(_invalid(path, f"Retained HTTP recipe is invalid: {exc}"))
                elif body is not None:
                    contents[path] = bytes(body)
            except OSError:
                problems.append(_invalid(f"{field}.path", "Artifact is missing or is not a regular file"))
        for path, body in contents.items():
            if path.startswith("files/"):
                continue
            try:
                if path.startswith("records/"):
                    record = EvidenceRecord.from_bytes(body)
                    if records is not None:
                        records.append(record)
                    if path != f"records/{record.id}.json":
                        problems.append(_invalid(path + ".id", "Record ID and file name differ"))
                    if (record.kind == "segmentation" and record.options.get("schema") == "phonotope-regions/1"
                            and record.options.get("bundle")):
                        _check_phonotope(record, entries, contents, problems)
                    if record.kind == "contribution":
                        _check_contribution(root, record, entries, problems)
                    if record.kind == "transcript-synthesis":
                        _check_synthesis(root, manifest, record, entries, problems)
                    if record.kind == "evidence-pass":
                        _check_pass(record, entries, problems)
                    if record.kind == "layer-selection":
                        _check_selection(record, contents, problems, projection=projection)
                    if record.kind == "custody-write-intent":
                        _check_custody_write_intent(record, entries, contents, problems)
                    if record.kind == "source-custody":
                        _check_source_custody(record, problems)
                    rows = (record,)
                else:
                    header, records = projection(path)
                    if path != f"projections/{header.id}.jsonl" or header.job_id != manifest.job_id:
                        problems.append(_invalid(path + ".id", "Projection ID or job differs"))
                    for identifier in (header.segmentation_id, header.plan_id):
                        _check_reference(f"records/{identifier}.json", path + ".header", entries, gaps, problems)
                    identifiers = [record.id for record in records]
                    if len(set(identifiers)) != len(identifiers):
                        problems.append(_invalid(path + ".id", "Duplicate transcript record ID"))
                    utterances = {r.id for r in records if isinstance(r, Utterance)}
                    coverage = {r.id for r in records if isinstance(r, Coverage)}
                    for record in records:
                        if isinstance(record, ReviewFlag):
                            if record.utterance_id is not None and record.utterance_id not in utterances:
                                problems.append(_invalid(path + ".utterance_id", "Review flag names an absent utterance"))
                            if record.coverage_id is not None and record.coverage_id not in coverage:
                                problems.append(_invalid(path + ".coverage_id", "Review flag names absent coverage"))
                    rows = (header, *records)
                for row_index, row in enumerate(rows):
                    for index, reference in enumerate(row.references):
                        _check_reference(reference.path, f"{path}.records[{row_index}].references[{index}]",
                                         entries, gaps, problems)
                    for index, fallback in enumerate(getattr(row, "fallbacks", ())):
                        if fallback.estimate.price_evidence is not None:
                            _check_reference(fallback.estimate.price_evidence.path,
                                             f"{path}.fallbacks[{index}].estimate.price_evidence", entries, gaps, problems)
            except SchemaError as exc:
                problems.append(_invalid(f"{path}{exc.field}", exc.reason))
        for index, fallback in enumerate(manifest.fallbacks):
            if fallback.estimate.price_evidence is not None:
                _check_reference(fallback.estimate.price_evidence.path,
                                 f"fallbacks[{index}].estimate.price_evidence", entries, gaps, problems)
    except OSError:
        problems.append(_invalid("$", "Bundle changed or could not be read during verification"))
    finally:
        for descriptor in folders.values():
            os.close(descriptor)
    return tuple(problems)


def _check_phonotope(record, entries, contents, problems):
    from .phonotope import EVIDENCE, MANIFEST, PARTITION, retained_document

    try:
        bundle = record.options["bundle"]
        if not record.references:
            raise ValueError("Phonotope preparation reference is missing")
        def document(reference, shape):
            return retained_document(contents[reference["path"]], shape)[0]
        native = document(bundle["manifest"], MANIFEST)
        evidence = document(bundle["files"]["evidence.json"], EVIDENCE)
        partition = document(bundle["files"]["partition.json"], PARTITION)
        if set(bundle["files"]) != {m["path"] for m in native["files"]}:
            raise ValueError("Phonotope inventory binding differs")
        for member in native["files"]:
            artifact = entries[bundle["files"][member["path"]]["path"]][0]
            if (str(artifact.sha256) != member["sha256"] or artifact.bytes != member["bytes"]
                    or artifact.role != "phonotope-" + member["role"]):
                raise ValueError("Phonotope member binding differs")
        evidence_artifact = entries[bundle["files"]["evidence.json"]["path"]][0]
        manifest_artifact = entries[bundle["manifest"]["path"]][0]
        if (str(evidence_artifact.sha256) != bundle["evidence_sha256"]
                or str(manifest_artifact.sha256) != bundle["manifest_sha256"]
                or partition["evidence_sha256"] != bundle["evidence_sha256"]
                or any(partition[key] != evidence[key] for key in ("input", "fusion", "partition"))):
            raise ValueError("Phonotope document binding differs")
        identity = evidence["input"]
        reference = EvidenceRecord.from_bytes(contents[record.references[0].path]).data
        if (identity["pcm_sha256"] != reference["output"]["sha256"]
                or identity["samples"] != reference["samples"]
                or identity["sample_rate"] != reference["sample_rate"]
                or identity["format"] != "s16le-mono"
                or any(struct.pack("!d", identity["clock"][key]) != struct.pack("!d", reference["clock"][key])
                       for key in ("offset", "rate"))
                or identity["pcm_sha256"] != record.data["reference_pcm"]["sha256"]
                or identity["samples"] != record.data["samples"]
                or identity["sample_rate"] != record.data["sample_rate"]
                or bundle["samples"] != identity["samples"] or bundle["passes"] != len(evidence["passes"])):
            raise ValueError("Phonotope reference identity differs")
    except (KeyError, ValueError, TypeError) as exc:
        problems.append(_invalid(f"records/{record.id}.json", str(exc)))


def _check_reference(path, field, entries, gaps, problems):
    if path not in entries and path not in gaps:
        problems.append(_invalid(field, "Reference names an absent artifact or declared gap"))


def _contribution_source(root, record, entries):
    data = record.data["source"]
    ref = Reference.from_dict(data["manifest"])
    if ref not in record.references or ref.path not in entries or not ref.path.startswith("files/"):
        raise ValueError("Source manifest must be an inventoried closure reference")
    artifact = entries[ref.path][0]
    folder = os.open("files", disk._DIRECTORY_FLAGS, dir_fd=root)
    try:
        body = archive.read_regular(folder, Path(ref.path).name, limit=min(artifact.bytes, archive.MANIFEST_MAX_BYTES))
    finally:
        os.close(folder)
    if Sha256.of(body) != artifact.sha256 or str(artifact.sha256) != data["manifest_sha256"]:
        raise ValueError("Source manifest digest differs")
    source = EvidenceManifest.from_bytes(body)
    if str(source.id) != data["bundle_id"] or str(source.job_id) != data["job_id"]:
        raise ValueError("Source manifest identities differ")
    source_entries = {a.path: a for a in (*source.files, *source.records, *source.projections)}
    for path, inherited in source_entries.items():
        if path not in entries or entries[path][0] != inherited:
            raise ValueError("Inherited source artifact differs")
    return source, source_entries, ref


def _check_contribution(root, record, entries, problems):
    field = f"records/{record.id}.json.contribution"
    try:
        data = record.data
        if data["schema"] != "ai-transcribe-contribution/1":
            raise ValueError("Unsupported contribution schema")
        _, source_entries, _ = _contribution_source(root, record, entries)
        for item in data["consumed"]:
            artifact = Artifact.from_dict(item)
            if source_entries.get(artifact.path) != artifact:
                raise ValueError("Consumed evidence differs from source inventory")
        merged = Reference(data["projection"]["path"])
        summary = Reference.from_dict(data["summary"])
        if merged not in record.references or summary not in record.references:
            raise ValueError("Contribution outputs must be closure references")
        if "correction" in data:
            transformation = Reference.from_dict(data["correction"]["transformation"])
            corrected = data["correction"]["projection"]
            artifact = entries.get(corrected["path"], (None,))[0]
            if (transformation not in record.references or Reference(corrected["path"]) not in record.references
                    or artifact is None or corrected["path"] != f"projections/{corrected['id']}.jsonl"
                    or Artifact.from_dict({k: corrected[k] for k in ("path", "sha256", "bytes", "role")}) != artifact):
                raise ValueError("Corrected projection must be a bound closure reference")
        OpaqueId.parse(data["operation_job_id"])
        Sha256.parse(data["request_sha256"])
    except (KeyError, ValueError, TypeError, OSError) as exc:
        problems.append(_invalid(field, str(exc)))


def _check_synthesis(root, manifest, record, entries, problems):
    from .synthesis import Synthesis, reading_references

    try:
        synthesis = Synthesis.from_dict(record.data["synthesis"])
        source, _, source_ref = _contribution_source(root, record, entries)
        if source.job_id != manifest.job_id or source.id == manifest.id:
            raise ValueError("Synthesis must identify a separate source bundle for the same job")
        if (source_ref, *reading_references(source, synthesis)) != record.references:
            raise ValueError("Synthesis readings must be bound closure references")
    except (KeyError, ValueError, TypeError, OSError) as exc:
        problems.append(_invalid(f"records/{record.id}.json.synthesis", str(exc)))


def _check_pass(record, entries, problems):
    try:
        if record.data["kind"] not in ("transcribe", "align", "identify-language", "classify-regions", "identify-speakers"):
            raise ValueError("Unsupported evidence pass kind")
        for item in (*record.data["inputs"], *record.data["outputs"]):
            artifact = Artifact.from_dict(item)
            if artifact.path not in entries or entries[artifact.path][0] != artifact:
                raise ValueError("Pass artifact digest or identity differs")
    except (KeyError, ValueError, TypeError) as exc:
        problems.append(_invalid(f"records/{record.id}.json.pass", str(exc)))


def _check_selection(record, contents, problems, *, projection=None):
    try:
        if record.data["schema"] not in ("ai-transcribe-layer-selection/1", "ai-transcribe-layer-selection/2"):
            raise ValueError("Unsupported layer selection schema")
        path = f"records/{record.id}.json"
        identifier = record.data.get("projection_id")
        if identifier:
            names = [f"projections/{identifier}.jsonl"]
        else:
            names = [name for name, body in contents.items() if name.startswith("projections/")
                     and TranscriptHeader.from_bytes(body.split(b"\n", 1)[0]).options.get("layer_selection") == {"path": path}]
        selected = [(projection(name) if projection else _projection(contents[name]))
                    for name in names if name in contents]
        selected = [(h, rows) for h, rows in selected if h.options.get("layer_selection") == {"path": path}]
        if len(selected) != 1:
            raise ValueError("Layer selection must belong to exactly one projection")
        header, rows = selected[0]
        if record.data.get("projection_id", str(header.id)) != str(header.id):
            raise ValueError("Layer selection projection identity differs")
        utterances = {str(row.id): row for row in rows if isinstance(row, Utterance)}
        units = record.data["units"]
        if len(units) != len(utterances) or {u["utterance_id"] for u in units} != utterances.keys():
            raise ValueError("Layer selection must describe every projected utterance")
        record_refs = set(record.references)
        for unit in units:
            suppliers = [unit[k] for k in ("text", "timing", "language") if unit.get(k)]
            suppliers.extend(unit[k]["source"] for k in ("speaker", "region_labels") if unit.get(k))
            if len(unit["words"]) != len(utterances[unit["utterance_id"]].words):
                raise ValueError("Layer selection word count differs")
            attribution = unit.get("region_labels")
            if attribution and "label_set" in attribution:
                row = utterances[unit["utterance_id"]]
                if (attribution["label_set"] != row.label_set or attribution["source"]["path"] !=
                        header.options["region_attribution"]["path"]):
                    raise ValueError("Layer region attribution differs")
            for index, word in enumerate(unit["words"]):
                if word["index"] != index:
                    raise ValueError("Layer selection word indexes differ")
                suppliers.extend((word["text"], word["timing"]))
            if any(Reference.from_dict(s) not in record_refs for s in suppliers):
                raise ValueError("Layer suppliers must be closure references")
    except (KeyError, ValueError, TypeError, AttributeError) as exc:
        problems.append(_invalid(f"records/{record.id}.json.selection", str(exc)))


def _check_custody_write_intent(record, entries, contents, problems):
    from .mediahold import SOURCE_NAMESPACES, WriteIdentity

    try:
        identity = WriteIdentity.from_intent_document(record.data)
        acquisition_id = OpaqueId.parse(record.data["acquisition_id"])
        if acquisition_id.kind is not IdKind.ACQUISITION:
            raise ValueError("Custody write intent requires an acquisition identifier")
        acq_path = f"records/{acquisition_id}.json"
        if Reference(acq_path) not in record.references or acq_path not in entries:
            raise ValueError("Custody write intent must reference its acquisition record")
        if acq_path in contents:
            acquisition = EvidenceRecord.from_bytes(contents[acq_path])
            if acquisition.kind != "acquisition":
                raise ValueError("Custody write intent reference is not an acquisition")
            if (identity.subject["platform"], identity.subject["kind"]) in SOURCE_NAMESPACES:
                expected_sha = acquisition.data["observation"]["content"]["sha256"]
                if identity.subject["native_id"] != expected_sha:
                    raise ValueError("Custody write intent subject digest differs from acquisition")
    except (KeyError, ValueError, TypeError, SchemaError) as exc:
        problems.append(_invalid(f"records/{record.id}.json.custody_write_intent", str(exc)))


def _check_source_custody(record, problems):
    from .mediahold import WriteIdentity

    if not isinstance(record.data, dict) or "write_identity" not in record.data:
        return
    try:
        WriteIdentity.from_dict(record.data["write_identity"])
    except (KeyError, ValueError, TypeError) as exc:
        problems.append(_invalid(f"records/{record.id}.json.write_identity", str(exc)))
