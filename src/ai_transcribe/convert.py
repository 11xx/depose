"""Deterministic, attributed conversions of verified transcript projections."""
from __future__ import annotations

import os
from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Any, Literal

from . import _durability as disk
from .domain import (Artifact, Coverage, ErrorCode, EvidenceManifest, IdKind, OpaqueId,
    Problem, ProviderFailure, Recovery, ReviewFlag, SchemaError, Sha256, TranscriptHeader,
    Utterance, Wire, json_bytes)
from .evidence import _projection, _verify

FORMATS = ("md", "segments-jsonl")
CONVERSION_SCHEMA = "ai-transcribe-conversion/1"


@dataclass(frozen=True)
class ConversionSource(Wire):
    manifest_sha256: Sha256
    projection_id: OpaqueId
    projection: Artifact


@dataclass(frozen=True)
class Converter(Wire):
    name: str
    version: str
    options: dict[str, Any]


@dataclass(frozen=True)
class OutputMapping(Wire):
    byte_start: int
    byte_end: int
    utterance_ids: tuple[OpaqueId, ...]
    record_ids: tuple[OpaqueId, ...]

    def __post_init__(self):
        if not 0 <= self.byte_start < self.byte_end:
            raise ValueError("mapping requires a nonempty output byte range")


@dataclass(frozen=True)
class ConversionDescriptor(Wire):
    source: ConversionSource
    converter: Converter
    output: Artifact
    losses: dict[str, tuple[str, ...]]
    mappings: tuple[OutputMapping, ...]
    schema: Literal["ai-transcribe-conversion/1"] = CONVERSION_SCHEMA

    def __post_init__(self):
        if self.schema != CONVERSION_SCHEMA:
            raise ValueError("unsupported conversion schema")
        if not {"words", "timing_origins", "review_flags", "coverage", "attribution"} <= self.losses.keys():
            raise ValueError("conversion requires a complete loss inventory")


class UntimedProjectionError(ProviderFailure):
    """Timed conversion requires a separately recorded timed projection."""


def _request_error(field, message):
    return ProviderFailure(Problem(ErrorCode.INVALID_REQUEST, message, field,
        (Recovery("convert", {"field": field}),)))


def _invalid(field, message):
    return ProviderFailure(Problem.make(ErrorCode.BUNDLE_INVALID, message, field=field))


def _load(directory, projection):
    try:
        root = disk.open_directory(Path(directory))
        try:
            manifest_bytes = disk.read_regular(root, "manifest.json")
            manifest = EvidenceManifest.from_bytes(manifest_bytes)
            problems = _verify(root, manifest, require_manifest=True)
            if problems:
                raise ProviderFailure(problems[0])
            try:
                identifier = projection if isinstance(projection, OpaqueId) else OpaqueId.parse(projection)
                if identifier.kind is not IdKind.PROJECTION:
                    raise ValueError("expected projection identifier")
            except (ValueError, TypeError) as exc:
                raise _request_error("projection", "Expected a projection ID") from exc
            artifact = next((item for item in manifest.projections
                             if item.path == f"projections/{identifier}.jsonl"), None)
            if artifact is None:
                raise _request_error("projection", "Selected projection is absent from the verified bundle")
            folder = os.open("projections", disk._DIRECTORY_FLAGS, dir_fd=root)
            try:
                body = disk.read_regular(folder, Path(artifact.path).name)
            finally:
                os.close(folder)
            if Sha256.of(body) != artifact.sha256 or len(body) != artifact.bytes:
                raise _invalid(artifact.path, "Projection changed after closure verification")
            if disk.read_regular(root, "manifest.json") != manifest_bytes:
                raise _invalid("manifest.json", "Manifest changed during conversion")
            header, rows = _projection(body)
            return ConversionSource(Sha256.of(manifest_bytes), identifier, artifact), header, rows
        finally:
            os.close(root)
    except SchemaError as exc:
        raise _invalid(exc.field, exc.reason) from exc
    except OSError as exc:
        raise _invalid("bundle", "Bundle is missing, changed or is not a contained regular-file closure") from exc


class _Output:
    def __init__(self):
        self.body = bytearray()
        self.mappings = []

    def add(self, value, record=None, related=()):
        start = len(self.body)
        self.body.extend(value if isinstance(value, bytes) else value.encode("utf-8"))
        if record is not None:
            subjects = ((record.id,) if isinstance(record, Utterance) else
                        (record.utterance_id,) if isinstance(record, ReviewFlag) else ())
            self.mappings.append(OutputMapping(start, len(self.body), subjects, (record.id, *related)))


def _lf(text):
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _markdown(text):
    text = _lf(text)
    for char in "\\`*_{}[]<>()#+.!|~-":
        text = text.replace(char, "\\" + char)
    return text


def _milliseconds(seconds):
    return int((Decimal(str(seconds)) * 1000).to_integral_value(rounding=ROUND_HALF_UP))


def _stamp(seconds, separator="."):
    milliseconds = _milliseconds(seconds)
    sign = "-" if milliseconds < 0 else ""
    hours, remainder = divmod(abs(milliseconds), 3600000)
    minutes, remainder = divmod(remainder, 60000)
    seconds, fraction = divmod(remainder, 1000)
    return f"{sign}{hours:02d}:{minutes:02d}:{seconds:02d}{separator}{fraction:03d}"


def _md(header, rows):
    output = _Output()
    output.add(f"# Transcript\n\n- Projection: {header.id}\n"
               f"- Producer: {_markdown(header.producer.package)} {_markdown(header.producer.version)}\n\n"
               "## Transcript\n\n")
    for row in rows:
        if not isinstance(row, Utterance):
            continue
        interval = "untimed" if row.start is None else f"{_stamp(row.start)}–{_stamp(row.end)}"
        speaker = f" {_markdown(row.speaker)}" if row.speaker is not None else ""
        output.add(f"### [{interval}]{speaker}\n\n"
                   f"- Utterance: {row.id}\n- Timing origin: {row.timing_origin.value}\n\n"
                   f"{_markdown(row.text)}\n\n", row)
    coverage = [row for row in rows if isinstance(row, Coverage)]
    if coverage:
        output.add("## Coverage notes\n\n")
        for row in coverage:
            output.add(f"- [{_stamp(row.start)}–{_stamp(row.end)}] {row.state.value}: "
                       f"{_markdown(row.reason)} ({row.id})\n", row)
        output.add("\n")
    flags = [row for row in rows if isinstance(row, ReviewFlag)]
    if flags:
        output.add("## Review notes\n\n")
        for row in flags:
            output.add(f"- {row.utterance_id}: {_markdown(row.reason)} "
                       f"(by {_markdown(row.producer.package)} {_markdown(row.producer.version)}; {row.id})\n", row)
    return output


def _segments(header, rows):
    output = _Output()
    flags = {}
    for row in rows:
        if isinstance(row, ReviewFlag):
            flags.setdefault(row.utterance_id, []).append(row)
    for row in rows:
        if isinstance(row, Utterance):
            reviews = flags.get(row.id, [])
            output.add(json_bytes({**row.to_dict(), "review_flags": [flag.to_dict() for flag in reviews]}),
                       row, tuple(flag.id for flag in reviews))
    return output


def _losses(format):
    if format == "segments-jsonl":
        return {"words": (), "timing_origins": (), "review_flags": (),
                "coverage": ("All coverage records.",),
                "attribution": ("Projection header producer, options and references.",)}
    return {"words": ("Structured word text and intervals.",),
            "timing_origins": ("Word timing origins.",),
            "review_flags": ("Review flag structure and evidence references.",),
            "coverage": ("Coverage structure and evidence references.",),
            "attribution": ("Evidence references, region IDs and attributed region labels.",
                            "Producer revisions, build state and projection options."),
            "timing": ("Source intervals rounded to milliseconds, half away from zero.",),
            "text": ("CR and CRLF line endings normalized to LF.",)}


def _render(source, header, rows, format, name):
    if format not in FORMATS:
        raise _request_error("format", "Unsupported conversion format")
    output = {"md": _md, "segments-jsonl": _segments}[format](header, rows)
    body = bytes(output.body)
    descriptor = ConversionDescriptor(source,
        Converter(f"ai-transcribe.convert.{format}", "1", {"format": format, "ordering": "projection",
                  "line_endings": "LF"}),
        Artifact(name, Sha256.of(body), len(body), format), _losses(format), tuple(output.mappings))
    return body, descriptor


def descriptor_path(output: Path) -> Path:
    return Path(output).with_name(Path(output).name + ".conversion.json")


def _outside_bundle(bundle, output):
    if output.resolve().is_relative_to(Path(bundle).resolve()):
        raise _request_error("output", "Conversion output and descriptor must be outside the bundle")


def _publish(bundle, output, body, descriptor):
    _outside_bundle(bundle, output)
    companion = descriptor_path(output)
    _outside_bundle(bundle, companion)
    try:
        parent = disk.open_directory(output.absolute().parent, create=True)
        try:
            contents = ((output.name, body), (companion.name, descriptor.to_bytes()))
            for name, expected in contents:
                try:
                    existing = disk.read_regular(parent, name)
                except FileNotFoundError:
                    continue
                if existing != expected:
                    raise disk._conflict(name)
            for name, expected in contents:
                disk.publish_chunks(parent, parent, lambda digest, name=name: name, (expected,))
        finally:
            os.close(parent)
    except ProviderFailure as exc:
        if exc.problem.code is not ErrorCode.PUBLICATION_CONFLICT:
            raise
        raise ProviderFailure(Problem(exc.problem.code, exc.problem.message, exc.problem.field,
            (Recovery("convert", {"field": "output"}),))) from exc
    except OSError as exc:
        raise ProviderFailure(Problem(ErrorCode.STORAGE_FAILURE, "Conversion requires writable regular-file storage",
            "output", (Recovery("convert", {"field": "output"}),))) from exc


def convert(bundle: Path, *, projection: str | OpaqueId, format: str,
            output: Path) -> ConversionDescriptor:
    """Verify closure, convert one projection, and publish output plus descriptor."""
    source, header, rows = _load(bundle, projection)
    output = Path(output)
    body, descriptor = _render(source, header, rows, format, output.name)
    _publish(bundle, output, body, descriptor)
    return descriptor


def verify_conversion(bundle: Path, output: Path) -> tuple[Problem, ...]:
    """Check source closure, descriptor derivation, mappings and output bytes."""
    output = Path(output)
    try:
        parent = disk.open_directory(output.absolute().parent)
        try:
            descriptor = ConversionDescriptor.from_bytes(disk.read_regular(parent, descriptor_path(output).name))
            body = disk.read_regular(parent, output.name)
        finally:
            os.close(parent)
        source, header, rows = _load(bundle, descriptor.source.projection_id)
        expected, derivation = _render(source, header, rows, descriptor.output.role, output.name)
        if body != expected:
            raise _invalid("conversion.output", "Output bytes differ from the verified projection conversion")
        if descriptor != derivation:
            raise _invalid("conversion.descriptor", "Descriptor differs from the verified conversion derivation")
    except ProviderFailure as exc:
        return (exc.problem,)
    except SchemaError as exc:
        return (_invalid(f"conversion{exc.field}", exc.reason).problem,)
    except OSError:
        return (_invalid("conversion", "Output or descriptor is missing or is not a contained regular file").problem,)
    return ()
