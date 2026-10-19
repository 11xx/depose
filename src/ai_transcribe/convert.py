"""Deterministic, attributed conversions of verified transcript projections."""
from __future__ import annotations

import os
import re
import string
from html import escape
from itertools import groupby
from dataclasses import dataclass, field
from decimal import Context, Decimal, ROUND_HALF_UP, localcontext
from pathlib import Path
from typing import Any, Literal

from . import _durability as disk
from . import _archive as archive
from .domain import (Artifact, ChunkPlan, Coverage, CoverageState, ErrorCode, EvidenceManifest, IdKind, OpaqueId,
    EvidenceRecord, Problem, ProviderFailure, Recovery, ReviewFlag, SchemaError, Sha256, TranscriptHeader,
    TimingOrigin, Utterance, Wire, json_bytes)
from .evidence import _projection, _verify

FORMATS = ("md", "vtt", "srt", "segments-jsonl", "diff-md")
CONVERSION_SCHEMA = "ai-transcribe-conversion/1"


class _RegionGap(Exception):
    """Region evidence the manifest declares as a gap, which leaves singing coverage unknown."""


def _singing_intervals(header, read):
    from .attribution import read_map
    from .domain import SpeechRegion
    from .project import _Intervals

    segmentation = EvidenceRecord.from_bytes(read(f"records/{header.segmentation_id}.json"))
    planned = EvidenceRecord.from_bytes(read(f"records/{header.plan_id}.json"))
    if not segmentation.data or "speech_map" not in segmentation.data or not planned.data or "plan" not in planned.data:
        return ()
    speech_map = read_map(f"records/{header.segmentation_id}.json", read)
    plan = ChunkPlan.from_dict(planned.data["plan"])
    regions = tuple(SpeechRegion.from_dict(r) for r in speech_map.options.get("label_regions", ())) or speech_map.regions
    active = speech_map.options.get("active_labels", {})
    return tuple(_Intervals((plan.clock.offset + r.start * plan.sample_rate * plan.clock.rate,
                             plan.clock.offset + r.end * plan.sample_rate * plan.clock.rate)
        for r in regions if any(label.label == "singing" for label in r.labels)
        and (str(r.id) not in active or "singing" in active[str(r.id)])).spans)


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
    timing_origins: dict[str, TimingOrigin] = field(default_factory=dict)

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
    normalizations: tuple[str, ...] = ()
    comparisons: tuple[ConversionSource, ...] = ()

    def to_dict(self):
        from .compact import pack
        value = super().to_dict()
        if self.converter.version in ("5", "6", "7"):
            value["mappings"] = pack(value["mappings"])
        if not self.comparisons:
            del value["comparisons"]
        return value

    @staticmethod
    def _wire_input(value):
        from .compact import unpack
        if (isinstance(value, dict) and isinstance(value.get("converter"), dict)
                and value["converter"].get("version") in ("5", "6", "7")):
            return {**value, "mappings": unpack(value.get("mappings"))}
        return value

    def __post_init__(self):
        if self.schema != CONVERSION_SCHEMA:
            raise ValueError("unsupported conversion schema")
        if not {"words", "timing_origins", "review_flags", "coverage", "attribution"} <= self.losses.keys():
            raise ValueError("conversion requires a complete loss inventory")


class UntimedProjectionError(ProviderFailure):
    """Timed conversion requires a separately recorded timed projection."""


class UnrepresentableTimingError(ProviderFailure):
    """Source intervals must fit the subtitle format without fabrication."""


def _request_error(field, message):
    return ProviderFailure(Problem(ErrorCode.INVALID_REQUEST, message, field,
        (Recovery("convert", {"field": field}),)))


def _invalid(field, message):
    return ProviderFailure(Problem.make(ErrorCode.BUNDLE_INVALID, message, field=field))


def _load(directory, projection):
    try:
        root = archive.open_bundle(Path(directory))
        try:
            manifest_bytes = archive.read_manifest(root)
            manifest = EvidenceManifest.from_bytes(manifest_bytes)
            projections = {}
            problems = _verify(root, manifest, require_manifest=True, projections=projections)
            if problems:
                raise ProviderFailure(problems[0])
            if projection is None:
                folder = os.open("records", disk._DIRECTORY_FLAGS, dir_fd=root)
                try:
                    records = [EvidenceRecord.from_bytes(archive.read_regular(folder, Path(a.path).name)) for a in manifest.records]
                finally:
                    os.close(folder)
                contribution = next((r for r in reversed(records) if r.kind == "contribution"), None)
                inventory = next((r for r in records if r.kind == "transcription-passes"), None)
                summary = next((r for r in records if r.kind == "transcription-summary"), None)
                projection = contribution.data["projection"]["id"] if contribution else (
                    inventory.options["primary_projection_id"] if inventory else summary.data["projection"]["id"] if summary else None)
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
                body = archive.read_regular(folder, Path(artifact.path).name)
            finally:
                os.close(folder)
            if Sha256.of(body) != artifact.sha256 or len(body) != artifact.bytes:
                raise _invalid(artifact.path, "Projection changed after closure verification")
            if archive.read_manifest(root) != manifest_bytes:
                raise _invalid("manifest.json", "Manifest changed during conversion")
            header, rows = projections[artifact.path]
            from dataclasses import replace
            gaps = {gap.path for gap in manifest.gaps}
            folder = os.open("records", disk._DIRECTORY_FLAGS, dir_fd=root)
            try:
                def read_record(path):
                    if path in gaps:
                        raise _RegionGap(path)
                    held = next((a for a in manifest.records if a.path == path), None)
                    if held is None:
                        raise _invalid(path, "Region evidence is absent from the verified bundle")
                    body = archive.read_regular(folder, Path(path).name)
                    if Sha256.of(body) != held.sha256 or len(body) != held.bytes:
                        raise _invalid(path, "Region evidence changed after closure verification")
                    return body
                try:
                    intervals = _singing_intervals(header, read_record)
                except _RegionGap:
                    intervals = ()
            finally:
                os.close(folder)
            header = replace(header, options={**header.options, "_conversion_singing_intervals": intervals})
            selection = header.options.get("layer_selection")
            if selection:
                selected = next((a for a in manifest.records if a.path == selection["path"]), None)
                if selected is None:
                    raise _invalid("layer_selection", "Layer selection must be an inventoried record")
                folder = os.open("records", disk._DIRECTORY_FLAGS, dir_fd=root)
                try:
                    selection_bytes = archive.read_regular(folder, Path(selected.path).name)
                finally:
                    os.close(folder)
                if Sha256.of(selection_bytes) != selected.sha256 or len(selection_bytes) != selected.bytes:
                    raise _invalid("layer_selection", "Layer selection changed after verification")
                selected_record = EvidenceRecord.from_bytes(selection_bytes)
                data = selected_record.data
                if selected_record.kind != "layer-selection" or data.get("schema") not in ("ai-transcribe-layer-selection/1", "ai-transcribe-layer-selection/2"):
                    raise _invalid("layer_selection", "Projection must name a supported layer selection record")
                header = replace(header, options={**header.options, "_conversion_layer_selection": selected.to_dict(),
                    "_conversion_unit_provenance": {u["utterance_id"]: u for u in data["units"]}})
            return ConversionSource(Sha256.of(manifest_bytes), identifier, artifact), header, rows
        finally:
            os.close(root)
    except SchemaError as exc:
        raise _invalid(exc.field, exc.reason) from exc
    except OSError as exc:
        raise _invalid("bundle", "Bundle is missing, changed or is not a contained regular-file closure") from exc


class _Output:
    def __init__(self, rows):
        self.body = bytearray()
        self.mappings = []
        self.origins = {str(row.id): row.timing_origin for row in rows if isinstance(row, Utterance)}

    def add(self, value, record=None, related=(), *, subjects=None):
        start = len(self.body)
        self.body.extend(value if isinstance(value, bytes) else value.encode("utf-8"))
        if record is not None:
            subjects = subjects if subjects is not None else ((record.id,) if isinstance(record, Utterance) else
                        (record.utterance_id,) if isinstance(record, ReviewFlag) and record.utterance_id is not None else ())
            origins = {str(subject): self.origins[str(subject)] for subject in subjects}
            self.mappings.append(OutputMapping(start, len(self.body), subjects, (record.id, *related), origins))


def _lf(text):
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _markdown(text):
    text = _lf(text)
    text = re.sub(r"\\(?=[" + re.escape(string.punctuation) + r"])", r"\\\\", text)
    text = re.sub(r"(?m)^( {0,3})(#{1,6}(?=[ \t]|$)|>|[-+](?=[ \t]|$))", r"\1\\\2", text)
    text = re.sub(r"(?m)^( {0,3})([0-9]{1,9})([.)])(?=[ \t]|$)", r"\1\2\\\3", text)
    text = re.sub(r"`+|\*+|(?<!\w)_+|_+(?!\w)|~{2,}",
                  lambda match: "".join("\\" + char for char in match[0]), text)
    text = re.sub(r"\](?=\()", r"\\]", text)
    text = re.sub(r"<(?=[A-Za-z!/?])", r"\\<", text)
    text = re.sub(r"&(?=(?:#[0-9]+|#[xX][0-9a-fA-F]+|[A-Za-z][A-Za-z0-9]+);)", "&amp;", text)
    return text


def _md_text(text):
    return " ".join(line.strip() for line in _markdown(text.strip()).splitlines() if line.strip())


def _md_stamp(seconds):
    hours, remainder = divmod(abs(int(seconds)), 3600)
    minutes, seconds_part = divmod(remainder, 60)
    sign = "-" if seconds < 0 else ""
    return f"{sign}{hours:02d}:{minutes:02d}:{seconds_part:02d}"


def _milliseconds(seconds):
    with localcontext(Context(prec=32, rounding=ROUND_HALF_UP)):
        return int((Decimal(str(seconds)) * 1000).to_integral_value())


def _stamp(seconds, separator=".", *, precision=3):
    scale = 10 ** precision
    with localcontext(Context(prec=32 + precision, rounding=ROUND_HALF_UP)):
        ticks = int((Decimal(str(seconds)) * scale).to_integral_value())
    sign = "-" if ticks < 0 else ""
    hours, remainder = divmod(abs(ticks), 3600 * scale)
    minutes, remainder = divmod(remainder, 60 * scale)
    seconds, fraction = divmod(remainder, scale)
    return f"{sign}{hours:02d}:{minutes:02d}:{seconds:02d}{separator}{fraction:0{precision}d}"


def _md_range(start, end):
    left, right = _md_stamp(start), _md_stamp(end)
    precision = 3
    if start != end and int(start) == int(end):
        left, right = _stamp(start, precision=precision), _stamp(end, precision=precision)
    while start != end and left == right:
        precision += 1
        left, right = _stamp(start, precision=precision), _stamp(end, precision=precision)
    return f"{left}–{right}"


def _lyrics(row, intervals=None):
    if intervals is None:
        return any(label.label == "singing" for label in row.labels)
    if row.start is None or row.end <= row.start:
        return False
    covered = sum(end - start for start, end in intervals.intersections(row.start, row.end))
    return covered >= (row.end - row.start) * .5


def _chunk_route(header, row):
    window = header.options.get("source_units", {}).get(str(row.id), {}).get("window")
    return header.options.get("chunk_routes", {}).get(window)


def _chunk_groups(header, rows):
    def key(row):
        if row.timing_origin is not TimingOrigin.CHUNK_ONLY:
            return row.id
        window = header.options.get("source_units", {}).get(str(row.id), {}).get("window")
        return window, row.start, row.end
    return (tuple(group) for _, group in groupby((r for r in rows if isinstance(r, Utterance)), key))


def _md(header, rows, *, annotate_chunk=True, annotate_regions=False, group_chunks=False, skip_empty_turns=False,
        precise_ranges=False, lyrics_intervals=None):
    output = _Output(rows)
    output.add("# Transcript\n")
    flags = {}
    coverage_flags = {}
    for row in rows:
        if isinstance(row, ReviewFlag):
            flags.setdefault(row.utterance_id, []).append(row)
            if row.coverage_id is not None:
                coverage_flags.setdefault(row.coverage_id, []).append(row)
    coverage_states = (CoverageState.FAILED, CoverageState.NOT_ATTEMPTED, CoverageState.CLASSIFICATION_UNKNOWN)
    coverage = iter(sorted((row for row in rows if isinstance(row, Coverage) and
                            (row.state in coverage_states or annotate_regions and row.id in coverage_flags)),
                           key=lambda row: row.start))
    pending = next(coverage, None)

    def note(row):
        output.add("\n")
        interval = _md_range(row.start, row.end) if precise_ranges else f"{_md_stamp(row.start)}–{_md_stamp(row.end)}"
        text = f"**[{interval}]** *(coverage: {row.state.value.replace('-', ' ')})*"
        reviews = coverage_flags.get(row.id, ()) if annotate_regions else ()
        if not reviews:
            output.add(text + "\n", row)
        else:
            output.add(text, row)
            for review in reviews:
                reason = review.reason.partition(":")[0].replace("-", " ")
                output.add(f" *(review: {_md_text(reason)})*", review)
            output.add("\n")

    groups = _chunk_groups(header, rows) if group_chunks else ((r,) for r in rows if isinstance(r, Utterance))
    for group in groups:
        row = group[0]
        while pending is not None and row.start is not None and pending.start <= row.start:
            note(pending)
            pending = next(coverage, None)
        if len(group) > 1:
            subjects = tuple(u.id for u in group)
            output.add("\n")
            marker = "≈ (chunk-only) " if annotate_chunk else "≈ "
            lyrics = "*(lyrics)* " if annotate_regions and any(_lyrics(u, lyrics_intervals) for u in group) else ""
            route = _chunk_route(header, row)
            attribution = f"*(route: {_md_text(route)})* " if route else ""
            output.add(f"**[{_md_stamp(row.start)}]** {marker}{lyrics}{attribution}".rstrip(),
                       row, subjects[1:], subjects=subjects)
            shared = {}
            for utterance in group:
                for review in flags.get(utterance.id, ()):
                    if review.reason.partition(":")[0] in ("region-conflict", "text-in-non-vocal-region"):
                        shared.setdefault(review.reason, []).append(review)
            shared_ids = {review.id for reviews in shared.values() for review in reviews}
            for reason, reviews in shared.items():
                label = reason.partition(":")[0].replace("-", " ")
                output.add(f" *(review: {_md_text(label)})*", reviews[0],
                           tuple(r.id for r in reviews[1:]), subjects=tuple(r.utterance_id for r in reviews))
            output.add("  \n")
            for utterance in group:
                start = len(output.body)
                speaker = f"{_md_text(utterance.speaker)}: " if utterance.speaker is not None else ""
                text = speaker + _md_text(utterance.text)
                if text:
                    output.add(text, utterance)
                for review in flags.get(utterance.id, ()):
                    if review.id not in shared_ids:
                        label = review.reason.partition(":")[0].replace("-", " ")
                        output.add(f" *(review: {_md_text(label)})*", review)
                if skip_empty_turns and len(output.body) == start:
                    continue
                output.add("  \n" if utterance is not group[-1] else "\n")
            continue
        stamp = "untimed" if row.start is None else _md_stamp(row.start)
        marker = ("≈ (chunk-only) " if annotate_chunk and row.timing_origin is TimingOrigin.CHUNK_ONLY else
                  "≈ " if row.timing_origin in (TimingOrigin.CHUNK_ONLY, TimingOrigin.INTERPOLATED) else
                  "(aligned) " if row.timing_origin is TimingOrigin.ALIGNED else "")
        speaker = f"{_md_text(row.speaker)}: " if row.speaker is not None else ""
        output.add("\n")
        lyrics = "*(lyrics)* " if annotate_regions and _lyrics(row, lyrics_intervals) else ""
        route = _chunk_route(header, row)
        attribution = f"*(route: {_md_text(route)})* " if route else ""
        output.add(f"**[{stamp}]** {marker}{speaker}{lyrics}{attribution}{_md_text(row.text)}", row)
        for flag in flags.get(row.id, ()):
            reason = flag.reason.partition(":")[0].replace("-", " ")
            output.add(f" *(review: {_md_text(reason)})*", flag)
        output.add("\n")
    while pending is not None:
        note(pending)
        pending = next(coverage, None)
    return output


def _segments(header, rows):
    output = _Output(rows)
    if header.schema == "ai-transcribe-transcript/2":
        output.add(json_bytes({"kind": "region-attribution", "schema": "ai-transcribe-region-attribution/1",
                               "source": header.options.get("region_attribution"),
                               "reference_sets": header.options.get("reference_sets", {})}))
    flags = {}
    for row in rows:
        if isinstance(row, ReviewFlag):
            flags.setdefault(row.utterance_id, []).append(row)
    for row in rows:
        if isinstance(row, Utterance):
            reviews = flags.get(row.id, [])
            route = _chunk_route(header, row)
            output.add(json_bytes({**row.to_dict(), "review_flags": [flag.to_dict() for flag in reviews],
                                   **({"route": route} if route else {})}),
                       row, tuple(flag.id for flag in reviews))
    return output


def _timed(rows):
    utterances = [row for row in rows if isinstance(row, Utterance)]
    if any(row.start is None for row in utterances):
        raise UntimedProjectionError(Problem(ErrorCode.INVALID_REQUEST,
            "Timed formats require timed utterances; name a separately recorded timed projection or use md/segments-jsonl",
            "projection", (Recovery("convert", {"requires": "recorded-timed-projection",
                                                  "formats": ["md", "segments-jsonl"]}),)))
    previous = -1
    for row in utterances:
        start, end = _milliseconds(row.start), _milliseconds(row.end)
        if row.start < 0 or start < previous or end <= start:
            raise UnrepresentableTimingError(Problem(ErrorCode.INVALID_REQUEST,
                "Subtitle cues require nonnegative ordered starts and positive duration after millisecond rounding",
                "projection", (Recovery("convert", {"requires": "representable-timed-projection",
                                                       "formats": ["md", "segments-jsonl"]}),)))
        previous = start
    return utterances


def _cue_text(text):
    return escape("\n".join(line for line in _lf(text.strip()).split("\n") if line.strip()), quote=False)


def _speaker(speaker):
    return escape(" ".join(_lf(speaker).split()), quote=False)


def _vtt(header, rows, *, annotate_chunk=True, annotate_regions=False, lyrics_intervals=None):
    utterances = _timed(rows)
    output = _Output(rows)
    output.add("WEBVTT\n\n")
    if annotate_chunk and any(u.timing_origin is TimingOrigin.CHUNK_ONLY for u in utterances):
        output.add("NOTE timing-quality\nTiming includes chunk-only inference-window intervals.\n\n")
    for row in utterances:
        text = _cue_text(row.text)
        if annotate_regions and _lyrics(row, lyrics_intervals):
            text = "[lyrics] " + text
        if row.speaker is not None:
            text = f"<v {_speaker(row.speaker)}>{text}</v>"
        output.add(f"{row.id}\n{_stamp(row.start)} --> {_stamp(row.end)}\n{text}\n\n", row)
    for row in rows:
        if isinstance(row, (Coverage, ReviewFlag)):
            note = row.to_bytes().decode("utf-8").replace("-->", "--\\u003e")
            output.add(f"NOTE {row.kind}\n{note}\n", row)
    return output


def _srt(header, rows, *, annotate_regions=False, lyrics_intervals=None):
    output = _Output(rows)
    for index, row in enumerate(_timed(rows), 1):
        text = _cue_text(row.text)
        if annotate_regions and _lyrics(row, lyrics_intervals):
            text = "[lyrics] " + text
        if row.speaker is not None:
            text = f"{_speaker(row.speaker)}: {text}"
        output.add(f"{index}\n{_stamp(row.start, ',')} --> {_stamp(row.end, ',')}\n{text}\n\n", row)
    return output


def _losses(format):
    if format == "segments-jsonl":
        return {"words": (), "timing_origins": (), "review_flags": (),
                "coverage": ("All coverage records.",),
                "attribution": ("Projection header identity, producer, options and references.",)}
    if format in ("vtt", "srt"):
        return {"words": ("Structured word text and intervals.",),
                "timing_origins": ("Utterance and word timing origins.",),
                "review_flags": () if format == "vtt" else ("All review flag records.",),
                "coverage": () if format == "vtt" else ("All coverage records.",),
                "attribution": ("Utterance evidence references, region IDs and attributed region labels.",
                                "Projection header identity, producer, options and references.",
                                *(("Utterance IDs.",) if format == "srt" else ())),
                "timing": ("Utterance intervals rounded to milliseconds, half away from zero.",),
                "text": ("Blank payload lines removed; CR and CRLF normalized to LF.",
                         "Speaker whitespace collapsed; speaker represented as "
                         + ("a voice annotation." if format == "vtt" else "a text prefix."))}
    return {"words": ("Structured word text and intervals.",),
            "timing_origins": ("Word timing origins.",),
            "review_flags": ("Detailed review reasons, producer identity and evidence references.",),
            "coverage": ("Not-selected and transcribed-empty observations; coverage reasons and evidence references.",),
            "attribution": ("Evidence references, region IDs and attributed region labels.",
                            "Projection header producer, job, segmentation and plan IDs, options and references."),
            "timing": ("Utterance end times omitted; display timestamps truncated to whole seconds.",),
            "text": ()}


def _render(source, header, rows, format, name, *, version=None):
    version = version or ("7" if format == "segments-jsonl" else "9")
    if version == "4" and header.schema == "ai-transcribe-transcript/2":
        version = "5"
    if format not in FORMATS:
        raise _request_error("format", "Unsupported conversion format")
    if version not in ("2", "3", "4", "5", "6", "7", "8", "9"):
        raise _invalid("converter.version", "Unsupported converter version")
    renderer = {"md": _md, "vtt": _vtt, "srt": _srt, "segments-jsonl": _segments}[format]
    from .project import _Intervals
    lyrics_options = {"lyrics_intervals": _Intervals(header.options.get("_conversion_singing_intervals", ()))} if version == "9" else {}
    if format in ("md", "vtt"):
        output = renderer(header, rows, annotate_chunk=version != "2", annotate_regions=version in ("4", "5", "6", "7", "8", "9"), **lyrics_options,
                          **({"group_chunks": version in ("6", "7", "8", "9"), "skip_empty_turns": version in ("7", "8", "9"),
                              "precise_ranges": version in ("8", "9")} if format == "md" else {}))
    elif format == "srt":
        output = renderer(header, rows, annotate_regions=version in ("4", "5", "6", "7", "8", "9"), **lyrics_options)
    else:
        output = renderer(header, rows)
    body = bytes(output.body)
    options = {"format": format, "ordering": "projection", "line_endings": "LF"}
    normalizations = ()
    if format != "segments-jsonl":
        normalizations = ("trim-utterance-outer-whitespace",)
        options.update(utterance_outer_whitespace="trim")
    if format == "md":
        normalizations += ("fold-utterance-line-breaks-and-indentation-to-spaces",)
        options.update(layout="timestamp-paragraphs", timestamp_precision="seconds", rounding="toward-zero",
                       review_notes="reason-prefix", coverage_notes=["failed", "not-attempted", "classification-unknown"],
                       markup="syntax-escaped", utterance_line_breaks="spaces")
    if version in ("6", "7", "8", "9") and format == "md":
        options.update(layout="chunk-turn-lines", chunk_reviews=["region-conflict", "text-in-non-vocal-region"],
                       turn_line_breaks="markdown-hard-breaks")
        if version in ("7", "8", "9"):
            options.update(empty_chunk_turns="omit-lines")
    if version in ("8", "9") and format == "md":
        options.update(coverage_timestamp_precision="adaptive-fractional-seconds",
                       coverage_timestamp_rounding="half-away-from-zero-when-seconds-collapse")
    if format in ("vtt", "srt"):
        options.update(timestamp_precision="milliseconds", rounding="half-away-from-zero",
                       blank_payload_lines="remove", markup="entity-escaped",
                       speaker="voice-annotation" if format == "vtt" else "text-prefix")
    if version in ("3", "4", "5", "6", "7", "8", "9"):
        options.update(timing_quality=sorted({r.timing_origin.value for r in rows if isinstance(r, Utterance)}),
                       chunk_only=any(isinstance(r, Utterance) and r.timing_origin is TimingOrigin.CHUNK_ONLY for r in rows))
        if "_conversion_layer_selection" in header.options:
            options.update(layer_selection=header.options["_conversion_layer_selection"])
            if version in ("5", "6", "7", "8", "9"):
                options.update(unit_provenance_reference=header.options["_conversion_layer_selection"],
                               unit_provenance_index="utterance_id")
            else:
                options["unit_provenance"] = header.options["_conversion_unit_provenance"]
    if version in ("4", "5", "6", "7", "8", "9") and format in ("md", "srt", "vtt"):
        options.update(region_labels="singing-as-lyrics")
        if format == "md":
            options.update(coverage_reviews="reason-prefix")
    if version == "9":
        options.update(lyrics_min_coverage_share=.5, lyrics_coverage="union-of-active-singing-intervals",
                       lyrics_unknown_coverage="omit")
    losses = _losses(format)
    if version in ("8", "9") and format == "md":
        losses["timing"] = ("Utterance end times omitted; start timestamps truncated to whole seconds; coverage endpoints use fractional seconds when whole seconds collapse.",)
    if version in ("4", "5", "6", "7", "8", "9") and format == "segments-jsonl" and any(isinstance(r, ReviewFlag) and r.coverage_id is not None for r in rows):
        losses["review_flags"] = ("Coverage-subject review flags.",)
    descriptor = ConversionDescriptor(source,
        Converter(f"ai-transcribe.convert.{format}", version, options),
        Artifact(name, Sha256.of(body), len(body), format), losses, tuple(output.mappings),
        normalizations=normalizations)
    return body, descriptor


def unit_provenance(bundle, descriptor):
    """Recover exact supplying units from a digest-verified source bundle."""
    source, header, _ = _load(bundle, descriptor.source.projection_id)
    if source != descriptor.source:
        raise _invalid("conversion.source", "Conversion source differs")
    return header.options.get("_conversion_unit_provenance", {})


def read_projection(bundle, projection=None):
    """Read a verified projection with shared region labels recovered exactly."""
    _, header, rows = _load(bundle, projection)
    return header, rows


def descriptor_path(output: Path) -> Path:
    return Path(output).with_name(Path(output).name + ".conversion.json")


def _outside_bundle(bundle, output):
    try:
        inside = output.resolve().is_relative_to(Path(bundle).resolve())
    except (OSError, RuntimeError) as exc:
        raise _request_error("output", "Conversion requires a resolvable output path") from exc
    if inside:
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


def convert(bundle: Path, *, projection: str | OpaqueId | None = None, format: str,
            output: Path, comparisons: tuple[str | OpaqueId, ...] = ()) -> ConversionDescriptor:
    """Verify closure, convert one projection, and publish output plus descriptor."""
    source, header, rows = _load(bundle, projection)
    try:
        output = Path(output)
    except (TypeError, ValueError) as exc:
        raise _request_error("output", "Expected a regular-file output path") from exc
    if output.name in ("", ".", "..") or "\x00" in str(output):
        raise _request_error("output", "Expected a regular-file output path")
    if format == "diff-md":
        from .convert_diff import render
        body, descriptor = render(bundle, source, header, rows, comparisons, output.name)
    else:
        if comparisons:
            raise _request_error("comparisons", "Comparison projections require diff-md")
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
        if descriptor.output.role == "diff-md":
            from .convert_diff import render
            expected, derivation = render(bundle, source, header, rows,
                tuple(item.projection_id for item in descriptor.comparisons), output.name)
        else:
            if descriptor.comparisons:
                raise _invalid("conversion.comparisons", "Unexpected comparison sources")
            expected, derivation = _render(source, header, rows, descriptor.output.role, output.name,
                                           version=descriptor.converter.version)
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
