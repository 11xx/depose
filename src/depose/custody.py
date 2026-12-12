"""Digest-bound source discovery and reference-audio reproduction."""
from __future__ import annotations

import json
import math
import os
import secrets
import subprocess
import uuid
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

from .domain import ProviderFailure, Reference, SampleClock, json_bytes
from .stage_tools import ByteObservation, invalid, observe, run, subprocess_runner

_WRITE_CONTEXT: ContextVar[tuple[object, object]] = ContextVar("depose_custody_write_context", default=(None, None))


@contextmanager
def _write_context(*, store=None, write_identity=None):
    token = _WRITE_CONTEXT.set((store, write_identity))
    try:
        yield
    finally:
        _WRITE_CONTEXT.reset(token)


def subject(content, *, namespace=None):
    from .mediahold import DEFAULT_SOURCE_NAMESPACE, source_subject

    chosen = DEFAULT_SOURCE_NAMESPACE if namespace is None else namespace
    return source_subject(content.sha256, namespace=chosen)


def configured_custody(custody=None) -> dict:
    """The custody options an operation runs under: the caller's, or those the settings file resolves to."""
    if custody is None:
        from .setups import resolve
        request = resolve()
        custody = {**request.custody(), "retain_source": request["custody.retain_source"]}
    return validate_settings(custody)


def validate_settings(value):
    if not isinstance(value, dict) or set(value) - {"retain_source", "custodian", "root", "archive_id"}:
        raise ValueError("custody: expected retain_source, custodian, root and archive_id")
    if "retain_source" in value and type(value["retain_source"]) is not bool:
        raise ValueError("custody.retain_source: expected boolean")
    connection = set(value) - {"retain_source"}
    if connection:
        if connection != {"custodian", "root", "archive_id"} or value["custodian"] != "mediahold":
            raise ValueError("custody: mediahold requires custodian, root and archive_id")
        if not isinstance(value["root"], str) or not Path(value["root"]).is_absolute():
            raise ValueError("custody.root: expected absolute archive path")
        try:
            if str(uuid.UUID(value["archive_id"])) != value["archive_id"]:
                raise ValueError()
        except (ValueError, TypeError, AttributeError) as exc:
            raise ValueError("custody.archive_id: expected archive UUID") from exc
    return dict(value)


def _lookup_subjects(config, acquisition, expected):
    from .mediahold import SOURCE_NAMESPACES, source_lookup_subjects

    hold_source = acquisition.data.get("hold_source")
    if (isinstance(hold_source, dict) and hold_source.get("archive_id") == config["archive_id"]
            and isinstance(hold_source.get("subject"), dict)):
        held_subj = hold_source["subject"]
        if ((held_subj.get("platform"), held_subj.get("kind")) in SOURCE_NAMESPACES
                and held_subj.get("native_id") == str(expected.sha256)):
            return source_lookup_subjects(expected.sha256)
        return [held_subj]
    recorded = acquisition.data.get("custody_subject")
    if recorded is None or (
        isinstance(recorded, dict)
        and (recorded.get("platform"), recorded.get("kind")) in SOURCE_NAMESPACES
        and recorded.get("native_id") == str(expected.sha256)
    ):
        return source_lookup_subjects(expected.sha256)
    return [recorded]


def _resolved_holdings(config, acquisition, expected, invoke):
    from .mediahold import (
        DEFAULT_WRITE_CALLER_ID,
        SOURCE_NAMESPACES,
        _closed,
        _json,
        _run_bounded_command,
        read_archive,
        source_lookup_subjects,
        validate_locator_for_subject,
    )

    root = Path(config["root"])
    case_sensitive = True
    archive_file = root / "archive.json"
    if archive_file.exists() or archive_file.is_symlink():
        _, archive = read_archive(root, expected_archive_id=config["archive_id"])
        case_sensitive = archive["case_sensitive"]
    lookup_subjects = _lookup_subjects(config, acquisition, expected)
    is_source_digest_lookup = lookup_subjects == source_lookup_subjects(expected.sha256)
    request = {
        "schema": "mediahold.request/1",
        "expected_archive_id": config["archive_id"],
        "caller_id": DEFAULT_WRITE_CALLER_ID,
        "operation_key": f"resolve:{expected.sha256}",
        "subjects": lookup_subjects,
        "profile": None,
        "requirements": ["media"],
        "bounds": {},
    }
    result = _run_bounded_command(
        ["mediahold", "resolve", "--root", config["root"], "--request", "-", "--json"],
        input_bytes=json_bytes(request), timeout=30.0, invoke=invoke,
    )
    envelope = _json(result.stdout)
    if (result.returncode not in (0, 4) or not isinstance(envelope, dict)
            or envelope.get("schema") != "mediahold.result/1" or envelope.get("ok") is not True):
        raise ValueError(f"mediahold resolve failed (exit {result.returncode})")
    resolved = envelope["result"]
    if not isinstance(resolved, dict) or resolved.get("schema") != "mediahold.resolve/1":
        raise ValueError("unsupported mediahold resolve schema")
    if "archive_id" in resolved and resolved["archive_id"] != config["archive_id"]:
        raise ValueError("mediahold resolve archive_id mismatch")
    items = resolved["items"]
    if not isinstance(items, list):
        raise ValueError("unsupported mediahold resolve schema")
    requested_keys = {(s["platform"], s["kind"], s["native_id"]): s for s in lookup_subjects}
    items_by_key = {}
    for item in items:
        _closed(item, {"subject", "captures"}, {"found", "object"})
        subj = item["subject"]
        if not isinstance(subj, dict) or set(subj) != {"platform", "kind", "native_id"}:
            raise ValueError("mediahold returned a different subject")
        key = (subj["platform"], subj["kind"], subj["native_id"])
        if key not in requested_keys or key in items_by_key:
            raise ValueError("mediahold returned a different subject")
        items_by_key[key] = item
    found = []
    for subj in lookup_subjects:
        key = (subj["platform"], subj["kind"], subj["native_id"])
        item = items_by_key.get(key)
        if item is None:
            continue
        for capture in item["captures"]:
            if not isinstance(capture, dict) or not isinstance(capture.get("artifacts"), list):
                raise ValueError("invalid mediahold capture document")
            if "object" in capture and capture["object"] != subj:
                raise ValueError("mediahold returned a different subject")
            for artifact in capture["artifacts"]:
                if not isinstance(artifact, dict):
                    raise ValueError("invalid mediahold artifact")
                role = artifact.get("role")
                if role not in (None, "media", "derivative"):
                    continue
                if (artifact.get("sha256") != str(expected.sha256)
                        or type(artifact.get("size")) is not int or artifact["size"] != expected.bytes):
                    continue
                holding = artifact["holding"]
                if not isinstance(holding, dict) or not isinstance(holding.get("locator"), str):
                    raise ValueError("invalid mediahold holding")
                locator_text = holding["locator"]
                locator = Path(locator_text)
                if holding["kind"] == "managed":
                    if locator.is_absolute() or ".." in locator.parts:
                        raise ValueError("mediahold managed locator escapes its root")
                    path = root / locator
                    if not path.resolve().is_relative_to(root.resolve()):
                        raise ValueError("mediahold managed locator escapes its root")
                    validate_locator_for_subject(
                        locator_text, subj, case_sensitive=case_sensitive, role=role or "media",
                        allowed_namespaces=SOURCE_NAMESPACES if is_source_digest_lookup else None,
                    )
                elif holding["kind"] == "external" and locator.is_absolute():
                    path = locator
                else:
                    raise ValueError("invalid mediahold holding")
                found.append((path, subj, holding))
    return found


def _holdings(config, acquisition, expected, invoke):
    return [path for path, _, _ in _resolved_holdings(config, acquisition, expected, invoke)]


def resolve_source(directory, manifest, acquisition, work, *, source_path=None, custody=None,
                   runner=subprocess_runner, custodian_runner=subprocess.run, custody_evidence=None):
    """Prefer a retained copy, then explicit path, custodian, local path and URL."""
    from .everyday import _artifact_bytes

    expected = ByteObservation.from_dict(acquisition.data["observation"]["content"])
    tried = []

    def candidate(path, origin):
        path = Path(path).expanduser().absolute()
        try:
            actual = observe(path)
            if actual == expected:
                return path
            tried.append({"origin": origin, "path": str(path), "actual": actual.to_dict()})
        except ProviderFailure as exc:
            tried.append({"origin": origin, "path": str(path), "error": exc.problem.message})
        return None

    retained = next((a for a in manifest.files if str(a.sha256) == str(expected.sha256)
                     and a.bytes == expected.bytes), None)
    if retained:
        path = Path(work) / ("source" + Path(retained.path).suffix)
        path.write_bytes(_artifact_bytes(Path(directory), manifest, retained.path))
        found = candidate(path, "bundle")
        if found:
            return found
    if source_path is not None:
        found = candidate(source_path, "caller")
        if found:
            return found
    config = configured_custody(custody)
    from .domain import EvidenceRecord
    locations = custody_locations(manifest.job_id) if custody_evidence is None else custody_evidence
    attachments = load_custody_evidence(directory, manifest, locations, warnings=[])
    for location, thin, evidence in reversed(attachments):
        if evidence.data.get("identity") != expected.to_dict() or evidence.data.get("acquisition_id") != str(acquisition.id):
            continue
        if evidence.data.get("disposition") == "retained-locally":
            relative = evidence.data["source"]["path"]
            path = Path(work) / ("custody-source" + Path(relative).suffix)
            path.write_bytes(_artifact_bytes(Path(location.bundle_dir), thin, relative))
            found = candidate(path, "custody-bundle")
            if found:
                return found
    from .mediahold import verify_managed_holding_in_archive
    own_evidence = [EvidenceRecord.from_bytes(_artifact_bytes(Path(directory), manifest, a.path))
                    for a in manifest.records if a.role == "source-custody"]
    for evidence in reversed([*own_evidence, *(evidence for _, _, evidence in attachments)]):
        data = evidence.data
        if (data.get("disposition") not in ("held", "cited") or data.get("identity") != expected.to_dict()
                or "holding" not in data or "archive_id" not in data or "root" not in data
                or not (Reference(f"records/{acquisition.id}.json") in evidence.references
                        or data.get("acquisition_id") == str(acquisition.id))):
            continue
        root = (config["root"] if config.get("archive_id") == data["archive_id"] else data["root"])
        recorded_subject = data.get("subject") if isinstance(data.get("subject"), dict) else None
        try:
            return verify_managed_holding_in_archive(
                root, data["holding"], expected, expected_archive_id=data["archive_id"],
                strict_fields=False, expected_subject=recorded_subject,
            )
        except (OSError, RuntimeError, ValueError) as exc:
            tried.append({"origin": "custody-evidence", "error": str(exc)})
            continue
    hold_source = acquisition.data.get("hold_source")
    if (isinstance(hold_source, dict) and hold_source.get("holding")
            and hold_source.get("root") and hold_source.get("archive_id")):
        root = (config["root"] if config.get("archive_id") == hold_source["archive_id"] else hold_source["root"])
        try:
            return verify_managed_holding_in_archive(
                root, hold_source["holding"], expected, expected_archive_id=hold_source["archive_id"],
                strict_fields=False, expected_subject=hold_source.get("subject"),
            )
        except (OSError, RuntimeError, ValueError) as exc:
            tried.append({"origin": "hold-source", "error": str(exc)})
    if config.get("custodian"):
        try:
            entries = _resolved_holdings(config, acquisition, expected, custodian_runner)
            if not entries:
                tried.append({"origin": "mediahold", "error": "no matching holding"})
            else:
                config_root = Path(config["root"])
                chosen_subject = entries[0][1]
                for path, subj, holding in entries:
                    if subj != chosen_subject:
                        break
                    if holding["kind"] == "managed":
                        try:
                            return verify_managed_holding_in_archive(
                                config_root, holding, expected,
                                expected_archive_id=config["archive_id"], strict_fields=False,
                                expected_subject=subj,
                            )
                        except (OSError, RuntimeError, ValueError) as exc:
                            tried.append({"origin": "mediahold", "error": str(exc)})
                            break
                    found = candidate(path, "mediahold")
                    if found:
                        return found
                    break
        except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as exc:
            tried.append({"origin": "mediahold", "error": str(exc)})
    local = acquisition.options.get("local_path")
    if local:
        found = candidate(local, "recorded-local")
        if found:
            return found
    url = acquisition.options.get("url")
    if url:
        download = Path(work) / "reacquired"
        download.mkdir()
        argv = ["yt-dlp", "--ignore-config", "--no-playlist", "--no-simulate", "--no-overwrites",
                "--fixup", "never", "-f", acquisition.data["format_id"],
                "-o", str(download / "source.%(ext)s"), "--print", "after_move:filepath", "--", url]
        try:
            result = run(runner, argv)
            lines = result.stdout.decode().splitlines()
            if len(lines) != 1:
                raise ValueError("re-acquisition must return one media path")
            path = Path(lines[0]).absolute()
            if path.parent != download.absolute() or not path.name.startswith("source."):
                raise ValueError("re-acquisition returned an uncontained media path")
            found = candidate(path, "recorded-url")
            if found:
                return found
        except (ProviderFailure, OSError, ValueError, UnicodeError) as exc:
            tried.append({"origin": "recorded-url", "url": url, "error": str(exc)})
    raise invalid("source", "Source resolution refused: " + json.dumps(
        {"identity": expected.to_dict(), "container": acquisition.data["observation"]["container"],
         "tried": tried}, sort_keys=True))


def prepared_input(directory, manifest, records, preparation, work, **options):
    from .everyday import _artifact_bytes

    expected = ByteObservation.from_dict(preparation.data["input"])
    rendition = None
    retained = next((a for a in manifest.files if str(a.sha256) == str(expected.sha256)
                     and a.bytes == expected.bytes), None)
    if retained:
        path = Path(work) / ("prepared" + Path(retained.path).suffix)
        path.write_bytes(_artifact_bytes(Path(directory), manifest, retained.path))
    else:
        linked = {r.path for r in preparation.references}
        acquisition = next((r for r in records if r.kind == "acquisition"
                            and f"records/{r.id}.json" in linked), None)
        rendition = next((r for r in records if r.kind == "retained-audio"
                         and f"records/{r.id}.json" in linked), None)
        if acquisition is None or rendition is None:
            raise invalid("source", "Preparation has no acquired source identity")
        source = resolve_source(directory, manifest, acquisition, work, **options)
        if rendition.options["policy"] in ("native-opus", "native-source"):
            path = source
        else:
            argv = list(rendition.options["argv"])
            path = Path(work) / ("prepared" + Path(argv[-1]).suffix)
            argv[argv.index("-i") + 1], argv[-1] = str(source), str(path)
            run(options.get("runner", subprocess_runner), argv)
            if observe(source).to_dict() != acquisition.data["observation"]["content"]:
                raise invalid("source", "Resolved source changed during preparation")
    if observe(path) != expected:
        raise invalid("source", "Prepared media differs from recorded identity: " + json.dumps({"identity": expected.to_dict(),
            "encoder": rendition.producer.to_dict() if rendition else preparation.producer.to_dict()}, sort_keys=True))
    return path


def reference_audio(directory, manifest, records, preparation, work, **options):
    from .everyday import _artifact_bytes
    from .prepare import _decode_reports, _ffmpeg, _wav_samples

    data = preparation.data
    reference = Path(work) / "reference.wav"
    retained = next((a for a in manifest.files if a.role == "reference-pcm"
                     and str(a.sha256) == data["output"]["sha256"] and a.bytes == data["output"]["bytes"]), None)
    if data.get("pcm") or retained:
        reference.write_bytes(_artifact_bytes(Path(directory), manifest, data["pcm"]["path"] if data.get("pcm") else retained.path))
    else:
        source = prepared_input(directory, manifest, records, preparation, work, **options)
        result = run(options.get("runner", subprocess_runner), _ffmpeg(source, reference, preparation.options["filters"],
                     ["-c:a", "pcm_s16le", "-ar", "16000", "-ac", "1"]))
        decoded, samples, _, _ = _decode_reports(result.stderr)
        clock = SampleClock(data["source_offset"] + decoded.offset, decoded.rate)
        if clock.to_dict() != data["clock"] or samples != data["samples"]:
            raise invalid("clock", "Reprepared audio does not reproduce the recorded source clock")
        if observe(source).to_dict() != data["input"]:
            raise invalid("source", "Prepared source changed during decoding")
    if observe(reference).to_dict() != data["output"] or _wav_samples(reference) != data["samples"]:
        raise invalid("reference_pcm", "Reused PCM must have the exact recorded digest and sample count")
    return reference


def keeping_client(keep, only_hold, config, *, invoke=None):
    from .mediahold import Client, HoldUnavailable

    if not keep and not only_hold:
        return None, None
    try:
        return Client(config, invoke=invoke), None
    except Exception as exc:
        if only_hold:
            raise invalid("custody", "Source requires an available hold before acquisition: " + str(exc)) from exc
        return None, str(exc)


def _stream(stream):
    duration = stream.get("duration")
    duration = None if duration in (None, "N/A") else float(duration)
    if duration is not None and (not math.isfinite(duration) or duration < 0):
        raise ValueError("Stream duration must be finite and non-negative")
    return {"index": stream["index"], "kind": stream["codec_type"], "codec": stream.get("codec_name"),
            "language": stream.get("tags", {}).get("language"), "width": stream.get("width"),
            "height": stream.get("height"), "duration": duration}


def write_intent_directory(archive_id: str) -> Path:
    from .mediahold import _canonical_uuid
    from .xdg import root

    return root("STATE") / "custody-intents" / _canonical_uuid(archive_id)


def _read_write_intent_file(archive_id: str, intent_key, *,
                            expected_acquisition_id: str | None = None,
                            allowed_namespaces=None):
    from . import _durability as disk
    from .mediahold import SOURCE_NAMESPACES, WriteIdentity, _canonical_uuid, _json

    canonical_archive = _canonical_uuid(archive_id)
    namespaces = SOURCE_NAMESPACES if allowed_namespaces is None else allowed_namespaces
    expected_acq = str(intent_key) if expected_acquisition_id is None else str(expected_acquisition_id)
    try:
        directory = disk.open_directory(write_intent_directory(canonical_archive), create=False)
    except FileNotFoundError:
        return None
    try:
        try:
            body = disk.read_regular(directory, f"{intent_key}.json")
        except FileNotFoundError:
            return None
    finally:
        os.close(directory)
    document = _json(body)
    identity = WriteIdentity.from_intent_document(
        document, expected_acquisition_id=expected_acq, allowed_namespaces=namespaces,
    )
    if identity.archive_id != canonical_archive:
        raise ValueError("Persisted custody write intent belongs to another archive")
    return identity


def _write_intent_file(archive_id: str, intent_key, identity, *,
                       expected_acquisition_id: str | None = None,
                       allowed_namespaces=None):
    from . import _durability as disk
    from .mediahold import _canonical_uuid

    canonical_archive = _canonical_uuid(archive_id)
    expected_acq = str(intent_key) if expected_acquisition_id is None else str(expected_acquisition_id)
    existing = _read_write_intent_file(
        canonical_archive, intent_key,
        expected_acquisition_id=expected_acq, allowed_namespaces=allowed_namespaces,
    )
    if existing is not None:
        return existing
    directory = disk.open_directory(write_intent_directory(canonical_archive), create=True)
    body = json_bytes(identity.intent_document(expected_acq))
    name = f"{intent_key}.json"
    temporary = f".write-intent-{secrets.token_hex(16)}.partial"
    descriptor = None
    try:
        descriptor = os.open(temporary, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW | os.O_CLOEXEC,
                             0o600, dir_fd=directory)
        with os.fdopen(descriptor, "wb") as handle:
            descriptor = None
            handle.write(body)
            handle.flush()
            os.fsync(handle.fileno())
        try:
            os.link(temporary, name, src_dir_fd=directory, dst_dir_fd=directory, follow_symlinks=False)
        except FileExistsError:
            pass
        os.fsync(directory)
    finally:
        if descriptor is not None:
            os.close(descriptor)
        try:
            os.unlink(temporary, dir_fd=directory)
            os.fsync(directory)
        except FileNotFoundError:
            pass
        os.close(directory)
    stored = _read_write_intent_file(
        canonical_archive, intent_key,
        expected_acquisition_id=expected_acq, allowed_namespaces=allowed_namespaces,
    )
    if stored is None:
        raise ValueError("Persisted custody write intent could not be read back")
    return stored


def _identity_from_custody_record(record, acquisition_id, expected_archive_id):
    from .mediahold import SOURCE_NAMESPACES, WriteIdentity

    acq_str = str(acquisition_id)
    data = record.data if isinstance(record.data, dict) else {}
    if record.kind == "custody-write-intent":
        if data.get("acquisition_id") != acq_str or data.get("archive_id") != expected_archive_id:
            return None, False
        return WriteIdentity.from_intent_document(
            data, expected_acquisition_id=acq_str, allowed_namespaces=SOURCE_NAMESPACES,
        ), False
    if record.kind != "source-custody":
        return None, False
    if not (Reference(f"records/{acq_str}.json") in record.references or data.get("acquisition_id") == acq_str):
        return None, False
    if "write_identity" in data:
        identity = WriteIdentity.from_dict(data["write_identity"], allowed_namespaces=SOURCE_NAMESPACES)
        return (identity, False) if identity.archive_id == expected_archive_id else (None, False)
    request = data.get("request")
    if isinstance(request, dict) and request.get("expected_archive_id") == expected_archive_id:
        subjects = request.get("subjects")
        if isinstance(subjects, list) and len(subjects) == 1:
            return WriteIdentity(
                caller_id=request["caller_id"],
                operation_key=request["operation_key"],
                subject=subjects[0],
                archive_id=expected_archive_id,
            ), False
    if data.get("hold_state") == "indeterminate" and data.get("archive_id") in (None, expected_archive_id):
        return None, True
    if (data.get("disposition") == "held" and data.get("archive_id") == expected_archive_id
            and not data.get("hold_acquisition_id")):
        return None, True
    return None, False


def _validate_recorded_source_subject(acquisition, expected):
    from .mediahold import SOURCE_NAMESPACES, validate_subject

    recorded = acquisition.data.get("custody_subject")
    if recorded is None:
        return None
    try:
        return validate_subject(recorded, allowed_namespaces=SOURCE_NAMESPACES, expected_native_id=str(expected.sha256))
    except ValueError as exc:
        raise invalid("custody_subject", "Deposit requires a declared source custody subject: " + str(exc)) from exc


def recover_write_identity(acquisition, expected, *, archive_id: str, store=None,
                           bundle_records=(), attachments=()):
    """Recover a persisted or legacy historical mediahold write identity for verbatim replay."""
    from .mediahold import LEGACY_CALLER_ID, SOURCE_NAMESPACES, WriteIdentity, _canonical_uuid, source_subject

    canonical_archive = _canonical_uuid(archive_id)
    explicit = []
    legacy_indeterminate = False
    if store is not None:
        stored = store.custody_write_intent(canonical_archive, acquisition.id)
        if stored is not None:
            explicit.append(WriteIdentity.from_intent_document(
                stored, expected_acquisition_id=str(acquisition.id), allowed_namespaces=SOURCE_NAMESPACES,
            ))
    file_intent = _read_write_intent_file(canonical_archive, acquisition.id)
    if file_intent is not None:
        explicit.append(file_intent)
    for rec in (*bundle_records, *attachments):
        found, is_legacy = _identity_from_custody_record(rec, acquisition.id, canonical_archive)
        if found is not None:
            explicit.append(found)
        if is_legacy:
            legacy_indeterminate = True
    if explicit:
        first = explicit[0]
        if first.subject["native_id"] != str(expected.sha256):
            raise invalid("custody", "Persisted mediahold write identity disagrees with acquisition digest")
        for other in explicit[1:]:
            if other != first:
                raise invalid("custody", "Conflicting persisted mediahold write identities for acquisition")
        return first
    if legacy_indeterminate:
        _validate_recorded_source_subject(acquisition, expected)
        return WriteIdentity(
            caller_id=LEGACY_CALLER_ID,
            operation_key=f"deposit:2:{acquisition.id}",
            subject=source_subject(expected.sha256, namespace=("ai-transcribe", "sources")),
            archive_id=canonical_archive,
        )
    return None


def fresh_source_write_identity(acquisition, expected, *, archive_id: str,
                                caller_id: str | None = None, namespace=None):
    """Build the default write identity for a fresh source deposit."""
    from .mediahold import DEFAULT_SOURCE_NAMESPACE, DEFAULT_WRITE_CALLER_ID, WriteIdentity, source_subject

    _validate_recorded_source_subject(acquisition, expected)
    chosen_caller = DEFAULT_WRITE_CALLER_ID if caller_id is None else caller_id
    chosen_namespace = DEFAULT_SOURCE_NAMESPACE if namespace is None else namespace
    return WriteIdentity(
        caller_id=chosen_caller,
        operation_key=f"deposit:2:{acquisition.id}",
        subject=source_subject(expected.sha256, namespace=chosen_namespace),
        archive_id=archive_id,
    )


def resolve_source_write_identity(acquisition, expected, *, archive_id: str, store=None,
                                  bundle_records=(), attachments=(),
                                  default_caller_id: str | None = None, default_namespace=None):
    """Return `(write_identity, is_replay)`: persisted/historical identity verbatim, else fresh default."""
    recovered = recover_write_identity(
        acquisition, expected, archive_id=archive_id, store=store,
        bundle_records=bundle_records, attachments=attachments,
    )
    if recovered is not None:
        return recovered, True
    return fresh_source_write_identity(
        acquisition, expected, archive_id=archive_id,
        caller_id=default_caller_id, namespace=default_namespace,
    ), False


def _transcript_intent_key(operation_key: str) -> str:
    from .domain import Sha256

    return f"transcript-{Sha256.of(operation_key.encode('ascii'))}"


def persist_write_intent(acquisition, identity, *, store=None,
                         intent_key: str | None = None, allowed_namespaces=None):
    """Persist a mediahold write identity durably before dispatch, preserving any prior recorded intent."""
    from .mediahold import SOURCE_NAMESPACES, TRANSCRIPT_NAMESPACE, WriteIdentity

    subj_ns = (identity.subject["platform"], identity.subject["kind"])
    if allowed_namespaces is None:
        namespaces = (TRANSCRIPT_NAMESPACE,) if subj_ns == TRANSCRIPT_NAMESPACE else SOURCE_NAMESPACES
    else:
        namespaces = allowed_namespaces
    effective_key = intent_key
    if effective_key is None and subj_ns == TRANSCRIPT_NAMESPACE:
        effective_key = _transcript_intent_key(identity.operation_key)
    if store is not None:
        stored = store.record_custody_write_intent(
            identity.archive_id, acquisition.id, identity.intent_document(str(acquisition.id)),
            intent_key=effective_key,
        )
        return WriteIdentity.from_intent_document(
            stored, expected_acquisition_id=str(acquisition.id), allowed_namespaces=namespaces,
        )
    return _write_intent_file(
        identity.archive_id, effective_key or str(acquisition.id), identity,
        expected_acquisition_id=str(acquisition.id), allowed_namespaces=namespaces,
    )


def _deposit_request(client, acquisition, source, captured_at, *, write_identity=None):
    from .mediahold import DEFAULT_SOURCE_NAMESPACE, SOURCE_NAMESPACES, source_subject, validate_subject

    facts = acquisition.data["observation"]
    streams = [_stream(s) for s in facts["streams"]]
    expected = ByteObservation.from_dict(facts["content"])
    if write_identity is not None:
        if write_identity.archive_id != client.archive_id:
            raise invalid("custody", "Persisted write identity archive_id differs from custodian")
        identity = validate_subject(
            write_identity.subject, allowed_namespaces=SOURCE_NAMESPACES, expected_native_id=str(expected.sha256),
        )
        caller_id = write_identity.caller_id
        operation_key = write_identity.operation_key
    else:
        recorded = _validate_recorded_source_subject(acquisition, expected)
        identity = recorded or source_subject(expected.sha256, namespace=DEFAULT_SOURCE_NAMESPACE)
        caller_id = client.caller_id
        operation_key = f"deposit:2:{acquisition.id}"
    web = acquisition.options["source_type"] == "url"
    producer = {"name": acquisition.producer.package, "version": acquisition.producer.version}
    if web:
        downloader = acquisition.data["yt_dlp"]
        producer["downloader"] = {"name": downloader["package"], "version": downloader["version"]}
    request = client.request(operation_key, [identity], caller_id=caller_id)
    request["deposit"] = [{"subject": identity, "canonical_url": acquisition.data.get("canonical_url") or acquisition.options.get("url"),
        "origin": "web" if web else "local", "captured_at": captured_at, "time_authority": "fetched" if web else "import",
        "producer": producer, "artifacts": [{"artifact_id": "source", "source_path": str(source), "child_id": None,
            "role": "media", "format_id": acquisition.data.get("format_id") or (acquisition.data.get("provenance") or {}).get("format_id"),
            "container": facts["container"], "streams": streams, "size": expected.bytes, "sha256": str(expected.sha256)}]}]
    return request


class DepositFailure(ValueError):
    def __init__(self, cause, *, indeterminate):
        self.indeterminate = indeterminate
        super().__init__(str(cause))


def staging_directory(acquisition):
    from .xdg import root

    return root("CACHE") / "custody" / str(acquisition.id)


def deposit_source(client, acquisition, path, *, captured_at=None, store=None, write_identity=None):
    client.deposit_started = False
    try:
        extra = {}
        if store is not None:
            extra["store"] = store
        if write_identity is not None:
            extra["write_identity"] = write_identity
        return _deposit_source(client, acquisition, path, captured_at=captured_at, **extra)
    except Exception as exc:
        raise DepositFailure(exc, indeterminate=client.deposit_started) from exc


def _verified_same_archive_holding(acquisition, client, *, holding=None):
    """Verify an acquisition's existing holding when `client` targets the same archive UUID."""
    if client is None or not hasattr(client, "archive_id") or not hasattr(client, "root"):
        return None
    hold_source = acquisition.data.get("hold_source")
    if (not isinstance(hold_source, dict) or hold_source.get("custodian") != "mediahold"
            or hold_source.get("archive_id") != client.archive_id):
        return None
    expected = ByteObservation.from_dict(acquisition.data["observation"]["content"])
    if hold_source.get("sha256") != str(expected.sha256) or hold_source.get("size") != expected.bytes:
        raise ValueError("recorded hold_source identity disagrees with acquisition observation")
    target_holding = holding if holding is not None else hold_source.get("holding")
    from .mediahold import verify_managed_holding_in_archive
    verify_managed_holding_in_archive(
        client.root, target_holding, expected, expected_archive_id=client.archive_id,
        strict_fields=False, expected_subject=hold_source.get("subject"),
    )
    return {
        "disposition": "held",
        "hold_state": "verified",
        "custodian": "mediahold",
        "archive_id": client.archive_id,
        "root": str(client.root),
        "subject": hold_source["subject"],
        "hold_acquisition_id": hold_source["acquisition_id"],
        "artifact_id": hold_source["artifact_id"],
        "identity": expected.to_dict(),
        "holding": dict(target_holding),
        "shared_bytes": 0,
    }


def _verified_cited_source_holding(acquisition, data, client):
    """Verify a previously cited existing managed holding in `client`'s archive."""
    from .mediahold import SOURCE_NAMESPACES, validate_subject, verify_managed_holding_in_archive

    if _verified_same_archive_holding(acquisition, client, holding=data.get("holding")) is not None:
        return True
    subject_obj = data.get("subject")
    holding = data.get("holding")
    if not isinstance(subject_obj, dict) or not isinstance(holding, dict):
        return False
    expected = ByteObservation.from_dict(acquisition.data["observation"]["content"])
    validate_subject(subject_obj, allowed_namespaces=SOURCE_NAMESPACES, expected_native_id=str(expected.sha256))
    verify_managed_holding_in_archive(
        client.root, holding, expected, expected_archive_id=client.archive_id,
        strict_fields=False, expected_subject=subject_obj, allowed_namespaces=SOURCE_NAMESPACES,
    )
    return True


def _deposit_source(client, acquisition, path, *, captured_at=None, store=None, write_identity=None):
    import fcntl
    from . import _durability as disk
    from .acquire import _extension
    from .mediahold import SOURCE_NAMESPACES

    same_archive = _verified_same_archive_holding(acquisition, client)
    if same_archive is not None:
        return same_archive
    captured_at = acquisition.data.get("captured_at") or captured_at
    if not captured_at:
        raise invalid("captured_at", "Deposit requires recorded acquisition time")
    expected = ByteObservation.from_dict(acquisition.data["observation"]["content"])
    if observe(path) != expected:
        raise invalid("source", "Deposit source differs from acquisition identity")
    staging = staging_directory(acquisition)
    descriptor = disk.open_directory(staging, create=True)
    source_parent = None
    locked = False
    staged = None
    try:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
            locked = True
        except BlockingIOError as exc:
            raise invalid("custody", "A source deposit is already in progress") from exc
        staged = staging / ("source." + _extension(Path(acquisition.data["observation"]["probe_argv"][-1])))
        source_parent = disk.open_directory(Path(path).absolute().parent)
        with os.fdopen(disk.open_regular(source_parent, Path(path).name), "rb") as original:
            def chunks():
                while block := original.read(1024 * 1024):
                    yield block
            disk.publish_chunks(descriptor, descriptor, lambda digest: staged.name, chunks())
        if observe(staged) != expected or observe(path) != expected:
            raise invalid("source", "Source changed during deposit staging")
        ctx_store, ctx_identity = _WRITE_CONTEXT.get()
        active_store = store if store is not None else ctx_store
        active_identity = write_identity if write_identity is not None else ctx_identity
        if active_identity is None:
            active_identity, _ = resolve_source_write_identity(
                acquisition, expected, archive_id=client.archive_id, store=active_store,
            )
        active_identity = persist_write_intent(acquisition, active_identity, store=active_store)
        request = _deposit_request(client, acquisition, staged, captured_at, write_identity=active_identity)
        receipt, verification = client.deposit(request, allowed_namespaces=SOURCE_NAMESPACES)
        return {"disposition": "held", "hold_state": "verified", "custodian": "mediahold", "archive_id": client.archive_id,
                "root": str(client.root), "subject": request["subjects"][0], "identity": expected.to_dict(),
                "request": request, "receipt": receipt, "verification": verification,
                "holding": receipt["artifacts"][0]["holding"],
                "shared_bytes": expected.bytes if receipt["artifacts"][0]["holding"].get("shared_with") else 0}
    finally:
        try:
            if source_parent is not None:
                os.close(source_parent)
            if locked and staged is not None:
                try:
                    os.unlink(staged.name, dir_fd=descriptor)
                except FileNotFoundError:
                    pass
            os.fsync(descriptor)
        finally:
            os.close(descriptor)


def keep_acquired_stage(acquired, *, client, keep, only_hold=False, reason=None, store=None):
    from dataclasses import replace
    from .acquire import _extension
    from .domain import EvidenceRecord, IdKind, OpaqueId, Processing, Producer, Status
    from .mediahold import Client as MediaholdClient
    from .pipeline.effects import publish_file, record_to

    acquisition = acquired.observation
    hold_source = acquisition.data.get("hold_source")
    if isinstance(hold_source, dict):
        data = {
            "disposition": "cited",
            "identity": acquired.facts.content.to_dict(),
            "custodian": "mediahold",
            "archive_id": hold_source["archive_id"],
            "root": hold_source["root"],
            "subject": hold_source["subject"],
            "hold_acquisition_id": hold_source["acquisition_id"],
            "artifact_id": hold_source["artifact_id"],
            "holding": hold_source["holding"],
        }
    else:
        data = {"disposition": "cited", "identity": acquired.facts.content.to_dict()}
    failed = False
    hold_state = "not-deposited"
    persisted_intent = None
    intent_ref = None
    if client:
        try:
            same_archive = _verified_same_archive_holding(acquisition, client)
            if same_archive is not None:
                data = same_archive
            elif isinstance(client, MediaholdClient):
                candidate_intent, is_replay = resolve_source_write_identity(
                    acquisition, acquired.facts.content, archive_id=client.archive_id, store=store,
                )
                existing = None if is_replay else client.find_source_holding(acquired.facts.content)
                if existing is not None:
                    data = existing
                else:
                    persisted_intent = persist_write_intent(acquisition, candidate_intent, store=store)
                    intent_ref = yield from record_to(EvidenceRecord(
                        OpaqueId.mint(IdKind.RECORD), "custody-write-intent",
                        Producer("ai-transcribe.custody", "1"), {}, Status(Processing.SUCCEEDED),
                        (acquired.record,), persisted_intent.intent_document(str(acquisition.id)),
                    ))
                    with _write_context(store=store, write_identity=persisted_intent):
                        data = deposit_source(client, acquisition, acquired.path)
                    data = {**data, "write_identity": persisted_intent.to_dict()}
            else:
                data = deposit_source(client, acquisition, acquired.path)
        except Exception as exc:
            reason = str(exc)
            hold_state = "indeterminate" if getattr(exc, "indeterminate", False) else "not-deposited"
            client = None
            failed = only_hold
    if failed:
        recovery_source = (str(Path(hold_source["root"]) / hold_source["locator"])
                           if isinstance(hold_source, dict) and hold_source.get("root") and hold_source.get("locator")
                           else str(acquired.path))
        data = {"disposition": "not-kept", "identity": acquired.facts.content.to_dict(),
                "reason": reason, "hold_state": hold_state, "recovery_source": recovery_source,
                **({"write_identity": persisted_intent.to_dict()} if persisted_intent is not None else {})}
    if keep and client is None and not only_hold:
        if acquired.source is None:
            saved = yield from publish_file(acquired.path, extension=_extension(acquired.path),
                                            role="acquired-media", expected=acquired.facts.content)
            acquired = replace(acquired, source=saved.reference, path=saved.path)
        source = acquired.source
        data = {"disposition": "retained-locally", "identity": acquired.facts.content.to_dict(),
                "source": source.to_dict(), "reason": reason, "hold_state": hold_state,
                **({"write_identity": persisted_intent.to_dict()} if persisted_intent is not None else {})}
    ref = yield from record_to(EvidenceRecord(OpaqueId.mint(IdKind.RECORD), "source-custody", Producer("ai-transcribe.custody", "1"),
        {"keep_source": keep, "keep_source_in_hold": only_hold}, Status(Processing.FAILED if failed else Processing.SUCCEEDED),
        tuple(r for r in (acquired.record, intent_ref, acquired.source) if r), data))
    return acquired, data, ref


def custody_locations(job_id, store=None, *, setup=None, jobs_dir=None):
    from .jobs import JobStore, default_job_directory
    if store is not None:
        return store.custody_locations(job_id)
    try:
        with JobStore(default_job_directory(setup=setup, jobs_dir=jobs_dir), create=False) as owned:
            return owned.custody_locations(job_id)
    except ProviderFailure:
        return ()


def _custody_attachment(manifest, location, digest):
    from .domain import Sha256
    from .everyday import _records, _artifact_bytes
    from .evidence import read_bytes

    path = Path(location.bundle_dir)
    if Sha256.of(read_bytes(path / "manifest.json")) != location.manifest_sha256:
        raise invalid("custody", "Custody evidence manifest differs from its job registration")
    thin, records = _records(path)
    if thin.job_id != manifest.job_id or thin.projections or len(records) != 1 or records[0].kind != "source-custody":
        raise invalid("custody", "Custody attachment must be a thin evidence bundle for this job")
    evidence = records[0]
    source = evidence.data["source_bundle"]
    if (source["id"] != str(manifest.id) or source["manifest_sha256"] != str(digest)
            or evidence.data["acquisition_id"] != str(location.acquisition_id)
            or Sha256.of(_artifact_bytes(path, thin, source["manifest"]["path"])) != digest
            or any(a.role not in ("source-manifest", "acquired-media", "retained-audio", "reference-pcm") for a in thin.files)):
        raise invalid("custody", "Custody attachment differs from its source binding")
    return thin, evidence


def load_custody_evidence(directory, manifest, locations, *, warnings=None):
    from .domain import Sha256, Processing
    from .jobs import CustodyLocation
    from .evidence import read_bytes

    locations = [CustodyLocation.from_dict(location) if isinstance(location, dict) else location for location in locations]
    locations = [location for location in locations if location.source_bundle_id == manifest.id]
    if not locations:
        return []
    digest = Sha256.of(read_bytes(Path(directory) / "manifest.json"))
    attachments = []
    for location in locations:
        if location.source_manifest_sha256 != digest:
            continue
        try:
            thin, evidence = _custody_attachment(manifest, location, digest)
            if evidence.status.processing is Processing.FAILED or evidence.data.get("disposition") == "not-kept":
                if warnings is not None:
                    warnings.append({"bundle_dir": location.bundle_dir, "message": "Source custody failed: " + evidence.data.get("reason", "not kept"),
                                     "source_custody": evidence.data})
                continue
            attachments.append((location, thin, evidence))
        except (ProviderFailure, OSError, ValueError, KeyError, TypeError) as exc:
            if warnings is None:
                raise
            message = exc.problem.message if isinstance(exc, ProviderFailure) else str(exc)
            warnings.append({"bundle_dir": location.bundle_dir, "message": "Custody attachment unavailable or invalid: " + message})
    return attachments


def valid_attachment(job_id, location):
    from dataclasses import replace
    from .domain import EvidenceManifest, Processing
    from .everyday import _records, _artifact_bytes

    try:
        path = Path(location.bundle_dir).expanduser().resolve()
        thin, records = _records(path)
        if len(records) != 1 or records[0].kind != "source-custody":
            return False
        source = records[0].data["source_bundle"]["manifest"]["path"]
        manifest = EvidenceManifest.from_bytes(_artifact_bytes(path, thin, source))
        _, evidence = _custody_attachment(manifest, replace(location, bundle_dir=str(path)), location.source_manifest_sha256)
        return (manifest.job_id == job_id and manifest.id == location.source_bundle_id
                and evidence.status.processing is Processing.SUCCEEDED
                and evidence.data.get("disposition") in ("held", "retained-locally"))
    except (ProviderFailure, OSError, RuntimeError, ValueError, KeyError, TypeError):
        return False


def unregister_attachment(job_id, bundle_dir, *, confirm=False, store=None, setup=None, jobs_dir=None):
    from .domain import OpaqueId, ProviderEnvelope, Processing, Status
    from .jobs import JobStore, custody_path, default_job_directory

    identifier = job_id if isinstance(job_id, OpaqueId) else OpaqueId.parse(job_id)
    if store is None:
        directory = default_job_directory(setup=setup, jobs_dir=jobs_dir)
        if not directory.exists() and not directory.is_symlink():
            spelled, resolved = custody_path(bundle_dir)
            return ProviderEnvelope("custody unregister", identifier, status=Status(Processing.SUCCEEDED),
                                    data={"unregistered": 0, "bundle_dir": str(resolved or spelled)})
        with JobStore(directory, create=False) as owned:
            return unregister_attachment(identifier, bundle_dir, confirm=confirm, store=owned)
    removed = store.unregister_custody(identifier, bundle_dir, confirm=confirm)
    spelled, resolved = custody_path(bundle_dir)
    return ProviderEnvelope("custody unregister", identifier, status=Status(Processing.SUCCEEDED),
                            data={"unregistered": removed, "bundle_dir": str(resolved or spelled)})


def report_custody_warnings(warnings):
    import sys
    for warning in warnings:
        print(f"Custody warning: {warning['message']} ({warning['bundle_dir']})", file=sys.stderr)


def import_custody_evidence(writer, attachments):
    from .everyday import _artifact_bytes
    from .stage_tools import published

    for location, manifest, evidence in attachments:
        directory = Path(location.bundle_dir)
        for artifact in manifest.files:
            published(writer.add_bytes(_artifact_bytes(directory, manifest, artifact.path),
                      extension=artifact.path.rsplit(".", 1)[1], role=artifact.role), artifact.path)
        published(writer.add_record(evidence), f"records/{evidence.id}.json")


def _retained_identity(manifest, reference, expected, role):
    return bool(isinstance(reference, dict) and any(a.path == reference.get("path") and a.role == role
                and str(a.sha256) == expected["sha256"] and a.bytes == expected["bytes"] for a in manifest.files))


def _all_attachment_custody_records(directory, manifest, locations, *, manifest_digest=None):
    """Load source-custody records from all registered attachments, including failed/indeterminate attempts."""
    from .domain import Sha256
    from .evidence import read_bytes
    from .jobs import CustodyLocation

    locations = [CustodyLocation.from_dict(location) if isinstance(location, dict) else location for location in locations]
    locations = [location for location in locations if location.source_bundle_id == manifest.id]
    if not locations:
        return []
    digest = Sha256.of(read_bytes(Path(directory) / "manifest.json")) if manifest_digest is None else manifest_digest
    found = []
    for location in locations:
        if location.source_manifest_sha256 != digest:
            continue
        try:
            _, evidence = _custody_attachment(manifest, location, digest)
            found.append(evidence)
        except (ProviderFailure, OSError, ValueError, KeyError, TypeError):
            continue
    return found


def satisfied_attachment(directory, manifest, acquisition, locations, *, client, only_hold, keep_source, keep_pcm, preparation):
    from .mediahold import SOURCE_NAMESPACES

    attachments = load_custody_evidence(directory, manifest, locations, warnings=[])
    for location, thin, evidence in reversed(attachments):
        data = evidence.data
        if data.get("acquisition_id") != str(acquisition.id) or data.get("identity") != acquisition.data["observation"]["content"]:
            continue
        if keep_pcm and (preparation is None or not _retained_identity(thin, data.get("pcm"), preparation.data["output"], "reference-pcm")):
            continue
        verification = None
        if keep_source:
            local = data.get("disposition") == "retained-locally" and _retained_identity(
                thin, data.get("source"), data["identity"], "acquired-media")
            if local and not only_hold and client is None:
                return location, evidence, None
            if client:
                if data.get("disposition") != "held" or data.get("archive_id") != client.archive_id:
                    continue
                try:
                    if "receipt" in data and "request" in data:
                        artifact = client.validate_receipt(
                            data["receipt"], data["request"], allowed_namespaces=SOURCE_NAMESPACES,
                        )
                        verification = client.verify(data["request"], artifact, allowed_namespaces=SOURCE_NAMESPACES)
                    elif not _verified_cited_source_holding(acquisition, data, client):
                        continue
                except (ProviderFailure, OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError):
                    continue
            elif data.get("disposition") != "retained-locally" or not _retained_identity(
                    thin, data.get("source"), data["identity"], "acquired-media"):
                continue
        return location, evidence, verification
    return None


def _satisfied_in_bundle(manifest, records, acquisition, *, client, only_hold, keep_source, keep_pcm, preparation):
    from .domain import Processing
    from .mediahold import SOURCE_NAMESPACES

    if keep_pcm:
        if preparation is None:
            return None
        expected_pcm = preparation.data["output"]
        if not any(a.role == "reference-pcm" and str(a.sha256) == expected_pcm["sha256"]
                   and a.bytes == expected_pcm["bytes"] for a in manifest.files):
            return None
    expected_identity = acquisition.data["observation"]["content"]
    acq_ref = Reference(f"records/{acquisition.id}.json")
    for evidence in reversed([r for r in records if r.kind == "source-custody"]):
        data = evidence.data
        if (evidence.status.processing is not Processing.SUCCEEDED
                or data.get("identity") != expected_identity
                or not (acq_ref in evidence.references or data.get("acquisition_id") == str(acquisition.id))):
            continue
        verification = None
        if keep_source:
            local = data.get("disposition") == "retained-locally" and _retained_identity(
                manifest, data.get("source"), expected_identity, "acquired-media")
            if local and not only_hold and client is None:
                return evidence, None
            if client:
                if data.get("disposition") != "held" or data.get("archive_id") != client.archive_id:
                    continue
                try:
                    if "receipt" in data and "request" in data:
                        artifact = client.validate_receipt(
                            data["receipt"], data["request"], allowed_namespaces=SOURCE_NAMESPACES,
                        )
                        verification = client.verify(data["request"], artifact, allowed_namespaces=SOURCE_NAMESPACES)
                    elif not _verified_cited_source_holding(acquisition, data, client):
                        continue
                except (ProviderFailure, OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError):
                    continue
            elif not local:
                continue
        return evidence, verification
    return None


def deposit_bundle(source, *, bundle_dir=None, source_path=None, custody=None, runner=subprocess_runner,
                   custodian_runner=None, store=None, setup=None, jobs_dir=None,
                   only_hold=True, keep_source=True, keep_pcm=False):
    from datetime import datetime, timezone
    import tempfile
    import shutil
    from .acquire import _extension
    from .domain import EvidenceRecord, IdKind, OpaqueId, Processing, Producer, ProviderEnvelope, Status, Sha256
    from .everyday import _records
    from .evidence import EvidenceWriter, read_bytes
    from .jobs import CustodyLocation, JobStore, default_job_directory
    from .stage_tools import import_file, published, record

    if store is None:
        with JobStore(default_job_directory(setup=setup, jobs_dir=jobs_dir)) as owned:
            return deposit_bundle(source, bundle_dir=bundle_dir, source_path=source_path, custody=custody,
                runner=runner, custodian_runner=custodian_runner, store=owned, only_hold=only_hold,
                keep_source=keep_source, keep_pcm=keep_pcm)
    directory = Path(source).expanduser().absolute()
    manifest, records = _records(directory)
    acquisitions = [r for r in records if r.kind == "acquisition"]
    if len(acquisitions) != 1:
        raise invalid("source", "Deposit requires exactly one acquisition")
    acquisition = acquisitions[0]
    config = configured_custody(custody)
    client, reason = keeping_client(keep_source and not only_hold, keep_source and only_hold, config, invoke=custodian_runner)
    locations = custody_locations(manifest.job_id, store)
    if bundle_dir is not None:
        requested = str(Path(bundle_dir).expanduser().absolute())
        locations = [location for location in locations if location.bundle_dir == requested]
    preparation = next((r for r in records if r.kind == "preparation"), None)
    satisfied = satisfied_attachment(directory, manifest, acquisition, locations, client=client,
                                     only_hold=only_hold, keep_source=keep_source, keep_pcm=keep_pcm, preparation=preparation)
    if satisfied:
        location, evidence, verification = satisfied
        return ProviderEnvelope("custody deposit", manifest.job_id, status=Status(Processing.SUCCEEDED),
            handles=(Reference("manifest.json"),), data={"bundle_dir": location.bundle_dir,
                "source_custody": evidence.data, "custody_evidence": location.to_dict(),
                "reused": True, "custody_verification": verification})
    if bundle_dir is None:
        in_bundle = _satisfied_in_bundle(manifest, records, acquisition, client=client,
                                         only_hold=only_hold, keep_source=keep_source,
                                         keep_pcm=keep_pcm, preparation=preparation)
        if in_bundle:
            evidence, verification = in_bundle
            return ProviderEnvelope("custody deposit", manifest.job_id, status=Status(Processing.SUCCEEDED),
                handles=(Reference("manifest.json"),), data={"bundle_dir": str(directory),
                    "source_custody": evidence.data, "custody_evidence": None,
                    "reused": True, "custody_verification": verification})
    destination = (Path(bundle_dir).expanduser().absolute() if bundle_dir else
                   directory.parent / "custody" / str(OpaqueId.mint(IdKind.BUNDLE)))
    if destination == directory or destination.is_relative_to(directory):
        raise invalid("bundle_dir", "Custody evidence storage must be outside the source bundle")
    body = read_bytes(directory / "manifest.json")
    timestamp = next((r.data["acquired_at"] for r in records if r.kind == "provider-acquisition"
                      and Reference(f"records/{acquisition.id}.json") in r.references), None)
    captured_at = datetime.fromtimestamp(timestamp, timezone.utc).isoformat().replace("+00:00", "Z") if timestamp else None
    producer = Producer("ai-transcribe.custody", "1")
    failure = None
    with EvidenceWriter(destination, job_id=manifest.job_id, producer=producer) as writer:
        source_ref = published(writer.add_bytes(body, extension="json", role="source-manifest"), "source-manifest")
        recovery = directory.parent / "source-recovery" / str(manifest.job_id)
        recovery.mkdir(parents=True, exist_ok=True)
        work = Path(tempfile.mkdtemp(prefix="deposit-", dir=recovery))
        path = None
        keep_refs = []
        expected = ByteObservation.from_dict(acquisition.data["observation"]["content"])
        all_attachment_records = (
            _all_attachment_custody_records(
                directory, manifest, custody_locations(manifest.job_id, store),
                manifest_digest=Sha256.of(body),
            ) if client is not None else []
        )
        persisted_intent = None
        try:
            data = {"disposition": "cited", "identity": acquisition.data["observation"]["content"]}
            indeterminate = False
            if client:
                try:
                    same_archive = _verified_same_archive_holding(acquisition, client)
                    if same_archive is not None:
                        data = same_archive
                        path = client.root / data["holding"]["locator"]
                    else:
                        candidate_intent, is_replay = resolve_source_write_identity(
                            acquisition, expected, archive_id=client.archive_id, store=store,
                            bundle_records=records, attachments=all_attachment_records,
                        )
                        existing = None if is_replay else client.find_source_holding(expected)
                        if existing is not None:
                            data = existing
                            path = client.root / data["holding"]["locator"]
                        else:
                            if keep_source:
                                path = resolve_source(
                                    directory, manifest, acquisition, work, source_path=source_path, custody=config,
                                    runner=runner, custodian_runner=custodian_runner or subprocess.run,
                                    custody_evidence=custody_locations(manifest.job_id, store),
                                )
                            persisted_intent = persist_write_intent(acquisition, candidate_intent, store=store)
                            with _write_context(store=store, write_identity=persisted_intent):
                                data = deposit_source(client, acquisition, path, captured_at=captured_at)
                            data = {**data, "write_identity": persisted_intent.to_dict()}
                except Exception as exc:
                    reason = str(exc)
                    indeterminate = getattr(exc, "indeterminate", False)
                    if only_hold:
                        raise
                    client = None
            if keep_source and client is None:
                if path is None:
                    path = resolve_source(
                        directory, manifest, acquisition, work, source_path=source_path, custody=config,
                        runner=runner, custodian_runner=custodian_runner or subprocess.run,
                        custody_evidence=custody_locations(manifest.job_id, store),
                    )
                source_copy = import_file(writer, path, expected, extension=_extension(path), role="acquired-media")
                keep_refs.append(source_copy)
                data = {"disposition": "retained-locally", "identity": expected.to_dict(), "reason": reason,
                        "hold_state": "indeterminate" if indeterminate else "not-deposited", "source": source_copy.to_dict(),
                        **({"write_identity": persisted_intent.to_dict()} if persisted_intent is not None else {})}
            if keep_source and not only_hold:
                preparation = next((r for r in records if r.kind == "preparation"), None)
                if preparation and preparation.data["input"] != acquisition.data["observation"]["content"]:
                    try:
                        prepared = prepared_input(directory, manifest, records, preparation, work,
                                                  source_path=path, custody=config, runner=runner)
                        reference = import_file(writer, prepared, ByteObservation.from_dict(preparation.data["input"]),
                                                extension=_extension(prepared), role="retained-audio")
                        keep_refs.append(reference)
                        data["prepared_audio"] = reference.to_dict()
                    except Exception as exc:
                        data["prepared_audio_reason"] = str(exc)
        except Exception as exc:
            failure = invalid("custody", "Deposit failed: " + str(exc) + "; recovery directory remains at " + str(work)).problem
            data = {"disposition": "not-kept", "identity": acquisition.data["observation"]["content"],
                    "reason": str(exc), "hold_state": "indeterminate" if getattr(exc, "indeterminate", False) else "not-deposited",
                    "recovery_source": str(path) if path else None, "recovery_directory": str(work),
                    **({"write_identity": persisted_intent.to_dict()} if persisted_intent is not None else {})}
        if keep_pcm:
            if failure:
                data["pcm_retention"] = {"status": "not-attempted", "reason": "Source custody failed"}
            else:
                try:
                    preparation = next((r for r in records if r.kind == "preparation"), None)
                    if preparation is None:
                        raise invalid("reference_pcm", "PCM retention requires recorded preparation")
                    pcm = reference_audio(directory, manifest, records, preparation, work,
                        source_path=path or source_path, custody=config, runner=runner,
                        custody_evidence=custody_locations(manifest.job_id, store))
                    reference = import_file(writer, pcm, ByteObservation.from_dict(preparation.data["output"]),
                                            extension="wav", role="reference-pcm")
                    keep_refs.append(reference)
                    data["pcm"] = reference.to_dict()
                    data["pcm_retention"] = {"status": "retained"}
                except Exception as exc:
                    data["pcm_retention"] = {"status": "failed", "reason": str(exc)}
                    if not keep_source:
                        failure = invalid("reference_pcm", "PCM retention failed: " + str(exc)).problem
        if read_bytes(directory / "manifest.json") != body:
            raise invalid("source", "Source manifest changed during custody evidence publication")
        data["acquisition_id"] = str(acquisition.id)
        data["source_bundle"] = {"id": str(manifest.id), "manifest": source_ref.to_dict(), "manifest_sha256": str(Sha256.of(body))}
        status = Status(Processing.FAILED if failure else Processing.SUCCEEDED)
        record(writer, EvidenceRecord(OpaqueId.mint(IdKind.RECORD), "source-custody", producer,
            {"keep_source": keep_source, "keep_source_in_hold": only_hold, "retain_pcm": keep_pcm},
            status, (source_ref, *keep_refs), data))
        from dataclasses import replace
        writer.manifest = replace(writer.manifest, status=status)
        finished = writer.finish()
    location = CustodyLocation(str(destination), Sha256.of(finished.to_bytes()), Sha256.of(body), manifest.id, acquisition.id)
    store.register_custody(manifest.job_id, location)
    if not failure:
        shutil.rmtree(work)
    return ProviderEnvelope("custody deposit", manifest.job_id, status=status,
        handles=(Reference("manifest.json"),), problems=(failure,) if failure else (),
        data={"bundle_dir": str(destination), "source_custody": data, "custody_evidence": location.to_dict()})


TRANSCRIPT_EXPORT_FORMATS = ("vtt", "srt", "md", "jsonl")
_TRANSCRIPT_FORMAT_ALIASES = {
    "vtt": "vtt",
    "srt": "srt",
    "md": "md",
    "jsonl": "jsonl",
    "segments-jsonl": "jsonl",
}
_TRANSCRIPT_FORMAT_SPECS = {
    "vtt": ("vtt", "transcript.vtt", "transcript-vtt", "subtitle", "vtt"),
    "srt": ("srt", "transcript.srt", "transcript-srt", "subtitle", "srt"),
    "md": ("md", "transcript.md", "transcript-md", "sidecar", "md"),
    "jsonl": ("segments-jsonl", "segments.jsonl", "segments-jsonl", "sidecar", "jsonl"),
}
_TRANSCRIPT_TIMESTAMP_RE = r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d{1,6})?Z"


def _parse_transcript_formats(formats) -> tuple[str, ...]:
    if formats is None:
        return TRANSCRIPT_EXPORT_FORMATS
    raw_items = [formats] if isinstance(formats, str) else list(formats)
    chosen: set[str] = set()
    for item in raw_items:
        if not isinstance(item, str):
            raise invalid("formats", "Transcript export formats must be strings")
        for token in item.split(","):
            name = token.strip().lower()
            if not name:
                raise invalid("formats", "Transcript export format name must not be empty")
            mapped = _TRANSCRIPT_FORMAT_ALIASES.get(name)
            if mapped is None:
                raise invalid(
                    "formats",
                    f"Unsupported transcript export format {name!r}; expected vtt, srt, md or jsonl",
                )
            chosen.add(mapped)
    if not chosen:
        raise invalid("formats", "At least one transcript export format is required")
    return tuple(fmt for fmt in TRANSCRIPT_EXPORT_FORMATS if fmt in chosen)


def _requirements_for_roles(roles) -> list[str]:
    role_set = set(roles)
    mapping = (
        ("media", ("media", "derivative")),
        ("metadata", ("response", "extractor_output")),
        ("subtitles", ("subtitle",)),
        ("thumbnails", ("thumbnail",)),
    )
    return [req for req, matching in mapping if role_set.intersection(matching)]


def transcript_staging_directory(scope_digest: str) -> Path:
    from .domain import Sha256
    from .xdg import root

    return root("CACHE") / "custody-transcripts" / str(Sha256.parse(scope_digest))


def _transcript_captured_at(acquisition, records) -> str:
    import re
    from datetime import datetime, timezone

    candidates = []
    if isinstance(acquisition.data.get("captured_at"), str):
        candidates.append(acquisition.data["captured_at"])
    timestamp = next(
        (r.data["acquired_at"] for r in records if r.kind == "provider-acquisition"
         and Reference(f"records/{acquisition.id}.json") in r.references
         and isinstance(r.data.get("acquired_at"), (int, float))),
        None,
    )
    if timestamp is not None:
        candidates.append(datetime.fromtimestamp(timestamp, timezone.utc).isoformat().replace("+00:00", "Z"))
    hold_source = acquisition.data.get("hold_source")
    if isinstance(hold_source, dict) and isinstance(hold_source.get("captured_at"), str):
        candidates.append(hold_source["captured_at"])
    for value in candidates:
        if re.fullmatch(_TRANSCRIPT_TIMESTAMP_RE, value):
            return value
    raise invalid("captured_at", "Transcript deposit requires recorded acquisition time")


def _reading_language(reading: dict, header, viewed: dict, records=()) -> str | None:
    utterance_langs = {
        u["language"].strip()
        for u in reading.get("utterances", ())
        if isinstance(u, dict) and isinstance(u.get("language"), str) and u["language"].strip()
    }
    if len(utterance_langs) == 1:
        return next(iter(utterance_langs))
    if len(utterance_langs) > 1:
        return None
    header_lang = header.options.get("language")
    if isinstance(header_lang, str) and header_lang.strip():
        return header_lang.strip()
    inference_ref = (reading.get("producer") or {}).get("inference")
    if isinstance(inference_ref, dict) and isinstance(inference_ref.get("path"), str):
        by_path = {f"records/{r.id}.json": r for r in records}
        inference = by_path.get(inference_ref["path"])
        if inference is not None and isinstance(inference.data, dict):
            observations = inference.data.get("language_observations")
            if isinstance(observations, list) and observations:
                obs_langs = {
                    item["language"].strip()
                    for item in observations
                    if isinstance(item, dict) and isinstance(item.get("language"), str) and item["language"].strip()
                }
                if len(obs_langs) == 1:
                    return next(iter(obs_langs))
                if len(obs_langs) > 1:
                    return None
            inf_lang = inference.data.get("language")
            if isinstance(inf_lang, str) and inf_lang.strip():
                return inf_lang.strip()
    attempt_paths = {
        ref["path"]
        for ref in ((reading.get("cost") or {}).get("attempts") or ())
        if isinstance(ref, dict) and isinstance(ref.get("path"), str)
    }
    if attempt_paths:
        attempt_langs = {
            attempt["language"].strip()
            for attempt in ((viewed.get("cost") or {}).get("attempts") or ())
            if isinstance(attempt, dict)
            and isinstance(attempt.get("evidence"), dict)
            and attempt["evidence"].get("path") in attempt_paths
            and isinstance(attempt.get("language"), str)
            and attempt["language"].strip()
        }
        if len(attempt_langs) == 1:
            return next(iter(attempt_langs))
    return None


def _transcript_attribution(reading: dict, manifest_sha256: str, hold_source: dict | None) -> str:
    from .mediahold import format_subject

    producer = reading.get("producer") or {}
    engine = producer.get("engine") if isinstance(producer.get("engine"), str) and producer.get("engine").strip() else None
    model = producer.get("reported_model") or producer.get("requested_model")
    model = model.strip() if isinstance(model, str) and model.strip() else None
    route = producer.get("route")
    route = route.strip() if isinstance(route, str) and route.strip() else None
    if engine and model:
        label = f"{engine}/{model}"
    elif route:
        label = route
    elif model:
        label = model
    elif engine:
        label = engine
    else:
        proj_pkg = (producer.get("projection") or {}).get("package")
        label = proj_pkg.strip() if isinstance(proj_pkg, str) and proj_pkg.strip() else "depose"
    parts = [f"depose:{label}", f"reading={reading['id']}", f"manifest={manifest_sha256}"]
    clock_basis = (reading.get("clock") or {}).get("basis")
    if isinstance(clock_basis, str) and clock_basis.strip():
        parts.append(f"clock={clock_basis.strip()}")
    if isinstance(hold_source, dict) and isinstance(hold_source.get("subject"), dict):
        parent = format_subject(hold_source["subject"])
        acq = hold_source.get("acquisition_id")
        art = hold_source.get("artifact_id")
        suffix = f"@{acq}/{art}" if acq and art else (f"@{acq}" if acq else "")
        parts.append(f"parent={parent}{suffix}")
    return "; ".join(parts)


def _build_transcript_conversion_descriptor(
    *,
    conv_source,
    manifest,
    manifest_sha256,
    reading: dict,
    observed_language: str | None,
    acquisition,
    captured_at: str,
    preparation,
    retained_audio_rec,
    target_subject: dict[str, str],
    derived_from: list[str],
    selected_formats: tuple[str, ...],
    rendered_exports: list[tuple[str, str, str, str, str, str, bytes, object]],
):
    from .convert import ConversionDescriptor, Converter
    from .domain import Artifact, Sha256

    obs_data = acquisition.data["observation"]
    streams = [_stream(s) for s in obs_data["streams"]]
    audio_stream = obs_data["audio_stream"]
    consumed_audio_summary = {
        key: audio_stream[key]
        for key in ("index", "codec_name", "sample_rate", "channels", "time_base", "start_time", "duration")
        if key in audio_stream
    }
    audio_tags = audio_stream.get("tags")
    if isinstance(audio_tags, dict) and isinstance(audio_tags.get("language"), str) and audio_tags["language"]:
        consumed_audio_summary["language"] = audio_tags["language"]

    export_entries = []
    merged_losses: dict[str, list[str]] = {
        "words": [], "timing_origins": [], "review_flags": [], "coverage": [], "attribution": [],
    }
    merged_normalizations: list[str] = []
    inventory_rows = []
    for fmt, convert_fmt, filename, artifact_id, role, container, body, desc in rendered_exports:
        digest = str(Sha256.of(body))
        export_entries.append({
            "artifact_id": artifact_id,
            "name": filename,
            "path": filename,
            "format": fmt,
            "convert_format": convert_fmt,
            "role": role,
            "container": container,
            "sha256": digest,
            "bytes": len(body),
            "converter": desc.converter.to_dict(),
            "losses": {k: list(v) for k, v in desc.losses.items()},
            "normalizations": list(desc.normalizations),
            "conversion_descriptor_sha256": str(Sha256.of(desc.to_bytes())),
        })
        inventory_rows.append({
            "artifact_id": artifact_id,
            "path": filename,
            "format": fmt,
            "role": role,
            "container": container,
            "sha256": digest,
            "bytes": len(body),
        })
        for key, items in desc.losses.items():
            bucket = merged_losses.setdefault(key, [])
            for item in items:
                if item not in bucket:
                    bucket.append(item)
        for norm in desc.normalizations:
            if norm not in merged_normalizations:
                merged_normalizations.append(norm)

    clock_info: dict = dict(reading["clock"])
    if preparation is not None and isinstance(preparation.data, dict):
        clock_info["preparation"] = {
            "record_id": str(preparation.id),
            "input": preparation.data.get("input"),
            "output": preparation.data.get("output"),
            "source_offset": preparation.data.get("source_offset"),
            "samples": preparation.data.get("samples"),
            "sample_rate": preparation.data.get("sample_rate"),
            "clock": preparation.data.get("clock"),
        }
    if retained_audio_rec is not None and isinstance(retained_audio_rec.data, dict):
        clock_info["retained_audio"] = {
            "record_id": str(retained_audio_rec.id),
            "policy": retained_audio_rec.options.get("policy"),
            "derived": retained_audio_rec.data.get("derived"),
            "input": retained_audio_rec.data.get("input"),
            "output": retained_audio_rec.data.get("output") or retained_audio_rec.data.get("content"),
            "source_format_id": retained_audio_rec.data.get("source_format_id"),
            "source_container": retained_audio_rec.data.get("source_container"),
        }

    hold_source = acquisition.data.get("hold_source")
    parent_hold = None
    if isinstance(hold_source, dict):
        parent_hold = {
            "custodian": hold_source.get("custodian"),
            "archive_id": hold_source.get("archive_id"),
            "subject": hold_source.get("subject"),
            "acquisition_id": hold_source.get("acquisition_id"),
            "artifact_id": hold_source.get("artifact_id"),
            "role": hold_source.get("role"),
            "format_id": hold_source.get("format_id"),
            "sha256": hold_source.get("sha256"),
            "size": hold_source.get("size"),
            "locator": hold_source.get("locator"),
            "captured_at": hold_source.get("captured_at"),
            "canonical_url": hold_source.get("canonical_url"),
            "streams": streams,
        }
        if retained_audio_rec is not None and isinstance(retained_audio_rec.data, dict):
            parent_hold["audio_extraction"] = {
                "policy": retained_audio_rec.options.get("policy"),
                "derived": retained_audio_rec.data.get("derived"),
                "source_offset": preparation.data.get("source_offset") if preparation and isinstance(preparation.data, dict) else None,
                "prepared_audio": retained_audio_rec.data.get("output") or retained_audio_rec.data.get("content"),
                "clock": clock_info.get("reference_sample_clock"),
            }

    coverage_data = reading.get("coverage")
    coverage_summary = (
        {k: v for k, v in coverage_data.items() if k != "records"}
        if isinstance(coverage_data, dict) else None
    )
    options = {
        "subject": dict(target_subject),
        "derived_from": list(derived_from),
        "formats": list(selected_formats),
        "artifacts": export_entries,
        "bundle": {
            "bundle_id": str(manifest.id),
            "job_id": str(manifest.job_id),
            "manifest_sha256": str(manifest_sha256),
            "status": manifest.status.to_dict(),
        },
        "reading": {
            "id": reading["id"],
            "projection_schema": reading["projection_schema"],
            "member": reading["member"],
            "producer": reading["producer"],
            "status": reading["status"],
            "language": observed_language,
            "speaker_scope": reading["speaker_scope"],
            "subject": reading["subject"],
            "coverage": coverage_summary,
        },
        "consumed_input": {
            "acquisition_id": str(acquisition.id),
            "captured_at": captured_at,
            "source_type": acquisition.options.get("source_type"),
            "sha256": obs_data["content"]["sha256"],
            "bytes": obs_data["content"]["bytes"],
            "container": obs_data["container"],
            "duration": obs_data["duration"],
            "duration_source": obs_data.get("duration_source"),
            "audio_stream": consumed_audio_summary,
            "streams": streams,
            "format_id": acquisition.data.get("format_id"),
            "canonical_url": acquisition.data.get("canonical_url"),
        },
        "clock": clock_info,
        **({"parent_hold": parent_hold} if parent_hold is not None else {}),
    }
    inventory_bytes = json_bytes(inventory_rows)
    descriptor = ConversionDescriptor(
        conv_source,
        Converter("depose.custody.deposit-transcripts", "1", options),
        Artifact("transcript-exports", Sha256.of(inventory_bytes), len(inventory_bytes), "transcript-export-set"),
        {k: tuple(v) for k, v in merged_losses.items()},
        (),
        normalizations=tuple(merged_normalizations),
    )
    return descriptor


def deposit_transcripts(
    bundle: Path | str,
    *,
    hold_root: Path | str,
    archive_id: str | None = None,
    projection: str | None = None,
    synthesis: str | None = None,
    formats=None,
    custodian_runner=None,
    store=None,
):
    """Verify an evidence bundle and opt-in deposit deterministic transcript or synthesis exports into `--hold`.

    Completely independent of global/config `[custody]` source-custody settings. Deposits
    `.vtt`/`.srt` (`role: "subtitle"`), `.md`/`.jsonl` (`role: "sidecar"`), and a deterministic
    descriptor (`role: "sidecar"`) in one structured capture under
    `depose/transcripts/<consumed-input-sha256>` with `caller_id: "depose"`.
    """
    import fcntl
    from . import _durability as disk
    from . import convert as convert_mod
    from . import evidence_view
    from .domain import IdKind, OpaqueId, Processing, ProviderEnvelope, Sha256, Status
    from .evidence import inspect_bundle
    from .mediahold import (
        CANONICAL_CALLER_ID,
        TRANSCRIPT_NAMESPACE,
        Client,
        WriteIdentity,
        format_subject,
        read_archive,
        transcript_subject,
    )

    if projection is not None and synthesis is not None:
        raise invalid("synthesis", "--synthesis cannot be combined with --projection")
    if hold_root is None or (isinstance(hold_root, str) and not hold_root.strip()):
        raise invalid("hold", "Transcript deposit requires an explicit --hold archive directory")
    directory = Path(bundle).expanduser().absolute()
    records = []
    manifest_bytes, manifest = inspect_bundle(directory, records=records)
    manifest_sha256 = Sha256.of(manifest_bytes)
    viewed = evidence_view.view(directory, manifest_sha256=manifest_sha256)

    acquisitions = [r for r in records if r.kind == "acquisition"]
    if len(acquisitions) != 1:
        raise invalid("source", "Transcript deposit requires exactly one acquisition")
    acquisition = acquisitions[0]
    consumed_obs = ByteObservation.from_dict(acquisition.data["observation"]["content"])
    consumed_sha256 = str(consumed_obs.sha256)
    captured_at = _transcript_captured_at(acquisition, records)

    resolved_hold_root, archive = read_archive(hold_root, expected_archive_id=archive_id)
    resolved_archive_id = archive["archive_id"]

    target_subject = transcript_subject(consumed_sha256)
    derived_from = [consumed_sha256]
    hold_source = acquisition.data.get("hold_source")
    if isinstance(hold_source, dict) and isinstance(hold_source.get("sha256"), str):
        parent_sha = str(Sha256.parse(hold_source["sha256"]))
        if parent_sha not in derived_from:
            derived_from.append(parent_sha)

    reading_id = None
    synthesis_id = None
    synthesis_obj = None
    if synthesis is not None:
        from .synthesis import (
            SYNTHESIS_DESCRIPTOR_SCHEMA,
            render_synthesis,
            select_synthesis,
        )

        synth_rec, synthesis_obj = select_synthesis(records, synthesis)
        synthesis_id = str(synth_rec.id)
        if formats is None:
            selected_formats = TRANSCRIPT_EXPORT_FORMATS if synthesis_obj.segments else ("md", "jsonl")
        else:
            selected_formats = _parse_transcript_formats(formats)

        staged_items = []
        artifact_rows = []
        for fmt in selected_formats:
            convert_fmt, _, _, role, container = _TRANSCRIPT_FORMAT_SPECS[fmt]
            filename = f"synthesis.{fmt}"
            artifact_id = f"synthesis-{fmt}"
            body = render_synthesis(
                synthesis_obj, synthesis_id, convert_fmt,
                bundle_id=str(manifest.id), manifest_sha256=str(manifest_sha256),
            )
            staged_items.append((filename, artifact_id, role, container, body))
            artifact_rows.append({
                "artifact_id": artifact_id,
                "path": filename,
                "format": fmt,
                "role": role,
                "container": container,
                "sha256": str(Sha256.of(body)),
                "bytes": len(body),
            })

        parent_note = ""
        if isinstance(hold_source, dict) and isinstance(hold_source.get("subject"), dict):
            parent_note = f" from {format_subject(hold_source['subject'])}"
        auth_label = "authoritative synthesis" if synthesis_obj.authoritative else "synthesis"
        attribution = (
            f"depose {auth_label} {synthesis_obj.producer} "
            f"({synthesis_id}; manifest {manifest_sha256}){parent_note}"
        )
        primary_reading = next(
            (r for r in viewed.get("readings", ()) if r["id"] == viewed.get("primary_reading_id")),
            None,
        )
        observed_language = None
        if primary_reading is not None:
            try:
                _, conv_header, _ = convert_mod._load(directory, primary_reading["id"])
                observed_language = _reading_language(primary_reading, conv_header, viewed, records)
            except ProviderFailure:
                observed_language = None
        provenance = {"attribution": attribution, **({"language": observed_language} if observed_language else {})}

        descriptor_dict = {
            "schema": SYNTHESIS_DESCRIPTOR_SCHEMA,
            "subject": dict(target_subject),
            "derived_from": list(derived_from),
            "formats": list(selected_formats),
            "artifacts": artifact_rows,
            "bundle": {
                "bundle_id": str(manifest.id),
                "job_id": str(manifest.job_id),
                "manifest_sha256": str(manifest_sha256),
                "status": manifest.status.to_dict(),
            },
            "synthesis": {
                "id": synthesis_id,
                **synthesis_obj.to_dict(),
                "source_manifest_sha256": synth_rec.data["source"]["manifest_sha256"],
                **({"extra_sources": synth_rec.data["extra_sources"]}
                   if synth_rec.data.get("extra_sources") else {}),
            },
            "consumed_input": {
                "acquisition_id": str(acquisition.id),
                "captured_at": captured_at,
                "sha256": consumed_sha256,
                "bytes": consumed_obs.bytes,
            },
            **({"parent_hold": hold_source} if isinstance(hold_source, dict) else {}),
        }
        descriptor_bytes = json_bytes(descriptor_dict)
        staged_items.append(("synthesis.json", "synthesis-descriptor", "sidecar", "json", descriptor_bytes))

        scope_digest = str(Sha256.of(json_bytes({
            "bundle_id": str(manifest.id),
            "manifest_sha256": str(manifest_sha256),
            "synthesis_id": synthesis_id,
            "formats": list(selected_formats),
        })))
        operation_key = f"deposit-synthesis:1:{scope_digest}"
        intent_key = f"synthesis-{scope_digest}"
    else:
        selected_formats = _parse_transcript_formats(formats)
        if projection is not None:
            try:
                proj_id = projection if isinstance(projection, OpaqueId) else OpaqueId.parse(str(projection))
                if proj_id.kind is not IdKind.PROJECTION:
                    raise ValueError("expected projection identifier")
            except (ValueError, TypeError) as exc:
                raise invalid("projection", "Expected a projection ID") from exc
            reading_id = str(proj_id)
        else:
            reading_id = viewed.get("primary_reading_id")
            if not reading_id:
                raise invalid("bundle", "Bundle has no primary reading to deposit")

        reading = next((r for r in viewed.get("readings", ()) if r["id"] == reading_id), None)
        if reading is None:
            raise invalid("projection", "Selected projection is absent from the verified bundle")
        bundle_processing = (viewed.get("status") or {}).get("processing")
        reading_status = reading.get("status")
        reading_processing = reading_status.get("processing") if isinstance(reading_status, dict) else bundle_processing
        if bundle_processing != Processing.SUCCEEDED.value or reading_processing != Processing.SUCCEEDED.value:
            raise invalid("bundle", "Transcript deposit requires a succeeded reading")

        conv_source, conv_header, conv_rows = convert_mod._load(directory, reading_id)
        if conv_source.manifest_sha256 != manifest_sha256:
            raise invalid("bundle", "Bundle manifest changed during transcript export")

        rendered_exports = []
        for fmt in selected_formats:
            convert_fmt, filename, artifact_id, role, container = _TRANSCRIPT_FORMAT_SPECS[fmt]
            body, export_desc = convert_mod._render(conv_source, conv_header, conv_rows, convert_fmt, filename)
            rendered_exports.append((fmt, convert_fmt, filename, artifact_id, role, container, body, export_desc))

        preparation = next((r for r in records if r.kind == "preparation"), None)
        retained_audio_rec = next((r for r in records if r.kind == "retained-audio"), None)
        observed_language = _reading_language(reading, conv_header, viewed, records)
        attribution = _transcript_attribution(reading, str(manifest_sha256), hold_source if isinstance(hold_source, dict) else None)
        provenance = {"attribution": attribution, **({"language": observed_language} if observed_language else {})}

        descriptor = _build_transcript_conversion_descriptor(
            conv_source=conv_source,
            manifest=manifest,
            manifest_sha256=manifest_sha256,
            reading=reading,
            observed_language=observed_language,
            acquisition=acquisition,
            captured_at=captured_at,
            preparation=preparation,
            retained_audio_rec=retained_audio_rec,
            target_subject=target_subject,
            derived_from=derived_from,
            selected_formats=selected_formats,
            rendered_exports=rendered_exports,
        )
        descriptor_bytes = descriptor.to_bytes()
        if convert_mod.ConversionDescriptor.from_bytes(descriptor_bytes) != descriptor:
            raise invalid("conversion", "Generated transcript conversion descriptor failed schema verification")
        descriptor_dict = descriptor.to_dict()

        staged_items = [
            (filename, artifact_id, role, container, body)
            for _, _, filename, artifact_id, role, container, body, _ in rendered_exports
        ]
        staged_items.append(("conversion.json", "conversion-descriptor", "sidecar", "json", descriptor_bytes))

        scope_digest = str(Sha256.of(json_bytes({
            "bundle_id": str(manifest.id),
            "manifest_sha256": str(manifest_sha256),
            "reading_id": reading_id,
            "formats": list(selected_formats),
        })))
        operation_key = f"deposit-transcripts:1:{scope_digest}"
        intent_key = f"transcript-{scope_digest}"

    existing_intents = []
    if store is not None:
        stored_doc = store.custody_write_intent(resolved_archive_id, acquisition.id, intent_key=intent_key)
        if stored_doc is not None:
            existing_intents.append(WriteIdentity.from_intent_document(
                stored_doc, expected_acquisition_id=str(acquisition.id), allowed_namespaces=(TRANSCRIPT_NAMESPACE,),
            ))
    file_intent = _read_write_intent_file(
        resolved_archive_id, intent_key,
        expected_acquisition_id=str(acquisition.id), allowed_namespaces=(TRANSCRIPT_NAMESPACE,),
    )
    if file_intent is not None:
        existing_intents.append(file_intent)
    if existing_intents:
        candidate_intent = existing_intents[0]
        if candidate_intent.subject != target_subject or candidate_intent.archive_id != resolved_archive_id:
            raise invalid("custody", "Persisted transcript deposit write identity disagrees with bundle subject")
        for other in existing_intents[1:]:
            if other != candidate_intent:
                raise invalid("custody", "Conflicting persisted transcript deposit write identities")
    else:
        candidate_intent = WriteIdentity(
            caller_id=CANONICAL_CALLER_ID,
            operation_key=operation_key,
            subject=target_subject,
            archive_id=resolved_archive_id,
        )

    client = Client(
        {"custodian": "mediahold", "root": str(resolved_hold_root), "archive_id": resolved_archive_id},
        invoke=custodian_runner,
        caller_id=CANONICAL_CALLER_ID,
    )

    active_identity = persist_write_intent(
        acquisition, candidate_intent, store=store,
        intent_key=intent_key, allowed_namespaces=(TRANSCRIPT_NAMESPACE,),
    )

    staging = transcript_staging_directory(scope_digest)
    dir_fd = disk.open_directory(staging, create=True)
    locked = False
    staged_names: list[str] = []
    try:
        try:
            fcntl.flock(dir_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            locked = True
        except BlockingIOError as exc:
            raise invalid("custody", "A transcript deposit for this export set is already in progress") from exc

        request_artifacts = []
        for filename, artifact_id, role, container, body in staged_items:
            if role in ("media", "derivative"):
                raise invalid("custody", "Transcript deposits cannot use media or derivative roles")
            disk.publish_chunks(dir_fd, dir_fd, lambda _digest, name=filename: name, (body,))
            staged_names.append(filename)
            staged_path = (staging / filename).resolve()
            expected_obs = ByteObservation(Sha256.of(body), len(body))
            if observe(staged_path) != expected_obs:
                raise invalid("custody", f"Staged transcript export changed before deposit: {filename}")
            request_artifacts.append({
                "artifact_id": artifact_id,
                "source_path": str(staged_path),
                "child_id": None,
                "role": role,
                "format_id": None,
                "container": container,
                "streams": [],
                "size": expected_obs.bytes,
                "sha256": str(expected_obs.sha256),
                "derived_from": list(derived_from),
                "provenance": dict(provenance),
            })

        requirements = _requirements_for_roles(item["role"] for item in request_artifacts)
        request = client.request(
            active_identity.operation_key,
            [active_identity.subject],
            requirements=requirements,
            caller_id=active_identity.caller_id,
        )
        request["deposit"] = [{
            "subject": active_identity.subject,
            "origin": "local",
            "canonical_url": None,
            "captured_at": captured_at,
            "time_authority": "import",
            "producer": {"name": "depose", "version": "1"},
            "artifacts": request_artifacts,
        }]

        client.deposit_started = False
        try:
            receipt, verification = client.deposit(request, allowed_namespaces=(TRANSCRIPT_NAMESPACE,))
        except Exception as exc:
            raise DepositFailure(exc, indeterminate=client.deposit_started) from exc
    finally:
        try:
            if locked:
                for filename in staged_names:
                    try:
                        os.unlink(filename, dir_fd=dir_fd)
                    except FileNotFoundError:
                        pass
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)

    return ProviderEnvelope(
        "custody deposit-transcripts",
        manifest.job_id,
        status=Status(Processing.SUCCEEDED),
        handles=(Reference("manifest.json"),),
        data={
            "custodian": "mediahold",
            "archive_id": resolved_archive_id,
            "root": str(resolved_hold_root),
            "subject": active_identity.subject,
            "bundle": {
                "bundle_id": str(manifest.id),
                "job_id": str(manifest.job_id),
                "manifest_sha256": str(manifest_sha256),
            },
            **({"synthesis_id": synthesis_id, "producer": synthesis_obj.producer,
                "authoritative": bool(synthesis_obj.authoritative),
                "synthesis_descriptor": descriptor_dict}
               if synthesis_id is not None else {
                "reading_id": reading_id,
                "conversion_descriptor": descriptor_dict,
            }),
            "formats": list(selected_formats),
            "derived_from": list(derived_from),
            "write_identity": active_identity.to_dict(),
            "request": request,
            "receipt": receipt,
            "verification": verification,
            "artifacts": receipt["artifacts"],
        },
    )


def custody_lines(records):
    lines = []
    custody = next((r.data for r in reversed(records) if r.kind == "source-custody"), None)
    if custody:
        lines.append("Source: " + custody["disposition"])
        if custody.get("reason"):
            lines.append("Source keep reason: " + custody["reason"])
        if custody.get("hold_state") == "indeterminate":
            lines.append("Hold state: indeterminate; the deposit may have committed")
        if custody.get("recovery_source"):
            lines.append("Recovery source: " + custody["recovery_source"])
        pcm = custody.get("pcm_retention", {})
        if pcm.get("status") == "failed":
            lines.append("Reference PCM: failed: " + pcm["reason"])
        if custody.get("shared_bytes"):
            lines.append(f"Shared source bytes: {custody['shared_bytes']} ({custody['holding']['shared_with']})")
    return lines


def report_custody(records):
    import sys

    for line in custody_lines(records):
        print(line, file=sys.stderr)


def main(argv, *, prog="depose evidence custody"):
    from . import keys
    keys.adopt_environment()
    from .domain import Processing, ProviderEnvelope, Status
    from .commands import Parser, emit_envelope

    parser = Parser(prog=prog)
    commands = parser.add_subparsers(dest="command")
    deposit = commands.add_parser("deposit", help="Deposit an existing bundle's source and publish separate custody evidence")
    deposit.add_argument("bundle")
    deposit.add_argument("--bundle-dir", help="Destination for the bundle containing custody evidence")
    deposit.add_argument("--source-path", help="Digest-matching acquired source candidate")
    deposit.add_argument("--setup", metavar="NAME", help="Named setup whose state.jobs_dir selects the job store (default: cli)")
    deposit.add_argument("--jobs-dir", metavar="PATH", help="Job-store directory, overriding config and setup state.jobs_dir")
    deposit.add_argument("--json", action="store_true")
    unregister = commands.add_parser("unregister", help="Remove an attachment registration without deleting evidence or holdings")
    unregister.add_argument("job")
    unregister.add_argument("attachment")
    unregister.add_argument("--confirm", action="store_true", help="Confirm unregistering valid held or retained source evidence")
    unregister.add_argument("--setup", metavar="NAME", help="Named setup whose state.jobs_dir selects the job store (default: cli)")
    unregister.add_argument("--jobs-dir", metavar="PATH", help="Job-store directory, overriding config and setup state.jobs_dir")
    unregister.add_argument("--json", action="store_true")
    compact = commands.add_parser("compact", help="Discard embedded cloud payload audio from the job store")
    compact.add_argument("--store-dir", type=Path, help="Job-store directory")
    compact.add_argument("--setup", metavar="NAME", help="Named setup whose state.jobs_dir selects the job store (default: cli)")
    compact.add_argument("--jobs-dir", metavar="PATH", help="Job-store directory, overriding config and setup state.jobs_dir")
    compact.add_argument("--vacuum", action="store_true", help="Return free database pages to the filesystem")
    compact.add_argument("--json", action="store_true", help="Print the compaction report as JSON")
    transcripts = commands.add_parser(
        "deposit-transcripts",
        help="Deposit deterministic transcript exports and conversion descriptor into an explicit --hold archive",
    )
    transcripts.add_argument("bundle", help="Verified evidence bundle directory or job handle")
    transcripts.add_argument("--hold", required=True, metavar="DIR",
                             help="Target mediahold archive root directory (independent of global [custody] config)")
    transcripts.add_argument("--archive-id", metavar="UUID", help="Expected target mediahold archive UUID")
    transcripts.add_argument("--projection", metavar="ID",
                             help="Projection ID to export (defaults to verified primary reading)")
    transcripts.add_argument("--synthesis", nargs="?", const="authoritative", default=None, metavar="ID",
                             help="Deposit a verified transcript synthesis (defaults to latest authoritative synthesis)")
    transcripts.add_argument("--formats", action="append", metavar="FORMATS",
                             help="Comma-separated export formats: vtt, srt, md, jsonl (default: vtt,srt,md,jsonl)")
    transcripts.add_argument("--setup", metavar="NAME",
                             help="Named setup for optional job-store lookup when given a job handle")
    transcripts.add_argument("--jobs-dir", metavar="PATH",
                             help="Job-store directory for optional job handle or write-intent persistence")
    transcripts.add_argument("--json", action="store_true", help="Print the deposit result envelope as JSON")
    operation = (
        "custody unregister" if argv and argv[0] == "unregister" else
        "custody compact" if argv and argv[0] == "compact" else
        "custody deposit-transcripts" if argv and argv[0] == "deposit-transcripts" else
        "custody deposit"
    )
    try:
        args = parser.parse_args(argv)
        if args.command is None:
            parser.print_help()
            return 0
        if args.command == "compact":
            from .jobs import JobStore, default_job_directory

            operation = "custody compact"
            if args.store_dir is not None and args.jobs_dir is not None:
                raise invalid("jobs_dir", "Specify either --jobs-dir or --store-dir, not both")
            directory = default_job_directory(setup=args.setup, jobs_dir=args.jobs_dir or args.store_dir)
            with JobStore(directory, create=False) as store:
                report = store.compact_payloads(vacuum=args.vacuum)
            result = ProviderEnvelope(operation, status=Status(Processing.SUCCEEDED), data=report)
        elif args.command == "deposit-transcripts":
            operation = "custody deposit-transcripts"
            bundle_arg = args.bundle
            if bundle_arg.startswith("job-") and "/" not in bundle_arg:
                from .evidence_cli import bundle_argument
                bundle_path, _ = bundle_argument(bundle_arg, setup=args.setup, jobs_dir=args.jobs_dir)
            else:
                bundle_path = Path(bundle_arg)
            if args.jobs_dir is not None:
                from .jobs import JobStore, default_job_directory
                with JobStore(default_job_directory(setup=args.setup, jobs_dir=args.jobs_dir)) as owned:
                    result = deposit_transcripts(
                        bundle_path, hold_root=args.hold, archive_id=args.archive_id,
                        projection=args.projection, synthesis=args.synthesis, formats=args.formats, store=owned,
                    )
            else:
                result = deposit_transcripts(
                    bundle_path, hold_root=args.hold, archive_id=args.archive_id,
                    projection=args.projection, synthesis=args.synthesis, formats=args.formats,
                )
        else:
            result = (unregister_attachment(args.job, args.attachment, confirm=args.confirm,
                                            setup=args.setup, jobs_dir=args.jobs_dir)
                      if args.command == "unregister" else
                      deposit_bundle(args.bundle, bundle_dir=args.bundle_dir, source_path=args.source_path,
                                     setup=args.setup, jobs_dir=args.jobs_dir))
        if result.data and result.data.get("reused"):
            import sys
            print("Source custody already satisfied; reused verified attachment", file=sys.stderr)
    except ProviderFailure as exc:
        result = ProviderEnvelope(operation, status=Status(Processing.FAILED), problems=(exc.problem,))
    except (ValueError, TypeError, OSError, RuntimeError, subprocess.SubprocessError) as exc:
        result = ProviderEnvelope(operation, status=Status(Processing.FAILED), problems=(invalid("custody", str(exc)).problem,))
    return emit_envelope(result, "--json" in argv)
