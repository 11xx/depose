"""Digest-bound source discovery and reference-audio reproduction."""
from __future__ import annotations

import json
import math
import subprocess
import uuid
from pathlib import Path

from .domain import ProviderFailure, Reference, SampleClock, json_bytes
from .stage_tools import ByteObservation, invalid, observe, run, subprocess_runner


def subject(content):
    return {"platform": "ai-transcribe", "kind": "sources", "native_id": str(content.sha256)}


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


def _holdings(config, acquisition, expected, invoke):
    from .mediahold import _run_bounded_command

    hold_source = acquisition.data.get("hold_source")
    lookup_subject = (hold_source["subject"] if isinstance(hold_source, dict)
                      and hold_source.get("archive_id") == config["archive_id"] and hold_source.get("subject")
                      else acquisition.data.get("custody_subject") or subject(expected))
    request = {"schema": "mediahold.request/1", "expected_archive_id": config["archive_id"],
        "caller_id": "ai-transcribe", "operation_key": f"resolve:{expected.sha256}",
        "subjects": [lookup_subject],
        "profile": None, "requirements": ["media"], "bounds": {}}
    result = _run_bounded_command(
        ["mediahold", "resolve", "--root", config["root"], "--request", "-", "--json"],
        input_bytes=json_bytes(request), timeout=30.0, invoke=invoke,
    )
    envelope = json.loads(result.stdout)
    if result.returncode or envelope.get("schema") != "mediahold.result/1" or envelope.get("ok") is not True:
        raise ValueError(f"mediahold resolve failed (exit {result.returncode})")
    resolved = envelope["result"]
    if resolved["schema"] != "mediahold.resolve/1":
        raise ValueError("unsupported mediahold resolve schema")
    if "archive_id" in resolved and resolved["archive_id"] != config["archive_id"]:
        raise ValueError("mediahold resolve archive_id mismatch")
    paths = []
    root = Path(config["root"])
    for item in resolved["items"]:
        if item["subject"] != request["subjects"][0]:
            raise ValueError("mediahold returned a different subject")
        for capture in item["captures"]:
            for artifact in capture["artifacts"]:
                if artifact["sha256"] != str(expected.sha256) or artifact["size"] != expected.bytes:
                    continue
                holding = artifact["holding"]
                locator = Path(holding["locator"])
                if holding["kind"] == "managed":
                    if locator.is_absolute() or ".." in locator.parts:
                        raise ValueError("mediahold managed locator escapes its root")
                    path = root / locator
                    if not path.resolve().is_relative_to(root.resolve()):
                        raise ValueError("mediahold managed locator escapes its root")
                elif holding["kind"] == "external" and locator.is_absolute():
                    path = locator
                else:
                    raise ValueError("invalid mediahold holding")
                paths.append(path)
    return paths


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
        try:
            return verify_managed_holding_in_archive(
                root, data["holding"], expected, expected_archive_id=data["archive_id"], strict_fields=False,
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
                root, hold_source["holding"], expected, expected_archive_id=hold_source["archive_id"], strict_fields=False,
            )
        except (OSError, RuntimeError, ValueError) as exc:
            tried.append({"origin": "hold-source", "error": str(exc)})
    if config.get("custodian"):
        try:
            paths = _holdings(config, acquisition, expected, custodian_runner)
            if not paths:
                tried.append({"origin": "mediahold", "error": "no matching holding"})
            config_root = Path(config["root"])
            for path in paths:
                if path.is_relative_to(config_root):
                    locator = path.relative_to(config_root).as_posix()
                    try:
                        return verify_managed_holding_in_archive(
                            config_root, {"kind": "managed", "locator": locator}, expected,
                            expected_archive_id=config["archive_id"], strict_fields=False,
                        )
                    except (OSError, RuntimeError, ValueError) as exc:
                        tried.append({"origin": "mediahold", "error": str(exc)})
                        continue
                found = candidate(path, "mediahold")
                if found:
                    return found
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
        if rendition.options["policy"] == "native-opus":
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


def _deposit_request(client, acquisition, source, captured_at):
    facts = acquisition.data["observation"]
    streams = [_stream(s) for s in facts["streams"]]
    expected = ByteObservation.from_dict(facts["content"])
    identity = acquisition.data.get("custody_subject") or subject(expected)
    if identity != subject(expected):
        raise invalid("custody_subject", "Deposit requires the ai-transcribe source subject")
    web = acquisition.options["source_type"] == "url"
    producer = {"name": acquisition.producer.package, "version": acquisition.producer.version}
    if web:
        downloader = acquisition.data["yt_dlp"]
        producer["downloader"] = {"name": downloader["package"], "version": downloader["version"]}
    request = client.request(f"deposit:2:{acquisition.id}", [identity])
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


def deposit_source(client, acquisition, path, *, captured_at=None):
    client.deposit_started = False
    try:
        return _deposit_source(client, acquisition, path, captured_at=captured_at)
    except Exception as exc:
        raise DepositFailure(exc, indeterminate=client.deposit_started) from exc


def _verified_same_archive_holding(acquisition, client, *, holding=None):
    """Verify an acquisition's existing holding when `client` targets the same archive UUID."""
    if client is None:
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
        client.root, target_holding, expected, expected_archive_id=client.archive_id, strict_fields=False,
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


def _deposit_source(client, acquisition, path, *, captured_at=None):
    import fcntl
    import os
    from . import _durability as disk
    from .acquire import _extension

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
        request = _deposit_request(client, acquisition, staged, captured_at)
        receipt, verification = client.deposit(request)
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


def keep_acquired_stage(acquired, *, client, keep, only_hold=False, reason=None):
    from dataclasses import replace
    from .acquire import _extension
    from .domain import EvidenceRecord, IdKind, OpaqueId, Processing, Producer, Status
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
    if client:
        try:
            same_archive = _verified_same_archive_holding(acquisition, client)
            data = same_archive if same_archive is not None else deposit_source(client, acquisition, acquired.path)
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
                "reason": reason, "hold_state": hold_state, "recovery_source": recovery_source}
    if keep and client is None and not only_hold:
        if acquired.source is None:
            saved = yield from publish_file(acquired.path, extension=_extension(acquired.path),
                                            role="acquired-media", expected=acquired.facts.content)
            acquired = replace(acquired, source=saved.reference, path=saved.path)
        source = acquired.source
        data = {"disposition": "retained-locally", "identity": acquired.facts.content.to_dict(),
                "source": source.to_dict(), "reason": reason, "hold_state": hold_state}
    ref = yield from record_to(EvidenceRecord(OpaqueId.mint(IdKind.RECORD), "source-custody", Producer("ai-transcribe.custody", "1"),
        {"keep_source": keep, "keep_source_in_hold": only_hold}, Status(Processing.FAILED if failed else Processing.SUCCEEDED),
        tuple(r for r in (acquired.record, acquired.source) if r), data))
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


def satisfied_attachment(directory, manifest, acquisition, locations, *, client, only_hold, keep_source, keep_pcm, preparation):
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
                        artifact = client.validate_receipt(data["receipt"], data["request"])
                        verification = client.verify(data["request"], artifact)
                    elif _verified_same_archive_holding(acquisition, client, holding=data.get("holding")) is None:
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
                        artifact = client.validate_receipt(data["receipt"], data["request"])
                        verification = client.verify(data["request"], artifact)
                    elif _verified_same_archive_holding(acquisition, client, holding=data.get("holding")) is None:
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
        try:
            data = {"disposition": "cited", "identity": acquisition.data["observation"]["content"]}
            if keep_source:
                path = resolve_source(directory, manifest, acquisition, work, source_path=source_path, custody=config,
                                      runner=runner, custodian_runner=custodian_runner or subprocess.run,
                                      custody_evidence=custody_locations(manifest.job_id, store))
            indeterminate = False
            if client:
                try:
                    data = deposit_source(client, acquisition, path, captured_at=captured_at)
                except Exception as exc:
                    reason = str(exc)
                    indeterminate = getattr(exc, "indeterminate", False)
                    if only_hold:
                        raise
                    client = None
            if keep_source and client is None:
                expected = ByteObservation.from_dict(acquisition.data["observation"]["content"])
                source_copy = import_file(writer, path, expected, extension=_extension(path), role="acquired-media")
                keep_refs.append(source_copy)
                data = {"disposition": "retained-locally", "identity": expected.to_dict(), "reason": reason,
                        "hold_state": "indeterminate" if indeterminate else "not-deposited", "source": source_copy.to_dict()}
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
                    "recovery_source": str(path) if path else None, "recovery_directory": str(work)}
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
    operation = "custody unregister" if argv and argv[0] == "unregister" else "custody deposit"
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
