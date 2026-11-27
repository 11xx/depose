"""Durable job receipts and explicit dispatch with conservative crash recovery."""
from __future__ import annotations

import hmac
import json
import os
import re
import secrets
import sqlite3
from collections.abc import Callable, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, replace
from enum import Enum
from pathlib import Path
from typing import Any, Literal, Protocol

from . import _durability as disk
from .domain import (
    ErrorCode, Fallback, IdKind, OpaqueId, Problem, Processing, ProviderFailure,
    Receipt, Reference, SchemaError, Sha256, Status, Wire, json_bytes, require_kind,
)


class AttemptState(str, Enum):
    INDETERMINATE = "indeterminate"
    COMPLETED = "completed"
    DENIED = "denied"


@dataclass(frozen=True)
class DispatchGrant(Wire):
    attempt_id: OpaqueId
    authority: str
    token: str

    def __post_init__(self):
        require_kind(self.attempt_id, IdKind.ATTEMPT)
        if not self.authority or not self.token:
            raise ValueError("dispatch grant requires authority and token")


@dataclass(frozen=True)
class AttemptOutcome(Wire):
    status: Status
    handles: tuple[Reference, ...] = ()
    problems: tuple[Problem, ...] = ()

    def __post_init__(self):
        if self.status.processing in (Processing.NOT_RUN, Processing.RUNNING, Processing.INDETERMINATE):
            raise ValueError("an outcome requires terminal processing state")


@dataclass(frozen=True)
class AttemptRecord(Wire):
    id: OpaqueId
    job_id: OpaqueId
    route: str
    request: dict[str, Any]
    request_sha256: Sha256
    state: AttemptState = AttemptState.INDETERMINATE
    grant: DispatchGrant | None = None
    outcome: AttemptOutcome | None = None
    fallbacks: tuple[Fallback, ...] = ()
    parent_id: OpaqueId | None = None
    request_storage_sha256: Sha256 | None = None

    def to_dict(self):
        value = super().to_dict()
        if self.request_storage_sha256 is None:
            del value["request_storage_sha256"]
        return value

    def __post_init__(self):
        require_kind(self.id, IdKind.ATTEMPT)
        require_kind(self.job_id, IdKind.JOB)
        if self.parent_id is not None:
            require_kind(self.parent_id, IdKind.ATTEMPT)
        if self.grant is not None and self.grant.attempt_id != self.id:
            raise ValueError("grant names a different attempt")
        if (self.state is AttemptState.INDETERMINATE) != (self.outcome is None):
            raise ValueError("attempt state and outcome disagree")
        storage_digest = self.request_storage_sha256 or self.request_sha256
        if not self.route or Sha256.of(json_bytes(self.request)) != storage_digest:
            raise ValueError("attempt route or request digest is invalid")
        if self.request_storage_sha256 is not None:
            from .request_payload import validate
            if "payload_base64" in self.request:
                raise ValueError("Compacted snapshots cannot contain upload media")
            try:
                value = validate(self.request.get("payload_recipe"))
            except (KeyError, TypeError, AttributeError) as exc:
                raise ValueError("Invalid compacted snapshot recipe") from exc
            if (value["payload_sha256"] != self.request.get("payload_sha256")
                    or value["payload_bytes"] != self.request.get("payload_bytes")):
                raise ValueError("Compacted snapshot payload metadata differs")


@dataclass(frozen=True)
class Submission(Wire):
    job_id: OpaqueId
    receipt_id: OpaqueId
    request: dict[str, Any]
    request_sha256: Sha256

    def __post_init__(self):
        require_kind(self.job_id, IdKind.JOB)
        require_kind(self.receipt_id, IdKind.RECEIPT)
        if Sha256.of(json_bytes(self.request)) != self.request_sha256:
            raise SchemaError("submission.request_sha256", "submission digest differs")


@dataclass(frozen=True)
class JobSnapshot(Wire):
    submission: Submission
    status: Status
    attempts: tuple[AttemptRecord, ...]
    problems: tuple[Problem, ...]
    fallbacks: tuple[Fallback, ...]


@dataclass(frozen=True)
class CustodyLocation(Wire):
    bundle_dir: str
    manifest_sha256: Sha256
    source_manifest_sha256: Sha256
    source_bundle_id: OpaqueId
    acquisition_id: OpaqueId

    def __post_init__(self):
        if not Path(self.bundle_dir).is_absolute():
            raise ValueError("Custody evidence requires an absolute bundle directory")
        require_kind(self.source_bundle_id, IdKind.BUNDLE)
        require_kind(self.acquisition_id, IdKind.ACQUISITION)


@dataclass(frozen=True)
class CustodyLocations(Wire):
    job_id: OpaqueId
    locations: tuple[CustodyLocation, ...] = ()
    schema: Literal["ai-transcribe-custody-locations/1"] = "ai-transcribe-custody-locations/1"

    def __post_init__(self):
        require_kind(self.job_id, IdKind.JOB)


def custody_path(bundle_dir: str) -> tuple[Path, Path | None]:
    """A custody path as spelled and as resolved; the resolved form is None when the path cannot resolve."""
    spelled = Path(bundle_dir).expanduser().absolute()
    try:
        return spelled, spelled.resolve()
    except (OSError, RuntimeError):
        return spelled, None


def _same_custody_path(left: str, right: str) -> bool:
    """Paths match when they resolve to one place; a path that cannot resolve matches only its own spelling."""
    (left_spelled, left_resolved), (right_spelled, right_resolved) = custody_path(left), custody_path(right)
    return left_spelled == right_spelled or (left_resolved is not None and left_resolved == right_resolved)


class DispatchAuthority(Protocol):
    def authorize(self, attempt: AttemptRecord) -> DispatchGrant:
        """Grant this registered attempt or raise a typed refusal."""
        ...


class LocalDispatchAuthority:
    """Standalone authorization without an external authority service."""
    def authorize(self, attempt: AttemptRecord) -> DispatchGrant:
        return DispatchGrant(attempt.id, "standalone-local", secrets.token_hex(16))


def authorize_attempt(attempt, authority):
    """Validate the consumer's grant before invoking the supplied executor."""
    authority = authority if authority is not None else LocalDispatchAuthority()
    try:
        grant = authority.authorize(attempt)
    except ProviderFailure:
        raise
    except Exception:
        raise ProviderFailure(Problem.make(ErrorCode.AUTHORITY_MISSING, "Authority failed before granting dispatch",
            arguments={"attempt_id": str(attempt.id), "authority": "dispatch"})) from None
    if not isinstance(grant, DispatchGrant) or grant.attempt_id != attempt.id:
        raise ProviderFailure(Problem.make(ErrorCode.AUTHORITY_MISSING, "Authority did not grant this attempt",
            arguments={"attempt_id": str(attempt.id), "authority": "dispatch"}))
    return grant


def default_job_directory(
    request: Mapping[str, Any] | None = None,
    *,
    setup: str | None = None,
    jobs_dir: Path | str | None = None,
) -> Path:
    """Resolve the active job-store directory from explicit overrides, request, setup, config, or XDG state."""
    from . import settings

    if jobs_dir is not None:
        if isinstance(jobs_dir, str) and not jobs_dir:
            from .request import refusal

            raise refusal("state.jobs_dir", "state.jobs_dir: expected text")
        return settings.normalize_user_path(jobs_dir, field="state.jobs_dir")
    if request is not None:
        configured = request.get("state.jobs_dir")
    else:
        from . import setups
        from .request import refusal

        loaded = settings.read()
        selected = setups.DEFAULT if setup is None else setup
        if setup is not None and setup not in setups.BUILT_IN and setup not in loaded.setups:
            raise refusal("setup", f"setup: unknown setup {settings.shown_name(setup)}; "
                                   "`depose setup list` names them")
        setup_values = loaded.setups.get(selected, {})
        configured = (
            setup_values["state.jobs_dir"]
            if "state.jobs_dir" in setup_values
            else loaded.values.get("state.jobs_dir")
        )
    if configured is not None:
        return settings.normalize_user_path(configured, field="state.jobs_dir")
    from .xdg import root

    return root("STATE") / "jobs"


def _indeterminate(attempt: AttemptRecord) -> Problem:
    return Problem.make(
        ErrorCode.DISPATCH_INDETERMINATE, "Attempt has no recorded outcome; dispatch cannot be repeated",
        arguments={"job_id": str(attempt.job_id), "attempt_id": str(attempt.id)},
    )


class JobStore:
    def __init__(self, directory: Path | None = None, *, create: bool = True):
        self.directory = Path(directory) if directory is not None else default_job_directory()
        self._directory = None
        self._closed = False
        self.database = self.directory.absolute() / "jobs.sqlite3"
        try:
            self._directory = disk.open_directory(self.directory, create=create)
            if create:
                try:
                    descriptor = os.open("jobs.sqlite3", os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                                         0o600, dir_fd=self._directory)
                except FileExistsError:
                    descriptor = disk.open_regular(self._directory, "jobs.sqlite3")
            else:
                descriptor = disk.open_regular(self._directory, "jobs.sqlite3")
            try:
                os.fsync(descriptor)
            finally:
                os.close(descriptor)
            os.fsync(self._directory)
            with self._transaction() as connection:
                version = connection.execute("PRAGMA user_version").fetchone()[0]
                if version not in ((0, 1, 2) if create else (1, 2)):
                    raise ProviderFailure(Problem.make(ErrorCode.STORAGE_FAILURE, "Unsupported job store version",
                                                       arguments={"directory": str(self.directory)}))
                if not create:
                    tables = {row[0] for row in connection.execute(
                        "SELECT name FROM sqlite_master WHERE type='table'")}
                    if not {"metadata", "jobs", "attempts"} <= tables:
                        raise self._storage_failure()
                    if connection.execute("SELECT 1 FROM metadata WHERE name='operation-key-secret'").fetchone() is None:
                        raise self._storage_failure()
                else:
                    connection.execute("CREATE TABLE IF NOT EXISTS metadata (name TEXT PRIMARY KEY, value BLOB NOT NULL)")
                    connection.execute("INSERT OR IGNORE INTO metadata VALUES ('operation-key-secret', ?)", (secrets.token_bytes(32),))
                    connection.execute("""CREATE TABLE IF NOT EXISTS jobs (
                        id TEXT PRIMARY KEY, receipt_id TEXT UNIQUE NOT NULL, key_hash BLOB UNIQUE NOT NULL,
                        request_sha256 TEXT NOT NULL, request BLOB NOT NULL, status BLOB NOT NULL)""")
                    connection.execute("""CREATE TABLE IF NOT EXISTS attempts (
                        ordinal INTEGER PRIMARY KEY AUTOINCREMENT, id TEXT UNIQUE NOT NULL,
                        job_id TEXT NOT NULL REFERENCES jobs(id), record BLOB NOT NULL)""")
                    connection.execute("CREATE INDEX IF NOT EXISTS attempts_by_job ON attempts(job_id, ordinal)")
                    connection.execute(f"PRAGMA user_version={max(version, 1)}")
        except OSError as exc:
            self.close()
            raise self._storage_failure() from exc
        except BaseException:
            self.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def close(self):
        if not self._closed:
            if self._directory is not None:
                os.close(self._directory)
            self._closed = True

    def _storage_failure(self):
        return ProviderFailure(Problem.make(
            ErrorCode.STORAGE_FAILURE, "Job store could not be read or durably written",
            arguments={"directory": str(self.directory)},
        ))

    @contextmanager
    def _connection(self):
        if self._closed:
            raise ValueError("job store is closed")
        connection = None
        try:
            descriptor = disk.open_regular(self._directory, "jobs.sqlite3")
            os.close(descriptor)
            connection = sqlite3.connect(self.database.as_uri() + "?mode=rw", uri=True, timeout=30, isolation_level=None)
            connection.row_factory = sqlite3.Row
            connection.execute("PRAGMA foreign_keys=ON")
            connection.execute("PRAGMA synchronous=FULL")
            connection.execute("PRAGMA journal_mode=DELETE")
            yield connection
        except (sqlite3.Error, OSError, SchemaError) as exc:
            raise self._storage_failure() from exc
        finally:
            if connection is not None:
                connection.close()

    @contextmanager
    def _transaction(self):
        with self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            try:
                yield connection
                connection.commit()
                os.fsync(self._directory)
            except BaseException:
                connection.rollback()
                raise

    def compact_payloads(self, *, vacuum: bool = False) -> dict:
        """Remove legacy embedded payloads only through explicit maintenance."""
        from .job_compaction import compact
        return compact(self, vacuum=vacuum)

    def submit(self, request: dict[str, Any], *, operation_key: str | None = None,
               usage_setup: str | None = None) -> Receipt:
        try:
            body = _request_body(request)
            key = operation_key if operation_key is not None else secrets.token_hex(16)
            if not isinstance(key, str) or not re.fullmatch(r"[A-Za-z0-9_.:-]{1,128}", key):
                raise ValueError("operation key must be 1..128 ASCII letters, digits or _.:-")
        except (ValueError, TypeError, UnicodeError) as exc:
            raise ProviderFailure(Problem.make(ErrorCode.INVALID_REQUEST, str(exc),
                                               arguments={"operation_key": "mint", "request": "valid JSON object"})) from exc
        digest = Sha256.of(body)
        with self._transaction() as connection:
            secret = connection.execute("SELECT value FROM metadata WHERE name='operation-key-secret'").fetchone()[0]
            key_hash = hmac.digest(secret, key.encode("ascii"), "sha256")
            previous = connection.execute("SELECT * FROM jobs WHERE key_hash=?", (key_hash,)).fetchone()
            if previous is not None:
                if previous["request_sha256"] != str(digest) or previous["request"] != body:
                    raise ProviderFailure(Problem.make(
                        ErrorCode.OPERATION_KEY_CONFLICT, "Operation key is already bound to a different request",
                        arguments={"operation_key": "mint", "existing_job_id": previous["id"]},
                    ))
                return Receipt(OpaqueId.parse(previous["receipt_id"]), OpaqueId.parse(previous["id"]), key, digest)
            job_id, receipt_id = OpaqueId.mint(IdKind.JOB), OpaqueId.mint(IdKind.RECEIPT)
            connection.execute("INSERT INTO jobs VALUES (?, ?, ?, ?, ?, ?)",
                               (str(job_id), str(receipt_id), key_hash, str(digest), body, Status().to_bytes()))
            if usage_setup is not None:
                connection.execute("INSERT INTO metadata VALUES (?, ?)",
                                   (f"usage-setup:{job_id}", usage_setup))
            return Receipt(receipt_id, job_id, key, digest)

    def usage_setup(self, job_id: OpaqueId) -> str | None:
        with self._connection() as connection:
            row = connection.execute("SELECT value FROM metadata WHERE name=?", (f"usage-setup:{job_id}",)).fetchone()
            return row[0] if row else None

    def has_job(self, job_id: OpaqueId) -> bool:
        require_kind(job_id, IdKind.JOB)
        with self._connection() as connection:
            return connection.execute("SELECT 1 FROM jobs WHERE id=?", (str(job_id),)).fetchone() is not None

    def custody_locations(self, job_id: OpaqueId) -> tuple[CustodyLocation, ...]:
        require_kind(job_id, IdKind.JOB)
        with self._connection() as connection:
            return self._custody_locations(connection, job_id).locations

    @staticmethod
    def _custody_locations(connection, job_id):
        row = connection.execute("SELECT value FROM metadata WHERE name=?", (f"custody:{job_id}",)).fetchone()
        document = CustodyLocations.from_bytes(row["value"]) if row else CustodyLocations(job_id)
        if document.job_id != job_id:
            raise SchemaError("custody.job_id", "Custody registration belongs to another job")
        return document

    def register_custody(self, job_id: OpaqueId, location: CustodyLocation):
        require_kind(job_id, IdKind.JOB)
        location = CustodyLocation.from_bytes(location.to_bytes())
        with self._transaction() as connection:
            document = self._custody_locations(connection, job_id)
            if location in document.locations:
                return
            document = replace(document, locations=(*document.locations, location))
            connection.execute("INSERT OR REPLACE INTO metadata VALUES (?, ?)",
                               (f"custody:{job_id}", document.to_bytes()))

    def custody_write_intent(self, archive_id: str, acquisition_id: OpaqueId, *,
                             intent_key: str | None = None) -> dict[str, Any] | None:
        """Read a persisted pre-dispatch mediahold write intent for `(archive_id, acquisition_id)` or `intent_key`."""
        from .mediahold import WriteIdentity, _canonical_uuid

        require_kind(acquisition_id, IdKind.ACQUISITION)
        canonical_archive = _canonical_uuid(archive_id)
        if intent_key is not None and (
            not isinstance(intent_key, str) or not re.fullmatch(r"[A-Za-z0-9_.:-]{1,128}", intent_key)
        ):
            raise ProviderFailure(Problem.make(ErrorCode.INVALID_REQUEST, "invalid custody write intent key", field="custody"))
        key = f"custody-write-intent:{canonical_archive}:{intent_key or acquisition_id}"
        with self._connection() as connection:
            row = connection.execute("SELECT value FROM metadata WHERE name=?", (key,)).fetchone()
            if row is None:
                return None
            document = _request(row["value"])
            try:
                WriteIdentity.from_intent_document(document, expected_acquisition_id=str(acquisition_id))
            except ValueError as exc:
                raise SchemaError("custody_write_intent", str(exc)) from exc
            if document["archive_id"] != canonical_archive:
                raise SchemaError("custody_write_intent.archive_id", "Custody write intent belongs to another archive")
            return document

    def record_custody_write_intent(self, archive_id: str, acquisition_id: OpaqueId,
                                    intent: dict[str, Any], *,
                                    intent_key: str | None = None) -> dict[str, Any]:
        """Durably persist a pre-dispatch mediahold write intent once; existing intents replay verbatim."""
        from .mediahold import WriteIdentity, _canonical_uuid

        require_kind(acquisition_id, IdKind.ACQUISITION)
        canonical_archive = _canonical_uuid(archive_id)
        if intent_key is not None and (
            not isinstance(intent_key, str) or not re.fullmatch(r"[A-Za-z0-9_.:-]{1,128}", intent_key)
        ):
            raise ProviderFailure(Problem.make(ErrorCode.INVALID_REQUEST, "invalid custody write intent key", field="custody"))
        try:
            WriteIdentity.from_intent_document(intent, expected_acquisition_id=str(acquisition_id))
            if intent["archive_id"] != canonical_archive:
                raise ValueError("Custody write intent belongs to another archive")
        except ValueError as exc:
            raise ProviderFailure(Problem.make(ErrorCode.INVALID_REQUEST, str(exc), field="custody")) from exc
        body = _request_body(intent)
        key = f"custody-write-intent:{canonical_archive}:{intent_key or acquisition_id}"
        with self._transaction() as connection:
            row = connection.execute("SELECT value FROM metadata WHERE name=?", (key,)).fetchone()
            if row is not None:
                existing = _request(row["value"])
                try:
                    WriteIdentity.from_intent_document(existing, expected_acquisition_id=str(acquisition_id))
                except ValueError as exc:
                    raise SchemaError("custody_write_intent", str(exc)) from exc
                if existing["archive_id"] != canonical_archive:
                    raise SchemaError("custody_write_intent.archive_id", "Custody write intent belongs to another archive")
                return existing
            connection.execute("INSERT INTO metadata VALUES (?, ?)", (key, body))
            return _request(body)

    def unregister_custody(self, job_id: OpaqueId, bundle_dir: str, *, confirm: bool = False) -> int:
        from .custody import valid_attachment
        from .stage_tools import invalid

        require_kind(job_id, IdKind.JOB)
        with self._transaction() as connection:
            document = self._custody_locations(connection, job_id)
            matches = tuple(location for location in document.locations if _same_custody_path(location.bundle_dir, bundle_dir))
            if not confirm and any(valid_attachment(job_id, location) for location in matches):
                raise invalid("confirm", "Unregistering valid source custody requires --confirm")
            remaining = tuple(location for location in document.locations if location not in matches)
            removed = len(matches)
            if removed:
                document = replace(document, locations=remaining)
                connection.execute("UPDATE metadata SET value=? WHERE name=?",
                                   (document.to_bytes(), f"custody:{job_id}"))
            return removed

    def job_status(self, job_id: OpaqueId) -> JobSnapshot:
        require_kind(job_id, IdKind.JOB)
        with self._connection() as connection:
            connection.execute("BEGIN")
            row = self._job(connection, job_id)
            attempts = self._attempts(connection, job_id)
            submission = Submission(job_id, OpaqueId.parse(row["receipt_id"]),
                                    _request(row["request"]), Sha256.parse(row["request_sha256"]))
            status = Status.from_bytes(row["status"])
            problems = tuple(_indeterminate(a) for a in attempts if a.state is AttemptState.INDETERMINATE)
            if problems:
                status = replace(status, processing=Processing.INDETERMINATE)
            problems += tuple(p for a in attempts if a.outcome and a.parent_id is None for p in a.outcome.problems)
            problems = tuple({p.to_bytes(): p for p in problems}.values())
            return JobSnapshot(submission, status, attempts, problems, tuple(f for a in attempts for f in a.fallbacks))

    def register_attempt(self, job_id: OpaqueId, *, route: str, request: dict[str, Any],
                         fallbacks: tuple[Fallback, ...] = (), require_unattempted: bool = False,
                         parent_id: OpaqueId | None = None) -> AttemptRecord:
        require_kind(job_id, IdKind.JOB)
        body = _request_body(request)
        if not isinstance(route, str) or not route:
            raise ProviderFailure(Problem.make(ErrorCode.INVALID_REQUEST, "Attempt requires a route",
                                               arguments={"route": "available route"}))
        attempt = AttemptRecord(OpaqueId.mint(IdKind.ATTEMPT), job_id, route, _request(body), Sha256.of(body),
                                fallbacks=fallbacks, parent_id=parent_id)
        with self._transaction() as connection:
            job = self._job(connection, job_id)
            if parent_id is not None:
                parent = self._attempt(connection, parent_id)
                if (parent.job_id != job_id or parent.parent_id is not None or parent.grant is None
                        or parent.state is not AttemptState.INDETERMINATE):
                    raise ProviderFailure(Problem.make(ErrorCode.AUTHORITY_MISSING,
                        "Child dispatch requires an active authorized parent in the same job",
                        arguments={"attempt_id": str(parent_id), "authority": "dispatch"}))
            for existing in self._attempts(connection, job_id):
                if existing.id == parent_id:
                    continue
                if existing.state is AttemptState.INDETERMINATE:
                    raise ProviderFailure(_indeterminate(existing))
                if require_unattempted:
                    raise ProviderFailure(Problem.make(ErrorCode.INVALID_REQUEST, "Job has an established attempt",
                        arguments={"job_id": str(job_id), "operation": "job status"}))
            connection.execute("INSERT INTO attempts(id, job_id, record) VALUES (?, ?, ?)",
                               (str(attempt.id), str(job_id), attempt.to_bytes()))
            status = replace(Status.from_bytes(job["status"]), processing=Processing.RUNNING)
            connection.execute("UPDATE jobs SET status=? WHERE id=?", (status.to_bytes(), str(job_id)))
        return attempt

    def record_outcome(self, attempt_id: OpaqueId, outcome: AttemptOutcome, *, denied: bool = False) -> AttemptRecord:
        """Persist an observed outcome; identical recordings replay without replacement."""
        require_kind(attempt_id, IdKind.ATTEMPT)
        outcome = AttemptOutcome.from_bytes(outcome.to_bytes())
        state = AttemptState.DENIED if denied else AttemptState.COMPLETED
        with self._transaction() as connection:
            attempt = self._attempt(connection, attempt_id)
            if denied and attempt.grant is not None:
                raise ProviderFailure(Problem.make(ErrorCode.INVALID_REQUEST, "Granted attempt cannot be denied",
                                                   arguments={"attempt_id": str(attempt_id), "operation": "job status"}))
            if attempt.outcome is not None:
                if attempt.outcome == outcome and attempt.state is state:
                    return attempt
                raise ProviderFailure(Problem.make(ErrorCode.INVALID_REQUEST, "Attempt already has a different outcome",
                                                   arguments={"attempt_id": str(attempt_id), "operation": "job status"}))
            attempt = replace(attempt, state=state, outcome=outcome)
            connection.execute("UPDATE attempts SET record=? WHERE id=?", (attempt.to_bytes(), str(attempt_id)))
            if attempt.parent_id is None:
                connection.execute("UPDATE jobs SET status=? WHERE id=?", (outcome.status.to_bytes(), str(attempt.job_id)))
        return attempt

    def record_fallbacks(self, attempt_id: OpaqueId, fallbacks: tuple[Fallback, ...]) -> AttemptRecord:
        """Retain observed routing transitions before starting another route."""
        require_kind(attempt_id, IdKind.ATTEMPT)
        with self._transaction() as connection:
            attempt = self._attempt(connection, attempt_id)
            if attempt.state is not AttemptState.INDETERMINATE:
                raise ProviderFailure(Problem.make(ErrorCode.INVALID_REQUEST, "Attempt is already terminal",
                                                   arguments={"attempt_id": str(attempt_id)}))
            if attempt.fallbacks != fallbacks[:len(attempt.fallbacks)]:
                raise ProviderFailure(Problem.make(ErrorCode.INVALID_REQUEST, "Fallback history cannot be replaced",
                                                   arguments={"attempt_id": str(attempt_id)}))
            attempt = replace(attempt, fallbacks=fallbacks)
            connection.execute("UPDATE attempts SET record=? WHERE id=?", (attempt.to_bytes(), str(attempt_id)))
            return attempt

    def dispatch(self, job_id: OpaqueId, *, route: str, request: dict[str, Any],
                 executor: Callable[[AttemptRecord], AttemptOutcome],
                 authority: DispatchAuthority | None = None,
                 fallbacks: tuple[Fallback, ...] = (), require_unattempted: bool = False,
                 parent_id: OpaqueId | None = None) -> AttemptRecord:
        attempt = self.register_attempt(job_id, route=route, request=request, fallbacks=fallbacks,
                                        require_unattempted=require_unattempted, parent_id=parent_id)
        try:
            grant = authorize_attempt(attempt, authority)
        except ProviderFailure as exc:
            return self.record_outcome(attempt.id, AttemptOutcome(Status(Processing.UNAVAILABLE),
                                                                  problems=(exc.problem,)), denied=True)
        with self._transaction() as connection:
            current = self._attempt(connection, attempt.id)
            if current.state is not AttemptState.INDETERMINATE or current.grant is not None:
                raise ProviderFailure(_indeterminate(current))
            attempt = replace(current, grant=grant)
            connection.execute("UPDATE attempts SET record=? WHERE id=?", (attempt.to_bytes(), str(attempt.id)))
        try:
            outcome = executor(attempt)
            if not isinstance(outcome, AttemptOutcome):
                raise TypeError("executor must return an AttemptOutcome")
        except Exception as exc:
            raise ProviderFailure(_indeterminate(attempt)) from exc
        return self.record_outcome(attempt.id, outcome)

    @staticmethod
    def _job(connection, identifier):
        row = connection.execute("SELECT * FROM jobs WHERE id=?", (str(identifier),)).fetchone()
        if row is None:
            raise ProviderFailure(Problem.make(ErrorCode.INVALID_REQUEST, "Unknown job identifier",
                                               arguments={"job_id": str(identifier), "operation": "submit"}))
        return row

    @staticmethod
    def _attempts(connection, job_id):
        return tuple(AttemptRecord.from_bytes(row[0]) for row in connection.execute(
            "SELECT record FROM attempts WHERE job_id=? ORDER BY ordinal", (str(job_id),)))

    @staticmethod
    def _attempt(connection, identifier):
        row = connection.execute("SELECT record FROM attempts WHERE id=?", (str(identifier),)).fetchone()
        if row is None:
            raise ProviderFailure(Problem.make(ErrorCode.INVALID_REQUEST, "Unknown attempt identifier",
                                               arguments={"attempt_id": str(identifier), "operation": "job status"}))
        return AttemptRecord.from_bytes(row[0])


def _request(body: bytes) -> dict[str, Any]:
    try:
        value = json.loads(body)
        if not isinstance(value, dict):
            raise ValueError("request is not an object")
        json_bytes(value)
        return value
    except (ValueError, TypeError, UnicodeError, RecursionError) as exc:
        raise SchemaError("request", "invalid persisted request") from exc


def _request_body(request: dict[str, Any]) -> bytes:
    try:
        if not isinstance(request, dict):
            raise ValueError("request must be a JSON object")
        return json_bytes(request)
    except (ValueError, TypeError, UnicodeError, RecursionError) as exc:
        raise ProviderFailure(Problem.make(ErrorCode.INVALID_REQUEST, "Request must contain valid JSON values",
                                           arguments={"request": "valid JSON object"})) from exc
