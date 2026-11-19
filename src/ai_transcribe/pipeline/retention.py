"""Pipeline sinks and job dispatch boundaries."""
import hashlib
import tempfile
from contextlib import contextmanager
from dataclasses import replace
from itertools import chain
from pathlib import Path

from .._archive import read_bytes
from ..domain import (Artifact, EvidenceRecord, Gap, IdKind, OpaqueId, Processing, ProviderFailure,
                      Reference, ReferenceIntegrity, Sha256, Status, json_bytes)
from ..evidence import EvidenceWriter
from ..jobs import AttemptOutcome, AttemptRecord, AttemptState, _indeterminate, authorize_attempt
from ..stage_tools import invalid, observe, published
from .effects import Bytes, Fallbacks, File, Finish, Integrity, LatestDispatch, Observations, Projection, Record, SavedFile
from .runner import Runner


class EvidenceSink:
    def __init__(self, writer, *, store=None, attempt=None, authority=None):
        self.writer = writer
        self.store = store
        self.attempt = attempt
        self.authority = authority
        self.artifacts = {a.path: a for a in (*writer.manifest.files, *writer.manifest.records,
                                              *writer.manifest.projections)}

    def _artifact(self, ref, group):
        if ref.path not in self.artifacts:
            self.artifacts[ref.path] = getattr(self.writer.manifest, group)[-1]
        return self.artifacts[ref.path]

    def retain(self, effect):
        writer = self.writer
        if isinstance(effect, Bytes):
            ref = published(writer.add_bytes(effect.body, extension=effect.extension, role=effect.role), effect.field)
            return ref, self._artifact(ref, "files")
        if isinstance(effect, File):
            ref = published(writer.add_file(effect.path, extension=effect.extension, role=effect.role), effect.field)
            artifact = self._artifact(ref, "files")
            if effect.expected is not None and (artifact.sha256 != effect.expected.sha256
                                                or artifact.bytes != effect.expected.bytes):
                if effect.mismatch is not None:
                    raise ValueError(effect.mismatch)
                raise invalid("source", "Media changed between observation and publication")
            return SavedFile(artifact, writer.directory.absolute() / ref.path), artifact
        if isinstance(effect, Record):
            ref = writer.add_record(effect.value)
            if ref is None and effect.failure is not None:
                raise ValueError(effect.failure)
            ref = published(ref, effect.reference.path)
            artifact = self._artifact(ref, "records")
            return artifact, artifact
        if isinstance(effect, Projection):
            ref = published(writer.add_projection(effect.header, effect.rows), "projection")
            return ref, self._artifact(ref, "projections")
        if isinstance(effect, Gap):
            writer.manifest = replace(writer.manifest, gaps=(*writer.manifest.gaps, effect))
        elif isinstance(effect, Fallbacks):
            self.store.record_fallbacks(self.attempt.id, effect.values)
        elif isinstance(effect, LatestDispatch):
            return self.latest_dispatch(effect.payload_sha256), None
        elif isinstance(effect, Integrity):
            status = replace(effect.status, reference_integrity=ReferenceIntegrity.MISSING
                             if writer.manifest.gaps else ReferenceIntegrity.INTACT)
            writer.manifest = replace(writer.manifest, status=status, fallbacks=effect.fallbacks)
            return status, None
        elif isinstance(effect, Finish):
            return writer.finish().status, None
        else:
            raise TypeError(f"Unsupported pipeline effect {type(effect).__name__}")
        return None, None

    def dispatch(self, effect, execute):
        return self.store.dispatch(self.attempt.job_id, route=effect.route, request=effect.request,
                                   parent_id=self.attempt.id, authority=self.authority, executor=execute)

    def latest_dispatch(self, payload_sha256):
        attempts = self.store.job_status(self.attempt.job_id).attempts
        return next((a for a in reversed(attempts) if a.parent_id == self.attempt.id
                     and a.request.get("payload_sha256") == payload_sha256), None)


class MemorySink:
    """Acknowledge references without retaining the bytes they identify."""

    def __init__(self, authority=None):
        self.authority = authority
        self.job_id = OpaqueId.mint(IdKind.JOB)
        self.parent = self.latest = None
        self.missing = False
        self.status = None

    def retain(self, effect):
        if isinstance(effect, Bytes):
            digest = Sha256.of(effect.body)
            artifact = Artifact(f"files/sha256-{digest}.{effect.extension}", digest, len(effect.body), effect.role)
            return Reference(artifact.path), artifact
        if isinstance(effect, File):
            content = observe(effect.path)
            if effect.expected is not None and content != effect.expected:
                if effect.mismatch is not None:
                    raise ValueError(effect.mismatch)
                raise invalid("source", "Media changed between observation and publication")
            artifact = Artifact(f"files/sha256-{content.sha256}.{effect.extension}",
                                content.sha256, content.bytes, effect.role)
            return SavedFile(artifact, effect.path), artifact
        if isinstance(effect, Record):
            body = effect.value.to_bytes()
            artifact = Artifact(effect.reference.path, Sha256.of(body), len(body), effect.value.kind)
            return artifact, artifact
        if isinstance(effect, Projection):
            digest, length = hashlib.sha256(), 0
            for value in chain((effect.header,), effect.rows):
                body = value.to_bytes()
                digest.update(body)
                length += len(body)
            path = f"projections/{effect.header.id}.jsonl"
            return Reference(path), Artifact(path, Sha256.parse(digest.hexdigest()), length, "transcript")
        if isinstance(effect, Gap):
            self.missing = True
        elif isinstance(effect, LatestDispatch):
            attempt = self.latest
            return (attempt if attempt and attempt.request.get("payload_sha256") == effect.payload_sha256 else None), None
        elif isinstance(effect, Integrity):
            self.status = replace(effect.status, reference_integrity=ReferenceIntegrity.MISSING
                                  if self.missing else ReferenceIntegrity.INTACT)
            return self.status, None
        elif isinstance(effect, Finish):
            return self.status, None
        elif not isinstance(effect, Fallbacks):
            raise TypeError(f"Unsupported pipeline effect {type(effect).__name__}")
        return None, None

    def start(self, request):
        parent = self._attempt("provider-pipeline", request)
        self.parent = replace(parent, grant=authorize_attempt(parent, self.authority))

    def _attempt(self, route, request, parent_id=None):
        return AttemptRecord(OpaqueId.mint(IdKind.ATTEMPT), self.job_id, route, request,
                             Sha256.of(json_bytes(request)), parent_id=parent_id)

    def dispatch(self, effect, execute):
        if self.latest and self.latest.state is AttemptState.INDETERMINATE:
            raise ProviderFailure(_indeterminate(self.latest))
        attempt = self._attempt(effect.route, effect.request, self.parent.id)
        self.latest = attempt
        try:
            grant = authorize_attempt(attempt, self.authority)
        except ProviderFailure as exc:
            outcome = AttemptOutcome(Status(Processing.UNAVAILABLE), problems=(exc.problem,))
            self.latest = replace(attempt, state=AttemptState.DENIED, outcome=outcome)
        else:
            self.latest = attempt = replace(attempt, grant=grant)
            try:
                outcome = execute(attempt)
            except Exception as exc:
                raise ProviderFailure(_indeterminate(attempt)) from exc
            self.latest = replace(attempt, state=AttemptState.COMPLETED, outcome=outcome)
        return self.latest


def submit_job(store, request, directory, operation_key):
    entry = {**request.stored(), "bundle_dir": str(Path(directory).expanduser().absolute())}
    from ..settings import shown_name
    setup = request.setup if shown_name(request.setup) == request.setup else None
    return store.submit(entry, operation_key=operation_key or request["output.operation_key"], usage_setup=setup)


def dispatch_pipeline(store, submission, authority, execute):
    return store.dispatch(submission.job_id, route="provider-pipeline", request=submission.request,
                          authority=authority, require_unattempted=True, executor=execute)


def persisted_observations(writer):
    """Decode evidence supplied by an existing bundle reader."""
    manifest = writer.manifest
    return Observations(
        {a.path: EvidenceRecord.from_bytes(read_bytes(writer.directory / a.path)) for a in manifest.records},
        {a.path: a for a in (*manifest.files, *manifest.records, *manifest.projections)},
    )


def retain(writer, stage, observations=None):
    return Runner(EvidenceSink(writer), observations).run(stage)


@contextmanager
def open_pipeline(bundle_directory, producer, store, attempt, authority):
    with EvidenceWriter(bundle_directory, job_id=attempt.job_id, producer=producer) as writer:
        with tempfile.TemporaryDirectory(prefix=".provider-", dir=writer.directory.parent) as work:
            yield Runner(EvidenceSink(writer, store=store, attempt=attempt, authority=authority)), Path(work)
