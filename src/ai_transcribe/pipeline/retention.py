"""Evidence retention for the pipeline and an adapter for persisted callers."""
import tempfile
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

from .._archive import read_bytes
from ..domain import EvidenceRecord, Gap, ReferenceIntegrity
from ..evidence import EvidenceWriter
from ..stage_tools import invalid, published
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


def submit_job(store, request, directory, operation_key):
    entry = {**request.stored(), "bundle_dir": str(Path(directory).expanduser().absolute())}
    return store.submit(entry, operation_key=operation_key or request["output.operation_key"])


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
