"""Values handed to the runner at publication and dispatch checkpoints."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from ..domain import Artifact, Coverage, EvidenceRecord, Reference, ReviewFlag, Status, TranscriptHeader, Utterance
from ..stage_tools import ByteObservation


@dataclass(frozen=True)
class Bytes:
    body: bytes
    extension: str
    role: str
    field: str


@dataclass(frozen=True)
class File:
    path: Path
    extension: str
    role: str
    field: str
    expected: ByteObservation | None = None
    mismatch: str | None = None


@dataclass(frozen=True)
class SavedFile:
    artifact: Artifact
    path: Path

    @property
    def reference(self):
        return Reference(self.artifact.path)


@dataclass(frozen=True)
class Record:
    value: EvidenceRecord
    failure: str | None = None

    @property
    def reference(self):
        return Reference(f"records/{self.value.id}.json")


@dataclass(frozen=True)
class Projection:
    header: TranscriptHeader
    rows: tuple[Utterance | Coverage | ReviewFlag, ...]


@dataclass(frozen=True)
class Dispatch:
    route: str
    request: dict
    execute: Callable


@dataclass(frozen=True)
class LatestDispatch:
    payload_sha256: str


@dataclass(frozen=True)
class Fallbacks:
    values: tuple


@dataclass(frozen=True)
class Integrity:
    status: Status
    fallbacks: tuple


@dataclass(frozen=True)
class Finish:
    pass


@dataclass
class Observations:
    """Prior stage records and the artifact identities acknowledged by the runner."""

    records: dict[str, EvidenceRecord] = field(default_factory=dict)
    artifacts: dict[str, Artifact] = field(default_factory=dict)


def record_to(value):
    acknowledgment = yield Record(value)
    return Reference(acknowledgment.path)


def publish_bytes(body, *, extension, role, field=None):
    return (yield Bytes(body, extension, role, field or role))


def publish_file(path, *, extension, role, field=None, expected=None, mismatch=None):
    saved = yield File(path, extension, role, field or role, expected, mismatch)
    return saved if expected is not None else saved.reference
