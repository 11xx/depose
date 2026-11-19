"""Provider-neutral input and output at the inference boundary."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, TypeVar

from ..domain import Sha256


def join_utterances(texts):
    """Collect nonblank utterances with the same boundaries as result text."""
    return " ".join(text for text in (part.strip() for part in texts) if text)


@dataclass(frozen=True)
class AudioPayload:
    body: bytes
    extension: str


@dataclass(frozen=True)
class HTTPRequest:
    backend: str
    url: str
    content_type: str
    body: bytes
    provider_options: dict = field(default_factory=dict)
    transcription_controls: dict | None = None

    def snapshot(self, payload_artifact):
        return {"backend": self.backend, "method": "POST", "url": self.url,
                "headers": {"Content-Type": self.content_type, "Accept-Encoding": "identity"},
                "payload_artifact": payload_artifact.to_dict(), "payload_bytes": len(self.body),
                "payload_sha256": str(Sha256.of(self.body))}


@dataclass(frozen=True)
class Reading:
    """Observations for the requested route, with intervals on the input clock.

    Segments use the retained engine-output fields shared with installed workers.
    A missing field carries no observation. The projection maps intervals through
    the source clock, and the bundle keeps the original response or worker stream.
    Language can describe an emitted hypothesis without implying language detection.
    """

    route: str
    text: str | None = None
    segments: tuple[dict, ...] = ()
    events: tuple[dict, ...] = ()
    language: str | None = None
    usage: dict | None = None
    reported_model: str | None = None
    reported_provider: str | None = None
    evidence: dict = field(default_factory=dict)
    stream: tuple[dict, ...] = ()

    def observations(self):
        return {"reported_model": self.reported_model, "reported_provider": self.reported_provider,
                "usage": self.usage, "language": self.language, **self.evidence}

    def segment_rows(self, chunk):
        return [{"record": "segment", "chunk": {"id": chunk.id}, "native": segment}
                for segment in self.segments]


Candidate = TypeVar("Candidate", contravariant=True)
Source = TypeVar("Source", contravariant=True)
Options = TypeVar("Options", contravariant=True)
Request = TypeVar("Request", covariant=True)
Response = TypeVar("Response", contravariant=True)


class ProviderAdapter(Protocol[Candidate, Source, Options, Request, Response]):
    def media(self, candidate: Candidate): ...

    def request(self, candidate: Candidate, source: Source, options: Options) -> Request: ...

    def read(self, route: str, response: Response, **context) -> Reading: ...
