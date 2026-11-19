"""Cloud adapter registry and request-independent transport policy."""
from __future__ import annotations

from typing import Any, Protocol

from .contract import AudioPayload, HTTPRequest, ProviderAdapter
from .elevenlabs import ELEVENLABS
from .openai import OPENAI
from .openrouter import OPENROUTER

class CloudAdapter(ProviderAdapter[Any, AudioPayload, Any, HTTPRequest, dict], Protocol):
    backend: str
    generation_url: str | None
    failed_transient_unbilled: bool
    retry_edge_failures: bool

    def refusal(self, candidate, status, options): ...

    def source_format(self, candidate, facts): ...

    def plannable_layers(self, candidate, *, timing, speakers, mai_diarization, policy=None): ...


CLOUD: dict[str, CloudAdapter] = {adapter.backend: adapter for adapter in (OPENAI, OPENROUTER, ELEVENLABS)}


def cloud_adapter(backend):
    return CLOUD[backend]


def generation_route(route):
    backend, separator, _ = route.partition(":")
    adapter = CLOUD.get(backend) if separator else None
    return adapter is not None and adapter.generation_url is not None

def input_error(backend, request, candidate):
    adapter = CLOUD.get(backend)
    validate = getattr(adapter, "input_error", None)
    return validate(request, adapter.effective_keywords(candidate, request)) if validate else None
