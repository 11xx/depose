import json
from dataclasses import replace
from pathlib import Path

import pytest

from ai_transcribe.cloud import HTTPResponse
from ai_transcribe.provider import provide
from support.cloud import TransportTools


DATED_MODEL = "microsoft/mai-transcribe-2-20260903"


def metadata(generation_id, cost=.001694444, **fields):
    return HTTPResponse(200, json.dumps({"data": {"id": generation_id, "api_type": "stt",
        "model": DATED_MODEL, "provider_name": "Azure", "total_cost": cost,
        "finish_reason": None, "cancelled": False,
        "provider_responses": [{"provider_name": "Azure", "status": 200}], **fields}}).encode())


@pytest.fixture
def isolated_lookup_clock(monkeypatch):
    monkeypatch.setattr("ai_transcribe.cloud_generation._next_query", 0.0)
    monkeypatch.setattr("ai_transcribe.cloud_generation.time.sleep", lambda _: None)


class Transport:
    def __init__(self, bodies=None, lookup=None):
        self.events = []
        self.bodies = iter(bodies or [HTTPResponse(200, b'{"text":"Example"}',
                                                 headers={"X-Generation-ID": "gen-example"})])
        self.lookup = lookup or metadata

    def __call__(self, request):
        self.events.append(("transcription", request.backend))
        return next(self.bodies)

    def generation(self, generation_id, *, timeout):
        assert 0 < timeout <= 2
        self.events.append(("lookup", generation_id))
        return self.lookup(generation_id)


def execute(context, transport, **options):
    request, policy, store = context
    result = provide(replace(request, engine="openrouter", model="microsoft/mai-transcribe-2", **options),
        store=store, policy=policy, runner=TransportTools(duration=1), http_transport=transport)
    return result, Path(request.bundle_dir)
