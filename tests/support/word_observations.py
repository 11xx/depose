import json
from dataclasses import replace
from pathlib import Path
from ai_transcribe.cloud import HTTPResponse
from ai_transcribe.evidence import read_bytes
from ai_transcribe.provider import provide
from support.media_stages import FakeTools
from support.provider_surface import records, summary
import support


FIXTURES = support.FIXTURES / "cloud"


class Scribe:
    """Serves a retained Scribe qualification response and the generation lookup naming its supplier."""

    def __init__(self, fixture, provider=None):
        self.live = json.loads(read_bytes(FIXTURES / fixture))
        self.provider = provider or self.live["generation"]["provider_name"]

    def __call__(self, payload):
        return HTTPResponse(200, json.dumps(self.live["response"]).encode(), headers={"x-generation-id": "gen-example"})

    def generation(self, identifier, *, timeout):
        return HTTPResponse(200, json.dumps({"data": {"id": identifier, "api_type": "stt",
            "model": self.live["generation"]["model"], "provider_name": self.provider}}).encode())


def scribe_job(context, model, mode="require", provider=None):
    request, policy, store = context
    request = request.with_values({"routing.model": f"openrouter:{model}", "features.word_confidence": mode})
    transport = Scribe(f"{model.split('/')[1]}-qualification-2026-10-10.json", provider)
    result = provide(request, store=store, policy=replace(policy, as_of="2026-10-12"),
                     runner=FakeTools(duration=8), http_transport=transport)
    return Path(request["output.bundle_dir"]), result, transport.live


def bound(directory):
    """The projection's header, utterances, word-observation sidecar and word-confidence layer."""
    rows = [json.loads(line) for line in read_bytes(directory / summary(directory)["projection"]["file"]).splitlines()]
    binding = rows[0]["options"].get("word_observations")
    sidecar = json.loads(read_bytes(directory / binding["path"])) if binding else None
    layer = next(r for r in records(directory) if r.kind == "evidence-layers").data["layers"]["word_confidence"]
    return rows[0], [r for r in rows if r["kind"] == "utterance"], sidecar, layer
