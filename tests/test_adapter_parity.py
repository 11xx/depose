"""Replay retained response bodies through submission, projection and export."""
import json
from dataclasses import replace
from pathlib import Path

import pytest

from ai_transcribe.cloud import HTTPResponse
from ai_transcribe.domain import Sha256, json_bytes
from ai_transcribe.engine import execute, result as result_document
from ai_transcribe.evidence import read_bytes, verify_bundle
from ai_transcribe.everyday import render
from ai_transcribe.provider import provide
from support.cloud import TransportTools
from support.media_stages import FakeTools
from support.provider_list import install_assets
from support.provider_surface import fake_worker, records, summary
from support.cloud_timing import qualified

FIXTURES = Path(__file__).parent / "fixtures" / "cloud"


@pytest.mark.landing_cases("mai-qualification-2026-10-06")
@pytest.mark.parametrize("name", [
    "mai-qualification-2026-10-06", "scribe-v2-qualification-2026-10-10",
    "scribe-v2-medical-qualification-2026-10-10", "missing-fields", "provider-substitution",
    "out-of-range", "segments-only", "alternating-speakers",
])
def test_retained_provider_readings(context, name, tmp_path, isolated_lookup_clock, monkeypatch):
    request, policy, store = context
    policy = replace(policy, as_of="2026-10-10")
    fixture = json.loads((FIXTURES / f"{name}.json").read_bytes())
    model = fixture.get("requested_model", "microsoft/mai-transcribe-2")
    generation = fixture.get("generation")
    raw = fixture.get("response", fixture)
    if "provider" in raw and generation is None:
        from ai_transcribe import catalog

        candidate = qualified(("segment",) if name == "segments-only" else ("segment", "word"))
        original = catalog.cloud_candidates
        monkeypatch.setattr(catalog, "cloud_candidates", lambda: tuple(
            candidate if row.model == candidate.model and row.backend == candidate.backend else row
            for row in original()))
        generation = {"model": raw["model"], "provider_name": raw["provider"]}
    body = json.dumps(raw).encode()
    calls = []

    class Transport:
        def __call__(self, payload):
            calls.append(json.loads(payload.body))
            return HTTPResponse(200, body, headers={"x-generation-id": "gen-parity"} if generation else {})

        def generation(self, identifier, *, timeout):
            return HTTPResponse(200, json.dumps({"data": {"id": identifier, "api_type": "stt", **generation}}).encode())

    request = request.with_values({"routing.model": f"openrouter:{model}", "evidence.requests": "full",
                                   "hints.languages": ("en",), "audio.chunk_seconds": 60})
    if name.startswith("scribe-"):
        request = request.with_values({"features.word_confidence": "require"})
    outcome = execute(request, store=store, policy=policy, http_transport=Transport(),
                      runner=TransportTools(duration=fixture.get("audio_seconds", raw.get("duration", 1))))
    result = outcome.envelope
    assert result.status.processing.value == "succeeded", result.to_dict()
    document = result_document("run", outcome)
    directory = Path(request["output.bundle_dir"])
    export = tmp_path / "export"
    render(directory, export)
    data = summary(directory)
    evidence = records(directory)
    inference = next(r.data for r in evidence
                     if r.kind == ("cloud-generation-inference" if generation else "inference"))
    rows = [json.loads(line) for line in read_bytes(directory / data["projection"]["file"]).splitlines()]
    utterances = [{k: r[k] for k in ("text", "start", "end", "speaker", "timing_origin", "words") if k in r}
                  for r in rows if r["kind"] == "utterance"]
    binding = rows[0]["options"].get("word_observations")
    confidence = [w["confidence"] for w in json.loads(read_bytes(directory / binding["path"]))["data"]["words"]
                  ] if binding else []
    layers = next(r.data["layers"] for r in evidence if r.kind == "evidence-layers")
    usage = json.loads((export / "usage.json").read_bytes())
    fields = ("reported_model", "reported_provider", "usage", "language", "provider_options", "speakers")
    original = next(r.data for r in evidence if r.kind == "cloud-request")
    assert read_bytes(directory / original["response"]["path"]) == body
    assert verify_bundle(directory) == ()
    observed = {
        "wire_sha256": str(Sha256.of(read_bytes(directory / original["request"]["path"]))),
        "wire_options": calls[0].get("provider"),
        "route": document.route, "reported_model": document.reported_model,
        "suppliers": inference["route_suppliers"], "decision": inference["timing_observations"],
        "utterances": utterances, "confidence": confidence, "counts": result.counts,
        "status": result.status.to_dict(), "layers": {name: value.get("state") if value else None
                                                       for name, value in layers.items()},
        "usage": [{k: r.get(k) for k in fields} for r in usage["requests"]],
        "requests": [{k: r.get(k) for k in fields} for r in inference["requests"]],
    }
    compare(name, observed)


def test_local_stream_reading(context, tmp_path):
    request, policy, store = context
    model = install_assets(policy, tmp_path, profile="cpu")
    request = request.with_values({"routing.offline": True})

    def worker(path, output, **options):
        code = fake_worker(path, output, **options)
        rows = [json.loads(line) for line in output.read_bytes().splitlines()]
        for row in rows:
            if row["record"] == "loaded":
                row["model_manifest_digest"] = model["manifest_digest"]
            if row["record"] == "segment":
                row["native"]["words"][0]["probability"] = .69
        output.write_bytes(b"".join(json_bytes(row) for row in rows))
        return code

    result = provide(request, store=store, policy=policy, worker=worker, runner=FakeTools(duration=1))
    assert result.status.processing.value == "succeeded", result.to_dict()
    directory = Path(request["output.bundle_dir"])
    data = summary(directory)
    evidence = records(directory)
    assert verify_bundle(directory) == ()
    files = json.loads(read_bytes(directory / "manifest.json"))["files"]
    stream = next(item for item in files if item.get("role") == "worker-output")
    native = [json.loads(line) for line in read_bytes(directory / stream["path"]).splitlines()]
    rows = [json.loads(line) for line in read_bytes(directory / data["projection"]["file"]).splitlines()]
    layers = next(r.data["layers"] for r in evidence if r.kind == "evidence-layers")
    compare("local-stream", {
        "records": [r["record"] for r in native],
        "segments": [r["native"] for r in native if r["record"] == "segment"],
        "utterances": [{k: r[k] for k in ("text", "start", "end", "timing_origin", "words")}
                       for r in rows if r["kind"] == "utterance"],
        "language": data["inference"]["language"], "layers": {name: value.get("state") if value else None
                                                               for name, value in layers.items()},
    })


def compare(name, observed):
    expected = json.loads((FIXTURES / "reading-parity.json").read_bytes())
    assert str(Sha256.of(json_bytes(observed))) == expected[name], observed
