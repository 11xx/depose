"""Replay retained response bodies through submission, projection and export."""
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from ai_transcribe.adapters.local import local_adapter
from ai_transcribe.adapters.openai import OPENAI
from ai_transcribe.adapters.openrouter import OPENROUTER
from ai_transcribe.cloud import HTTPResponse
from ai_transcribe.domain import Sha256, json_bytes
from ai_transcribe.engine import execute, result as result_document
from ai_transcribe.evidence import read_bytes, verify_bundle
from ai_transcribe.everyday import render
from ai_transcribe.local import transformer_worker
from ai_transcribe.provider import provide
from support.cloud import TransportTools
from support.cohere_route import engine_worker, install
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


@pytest.mark.landing_cases("openai:example-timed-None")
@pytest.mark.parametrize("top_level", [None, "  Native\n text.  "])
@pytest.mark.parametrize("route", ["openai:example-timed", "openrouter:example/steady"])
def test_cloud_reading_preserves_supplied_text_and_segment_boundaries(context, route, top_level):
    from ai_transcribe.catalog import cloud_candidates

    request, policy, store = context
    raw = {"segments": [{"text": "First."}, {"text": " Second."}]}
    if top_level is not None:
        raw["text"] = top_level
    wire = json_bytes(raw)
    backend, model = route.split(":", 1)
    candidate = next(row for row in cloud_candidates() if row.backend == backend and row.model == model)
    adapter = OPENAI if backend == "openai" else OPENROUTER
    reading = adapter.read(route, raw, candidate=candidate, interval=SimpleNamespace(input_start=0, input_end=2),
                           request_data={})
    assert reading.text == (top_level if top_level is not None else "First. Second.")
    assert reading.reported_model is reading.reported_provider is reading.language is None
    assert not reading.events and all(not s["words"] for s in reading.segments)

    outcome = execute(request.with_values({"routing.model": route}), store=store, policy=policy,
                      runner=TransportTools(duration=2), http_transport=lambda _: HTTPResponse(200, wire))
    document = result_document("run", outcome)
    assert (document.status, document.text, document.reported_model) == ("succeeded", "First. Second.", None)
    directory = Path(request["output.bundle_dir"])
    original = next(r.data for r in records(directory) if r.kind == "cloud-request")
    assert read_bytes(directory / original["response"]["path"]) == wire
    assert verify_bundle(directory) == ()


def test_transformer_reading_uses_emitted_windows(context, tmp_path, monkeypatch):
    request, policy, store = context
    install(policy, tmp_path)
    calls = []
    worker = engine_worker(policy, tmp_path, monkeypatch, calls)
    texts = iter(("First.", "Second."))

    class Backend:
        def infer(self, audio, language):
            assert language == "en"
            text = next(texts)
            return {"text": text, "raw": [text]}

    monkeypatch.setattr(transformer_worker, "load_backend", lambda *args: Backend())
    request = request.with_values({"routing.model": "local:cohere-transcribe", "routing.offline": True,
                                   "hints.languages": ("en",)})
    outcome = execute(request, store=store, policy=policy, worker=worker, runner=FakeTools(duration=36))
    document = result_document("run", outcome)
    assert (document.status, document.text) == ("succeeded", "First. Second.")
    assert calls == ["cohere-transcribe"]

    directory = Path(request["output.bundle_dir"])
    files = json.loads(read_bytes(directory / "manifest.json"))["files"]
    path = directory / next(item["path"] for item in files if item.get("role") == "worker-output")
    stream = read_bytes(path)
    rows = [json.loads(line) for line in stream.splitlines()]
    adapter = local_adapter("cohere-transcribe")
    reading = adapter.read(document.route, path)
    assert (reading.text, reading.language, reading.stream) == ("First. Second.", "en", tuple(rows))
    assert [s["text"] for s in reading.segments] == ["First.", "Second."]
    assert not reading.events and all(not s["words"] for s in reading.segments)
    assert reading.reported_model == next(r["model_manifest_digest"] for r in rows if r["record"] == "loaded")
    assert reading.reported_provider is None
    assert read_bytes(path) == stream and verify_bundle(directory) == ()
    selection = next(r.data for r in records(directory) if r.kind == "layer-selection")
    assert {u["language_basis"] for u in selection["units"]} == {"supplier-hint"}

    # Conflicting or missing window annotations cannot establish a shared language.
    hypotheses = [r for r in rows if r["record"] == "hypothesis"]
    assert len(hypotheses) == 2 and all(r["language_source"] is None for r in hypotheses)
    variant = tmp_path / "variant.jsonl"
    for first, second in (("en", "pt"), ("en", None), (None, None)):
        for row, value in zip(hypotheses, (first, second)):
            if value is None:
                row.pop("language", None)
            else:
                row["language"] = value
        variant.write_bytes(b"".join(json_bytes(r) for r in rows if r["record"] != "loaded"))
        reading = adapter.read(document.route, variant)
        assert reading.language is reading.reported_model is None
        assert reading.text == "First. Second."


def compare(name, observed):
    expected = json.loads((FIXTURES / "reading-parity.json").read_bytes())
    assert str(Sha256.of(json_bytes(observed))) == expected[name], observed
