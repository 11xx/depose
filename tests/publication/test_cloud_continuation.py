import json
from dataclasses import replace
from pathlib import Path
import httpx
import pytest
from ai_transcribe.evidence import read_bytes
from ai_transcribe.cloud import HTTPResponse
from ai_transcribe.domain import Processing
from ai_transcribe.evidence import verify_bundle
from ai_transcribe.provider import provide
from support.cloud_retry import two_clouds
from support.media_stages import FakeTools
from support.provider_surface import records
from support.cloud_continuation import request_options


pytestmark = pytest.mark.usefixtures("mocked_wait")


@pytest.mark.parametrize("status", [429, 520, 521, 522, 523, 524])
def test_remaining_chunks_change_route_with_exported_attribution(context, monkeypatch, mocked_wait, tmp_path, capsys, status):
    from ai_transcribe.everyday import _cost, _route_report
    from ai_transcribe.convert import convert
    request, policy, store = context
    models = two_clouds(monkeypatch)
    calls = []
    def transport(payload):
        model = json.loads(payload.body)["model"]
        calls.append(model)
        if model == models[0] and len(calls) > 1:
            return HTTPResponse(status, b'<html>Edge failure</html>' if status >= 520 else b'{"error":{}}', headers={"retry-after": "1"})
        return HTTPResponse(200, json.dumps({"text": "First" if model == models[0] else "Remaining", "cost": .001}).encode())
    request = request_options(request)
    result = provide(request, store=store, policy=policy, runner=FakeTools(duration=180), http_transport=transport)
    assert result.status.processing is Processing.SUCCEEDED, result.to_dict()
    assert calls == [models[0]] * 4 + [models[1]] * 2
    assert len(result.data["fallbacks"]) == 1
    directory = Path(request.bundle_dir)
    retained = records(directory)
    continuation = next(r for r in retained if r.kind == "cloud-continuation")
    assert continuation.data["chunk_routes"] == {
        "chunk-1": f"openrouter:{models[0]}", "chunk-2": f"openrouter:{models[1]}", "chunk-3": f"openrouter:{models[1]}"}
    assert continuation.data["reserved_unconfirmed_cost_usd"] > 0
    inventory = next(r.data for r in retained if r.kind == "transcription-passes")
    text_pass, = [p for p in inventory["passes"] if p["kind"] == "transcribe"]
    assert text_pass["chunk_routes"] == continuation.data["chunk_routes"]
    markdown, segments = tmp_path / "transcript.md", tmp_path / "segments.jsonl"
    convert(directory, projection=text_pass["projection_id"], format="md", output=markdown)
    convert(directory, projection=text_pass["projection_id"], format="segments-jsonl", output=segments)
    assert read_bytes(markdown).decode("utf-8").count("First") == 1 and read_bytes(markdown).decode("utf-8").count("Remaining") == 2
    assert all(f"route: openrouter:{model}" in read_bytes(markdown).decode("utf-8") for model in models)
    assert [row["route"] for row in map(json.loads, read_bytes(segments).decode("utf-8").splitlines()) if row["kind"] == "utterance"] == [
        f"openrouter:{models[0]}", f"openrouter:{models[1]}", f"openrouter:{models[1]}"]
    report = _route_report(retained)
    assert report["final_routes"] == [f"openrouter:{m}" for m in models]
    assert report["retry_count"] == 2 and len(report["chunk_routes"]) == 3
    assert report["unbilled_error_count"] == (0 if status >= 520 else 3)
    _cost(retained, reused=False)
    assert f"chunk-2: openrouter:{models[1]}" in capsys.readouterr().err
    assert verify_bundle(directory) == ()


@pytest.mark.parametrize("failure", ["disabled", "500", "charged", "output", "timeout", "cancel"])
def test_continuation_requires_enabled_safe_429(context, monkeypatch, mocked_wait, failure):
    request, policy, store = context
    models = two_clouds(monkeypatch)
    calls = []
    def transport(payload):
        model = json.loads(payload.body)["model"]
        calls.append(model)
        assert model == models[0]
        if len(calls) == 1:
            return HTTPResponse(200, b'{"text":"First","cost":0.001}')
        if failure == "timeout":
            raise httpx.ReadTimeout("Example ambiguous response")
        body = b'{"cost":0.003,"error":{}}' if failure == "charged" else b'{"text":"Partial","error":{}}' if failure == "output" else b'{"error":{}}'
        return HTTPResponse(500 if failure == "500" else 429, body, headers={"retry-after": "1"})
    if failure == "cancel":
        def interrupt(_):
            raise KeyboardInterrupt
        monkeypatch.setattr("ai_transcribe.cloud.time.sleep", interrupt)
    request = request_options(request, rate_limit_chunk_fallback=failure != "disabled")
    result = provide(request, store=store, policy=policy, runner=FakeTools(duration=180), http_transport=transport)
    assert result.status.processing is (Processing.CANCELLED if failure == "cancel" else Processing.FAILED)
    assert result.counts["utterances"] == 1 and not result.data["fallbacks"]
    assert not any(r.kind == "cloud-continuation" for r in records(Path(request.bundle_dir)))
    assert verify_bundle(Path(request.bundle_dir)) == ()


def test_continuation_can_advance_through_multiple_clouds(context, monkeypatch, mocked_wait):
    from ai_transcribe import catalog
    request, policy, store = context
    first, second = two_clouds(monkeypatch)
    third = "gpt-transcribe"
    rows = (*catalog.PRESETS["balanced"].candidates,
            next(c for c in catalog.cloud_candidates() if c.backend == "openai" and c.model == third))
    monkeypatch.setattr(catalog, "PRESETS", {**catalog.PRESETS, "balanced": replace(catalog.PRESETS["balanced"], candidates=rows)})
    calls = []
    def transport(payload):
        model = third if payload.backend == "openai" else json.loads(payload.body)["model"]
        calls.append(model)
        if len(calls) > 1 and model != third:
            return HTTPResponse(429, b'{"error":{}}', headers={"retry-after": "1"})
        return HTTPResponse(200, b'{"text":"Example"}')
    request = request_options(request)
    result = provide(request, store=store, policy=policy, runner=FakeTools(duration=180), http_transport=transport)
    assert result.status.processing is Processing.SUCCEEDED, result.to_dict()
    assert calls == [first] * 4 + [second] * 3 + [third] * 2
    assert len(result.data["fallbacks"]) == 2
    assert verify_bundle(Path(request.bundle_dir)) == ()


@pytest.mark.parametrize("same_backend", [True, False])
def test_mixed_pass_summary_and_usage_preserve_all_supplier_identities(context, monkeypatch, tmp_path, same_backend):
    from ai_transcribe import catalog
    from ai_transcribe.everyday import render
    from support.provider_surface import summary
    request, policy, store = context
    first = "microsoft/mai-transcribe-2"
    second = "example/steady" if same_backend else "gpt-transcribe"
    rows = tuple(next(c for c in catalog.cloud_candidates() if c.model == model) for model in (first, second))
    monkeypatch.setattr(catalog, "PRESETS", {**catalog.PRESETS, "balanced": replace(catalog.PRESETS["balanced"], candidates=rows)})
    calls = []
    def transport(payload):
        model = second if payload.backend == "openai" else json.loads(payload.body)["model"]
        calls.append(model)
        if model == first and len(calls) > 1:
            return HTTPResponse(429, b'{"error":{}}')
        label = "first" if model == first else "second"
        return HTTPResponse(200, json.dumps({"text": "Example", "model": "example-model-" + label,
            "provider": "example-provider-" + label, "usage": {"cost": .001}}).encode())
    request = replace(request, prefer="cloud", fallback=False, cloud_retry={"retry_max_attempts": 1})
    result = provide(request, store=store, policy=policy, runner=FakeTools(duration=180), http_transport=transport)
    assert result.status.processing is Processing.SUCCEEDED, result.to_dict()
    output = tmp_path / "exports"
    output.mkdir()
    render(Path(request.bundle_dir), output)
    usage = json.loads(read_bytes(output / "usage.json").decode("utf-8"))
    inference = summary(Path(request.bundle_dir))["inference"]
    backend = "openrouter" if same_backend else "mixed"
    assert usage["backend"] == inference["backend"] == backend
    assert usage["model"] == inference["model"] == inference["engine"] == "mixed"
    suppliers = usage["route_suppliers"]
    assert suppliers == inference["route_suppliers"] == usage["route_report"]["route_suppliers"]
    assert [s["model"] for s in suppliers] == [first, second]
    assert [s["route"] for s in suppliers] == usage["route_report"]["final_routes"]
    assert [s["reported_models"] for s in suppliers] == [["example-model-first"], ["example-model-second"]]
    assert [s["reported_providers"] for s in suppliers] == [["example-provider-first"], ["example-provider-second"]]
    assert verify_bundle(Path(request.bundle_dir)) == ()
