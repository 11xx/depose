import json
from dataclasses import replace
from pathlib import Path
import pytest
from ai_transcribe.cloud import HTTPResponse
from ai_transcribe.domain import Processing
from ai_transcribe.evidence import verify_bundle
from ai_transcribe.provider import provide
from support.cloud_retry import two_clouds
from support.media_stages import FakeTools
from support.provider_surface import records
from support.cloud_continuation import request_options
from ai_transcribe.evidence import read_bytes


pytestmark = pytest.mark.usefixtures("mocked_wait")


def test_continuation_checks_remaining_cost_and_keeps_failed_reservations(context, monkeypatch, mocked_wait):
    request, policy, store = context
    models = two_clouds(monkeypatch)
    from ai_transcribe import catalog
    rows = tuple(next(row for row in catalog.cloud_candidates() if row.model == model) for model in reversed(models))
    monkeypatch.setattr(catalog, "PRESETS", {**catalog.PRESETS,
        "balanced": replace(catalog.PRESETS["balanced"], candidates=rows)})
    calls = []
    def transport(payload):
        model = json.loads(payload.body)["model"]
        calls.append(model)
        if len(calls) == 1:
            return HTTPResponse(200, b'{"text":"First","cost":0.0042}')
        return HTTPResponse(429, b'{"error":{}}', headers={"retry-after": "1"})
    request = replace(request_options(request), max_cost_usd=.01)
    result = provide(request, store=store, policy=policy, runner=FakeTools(duration=180), http_transport=transport)
    assert result.status.processing is Processing.FAILED
    assert calls == [models[1], models[1]]
    outcome = next(r.data for r in records(Path(request.bundle_dir)) if r.kind == "provider-outcome")
    assert outcome["reserved_unconfirmed_cost_usd"] > 0
    assert result.counts["utterances"] == 1
    assert verify_bundle(Path(request.bundle_dir)) == ()


def test_fallback_option_is_validated_and_cli_configurable(capsys):
    from ai_transcribe import cli
    from ai_transcribe.cloud_retry import policy
    assert cli.main(["settings", "--no-cloud-rate-limit-chunk-fallback", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["data"]["cloud_retry"]["rate_limit_chunk_fallback"] is False
    with pytest.raises(ValueError):
        policy({"rate_limit_chunk_fallback": "false"})


def test_unaffordable_continuation_candidate_is_skipped_before_dispatch(context, monkeypatch, mocked_wait):
    from ai_transcribe import catalog
    request, policy, store = context
    first, second = "example/steady", "microsoft/mai-transcribe-2"
    third = "example/cheapest"
    rows = tuple(next(c for c in catalog.cloud_candidates() if c.model == model) for model in (first, second, third))
    monkeypatch.setattr(catalog, "PRESETS", {**catalog.PRESETS, "balanced": replace(catalog.PRESETS["balanced"], candidates=rows)})
    calls = []
    def transport(payload):
        model = json.loads(payload.body)["model"]
        calls.append(model)
        assert model != second
        if len(calls) == 1:
            return HTTPResponse(200, b'{"text":"First","cost":0.0042}')
        return HTTPResponse(429, b'{"error":{}}', headers={"retry-after": "1"}) if model == first else HTTPResponse(200, b'{"text":"Remaining"}')
    request = replace(request_options(request), max_cost_usd=.01)
    result = provide(request, store=store, policy=policy, runner=FakeTools(duration=180), http_transport=transport)
    assert result.status.processing is Processing.SUCCEEDED, result.to_dict()
    assert calls == [first, first, third, third]
    assert verify_bundle(Path(request.bundle_dir)) == ()


def test_continuation_overlap_keeps_left_route_and_right_prefix_evidence(context, monkeypatch, mocked_wait, tmp_path):
    from ai_transcribe.convert import convert
    from support.provider_surface import summary
    request, policy, store = context
    models = two_clouds(monkeypatch)
    left = "An example telling you what it thinks"
    right = "telling you what it thinks next example"
    calls = []
    def transport(payload):
        model = json.loads(payload.body)["model"]
        calls.append(model)
        if model == models[0] and len(calls) > 1:
            return HTTPResponse(429, b'{"error":{}}', headers={"retry-after": "1"})
        return HTTPResponse(200, json.dumps({"text": left if model == models[0] else right, "cost": .001}).encode())
    request = request_options(request)
    result = provide(request, store=store, policy=policy, runner=FakeTools(duration=120), http_transport=transport)
    assert result.status.processing is Processing.SUCCEEDED, result.to_dict()
    assert calls == [models[0]] * 4 + [models[1]]
    directory = Path(request.bundle_dir)
    projection = summary(directory)["projection"]
    header, *rows = map(json.loads, read_bytes(directory / projection["file"]).decode("utf-8").splitlines())
    routes = {"chunk-1": f"openrouter:{models[0]}", "chunk-2": f"openrouter:{models[1]}"}
    assert header["options"]["chunk_routes"] == routes
    boundary, = header["options"]["chunk_text_overlap"]["boundaries"]
    assert boundary["merged"] and boundary["reason"] == "bounded-local-alignment"
    assert boundary["left"] == boundary["owner"] == "chunk-1" and boundary["right"] == "chunk-2"
    assert boundary["removed_right_prefix"] == "telling you what it thinks "
    assert [r["text"] for r in rows if r["kind"] == "utterance"] == [left, "next example"]
    retained = records(directory)
    response_texts = [json.loads(read_bytes(directory / r.data["response"]["path"]))["text"]
                      for r in retained if r.kind == "cloud-request" and r.data.get("http_status") == 200]
    assert sorted(response_texts) == sorted([left, right])
    segments = tmp_path / "segments.jsonl"
    convert(directory, projection=header["id"], format="segments-jsonl", output=segments)
    exported = [row for row in map(json.loads, read_bytes(segments).decode("utf-8").splitlines()) if row["kind"] == "utterance"]
    assert [(r["text"], r["route"]) for r in exported] == [(left, routes["chunk-1"]), ("next example", routes["chunk-2"])]
    assert " ".join(r["text"] for r in exported).count("telling you what it thinks") == 1
    assert verify_bundle(directory) == ()


def test_continuation_preserves_completed_subdivisions_when_next_route_splits_again(context, monkeypatch, mocked_wait):
    from ai_transcribe import catalog
    from support.cloud import TransportTools
    request, policy, store = context
    models = two_clouds(monkeypatch)
    original = catalog.cloud_candidates()
    def candidates():
        return tuple(replace(c, media_policy=replace(c.media_policy, safe_extension="wav", safe_codec="pcm_s16le",
            safe_codec_args=("-c:a", "pcm_s16le"), max_chunk_bytes=210000 if c.model == models[0] else 100000))
            if c.model in models else c for c in original)
    monkeypatch.setattr(catalog, "cloud_candidates", candidates)
    calls = []
    def transport(payload):
        model = json.loads(payload.body)["model"]
        calls.append(model)
        if len(calls) > 1 and model == models[0]:
            return HTTPResponse(429, b'{"error":{}}', headers={"retry-after": "1"})
        return HTTPResponse(200, b'{"text":"Example"}')
    request = request_options(request)
    result = provide(request, store=store, policy=policy, runner=TransportTools(duration=12), http_transport=transport)
    assert result.status.processing is Processing.SUCCEEDED, result.to_dict()
    retained = records(Path(request.bundle_dir))
    combined = next(r.data for r in retained if r.kind == "cloud-continuation")
    assert combined["chunk_routes"] == {"chunk-1.1": f"openrouter:{models[0]}",
        "chunk-1.2.1": f"openrouter:{models[1]}", "chunk-1.2.2": f"openrouter:{models[1]}"}
    plan = next(r.data["plan"] for r in retained if r.kind == "cloud-continuation-plan" and r.data["plan"]["options"].get("chunk_routes"))
    assert [(c["core_start"], c["core_end"]) for c in plan["chunks"]] == [(0, 6), (6, 9), (9, 12)]
    assert verify_bundle(Path(request.bundle_dir)) == ()


def test_pacing_cancellation_preserves_output_without_reserving_undispatched_chunk(context, monkeypatch):
    request, policy, store = context
    two_clouds(monkeypatch)
    calls = []
    def transport(payload):
        calls.append(payload)
        return HTTPResponse(200, b'{"text":"First","cost":0.001}',
            headers={"x-ratelimit-limit-requests": "1", "x-ratelimit-reset-requests": "1s"})
    def interrupt(_):
        raise KeyboardInterrupt
    monkeypatch.setattr("ai_transcribe.cloud.time.sleep", interrupt)
    request = replace(request, prefer="cloud", fallback=False)
    result = provide(request, store=store, policy=policy, runner=FakeTools(duration=180), http_transport=transport)
    assert result.status.processing is Processing.CANCELLED and len(calls) == 1
    assert result.counts["utterances"] == 1 and not result.data["fallbacks"]
    retained = records(Path(request.bundle_dir))
    request_data = next(r.data for r in retained if r.kind == "cloud-request" and r.data.get("pacing_wait"))
    assert request_data["pacing_wait"]["wait_state"] == "cancelled" and request_data["dispatched_at_utc"] is None
    outcome = next(r.data for r in retained if r.kind == "provider-outcome")
    assert outcome["reserved_unconfirmed_cost_usd"] == 0
    assert verify_bundle(Path(request.bundle_dir)) == ()


@pytest.mark.landing_cases("True")
@pytest.mark.parametrize("after_429", [True, False])
def test_pacing_refusal_after_success_retains_safe_rate_limit_eligibility(context, monkeypatch, after_429):
    request, policy, store = context
    models = two_clouds(monkeypatch)
    clock, calls = [0.0], []
    monkeypatch.setattr("ai_transcribe.cloud.time.monotonic", lambda: clock[0])
    def sleep(seconds):
        clock[0] += seconds
    monkeypatch.setattr("ai_transcribe.cloud.time.sleep", sleep)
    def transport(payload):
        model = json.loads(payload.body)["model"]
        calls.append(model)
        clock[0] += 1
        if model == models[0] and len(calls) == 2:
            return HTTPResponse(429, b'{"error":{}}', headers={"retry-after": "2"})
        headers = {} if after_429 else {"x-ratelimit-reset-requests": "4s", "x-ratelimit-limit-requests": "1"}
        return HTTPResponse(200, b'{"text":"Example","cost":0.001}', headers=headers)
    request = replace(request, prefer="cloud", fallback=False, cloud_retry={"pacing_wait_seconds_per_chunk": 0})
    result = provide(request, store=store, policy=policy, runner=FakeTools(duration=180), http_transport=transport)
    assert result.status.processing is (Processing.SUCCEEDED if after_429 else Processing.FAILED), result.to_dict()
    assert calls == ([models[0]] * 3 + [models[1]] if after_429 else [models[0]])
    assert len(result.data["fallbacks"]) == (1 if after_429 else 0)
    assert verify_bundle(Path(request.bundle_dir)) == ()


@pytest.mark.landing_cases("4s-pacing-total-wait-limit")
@pytest.mark.parametrize("reset,refusal", [("4s", "pacing-total-wait-limit"), ("30s", "pacing-wait-exceeds-cap")])
def test_success_capacity_basis_replaces_rate_limit_continuation_eligibility(context, monkeypatch, reset, refusal):
    request, policy, store = context
    models = two_clouds(monkeypatch)
    clock, calls = [0.0], []
    monkeypatch.setattr("ai_transcribe.cloud.time.monotonic", lambda: clock[0])
    def sleep(seconds):
        clock[0] += seconds
    monkeypatch.setattr("ai_transcribe.cloud.time.sleep", sleep)
    headers = {"x-ratelimit-reset-requests": reset, "x-ratelimit-remaining-requests": "0"}
    def transport(payload):
        model = json.loads(payload.body)["model"]
        calls.append(model)
        clock[0] += 1
        if len(calls) == 2:
            return HTTPResponse(429, b'{"error":{}}', headers={"retry-after": "2"})
        return HTTPResponse(200, b'{"text":"Example","cost":0.001}', headers=headers if len(calls) == 3 else {})
    request = replace(request, prefer="cloud", fallback=False, cloud_retry={"pacing_wait_seconds_per_chunk": 0})
    result = provide(request, store=store, policy=policy, runner=FakeTools(duration=180), http_transport=transport)
    assert result.status.processing is Processing.FAILED, result.to_dict()
    assert calls == [models[0]] * 3 and not result.data["fallbacks"]
    assert result.counts["utterances"] == 2
    retained = records(Path(request.bundle_dir))
    blocked = next(r.data for r in retained if r.kind == "cloud-request" and r.data.get("pacing_refusal"))
    assert blocked["pacing_refusal"] == refusal and blocked["dispatched_at_utc"] is None
    assert blocked["pacing"]["basis"] == {"reason": "request-reset-capacity", "reset_seconds": float(reset[:-1]), "capacity": 0}
    assert blocked["pacing"]["learned_headers"] == headers
    assert blocked["pacing"]["rate_limit_eligible"] is False
    assert not any(r.kind == "cloud-continuation" for r in retained)
    assert verify_bundle(Path(request.bundle_dir)) == ()
