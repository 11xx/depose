import json
import sys
from dataclasses import replace
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from ai_transcribe.evidence import read_bytes
from ai_transcribe.cloud import HTTPResponse
from ai_transcribe.evidence import verify_bundle
from ai_transcribe.provider import ProviderPolicy
from test_local_benchmark import manifest, no_gpu_sampler
from test_media_stages import FakeTools

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "war"))
import cloud_benchmark as cloud
import local_benchmark as bench
from local_corpus import load_corpus


def config(route="openai:gpt-transcribe", *, repeats=1, passes=()):
    return {"profile": "cpu", "repeats": repeats,
            "arms": [{"id": "cloud", "route": route, "passes": list(passes)}]}


def corpus(tmp_path, *, duration=61.25):
    path, clip = manifest(tmp_path)
    clip["duration"] = duration
    clip["reference_segments"] = [{"start": 0, "end": duration, "text": "Example"}]
    manifest(tmp_path, [clip])
    return load_corpus(path, repository=tmp_path / "repository")


def run(tmp_path, settings=None, transport=None, **options):
    recordings = options.pop("corpus", None) or corpus(tmp_path)
    return bench.run_matrix(recordings, settings or config(), tmp_path / "results", budget_usd=.1,
        runner=FakeTools(duration=61.25), sampler_factory=no_gpu_sampler,
        http_transport=transport or (lambda r: HTTPResponse(200, b'{"text":"Example","usage":{"cost":0.001}}')),
        **options)


@pytest.mark.parametrize("route", ["openai:gpt-transcribe", "openrouter:microsoft/mai-transcribe-2"])
def test_cloud_uses_production_payload_adapter_and_retained_projection(tmp_path, route):
    calls = []

    def transport(request):
        calls.append(request)
        if route.startswith("openrouter:"):
            assert json.loads(request.body)["model"] == route.split(":", 1)[1]
        else:
            assert b'name="model"\r\n\r\ngpt-transcribe' in request.body
        return HTTPResponse(200, b'{"text":"Example","model":"example-model","provider":"example-provider","usage":{"cost":0.001}}')

    report, = run(tmp_path, config(route), transport)
    assert len(calls) == 1
    assert report["status"] == "complete" and report["qualification_eligible"]
    assert report["scores"]["wer"]["rate"] == 0
    observation, = report["cloud"]["requests"]
    assert observation["reported_model"] == "example-model"
    assert observation["reported_provider"] == "example-provider"
    assert observation["timing_structure"] == "none"
    assert observation["wall_seconds"] >= 0
    assert report["cloud"]["provider_reported_cost_usd"] == .001
    assert report["cloud"]["reported_usd_per_audio_minute"] == pytest.approx(.001 / 61.25 * 60)
    assert report["asr_seconds_dispatched"] == 61.25
    dispatch, ledger = [json.loads(line) for line in read_bytes(tmp_path / "spend.jsonl").decode("utf-8").splitlines()]
    assert dispatch["state"] == "dispatching" and ledger["state"] == "completed"
    assert dispatch["attempt_id"] == ledger["attempt_id"]
    assert dispatch["job_attempt_id"] == ledger["job_attempt_id"]
    from datetime import datetime
    assert ledger["dispatch_job_offset_seconds"] >= 0
    assert datetime.fromisoformat(ledger["dispatched_at_utc"]).utcoffset().total_seconds() == 0
    assert ledger["recording_id"] == "synthetic" and ledger["run_id"]
    assert ledger["estimate_usd"] > 0 and ledger["audio_seconds"] == 61.25
    assert verify_bundle(tmp_path / "results/synthetic/media") == ()
    summary = json.loads(read_bytes(tmp_path / "results/summary.json").decode("utf-8"))["cloud"][0]
    assert summary["model"] == route
    assert summary["wer"]["rate"] == 0
    assert summary["whole_recording"]["wer"]["rate"] == 0
    assert summary["whole_recording_clips"] == 1
    assert summary["provider_reported_cost_usd"] == .001 and summary["http_failures"] == 0
    assert "Cloud observations" in read_bytes(tmp_path / "results/summary.md").decode("utf-8")


def test_retained_rescoring_is_read_only_and_keeps_failed_attempts_ineligible(tmp_path, monkeypatch):
    import rescore

    report, = run(tmp_path)
    source = tmp_path / "results"
    failed = source / "synthetic/run-failed/report.json"
    failed.parent.mkdir()
    report.update(status="failed", qualification_eligible=False)
    failed.write_text(json.dumps(report))
    original = {path: read_bytes(path) for path in source.rglob("report.json")}
    monkeypatch.setattr(cloud, "HTTPTransport", lambda: pytest.fail("rescore constructed transport"))
    monkeypatch.setattr(bench, "run_matrix", lambda *a, **kw: pytest.fail("rescore ran inference"))
    output = tmp_path / "rescored"
    assert rescore.main(["--input", str(source), "--output", str(output)]) == 0
    assert all(read_bytes(path) == body for path, body in original.items())
    reports = [json.loads(read_bytes(path).decode("utf-8")) for path in output.rglob("report.json")]
    assert len(reports) == 2
    for result in reports:
        assert result["scores"]["whole_recording"]["wer"]["rate"] == 0
        assert result["rescoring"]["previous_scores"]["wer"]["rate"] == 0
        assert result["rescoring"]["source_sha256"]
    assert sum(r["qualification_eligible"] for r in reports) == 1
    summary = json.loads(read_bytes(output / "summary.json").decode("utf-8"))["cloud"][0]
    assert summary["eligible_clips"] == 1 and summary["attempted_clips"] == 2
    assert summary["whole_recording_clips"] == 1
    assert "Whole text WER" in read_bytes(output / "summary.md").decode("utf-8")
    with pytest.raises(FileExistsError):
        rescore.rescore(source, output)
    with pytest.raises(ValueError, match="outside the input"):
        rescore.rescore(source, source / "nested")
    with pytest.raises(ValueError, match="no retained reports"):
        rescore.rescore(tmp_path / "missing", tmp_path / "empty-output")
    assert not (tmp_path / "empty-output").exists()


def test_budget_required_and_preflight_refusal_dispatches_nothing(tmp_path):
    recordings = corpus(tmp_path)
    for ceiling in (None, .00001, float("nan"), -1, 4.01):
        with pytest.raises(ValueError):
            bench.run_matrix(recordings, config(), tmp_path / f"results-{ceiling}", budget_usd=ceiling,
                runner=FakeTools(duration=61.25), sampler_factory=no_gpu_sampler,
                http_transport=lambda r: pytest.fail("paid dispatch"))


def test_offline_overlap_rescoring_matches_production_and_preserves_source(tmp_path, monkeypatch):
    import rescore

    left = "An example telling you what it thinks"
    right = "telling you what it thinks next example"
    text = iter([left, right, "A separate final example"])
    reports = bench.run_matrix(corpus(tmp_path, duration=180), config(), tmp_path / "results", budget_usd=.1,
        runner=FakeTools(duration=180), sampler_factory=no_gpu_sampler,
        http_transport=lambda r: HTTPResponse(200, json.dumps({"text": next(text)}).encode()))
    report, = reports
    assert report["words"][1]["text"] == "next example"
    assert report["chunk_text_overlap"]["boundaries"][0]["merged"]
    source = tmp_path / "results"
    path, = source.rglob("report.json")
    historical = dict(report)
    historical.pop("chunk_text_overlap")
    historical["words"] = [dict(word) for word in report["words"]]
    historical["words"][1]["text"] = right
    path.write_text(json.dumps(historical))
    original = {p: read_bytes(p) for p in source.rglob("*") if p.is_file()}
    monkeypatch.setattr(cloud, "HTTPTransport", lambda: pytest.fail("offline rescoring constructed transport"))
    output = tmp_path / "rescored-overlap"
    assert rescore.main(["--input", str(source), "--output", str(output), "--chunk-text-overlap"]) == 0
    rescored = json.loads(read_bytes(output / path.relative_to(source)).decode("utf-8"))
    assert rescored["words"] == report["words"]
    assert rescored["rescoring"]["previous_scores"] == historical["scores"]
    assert all(read_bytes(p) == body for p, body in original.items())
    summary = json.loads(read_bytes(output / "overlap-summary.json").decode("utf-8"))["arms"][0]
    assert summary["eligible_reports"] == 1 and summary["merged"] == 1 and summary["declined"] == 1
    assert summary["after"]["wer"]["insertion"] < summary["before"]["wer"]["insertion"]
    repeated, = rescore.rescore(output, tmp_path / "rescored-again", chunk_text_overlap=True)
    assert repeated["words"] == rescored["words"]
    compared, = rescore.rescore(source, tmp_path / "compared", chunk_text_overlap=True, comparison=output)
    assert compared["rescoring"]["comparison_scores"] == rescored["scores"]
    comparison = json.loads(read_bytes(tmp_path / "compared/overlap-summary.json").decode("utf-8"))["arms"][0]
    assert comparison["comparison"] == comparison["after"]
    samples = json.loads(read_bytes(tmp_path / "compared/boundary-samples.json").decode("utf-8"))
    assert len(samples["merged"]) == len(samples["declined"]) == 1
    assert samples["merged"][0]["removed_right_prefix"] == "telling you what it thinks "
    invalid = json.loads(read_bytes(output / path.relative_to(source)).decode("utf-8"))
    invalid["rescoring"]["source_sha256"] = "0" * 64
    (output / path.relative_to(source)).write_text(json.dumps(invalid))
    with pytest.raises(ValueError, match="same retained reports"):
        rescore.rescore(source, tmp_path / "invalid-comparison", chunk_text_overlap=True, comparison=output)
    assert not (tmp_path / "invalid-comparison").exists()


def test_existing_spend_is_charged_and_unknown_cost_is_reserved(tmp_path):
    run(tmp_path, transport=lambda r: HTTPResponse(200, b'{"text":"Example"}'))
    total = cloud.ledger_total(tmp_path / "spend.jsonl")
    assert total == Decimal(str(json.loads(read_bytes(tmp_path / "spend.jsonl").decode("utf-8").splitlines()[0])["estimate_usd"]))
    with pytest.raises(ValueError, match="ledger exceeds"):
        bench.run_matrix(corpus(tmp_path), config(), tmp_path / "results-next", budget_usd=float(total) * 1.5,
            runner=FakeTools(duration=61.25), sampler_factory=no_gpu_sampler,
            http_transport=lambda r: pytest.fail("paid dispatch"))


def test_reported_overrun_stops_remaining_arms_and_is_persisted(tmp_path):
    calls = []

    def transport(request):
        calls.append(request)
        return HTTPResponse(200, b'{"text":"Example","cost":0.1}')

    reports = run(tmp_path, config(repeats=2), transport)
    assert len(calls) == 1
    assert reports[0]["status"] == "complete"
    assert reports[1]["status"] == "skipped" and "budget exhausted" in reports[1]["error"]
    assert cloud.ledger_total(tmp_path / "spend.jsonl") == Decimal(".1")


class GenerationTransport:
    """Scribe responses whose generation lookups confirm a different charge than the POST usage."""

    def __init__(self, posted=b'{"cost":0.001}', confirmed=.2, *, generation_ids=None):
        self.posted, self.confirmed, self.generation_ids = posted, confirmed, generation_ids
        self.calls, self.lookups = [], []

    def __call__(self, request):
        self.calls.append(request)
        identifier = (self.generation_ids or {}).get(len(self.calls), f"gen-example-{len(self.calls)}")
        body = {"text": "Example", "usage": json.loads(self.posted)} if self.posted else {"text": "Example"}
        return HTTPResponse(200, json.dumps(body).encode(), headers={"x-generation-id": identifier})

    def generation(self, identifier, *, timeout):
        self.lookups.append(identifier)
        if self.confirmed is None:
            return HTTPResponse(404, b'{"error":{}}')
        return HTTPResponse(200, json.dumps({"data": {"id": identifier, "api_type": "stt", "model": "example-model",
            "provider_name": "example", "total_cost": self.confirmed}}).encode())


def test_confirmed_generation_overrun_stops_the_next_repetition_before_its_post(tmp_path):
    """Benchmark spend charges confirmed generation costs, not the lower POST usage, before the next POST."""
    transport = GenerationTransport()
    reports = run(tmp_path, config("openrouter:elevenlabs/scribe-v2", repeats=2), transport)
    assert len(transport.calls) == 1
    assert reports[1]["status"] == "skipped" and "budget exhausted" in reports[1]["error"]
    assert cloud.ledger_total(tmp_path / "spend.jsonl") == Decimal(".2")
    observed, = reports[0]["cloud"]["requests"]
    assert observed["provider_reported_cost_usd"] == .2 and observed["cost_source"] == "generation-total-cost"
    assert reports[0]["cloud"]["provider_reported_cost_usd"] == reports[0]["cloud"]["conservative_cost_usd"] == .2


def spend_rows(tmp_path):
    return [json.loads(line) for line in read_bytes(tmp_path / "spend.jsonl").decode("utf-8").splitlines()]


@pytest.mark.parametrize("posted,confirmed", [(b'{"cost":0.05}', .001), (None, .002), (b'{"cost":0}', 0)])
def test_confirmed_generation_cost_replaces_the_posted_charge(tmp_path, posted, confirmed):
    report, = run(tmp_path, config("openrouter:elevenlabs/scribe-v2"), GenerationTransport(posted, confirmed))
    dispatch, completion, correction = spend_rows(tmp_path)
    assert completion["provider_reported_cost_usd"] == (json.loads(posted)["cost"] if posted else None)
    assert correction["state"] == "reconciled" and correction["attempt_id"] == dispatch["attempt_id"]
    assert correction["generation_id"] == "gen-example-1" and correction["provider_reported_cost_usd"] == confirmed
    assert cloud.ledger_total(tmp_path / "spend.jsonl") == Decimal(str(confirmed))
    observed, = report["cloud"]["requests"]
    assert observed["provider_reported_cost_usd"] == confirmed and observed["cost_confirmation"] == "confirmed"
    assert report["cloud"]["provider_reported_cost_usd"] == report["cloud"]["conservative_cost_usd"] == confirmed


def test_unconfirmed_lookup_keeps_the_conservative_estimate(tmp_path, monkeypatch):
    monkeypatch.setattr("ai_transcribe.cloud_generation.time.sleep", lambda _: None)
    report, = run(tmp_path, config("openrouter:elevenlabs/scribe-v2"), GenerationTransport(b'{"cost":0}', None))
    assert [r["state"] for r in spend_rows(tmp_path)] == ["dispatching", "completed"]
    observed, = report["cloud"]["requests"]
    assert observed["provider_reported_cost_usd"] is None and observed["cost_source"] == "estimate"
    assert observed["cost_confirmation"] == "unconfirmed" and report["cloud"]["provider_reported_cost_usd"] is None
    assert report["cloud"]["conservative_cost_usd"] == observed["estimate_usd"]
    assert cloud.ledger_total(tmp_path / "spend.jsonl") == Decimal(str(observed["estimate_usd"]))


def test_reused_generation_id_is_charged_once_across_repetitions(tmp_path):
    transport = GenerationTransport(confirmed=.002, generation_ids={1: "gen-example", 2: "gen-example"})
    reports = run(tmp_path, config("openrouter:elevenlabs/scribe-v2", repeats=2), transport)
    assert len(transport.calls) == 2
    assert [r["state"] for r in spend_rows(tmp_path)].count("reconciled") == 1
    assert cloud.ledger_total(tmp_path / "spend.jsonl") == Decimal(".003")
    second, = reports[1]["cloud"]["requests"]
    assert second["provider_reported_cost_usd"] == .001 and second["cost_source"] == "response-usage"
    assert second["cost_unconfirmed_reason"] == "generation-id-reused"


def test_restart_charges_confirmed_corrections_before_dispatch(tmp_path):
    run(tmp_path, config("openrouter:elevenlabs/scribe-v2"), GenerationTransport(confirmed=.05))
    assert cloud.ledger_total(tmp_path / "spend.jsonl") == Decimal(".05")
    with pytest.raises(ValueError, match="ledger exceeds"):
        bench.run_matrix(corpus(tmp_path), config("openrouter:elevenlabs/scribe-v2"), tmp_path / "results-next",
            budget_usd=.05, runner=FakeTools(duration=61.25), sampler_factory=no_gpu_sampler,
            http_transport=lambda request: pytest.fail("dispatch beyond the confirmed ledger"))


def test_chunk_overrun_stops_before_next_request(tmp_path):
    recordings = corpus(tmp_path, duration=121.25)
    calls = []

    def transport(request):
        calls.append(request)
        return HTTPResponse(200, b'{"text":"Example","cost":0.1}')

    report, = bench.run_matrix(recordings, config(), tmp_path / "results", budget_usd=.1,
        runner=FakeTools(duration=121.25), sampler_factory=no_gpu_sampler, http_transport=transport)
    assert len(calls) == 1 and report["status"] == "failed"
    assert len(report["cloud"]["requests"]) == 1
    assert any(p["code"] == "cost-ceiling-exceeded" for p in report["error"])


@pytest.mark.parametrize("status", [429, 503])
def test_failures_keep_http_history_retry_after_and_cost(tmp_path, status):
    response = SimpleNamespace(status=status, body=b'{"cost":0.0001}', truncated=False, interrupted=False,
                               headers={"Retry-After": "7"})
    report, = run(tmp_path, transport=lambda r: response)
    assert report["status"] == "failed"
    assert report["cloud"]["http_status_history"] == [{"status": status, "retry_after": "7"}]
    assert report["cloud"]["failures"] == 1
    assert cloud.ledger_total(tmp_path / "spend.jsonl") == Decimal(".0001")


def test_indeterminate_transport_is_charged_conservatively(tmp_path):
    def timeout(request):
        raise httpx.ReadTimeout("example timeout")

    report, = run(tmp_path, transport=timeout)
    assert report["status"] == "failed"
    assert report["cloud"]["requests"][0]["error"] == "ReadTimeout"
    assert cloud.ledger_total(tmp_path / "spend.jsonl") > 0


@pytest.mark.parametrize("status", [200, 400, 429, 503])
def test_zero_http_charge_keeps_catalog_estimate(tmp_path, status):
    path = tmp_path / "spend.jsonl"
    path.write_text(json.dumps({"schema": cloud.LEDGER_SCHEMA, "state": "completed",
        "attempt_id": "example", "route": "openrouter:microsoft/mai-transcribe-2",
        "http_status": status, "provider_reported_cost_usd": 0, "estimate_usd": .01}) + "\n")
    assert cloud.ledger_total(path) == Decimal(".01")


def test_preview_shows_cost_and_ledger_without_transport_or_assets(tmp_path, monkeypatch, capsys):
    corpus(tmp_path)
    path = tmp_path / "config.toml"
    path.write_text('[settings]\nrepeats=1\n[[settings.arms]]\nid="cloud"\nroute="openai:gpt-transcribe"\n')
    monkeypatch.setattr(cloud, "HTTPTransport", lambda: pytest.fail("transport constructed in preview"))
    monkeypatch.setattr(bench, "verify_model", lambda *a, **kw: pytest.fail("asset verified in preview"))
    assert bench.main(["--manifest", str(tmp_path / "corpus.json"), "--output", str(tmp_path / "results"),
                       "--config", str(path)]) == 0
    preview = json.loads(capsys.readouterr().out)
    assert preview["cloud"]["estimates"][0]["estimate_usd"] > 0
    assert preview["cloud"]["ledger_total_usd"] == 0
    assert not (tmp_path / "results").exists() and not (tmp_path / "spend.jsonl").exists()


def test_unverifiable_duration_price_refuses_even_in_preview():
    with pytest.raises(ValueError, match="price unavailable"):
        cloud.estimates(bench.variants(config("openai:gpt-4o-transcribe-diarize")),
                        [{"slice": {"start": 0, "end": 60}}])


@pytest.mark.parametrize("body", [b'[]', b'{"segments":"invalid"}', b'{"words":42}', b'not json'])
def test_malformed_response_is_retained_in_spend_ledger(tmp_path, body):
    report, = run(tmp_path, transport=lambda r: HTTPResponse(200, body))
    assert report["status"] == "failed"
    assert cloud.ledger_total(tmp_path / "spend.jsonl") > 0


def test_corrupt_ledger_refuses_before_dispatch(tmp_path):
    (tmp_path / "spend.jsonl").write_text('{"schema":"unknown"}\n')
    with pytest.raises(ValueError, match="ledger schema"):
        run(tmp_path, transport=lambda r: pytest.fail("paid dispatch"))


def test_entire_corpus_is_prepared_before_any_dispatch(tmp_path):
    recordings = corpus(tmp_path)
    recordings["recordings"].append({**recordings["recordings"][0], "id": "second", "duration": 62.25})
    with pytest.raises(ValueError, match="duration disagrees"):
        run(tmp_path, corpus=recordings, transport=lambda r: pytest.fail("paid dispatch"))


def test_cloud_defaults_bound_all_shared_preparation_and_scoring(tmp_path):
    recordings = corpus(tmp_path, duration=700)
    recordings["recordings"][0]["reference_segments"] = [{"start": 0, "end": 300, "text": "Example"},
                                                          {"start": 300, "end": 700, "text": "outside"}]
    reports = bench.run_matrix(recordings, config(), tmp_path / "results", budget_usd=.1,
        runner=FakeTools(duration=700), sampler_factory=no_gpu_sampler,
        http_transport=lambda r: HTTPResponse(200, b'{"text":"Example"}'))
    report, = reports
    assert report["recording"]["duration"] == 300
    assert report["recording"]["reference_segments"] == [{"start": 0, "end": 300, "text": "Example"}]
    assert report["cloud"]["planned_audio_seconds"] == 308
    assert len(report["cloud"]["requests"]) == 5


def test_cloud_named_slice_keeps_shifted_source_clock_and_word_scores(tmp_path):
    recordings = corpus(tmp_path)
    clip = recordings["recordings"][0]
    clip.update(source_start=2, reference_segments=[{"start": 12, "end": 13, "text": "Example"}],
                word_boundaries=[{"start": 12, "end": 13, "words": [{"start": 12.25, "end": 12.75, "text": "Example"}]}])
    settings = config("openai:whisper-1")
    settings["slices"] = {"synthetic": {"windows": [{"id": "middle", "start": 10, "end": 20}]}}
    tools = FakeTools(duration=61.25)
    tools.decode_offset = 2
    report, = bench.run_matrix(recordings, settings, tmp_path / "results", budget_usd=.1,
        runner=tools, sampler_factory=no_gpu_sampler, http_transport=lambda r: HTTPResponse(200,
            b'{"text":"Example","words":[{"word":"Example","start":0.25,"end":0.75}]}'))
    assert report["clock"]["offset"] == 12
    assert report["words"][0]["start"] == 12.25
    assert report["scores"]["wer"]["rate"] == 0
    assert report["scores"]["timestamps"]["p95_seconds"] == 0
    assert report["cloud"]["requests"][0]["timing_structure"] == "word"


@pytest.mark.parametrize("provider", ["example", "substitute"])
def test_openrouter_carried_timing_cannot_bypass_generation_identity(tmp_path, monkeypatch, provider):
    from ai_transcribe import catalog
    from ai_transcribe.catalog.presets import StructuredTimingQualification

    original = cloud.candidate("openrouter:microsoft/mai-transcribe-2")
    row = replace(original, structured_timing=StructuredTimingQualification(
        requested_model=original.model,
        requested_provider="example", reported_provider="example", reported_model="example-model",
        response_format="verbose_json", granularities=("segment", "word"),
        observed_on="2026-10-05", fixture="tests/fixtures/example.json", fixture_sha256="a" * 64,
        provider_options={"example": {}, "azure": {"diarization": {"enabled": True}}}))
    candidates = catalog.cloud_candidates()
    monkeypatch.setattr(catalog, "cloud_candidates", lambda: [row if c == original else c for c in candidates])
    raw = {"text": "Example", "provider": provider, "model": "example-model",
        "words": [{"word": "Example", "start": .25, "end": .75}],
        "segments": [{"text": "Example", "start": 0, "end": 61.25}]}
    report, = run(tmp_path, config(f"openrouter:{row.model}"),
                  transport=lambda r: HTTPResponse(200, json.dumps(raw).encode()))
    result, = report["cloud"]["requests"]
    assert result["timing_structure"] == "word" and result["timing_observation"]["status"] == "degraded"
    assert result["timing_observation"]["basis"] == "chunk-only"
    assert result["timing_observation"]["reason"] == "missing-reported-provider"
    assert report["words"] and all(word['timing'] == 'chunk-only' for word in report['words'])
    assert report["scores"]["timestamps"]["matched_units"] == 0


def test_benchmark_uses_generation_identity_to_project_qualified_scribe_words(tmp_path):
    from ai_transcribe.catalog.presets import OPENROUTER_SCRIBE_V2

    qualification = OPENROUTER_SCRIBE_V2.structured_timing

    class Transport:
        def __call__(self, request):
            payload = json.loads(request.body)
            assert payload['provider']['options']['elevenlabs']['tag_audio_events'] is False
            return HTTPResponse(200, json.dumps({'text': 'Example', 'usage': {'cost': .001},
                'segments': [{'text': 'Example', 'start': 0, 'end': 61.25}],
                'words': [{'word': 'Example', 'start': .25, 'end': .75}]}).encode(),
                headers={'x-generation-id': 'gen-example'})

        def generation(self, identifier, *, timeout):
            return HTTPResponse(200, json.dumps({'data': {'id': identifier, 'api_type': 'stt',
                'model': qualification.reported_model, 'provider_name': qualification.reported_provider,
                'total_cost': .001}}).encode())

    report, = run(tmp_path, config('openrouter:elevenlabs/scribe-v2'), transport=Transport())
    observed, = report['cloud']['requests']
    assert observed['reported_model'] == qualification.reported_model
    assert observed['reported_provider'] == qualification.reported_provider
    assert observed['timing_observation']['status'] == 'accepted'
    assert report['words'] and all(word['timing'] == 'word' for word in report['words'])


@pytest.mark.parametrize("overrun", [False, True])
def test_each_retry_obeys_shared_spend_guard(tmp_path, monkeypatch, overrun):
    original = cloud.OpenAIEngine

    class RetryingEngine(original):
        def __init__(self, transport):
            def retry(request):
                response = transport(request)
                return transport(request) if response.status == 503 else response
            super().__init__(retry)

    monkeypatch.setattr(cloud, "OpenAIEngine", RetryingEngine)
    calls = []

    def transport(request):
        calls.append(request)
        if len(calls) == 1:
            body = b'{"cost":0.1}' if overrun else b'{"cost":0.001}'
            return SimpleNamespace(status=503, body=body, truncated=False, interrupted=False,
                                   headers={"Retry-After": "0"})
        return HTTPResponse(200, b'{"text":"Example","cost":0.002}')

    report, = run(tmp_path, transport=transport)
    assert len(calls) == (1 if overrun else 2)
    assert report["status"] == ("failed" if overrun else "complete")
    assert [r["status"] for r in report["cloud"]["http_status_history"]] == ([503] if overrun else [503, 200])
    assert cloud.ledger_total(tmp_path / "spend.jsonl") == Decimal(".1" if overrun else ".003")


def test_transport_upload_subdivision_stays_inside_reserved_cost(tmp_path, monkeypatch):
    from ai_transcribe import catalog
    from test_cloud import TransportTools

    candidates = catalog.cloud_candidates()
    model = "assemblyai/universal-3-5-pro"
    monkeypatch.setattr(catalog, "cloud_candidates", lambda: [replace(c,
        media_policy=replace(c.media_policy, max_chunk_bytes=70000)) if c.model == model else c for c in candidates])
    recordings = corpus(tmp_path, duration=4)
    calls = []

    def transport(request):
        calls.append(request)
        return HTTPResponse(200, b'{"text":"Example","cost":0.00025}')

    report, = bench.run_matrix(recordings, config(f"openrouter:{model}"), tmp_path / "results", budget_usd=.0005,
        runner=TransportTools(duration=4), sampler_factory=no_gpu_sampler, http_transport=transport)
    assert len(calls) == 2 and report["qualification_eligible"]
    assert report["cloud"]["dispatched_audio_seconds"] == 4
    assert cloud.ledger_total(tmp_path / "spend.jsonl") == Decimal(".0005")
    assert verify_bundle(tmp_path / "results/synthetic/media") == ()


def test_unencodable_cloud_arm_retains_failure_without_dispatch(tmp_path, monkeypatch):
    from ai_transcribe import catalog
    from test_cloud import TransportTools

    candidates = catalog.cloud_candidates()
    model = "assemblyai/universal-3-5-pro"
    monkeypatch.setattr(catalog, "cloud_candidates", lambda: [replace(c,
        media_policy=replace(c.media_policy, max_chunk_bytes=1)) if c.model == model else c for c in candidates])
    recordings = corpus(tmp_path, duration=4)
    report, = bench.run_matrix(recordings, config(f"openrouter:{model}"), tmp_path / "results", budget_usd=.1,
        runner=TransportTools(duration=4), sampler_factory=no_gpu_sampler,
        http_transport=lambda r: pytest.fail("unencodable audio dispatched"))
    assert report["status"] == "failed" and not report["qualification_eligible"]
    assert report["cloud"]["requests"] == []
    assert not (tmp_path / "spend.jsonl").exists()
    assert verify_bundle(tmp_path / "results/synthetic/media") == ()


def test_persistent_ledger_cannot_overlap_result_artifacts(tmp_path):
    with pytest.raises(ValueError, match="outside the fresh results"):
        run(tmp_path, spend_ledger=tmp_path / "results/summary.json")
    assert not (tmp_path / "results").exists()


def test_cloud_region_reservation_matches_each_consumer_plan(tmp_path):
    from ai_transcribe.local.assets import LocalPaths
    from test_benchmark_regions import Adapter, low, vocal, registered

    paths = LocalPaths(data=tmp_path / "data", cache=tmp_path / "cache", config=tmp_path / "config")
    registered(paths, tmp_path)
    settings = config()
    settings["region_policies"] = ["off", "observe", "gate"]
    reports = run(tmp_path, settings, paths=paths, region_adapter=Adapter([low(30), vocal(61.25)]))
    clouds = [r for r in reports if r["variant"]["engine"] == "openai"]
    assert len(clouds) == 3 and all(r["qualification_eligible"] for r in clouds)
    assert clouds[0]["cloud"]["planned_audio_seconds"] == clouds[1]["cloud"]["planned_audio_seconds"] == 61.25
    assert 0 < clouds[2]["cloud"]["planned_audio_seconds"] < 61.25
    assert len({r["reference_sha256"] for r in clouds}) == 1
    assert verify_bundle(tmp_path / "results/synthetic/media") == ()


@pytest.mark.parametrize("failure", [None, "inference"])
@pytest.mark.parametrize("native", [False, True])
def test_cloud_plus_local_alignment_uses_existing_evidence_pass(tmp_path, monkeypatch, failure, native):
    from test_cohere_route import install, engine_worker
    from ai_transcribe.local.assets import LocalPaths

    paths = LocalPaths(data=tmp_path / "data", cache=tmp_path / "cache", config=tmp_path / "config")
    policy = ProviderPolicy(paths=paths, credentials={})
    install(policy, tmp_path)
    calls = []
    recordings = corpus(tmp_path)
    recordings["recordings"][0]["language"] = "pt-BR"
    raw = {"text": " Example text "}
    if native:
        raw["words"] = [{"word": "Example", "start": .1, "end": .2}, {"word": "text", "start": .2, "end": .3}]
    report, = run(tmp_path, config("openai:whisper-1", passes=["qwen3-align"]), corpus=recordings, paths=paths,
                    transport=lambda r: HTTPResponse(200, json.dumps(raw).encode()),
                    launcher=engine_worker(policy, tmp_path, monkeypatch, calls, failure=failure))
    assert calls == ["qwen3-align"]
    assert [p["kind"] for p in report["passes"]] == ["transcribe", "align"]
    assert report["qualification_eligible"] is (failure is None)
    assert report["words"]
    origin = "aligned" if failure is None else "engine" if native else "chunk-only"
    assert all(w["timing_origin"] == origin for w in report["words"])
    if failure is None:
        assert report["words"][0]["start"] == .25
    assert verify_bundle(tmp_path / "results/synthetic/media") == ()


@pytest.mark.parametrize("reported", [None, 0, .001])
def test_dispatch_reservation_is_durable_and_completion_supersedes_it(tmp_path, reported):
    def transport(request):
        row, = [json.loads(line) for line in read_bytes(tmp_path / "spend.jsonl").decode("utf-8").splitlines()]
        assert row["state"] == "dispatching"
        assert cloud.ledger_total(tmp_path / "spend.jsonl") == Decimal(str(row["estimate_usd"]))
        return HTTPResponse(200, json.dumps({"text": "Example", "cost": reported}).encode())

    report, = run(tmp_path, transport=transport)
    estimate = report["cloud"]["requests"][0]["estimate_usd"]
    assert cloud.ledger_total(tmp_path / "spend.jsonl") == Decimal(str(estimate if reported in (None, 0) else reported))
    assert report["cloud"]["provider_reported_cost_usd"] == reported


def test_process_death_between_dispatch_and_completion_keeps_budget_charged(tmp_path, command_timeout):
    import multiprocessing
    import os

    def child():
        run(tmp_path, transport=lambda request: os._exit(23))

    process = multiprocessing.get_context("fork").Process(target=child)
    process.start()
    process.join(timeout=command_timeout)
    if process.is_alive():
        process.kill()
        process.join()
        pytest.fail("crash fixture did not exit")
    assert process.exitcode == 23
    row, = [json.loads(line) for line in read_bytes(tmp_path / "spend.jsonl").decode("utf-8").splitlines()]
    assert row["state"] == "dispatching"
    total = cloud.ledger_total(tmp_path / "spend.jsonl")
    assert total == Decimal(str(row["estimate_usd"])) > 0
    with pytest.raises(ValueError, match="ledger exceeds"):
        bench.run_matrix(corpus(tmp_path), config(), tmp_path / "results-next", budget_usd=float(total) * 1.5,
            runner=FakeTools(duration=61.25), sampler_factory=no_gpu_sampler,
            http_transport=lambda request: pytest.fail("dispatch after crash exceeded budget"))


@pytest.mark.parametrize("failed_state", ["dispatching", "completed"])
def test_failed_ledger_append_blocks_dispatch_or_keeps_reservation(tmp_path, monkeypatch, failed_state):
    append = cloud.SpendRun.append
    calls = []

    def fail(self, row):
        if row["state"] == failed_state:
            raise OSError("example append failure")
        append(self, row)

    def transport(request):
        calls.append(request)
        return HTTPResponse(200, b'{"text":"Example","cost":0}')

    monkeypatch.setattr(cloud.SpendRun, "append", fail)
    report, = run(tmp_path, transport=transport)
    assert report["status"] == "failed"
    assert len(calls) == (failed_state == "completed")
    total = cloud.ledger_total(tmp_path / "spend.jsonl")
    assert (total > 0) == (failed_state == "completed")


@pytest.mark.parametrize("failure", [cloud.TransportUnavailable, httpx.ConnectError, httpx.ConnectTimeout])
def test_known_connection_refusal_completes_reservation_without_spend(tmp_path, failure):
    def transport(request):
        raise failure("example refusal")

    report, = run(tmp_path, transport=transport)
    assert report["status"] == "failed" and not report["cloud"]["requests"]
    assert cloud.ledger_total(tmp_path / "spend.jsonl") == 0
    rows = [json.loads(line) for line in read_bytes(tmp_path / "spend.jsonl").decode("utf-8").splitlines()]
    assert rows and len(rows) % 2 == 0
    assert [r["state"] for r in rows] == ["dispatching", "completed"] * (len(rows) // 2)
    assert len({r["attempt_id"] for r in rows}) == len(rows) // 2


def test_legacy_ledger_rows_keep_independent_charges(tmp_path):
    path = tmp_path / "spend.jsonl"
    row = {"schema": cloud.LEDGER_SCHEMA, "attempt_id": "example", "estimate_usd": .01,
           "provider_reported_cost_usd": None}
    path.write_text(json.dumps(row) + "\n" + json.dumps({**row, "provider_reported_cost_usd": .02}) + "\n")
    assert cloud.ledger_total(path) == Decimal(".03")


@pytest.mark.parametrize("state", ["unknown", "dispatching", "completed"])
def test_invalid_or_duplicate_attempt_rows_fail_closed(tmp_path, state):
    path = tmp_path / "spend.jsonl"
    row = {"schema": cloud.LEDGER_SCHEMA, "state": state, "attempt_id": "example",
           "estimate_usd": .01, "provider_reported_cost_usd": 0}
    path.write_text((json.dumps(row) + "\n") * 2)
    with pytest.raises(ValueError):
        cloud.ledger_total(path)


def ledger_row(state, attempt="example", **fields):
    return {"schema": cloud.LEDGER_SCHEMA, "state": state, "attempt_id": attempt, "estimate_usd": .01,
            "http_status": 200, "provider_reported_cost_usd": .001, **fields}


@pytest.mark.parametrize("rows", [
    [ledger_row("reconciled", generation_id="gen-example")],
    [ledger_row("dispatching"), ledger_row("reconciled", generation_id="gen-example")],
    [ledger_row("completed"), ledger_row("reconciled", generation_id="gen-example"), ledger_row("completed")],
    [ledger_row("completed"), *[ledger_row("reconciled", generation_id="gen-example")] * 2],
    [ledger_row("completed"), ledger_row("completed", "other"), ledger_row("reconciled", generation_id="gen-example"),
     ledger_row("reconciled", "other", generation_id="gen-example")],
    [ledger_row("completed"), ledger_row("reconciled")],
    [ledger_row("completed"), ledger_row("reconciled", generation_id="gen-example", provider_reported_cost_usd=None)],
])
def test_invalid_generation_confirmations_fail_closed(tmp_path, rows):
    path = tmp_path / "spend.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError):
        cloud.ledger_total(path)
