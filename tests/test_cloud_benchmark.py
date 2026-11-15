from dataclasses import replace
from decimal import Decimal
from ai_transcribe.cloud import HTTPResponse
from ai_transcribe.evidence import verify_bundle
from support.local_benchmark import no_gpu_sampler
import cloud_benchmark as cloud
import local_benchmark as bench
from support.cloud_benchmark import GenerationTransport, config, corpus, run, spend_rows


def test_unconfirmed_lookup_keeps_the_conservative_estimate(tmp_path, monkeypatch):
    monkeypatch.setattr("ai_transcribe.cloud_generation.time.sleep", lambda _: None)
    report, = run(tmp_path, config("openrouter:elevenlabs/scribe-v2"), GenerationTransport(b'{"cost":0}', None))
    assert [r["state"] for r in spend_rows(tmp_path)] == ["dispatching", "completed"]
    observed, = report["cloud"]["requests"]
    assert observed["provider_reported_cost_usd"] is None and observed["cost_source"] == "estimate"
    assert observed["cost_confirmation"] == "unconfirmed" and report["cloud"]["provider_reported_cost_usd"] is None
    assert report["cloud"]["conservative_cost_usd"] == observed["estimate_usd"]
    assert cloud.ledger_total(tmp_path / "spend.jsonl") == Decimal(str(observed["estimate_usd"]))


def test_transport_upload_subdivision_stays_inside_reserved_cost(tmp_path, monkeypatch):
    from ai_transcribe import catalog
    from support.cloud import TransportTools

    candidates = catalog.cloud_candidates()
    model = "example/wave-only"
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
