import json
from pathlib import Path

import pytest

from ai_transcribe import cli
from ai_transcribe.cloud import HTTPResponse
from ai_transcribe.cloud_generation import GenerationLookup
from ai_transcribe.domain import IdKind, OpaqueId, Processing, Producer, ProviderFailure
from ai_transcribe.evidence import EvidenceWriter, verify_bundle
from ai_transcribe.generation_reconcile import reconcile_bundle
from ai_transcribe.everyday import _records, _route_report, render
from ai_transcribe.provider_cli import exit_code
from test_cloud_generation import Transport, execute, isolated_lookup_clock, metadata
from test_provider_surface import context


def records(directory):
    return _records(directory)[1]


def snapshot(directory):
    return {str(p.relative_to(directory)): p.read_bytes() for p in directory.rglob("*") if p.is_file()}


def source_bundle(context):
    transport = Transport([
        HTTPResponse(429, b'{"error":{}}', headers={"retry-after": "0"}),
        HTTPResponse(200, b'{"text":"Example"}', headers={"x-generation-id": "gen-known"}),
        HTTPResponse(200, b'{"text":"Other","usage":{"cost":0}}', headers={"x-generation-id": "gen-later"})],
        lambda identifier: metadata(identifier, .001) if identifier == "gen-known" else HTTPResponse(401, b'{"error":{}}'))
    result, directory = execute(context, transport, also=("openai/whisper-large-v3-turbo",))
    assert result.status.processing is Processing.SUCCEEDED
    return directory


def test_later_reconciliation_preserves_source_queries_unresolved_and_exports_latest_cost(context, tmp_path):
    source = source_bundle(context)
    before = snapshot(source)
    transport = Transport(lookup=lambda identifier: metadata(identifier, .002, workspace_id="example-account"))
    destination = tmp_path / "reconciled"
    result = reconcile_bundle(source, bundle_dir=destination, transport=transport)
    assert result.status.processing is Processing.SUCCEEDED
    assert transport.events == [("lookup", "gen-later")]
    assert snapshot(source) == before
    assert all((destination / name).read_bytes() == data for name, data in before.items() if name != "manifest.json")
    assert verify_bundle(destination) == ()
    outcome = next(r for r in records(destination) if r.kind == "cloud-cost-reconciliation")
    assert outcome.data["source"]["manifest_sha256"]
    assert outcome.data["confirmed_cost_usd"] == .003 and outcome.data["actual_cost_usd"] is None
    assert outcome.data["no_generation_created_unconfirmed_count"] == 1
    report = _route_report(records(destination))
    assert report["confirmed_cost_usd"] == .003 and report["reserved_unconfirmed_cost_usd"] > 0
    assert report["requests"][1]["generation"]["cached"]
    render(destination, tmp_path / "exports")
    usage = json.loads((tmp_path / "exports/usage.json").read_bytes())
    assert usage["confirmed_cost_usd"] == .003 and "example-account" not in json.dumps(usage)
    assert usage["route_report"]["route_suppliers"][1]["reported_providers"] == ["Azure"]
    cached = Transport(lookup=lambda _: pytest.fail("confirmed generation was looked up again"))
    again = reconcile_bundle(destination, bundle_dir=tmp_path / "again", transport=cached)
    assert again.data["confirmed_cost_usd"] == .003 and cached.events == []
    assert verify_bundle(tmp_path / "again") == ()


def test_failed_later_lookup_can_be_retried_in_a_fresh_contribution(context, tmp_path):
    source = source_bundle(context)
    failing = Transport(lookup=lambda _: HTTPResponse(401, b'{"error":{}}'))
    first = reconcile_bundle(source, bundle_dir=tmp_path / "first", transport=failing)
    assert first.data["confirmed_cost_usd"] == .001
    assert failing.events == [("lookup", "gen-later")]
    successful = Transport(lookup=lambda identifier: metadata(identifier, 0))
    later = reconcile_bundle(tmp_path / "first", bundle_dir=tmp_path / "later", transport=successful)
    assert successful.events == [("lookup", "gen-later")]
    assert later.data["confirmed_cost_usd"] == .001
    assert later.data["reserved_unconfirmed_cost_usd"] == later.data["no_generation_created_unconfirmed_cost_usd"]
    again = reconcile_bundle(tmp_path / "later", bundle_dir=tmp_path / "cached",
                             transport=Transport(lookup=lambda _: pytest.fail("confirmed zero queried again")))
    assert again.data["confirmed_cost_usd"] == .001
    assert verify_bundle(tmp_path / "cached") == ()


def test_later_lookup_interrupt_publishes_cancelled_contribution(context, tmp_path):
    source = source_bundle(context)
    before = snapshot(source)
    def interrupt(_):
        raise KeyboardInterrupt
    transport = Transport(lookup=interrupt)
    destination = tmp_path / "cancelled"
    result = reconcile_bundle(source, bundle_dir=destination, transport=transport)
    assert exit_code(result) == 130
    assert transport.events == [("lookup", "gen-later")]
    assert snapshot(source) == before and verify_bundle(destination) == ()
    assert _route_report(records(destination))["cancelled"]
    assert result.data["confirmed_cost_usd"] == .001 and result.data["reserved_unconfirmed_cost_usd"] > 0


def test_command_dispatch_and_source_storage_guards(context, tmp_path, monkeypatch, capsys):
    source = source_bundle(context)
    before = snapshot(source)
    transport = Transport(lookup=metadata)
    monkeypatch.setattr("ai_transcribe.generation_reconcile.HTTPTransport", lambda **kwargs: transport)
    destination = tmp_path / "cli-contribution"
    assert cli.main(["reconcile", str(source), "--bundle-dir", str(destination), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["operation"] == "reconcile" and payload["data"]["bundle_dir"] == str(destination)
    assert snapshot(source) == before
    with pytest.raises(ProviderFailure):
        reconcile_bundle(source, bundle_dir=source / "nested", transport=transport)
    with pytest.raises(ProviderFailure):
        reconcile_bundle(source, bundle_dir=destination, transport=transport)
    assert snapshot(source) == before
    generated = reconcile_bundle(source, transport=transport)
    assert Path(generated.data["bundle_dir"]).parent == source.parent / "reconciliations"


def test_scaled_allowance_finishes_many_delayed_records_and_retains_absolute_bounds(tmp_path):
    clock, calls = [0.0], {}
    class DelayedTransport:
        def generation(self, identifier, *, timeout):
            clock[0] += .1
            calls[identifier] = calls.get(identifier, 0) + 1
            return metadata(identifier) if calls[identifier] == 3 else HTTPResponse(404, b'{"error":{}}')
    def sleep(seconds):
        clock[0] += seconds
    with EvidenceWriter(tmp_path / "evidence", job_id=OpaqueId.mint(IdKind.JOB), producer=Producer("example", "1")) as writer:
        lookup = GenerationLookup(writer, DelayedTransport(), request_count=8, sleep=sleep, clock=lambda: clock[0])
        for index in range(8):
            assert lookup.get(f"gen-delayed-{index}")[0]["state"] == "available"
        assert clock[0] > 15 and len(calls) == 8
        large = GenerationLookup(writer, DelayedTransport(), request_count=10000, sleep=sleep, clock=lambda: clock[0])
        assert large.job_seconds == 300 and large.max_queries == 512
        large.queries = large.max_queries
        assert large.get("gen-capped")[0]["state"] == "lookup-budget-exhausted"


def test_cancellation_does_not_confirm_zeros_in_unvisited_requests(context):
    transport = Transport([
        HTTPResponse(200, b'{"text":"Example","usage":{"cost":0}}', headers={"x-generation-id": "gen-first"}),
        HTTPResponse(200, b'{"text":"Other","usage":{"cost":0}}', headers={"x-generation-id": "gen-second"})])
    def interrupt(_):
        raise KeyboardInterrupt
    transport.lookup = interrupt
    result, source = execute(context, transport, also=("openai/whisper-large-v3-turbo",))
    assert result.status.processing is Processing.CANCELLED
    assert transport.events[-1] == ("lookup", "gen-first")
    outcome = next(r.data for r in records(source) if r.kind == "provider-outcome")
    estimates = [r.data["estimated_cost_usd"] for r in records(source) if r.kind == "cloud-request"]
    assert outcome["reserved_unconfirmed_cost_usd"] == pytest.approx(sum(estimates))
