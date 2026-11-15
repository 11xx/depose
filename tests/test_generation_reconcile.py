import json
from pathlib import Path

import pytest

from ai_transcribe.evidence import read_bytes
from ai_transcribe import cli
from ai_transcribe.cloud import HTTPResponse
from ai_transcribe.cloud_generation import GenerationLookup
from ai_transcribe.domain import IdKind, OpaqueId, Processing, Producer, ProviderFailure
from ai_transcribe.evidence import EvidenceWriter, verify_bundle
from ai_transcribe.generation_reconcile import reconcile_bundle
from ai_transcribe.everyday import _records, _route_report, render
from ai_transcribe.provider_cli import exit_code
from support.cloud import TransportTools
from support.cloud_generation import Transport, execute, metadata

pytestmark = pytest.mark.usefixtures("isolated_lookup_clock")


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
    assert all(read_bytes(destination / name) == read_bytes(source / name) for name in before if name != "manifest.json")
    assert verify_bundle(destination) == ()
    outcome = next(r for r in records(destination) if r.kind == "cloud-cost-reconciliation")
    assert outcome.data["source"]["manifest_sha256"]
    assert outcome.data["confirmed_cost_usd"] == .003 and outcome.data["actual_cost_usd"] is None
    assert outcome.data["no_generation_created_unconfirmed_count"] == 1
    report = _route_report(records(destination))
    assert report["confirmed_cost_usd"] == .003 and report["reserved_unconfirmed_cost_usd"] > 0
    assert report["requests"][1]["generation"]["cached"]
    render(destination, tmp_path / "exports")
    usage = json.loads(read_bytes(tmp_path / "exports/usage.json"))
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
        lookup = GenerationLookup(writer, DelayedTransport(), request_count=8, max_seconds=None,
                                  sleep=sleep, clock=lambda: clock[0])
        for index in range(8):
            assert lookup.get(f"gen-delayed-{index}")[0]["state"] == "available"
        assert clock[0] > 15 and len(calls) == 8
        large = GenerationLookup(writer, DelayedTransport(), request_count=10000, max_seconds=None,
                                 sleep=sleep, clock=lambda: clock[0])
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


def test_settings_disable_only_in_job_lookups_and_hint_names_the_bundle(context, tmp_path, capsys):
    from support.settings import configure
    from ai_transcribe.everyday import _cost
    configure('[cloud]\ngeneration_lookup_max_seconds = 0\n')
    in_job = Transport(lookup=lambda _: pytest.fail("disabled in-job lookup dispatched"))
    result, source = execute(context, in_job)
    assert result.status.processing is Processing.SUCCEEDED
    assert in_job.events == [("transcription", "openrouter")]
    lookup = next(r for r in records(source) if r.kind == "cloud-generation-lookup")
    assert lookup.data["state"] == "lookup-disabled" and lookup.options["job_seconds"] == 0
    _cost(records(source), reused=False, bundle=Path("/srv/media/Example bundle"))
    assert capsys.readouterr().err.splitlines()[-1] == (
        "Unconfirmed cost remains; run: ai-transcribe reconcile '/srv/media/Example bundle'")
    assert cli.main([str(source), "--render-only", "--output-dir", str(tmp_path / "exports")]) == 0
    assert capsys.readouterr().err.splitlines()[-1].endswith(f"ai-transcribe reconcile {source}")
    later = Transport()
    reconciled = reconcile_bundle(source, bundle_dir=tmp_path / "later", transport=later)
    assert later.events == [("lookup", "gen-example")]
    assert reconciled.data["actual_cost_usd"] == .001694444
    _cost(records(tmp_path / "later"), reused=False)
    assert "ai-transcribe reconcile" not in capsys.readouterr().err


def test_oldest_dispatch_is_queried_first_without_reassigning_reservations(tmp_path, monkeypatch):
    from ai_transcribe.cloud_generation import reconcile
    from ai_transcribe.domain import EvidenceRecord, Status
    from ai_transcribe.engines import CloudBudget
    from ai_transcribe.stage_tools import record
    clock, calls = [0.0], []
    monkeypatch.setattr("ai_transcribe.cloud_generation.time.monotonic", lambda: clock[0])
    def lookup(identifier):
        calls.append(identifier)
        clock[0] += 1
        return metadata(identifier, .02)
    with EvidenceWriter(tmp_path / "evidence", job_id=OpaqueId.mint(IdKind.JOB), producer=Producer("example", "1")) as writer:
        budget = CloudBudget()
        for index, (identifier, timestamp, estimate) in enumerate([
                ("gen-new", "2026-10-06T10:02:00+00:00", .1),
                ("gen-old", "2026-10-06T10:01:00+00:00", .2)]):
            data = {"attempt_id": identifier, "route": "openrouter:example/model", "estimated_cost_usd": estimate,
                    "dispatched_at_utc": timestamp, "response_headers": {"x-generation-id": identifier}}
            ref = record(writer, EvidenceRecord(OpaqueId.mint(IdKind.RECORD), "example-request", Producer("example", "1"),
                                               {}, Status(Processing.SUCCEEDED), (), data))
            budget.requests.append((index, data, ref))
            budget.reported_costs.append(None)
        reconcile(writer, budget, Transport(lookup=lookup), max_seconds=1)
        assert calls == ["gen-old"]
        assert budget.reported_costs == [None, .02]
        assert float(budget.unconfirmed_usd) == .1 and float(budget.committed_usd) == .12
        assert budget.reconciled["gen-new"][0]["generation"]["state"] == "lookup-budget-exhausted"


def test_timed_phase_awaits_missing_records_only_for_succeeded_requests(tmp_path, monkeypatch):
    # Rejects spending a timed job's allowance on a failed request's record, which carries no timing to confirm.
    from ai_transcribe.cloud_generation import reconcile
    from ai_transcribe.domain import EvidenceRecord, Status
    from ai_transcribe.engines import CloudBudget
    from ai_transcribe.stage_tools import record
    clock, calls = [0.0], []
    def sleep(seconds):
        clock[0] += seconds
    monkeypatch.setattr("ai_transcribe.cloud_generation._next_query", 0.0)
    monkeypatch.setattr("ai_transcribe.cloud_generation.time.monotonic", lambda: clock[0])
    monkeypatch.setattr("ai_transcribe.cloud_generation.time.sleep", sleep)
    def lookup(identifier):
        calls.append(identifier)
        late = identifier == "gen-succeeded" and calls.count(identifier) <= 4
        return HTTPResponse(404, b'{"error":{}}') if identifier == "gen-failed" or late else metadata(identifier, .02)
    with EvidenceWriter(tmp_path / "evidence", job_id=OpaqueId.mint(IdKind.JOB), producer=Producer("example", "1")) as writer:
        budget = CloudBudget()
        for index, (identifier, timestamp) in enumerate([
                ("gen-failed", "2026-10-06T10:01:00+00:00"), ("gen-succeeded", "2026-10-06T10:02:00+00:00")]):
            data = {"attempt_id": identifier, "route": "openrouter:example/model", "estimated_cost_usd": .1,
                    "status": identifier.removeprefix("gen-"), "dispatched_at_utc": timestamp,
                    "response_headers": {"x-generation-id": identifier}}
            ref = record(writer, EvidenceRecord(OpaqueId.mint(IdKind.RECORD), "example-request", Producer("example", "1"),
                                               {}, Status(Processing.SUCCEEDED), (), data))
            budget.requests.append((index, data, ref))
            budget.reported_costs.append(None)
        reconcile(writer, budget, Transport(lookup=lookup), max_seconds=20, scaled=True)
        assert calls == ["gen-failed"] * 3 + ["gen-succeeded"] * 5
        assert budget.reconciled["gen-failed"][0]["generation"]["state"] == "unavailable"
        assert budget.reconciled["gen-succeeded"][0]["generation"]["state"] == "available"


def test_large_in_job_phase_stops_at_twenty_seconds(tmp_path):
    clock, calls = [0.0], []
    class SlowTransport:
        def generation(self, identifier, *, timeout):
            calls.append(identifier)
            clock[0] += timeout
            return metadata(identifier)
    with EvidenceWriter(tmp_path / "evidence", job_id=OpaqueId.mint(IdKind.JOB), producer=Producer("example", "1")) as writer:
        lookup = GenerationLookup(writer, SlowTransport(), request_count=10000, clock=lambda: clock[0])
        for index in range(50):
            lookup.get(f"gen-example-{index}")
        assert clock[0] == 20 and len(calls) == 10
        assert lookup.job_seconds == 20 and lookup.max_queries == 64


def test_timed_in_job_phase_scales_with_the_job_unless_disabled(tmp_path):
    with EvidenceWriter(tmp_path / "evidence", job_id=OpaqueId.mint(IdKind.JOB), producer=Producer("example", "1")) as writer:
        timed = GenerationLookup(writer, Transport(), request_count=65, scaled=True)
        assert timed.job_seconds == 260 and timed.max_queries == 195
        short = GenerationLookup(writer, Transport(), request_count=2, max_seconds=20, scaled=True)
        assert short.job_seconds == 20 and short.max_queries == 64
        transport = Transport()
        disabled = GenerationLookup(writer, transport, request_count=65, max_seconds=0, scaled=True)
        assert disabled.job_seconds == 0 and disabled.get("gen-example")[0]["state"] == "lookup-disabled"
        assert transport.events == []


def test_cli_reconcile_hint_is_last_even_when_the_job_reports_errors(context, tmp_path, monkeypatch, capsys):
    from ai_transcribe import everyday
    request, policy, store = context
    def run(args):
        return everyday.run(args, store=store, policy=policy, runner=TransportTools(duration=1),
            http_transport=Transport([HTTPResponse(404, b'{"error":{}}', headers={"x-generation-id": "gen-unresolved"})],
                                     lookup=lambda _: HTTPResponse(401, b'{"error":{}}')))
    monkeypatch.setattr(cli, "run_everyday", run)
    assert cli.main([request.source, "--model", "openrouter:microsoft/mai-transcribe-2",
                     "--output-dir", str(tmp_path / "exports")]) == 4
    stderr = capsys.readouterr().err
    assert "ai-transcribe:" in stderr
    assert stderr.splitlines()[-1].startswith("Unconfirmed cost remains; run: ai-transcribe reconcile ")


def test_unconfirmed_requests_without_ids_have_no_reconcile_hint(context, capsys):
    from ai_transcribe.everyday import _cost
    transport = Transport([HTTPResponse(200, b'{"text":"Example","usage":{"cost":0}}')])
    result, source = execute(context, transport)
    assert result.status.processing is Processing.SUCCEEDED
    assert _route_report(records(source))["reserved_unconfirmed_cost_usd"] > 0
    _cost(records(source), reused=True, bundle=source)
    assert "ai-transcribe reconcile" not in capsys.readouterr().err


def test_reuse_names_latest_reconciliation_bundle(context, tmp_path, capsys):
    from ai_transcribe.everyday import _cost
    source = source_bundle(context)
    first = tmp_path / "first"
    reconcile_bundle(source, bundle_dir=first, transport=Transport(lookup=lambda _: HTTPResponse(401, b'{"error":{}}')))
    latest = tmp_path / "latest"
    reconcile_bundle(first, bundle_dir=latest, transport=Transport(lookup=lambda identifier: metadata(identifier, .002)))
    _cost(records(latest), reused=True, bundle=latest)
    stderr = capsys.readouterr().err
    assert f"Latest reconciliation bundle: {latest}" in stderr
    assert f"Latest reconciliation bundle: {first}" not in stderr
    assert "Recorded job cost: unavailable" in stderr
    assert "Confirmed cost subtotal: $0.003 (incomplete)" in stderr
    assert "ai-transcribe reconcile" not in stderr
    assert verify_bundle(latest) == ()
