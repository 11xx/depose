from pathlib import Path

import pytest

from ai_transcribe import cli
from ai_transcribe.cloud import HTTPResponse
from ai_transcribe.domain import Processing
from ai_transcribe.evidence import verify_bundle
from ai_transcribe.generation_reconcile import reconcile_bundle
from ai_transcribe.everyday import _route_report
from support.cloud import TransportTools
from support.cloud_generation import Transport, execute, metadata
from support.generation_reconcile import records, source_bundle

pytestmark = pytest.mark.usefixtures("isolated_lookup_clock")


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
