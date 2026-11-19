
import pytest

from ai_transcribe import cli
from ai_transcribe.cloud import HTTPResponse
from ai_transcribe.domain import Processing
from ai_transcribe.everyday import _route_report
from support.cloud import TransportTools
from support.everyday import run_with
from support.cloud_generation import Transport, execute
from support.generation_reconcile import records

pytestmark = pytest.mark.usefixtures("isolated_lookup_clock")


def test_cli_reconcile_hint_is_last_even_when_the_job_reports_errors(context, tmp_path, monkeypatch, capsys):
    request, policy, store = context
    run_with(monkeypatch, store=store, policy=policy, runner=TransportTools(duration=1),
             http_transport=Transport([HTTPResponse(404, b'{"error":{}}', headers={"x-generation-id": "gen-unresolved"})],
                                      lookup=lambda _: HTTPResponse(401, b'{"error":{}}')))
    assert cli.main([request["source.location"], "--model", "openrouter:microsoft/mai-transcribe-2",
                     "--output-dir", str(tmp_path / "exports")]) == 4
    stderr = capsys.readouterr().err
    assert "ai-transcribe:" in stderr
    assert stderr.splitlines()[-1].startswith("Unconfirmed cost remains; run: ai-transcribe evidence reconcile ")


def test_unconfirmed_requests_without_ids_have_no_reconcile_hint(context, capsys):
    from ai_transcribe.everyday import _cost
    transport = Transport([HTTPResponse(200, b'{"text":"Example","usage":{"cost":0}}')])
    result, source = execute(context, transport)
    assert result.status.processing is Processing.SUCCEEDED
    assert _route_report(records(source))["reserved_unconfirmed_cost_usd"] > 0
    _cost(records(source), reused=True, bundle=source)
    assert "ai-transcribe evidence reconcile" not in capsys.readouterr().err


