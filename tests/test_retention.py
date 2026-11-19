"""The run and plan boundaries for calls without a durable job."""
import base64
import io
import json
import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import pytest

from ai_transcribe import catalog, cli, commands, engine
from ai_transcribe.cloud import HTTPResponse
from ai_transcribe.domain import IdKind, OpaqueId
from ai_transcribe.jobs import DispatchGrant
from ai_transcribe.setups import resolve
from support.catalog import OPENROUTER_CHEAPEST, OPENROUTER_RELAY
from support.cloud import TransportTools
from support.isolation import PRIVATE_DIRECTORIES
from support.settings import configure

ROUTE = f"openrouter:{OPENROUTER_CHEAPEST.model}"
AUDIO = b"OggS synthetic low-bitrate audio"


class OggTools(TransportTools):
    def __call__(self, argv):
        result = super().__call__(argv)
        result.stdout = result.stdout.replace(b"matroska,webm", b"ogg")
        return result


@pytest.fixture
def source(tmp_path, monkeypatch):
    def no_storage(*args, **kwargs):
        pytest.fail("A private call opened the evidence writer or job store")
    monkeypatch.setattr("ai_transcribe.evidence.EvidenceWriter.__init__", no_storage)
    monkeypatch.setattr("ai_transcribe.jobs.JobStore.__init__", no_storage)
    source = tmp_path / "synthetic-source-name.ogg"
    source.write_bytes(AUDIO)
    return source


def success(model=OPENROUTER_CHEAPEST.model, *, cost=0.000003):
    return HTTPResponse(200, json.dumps({"text": "Synthetic private text.", "model": model,
                                        "usage": {"cost": cost}}).encode())


def contents(isolated_process):
    return {entry.relative_to(isolated_process.root) for leaf in PRIVATE_DIRECTORIES.values()
            for entry in (isolated_process.root / leaf).rglob("*") if entry.is_file()}


@pytest.mark.parametrize("retention", ["receipt", "none"])
@pytest.mark.landing_cases("none")
def test_dictation_plans_and_sends_one_original_upload(capsys, policy, source, isolated_process, retention):
    """Planning spends nothing; the run sends the probed format, exact bytes and required ZDR."""
    tools = OggTools(duration=0.8065)
    argv = ["--setup", "dictation", "--model", ROUTE, "--json", "-"]
    if retention == "none":
        argv.extend(["--retention", "none"])
    assert commands.plan_command(argv, policy=policy, runner=tools, audio=io.BytesIO(AUDIO)) == 0
    plan = json.loads(capsys.readouterr().out)
    assert (plan["plan"]["processing"], plan["plan"]["retention"], plan["route"], plan["cost"]["estimated_usd"]) == (
        "raw", retention, ROUTE, 0.00000268731)
    quote = plan["cost"]["estimated_usd"]
    assert plan["plan"]["passes"][0]["duration_seconds"] == 0.807
    sent = []

    def transport(request):
        sent.append(json.loads(request.body))
        return success()

    below = [*argv, "--max-cost", str(math.nextafter(quote, 0))]
    assert commands.plan_command(below, policy=policy, runner=tools, audio=io.BytesIO(AUDIO)) != 0
    refused = json.loads(capsys.readouterr().out)
    assert any("cost-ceiling-exceeded" in route["eligibility_reasons"]
               for route in refused["plan"]["passes"][0]["skipped"] if route["route"] == ROUTE)
    assert commands.run_command(below, policy=policy, runner=tools, audio=io.BytesIO(AUDIO),
                                http_transport=transport) != 0
    assert any(problem["code"] == "cost-ceiling-exceeded"
               for problem in json.loads(capsys.readouterr().out)["problems"])
    assert not sent
    tools.argv.clear()
    assert commands.run_command([*argv, "--max-cost", str(quote)], policy=policy, runner=tools, audio=io.BytesIO(AUDIO),
                                http_transport=transport) == 0
    result = json.loads(capsys.readouterr().out)
    assert (result["text"], result["route"], result["reported_model"], result["bundle"]) == (
        "Synthetic private text.", ROUTE, OPENROUTER_CHEAPEST.model, None)
    assert "text" in result["layers"] and result["cost"]["reported_usd"] == 0.000003
    assert result["cost"]["estimated_usd"] == quote
    assert result["plan"]["processing"] == "raw"
    payload, = sent
    assert payload["provider"]["zdr"] is True
    assert payload["input_audio"] == {"data": base64.b64encode(AUDIO).decode(), "format": "ogg"}
    assert not any(argv[0] == "ffmpeg" for argv in tools.argv)
    if retention == "receipt":
        ledger, = contents(isolated_process)
        assert ledger == Path("state/ai-transcribe/usage.jsonl")
        denied, success_row = [json.loads(line) for line in (isolated_process.root / ledger).read_text().splitlines()]
        assert denied["bytes_sent"] == 0
        assert success_row["outcome"] == "succeeded" and success_row["route"] == ROUTE
    else:
        assert contents(isolated_process) == set()
    assert not list((isolated_process.root / "tmp").iterdir())


def test_private_inputs_fail_and_cancel_without_writes(policy, source, isolated_process):
    """A refused upload and an interrupted human CLI call both release their scratch."""
    params = dict(policy=policy, runner=OggTools(duration=1))
    call = {"source.location": str(source), "routing.model": ROUTE, "output.retention": "none"}
    request = resolve(setup="dictation", call=call)
    result = engine.result("run", engine.execute(request, http_transport=lambda _: HTTPResponse(400, b"private"), **params))
    assert (result.status, result.route, result.bundle) == ("failed", ROUTE, None)

    def interrupted(_):
        raise KeyboardInterrupt

    assert cli.bare(["--setup", "dictation", "--retention", "none", "--model", ROUTE, "-"],
                    audio=io.BytesIO(AUDIO), http_transport=interrupted, **params) == 130
    for leaf in PRIVATE_DIRECTORIES.values():
        assert not list((isolated_process.root / leaf).iterdir())


def test_private_dispatch_obeys_authority_and_cumulative_cap(policy, source, isolated_process):
    """A foreign grant stops dispatch; an admitted first attempt consumes the retry allowance."""
    request = resolve(setup="dictation", call={"source.location": str(source), "routing.model": ROUTE,
                      "cloud.max_cost_usd": 0.000004, "output.retention": "none"})
    grants, sends = [], []

    class Authority:
        def __init__(self, deny):
            self.deny = deny

        def authorize(self, attempt):
            grants.append(attempt)
            target = OpaqueId.mint(IdKind.ATTEMPT) if self.deny and attempt.parent_id else attempt.id
            return DispatchGrant(target, "fixture", "synthetic-token")

    def transport(request):
        sends.append(request)
        return HTTPResponse(429, b'{"error":{"message":"Retry"}}', headers={"retry-after": "0"})

    options = dict(policy=policy, runner=OggTools(duration=1), http_transport=transport)
    outcome = engine.result("run", engine.execute(request, authority=Authority(True), **options))
    assert outcome.status == "unavailable" and not sends
    assert any(p.code.value == "authority-missing" for p in outcome.problems)
    parent, child = grants
    assert child.parent_id == parent.id and child.job_id == parent.job_id
    assert child.request["payload_bytes"] > len(AUDIO) and "payload_base64" not in child.request
    outcome = engine.result("run", engine.execute(request, authority=Authority(False), **options))
    assert len(sends) == 1 and len(grants) == 4
    assert any(p.code.value == "cost-ceiling-exceeded" for p in outcome.problems)
    assert contents(isolated_process) == set()


def test_receipt_appends_only_completed_measurements(policy, source, isolated_process):
    """Repeated and concurrent calls return text and append one whole allowlisted entry each."""
    request = resolve(setup="notes", call={"source.location": str(source), "routing.model": ROUTE, "regions.mode": "off"})
    payloads = []

    def transport(request):
        assert json.loads(request.body)["provider"]["zdr"] is True
        payloads.append(len(request.body))
        return success("untrusted model with embedded source or key", cost=None)

    def execute(_):
        return engine.result("run", engine.execute(request, setup="notes", policy=policy,
            runner=OggTools(duration=1), http_transport=transport))

    assert execute(0).text == "Synthetic private text."
    with ThreadPoolExecutor(max_workers=3) as threads:
        assert all(result.status == "succeeded" for result in threads.map(execute, range(3)))
    path, = contents(isolated_process)
    assert path == Path("state/ai-transcribe/usage.jsonl")
    lines = (isolated_process.root / path).read_text().splitlines()
    assert len(lines) == 4
    for line in lines:
        row = json.loads(line)
        assert set(row) == {"time", "surface", "setup", "outcome", "timings", "route", "audio_seconds",
                            "bytes_sent", "estimated_usd", "cloud_posts", "cloud_routes", "other_cloud_route", "route_basis", "reused"}
        assert (row["route"], row["audio_seconds"], row["bytes_sent"], row["outcome"]) == (ROUTE, 1.0, payloads[0], "succeeded")
        assert "Synthetic" not in line and source.name not in line and "untrusted" not in line
    assert not list((isolated_process.root / "tmp").iterdir())


def test_retention_defaults_and_conflicts_use_the_request_boundary(capsys, policy, source, monkeypatch):
    configure("[output]\ndir='/example'\n[custody]\nretain_source=true\n")
    preset = catalog.PRESETS["balanced"]
    monkeypatch.setitem(catalog.PRESETS, "balanced", replace(preset, candidates=(OPENROUTER_RELAY, OPENROUTER_CHEAPEST)))
    assert commands.setup_command(["show", "notes", "--json"]) == 0
    shown = json.loads(capsys.readouterr().out)["request"]
    assert (shown["output"]["retention"], shown["output"]["dir"], shown["regions"]["mode"],
            shown["routing"]["zdr"], shown["custody"]["retain_source"]) == ("receipt", None, "observe", True, False)
    args = [str(source), "--setup", "dictation", "--json"]
    assert commands.plan_command(args, policy=policy, runner=OggTools(duration=1)) == 0
    plan = json.loads(capsys.readouterr().out)["plan"]
    assert [entry["route"] for entry in plan["passes"][0]["routes"]] == [ROUTE]
    assert commands.run_command([*args, "--keep-source", "--bundle-dir", "/withheld"]) == 2
    refused = json.loads(capsys.readouterr().out)["problems"][0]
    assert all(option in refused["message"] for option in ("--keep-source", "--bundle-dir"))
    document = io.StringIO('{"output":{"retention":"evidence"}}')
    assert commands.plan_command([*args, "--request", "-"], stdin=document, policy=policy,
                                 runner=OggTools(duration=1)) == 0
    assert json.loads(capsys.readouterr().out)["plan"]["retention"] == "evidence"
