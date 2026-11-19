"""Usage claims at the command, callable and stored-job boundaries."""
import io
import json
import subprocess
import sys
import tarfile
from dataclasses import replace
from datetime import date

import pytest

from depose import cli, commands, engine, everyday, surface
from depose.catalog import openrouter
from depose.cloud import HTTPResponse
from depose.domain import EvidenceManifest, IdKind, OpaqueId, Processing, ResultKind
from depose.evidence import read_bytes
from depose.jobs import AttemptOutcome
from depose.setups import resolve
from support import FIXTURES
from support.catalog import OPENROUTER_CHEAPEST
from support.cloud import TransportTools
from support.media_stages import FakeTools
from test_catalog_frontier import FIRST, SECOND, endpoints, public as public


ROUTE = f"openrouter:{OPENROUTER_CHEAPEST.model}"
AUDIO = b"synthetic audio only"


@pytest.fixture
def source(tmp_path):
    path = tmp_path / "private-name.webm"
    path.write_bytes(AUDIO)
    return path


@pytest.fixture
def ledger(isolated_process):
    return isolated_process.root / "state" / "depose" / "usage.jsonl"


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_usage_enrichment_allows_new_receipts_outside_the_report_snapshot(ledger, monkeypatch):
    import fcntl
    from depose.pipeline import usage
    from depose.usage_report import report

    row = {"time": "2026-01-01T00:00:00+00:00", "route": ROUTE}
    usage._append(row)
    enrich = usage._enriched_rows

    def append_during_report(lines, metadata):
        with ledger.open("rb") as reader:
            fcntl.flock(reader, fcntl.LOCK_EX | fcntl.LOCK_NB)
        usage._append(row)
        yield from enrich(lines, metadata)

    monkeypatch.setattr(usage, "_enriched_rows", append_during_report)
    assert report("route", None, None, {})["groups"][0]["calls"] == 1
    assert len(rows(ledger)) == 2


def test_usage_counts_malformed_dictation_receipt_and_keeps_valid_calls(ledger):
    from depose.pipeline import usage
    from depose.usage_report import report

    usage._append({"time": "2026-01-01T00:00:00+00:00", "route": ROUTE})
    with ledger.open("ab") as stream:
        stream.write(b'{"dictation_receipt":}\n')
    result = report("route", None, None, {})
    assert result["invalid_rows"] == result["groups"][0]["calls"] == 1


def reading(model=OPENROUTER_CHEAPEST.model, *, cost=0.001):
    return HTTPResponse(200, json.dumps({"text": "Synthetic text.", "model": model, "language": "en",
                                        "usage": {"cost": cost}}).encode())


def test_notes_file_and_stdin_reading_and_tag(policy, source, ledger, capsys):
    """Rejects text-only metadata, missing attribution and one receipt per stage or per rendering."""
    sent = []

    def transport(payload):
        assert json.loads(payload.body)["provider"]["zdr"] is True
        sent.append(len(payload.body))
        return reading()

    opts = ["--setup", "notes", "--regions", "off", "--model", ROUTE]
    seams = dict(policy=policy, runner=TransportTools(duration=1), http_transport=transport)
    assert commands.run_command([str(source), *opts], **seams) == 0
    assert capsys.readouterr().out == "Synthetic text.\n"
    assert commands.run_command(["-", *opts, "--no-zdr", "--caller-tag", "tray", "--json"],
                                audio=io.BytesIO(AUDIO), **seams) == 0
    result = json.loads(capsys.readouterr().out)
    assert (result["requested_route"], result["route"], result["language"], result["duration_seconds"]) == (
        ROUTE, ROUTE, "en", 1)
    assert not result["partial"] and result["segments"][0]["text"].strip() == "Synthetic text."
    assert result["cost"]["reported_usd"] == 0.001 and result["timings"]["total"] > 0
    first, second = rows(ledger)
    assert "caller_tag" not in first and second["caller_tag"] == "tray"
    assert second["timings"] == result["timings"]
    assert [item["bytes_sent"] for item in (first, second)] == sent
    assert "Synthetic text" not in ledger.read_text() and source.name not in ledger.read_text()


@pytest.mark.parametrize("prefix", [[], ["run"]], ids=["bare", "run"])
def test_missing_local_source_reports_zero_without_an_export(prefix, tmp_path, ledger, command_timeout):
    """A refusal before dispatch reports the same zero spend as the usage row in both views."""
    output = tmp_path / "exports"
    args = [*prefix, str(tmp_path / "absent.wav"), "--backend", "fixture", "--output-dir", str(output)]

    def invoke(*options):
        result = subprocess.run([sys.executable, "-m", "depose", *args, *options],
                                capture_output=True, text=True, timeout=command_timeout)
        assert result.returncode == 2, (result.stdout, result.stderr)
        return result

    machine = json.loads(invoke("--json").stdout)
    human = invoke()
    expected = {"estimated_usd": 0, "reported_usd": 0}
    assert machine["status"] == "refused" and not machine.get("export_path") and not output.exists()
    assert not human.stdout and "invalid-request" in human.stderr
    assert len(receipts := rows(ledger)) == 2
    assert all(row["outcome"] == "refused" and row["cloud_posts"] == 0
               and {key: row[key] for key in expected} == expected for row in receipts)
    assert machine["cost"] == expected
    assert "Cost: estimated $0.000000; reported $0.000000" in human.stderr


@pytest.mark.parametrize("reported,cancelled", [(0.001, False), (None, True)], ids=["known-failed", "unknown-cancelled"])
def test_export_fault_preserves_attempted_spend(policy, source, ledger, tmp_path, monkeypatch, capsys, reported, cancelled):
    """A failure after an actual adapter POST keeps its observed estimate and any reported charge."""
    posted = []

    def transport(payload):
        posted.append(payload)
        return reading(cost=reported)

    def fail_export(*args, **kwargs):
        assert len(posted) == 1
        if cancelled:
            raise KeyboardInterrupt
        raise OSError("synthetic export fault")

    monkeypatch.setattr(everyday, "_render", fail_export)
    code = commands.run_command([str(source), "--setup", "cli", "--regions", "off", "--model", ROUTE,
                                 "--output-dir", str(tmp_path / "exports"), "--json"],
                                policy=policy, runner=TransportTools(duration=1), http_transport=transport)
    result = json.loads(capsys.readouterr().out)
    receipt, = rows(ledger)
    assert len(posted) == receipt["cloud_posts"] == 1
    assert code == (130 if cancelled else 1)
    assert result["status"] == receipt["outcome"] == ("cancelled" if cancelled else "failed")
    assert not result.get("export_path")
    assert receipt["estimated_usd"] > 0 and receipt.get("reported_usd") == reported
    assert result["cost"] == {"estimated_usd": receipt["estimated_usd"], "reported_usd": reported}


def test_failure_retry_and_interruption_preserve_missing_observations(policy, source, ledger):
    """Rejects counting attempted-but-unconfirmed bytes or treating missing cost as zero."""
    request = resolve(setup="notes", call={"source.location": str(source), "routing.model": ROUTE,
        "regions.mode": "off", "cloud.retry_base_seconds": 0.0})
    sent = []
    responses = iter([HTTPResponse(429, b'{"error":{"message":"retry"}}', headers={"retry-after": "0"}), reading()])

    def retry(payload):
        sent.append(len(payload.body))
        return next(responses)

    def interrupt(_):
        raise KeyboardInterrupt

    def run(transport, request=request):
        return engine.result("run", engine.execute(request, policy=policy, runner=TransportTools(duration=1),
                                                   http_transport=transport))

    assert run(retry).status == "succeeded"
    assert run(interrupt).status == "cancelled"
    assert run(lambda _: pytest.fail("missing source dispatched"),
               request.with_values({"source.location": None})).status == "refused"
    assert run(lambda _: HTTPResponse(400, b"synthetic diagnostics")).status == "failed"
    success, cancelled, refused, failed = rows(ledger)
    assert success["cloud_posts"] == len(sent) == 2 and success["bytes_sent"] == sum(sent)
    assert "reported_usd" not in success
    assert cancelled["outcome"] == "cancelled" and cancelled["cloud_posts"] == 1
    assert "bytes_sent" not in cancelled and "reported_usd" not in cancelled
    assert refused["outcome"] == "refused"
    assert (refused["bytes_sent"], refused["estimated_usd"], refused["reported_usd"]) == (0, 0, 0)
    assert failed["outcome"] == "failed" and failed["bytes_sent"] > 0
    assert "reported_usd" not in failed and "synthetic diagnostics" not in ledger.read_text()


def test_queued_stored_and_reused_provide(context, ledger):
    """Rejects usage on queueing or inspection, double-accounting provide/run, and replaying an old charge."""
    base, policy, store = context
    request = resolve(setup="evidence", call={**base, "routing.model": ROUTE, "regions.mode": "off"})
    posted = []

    def transport(payload):
        posted.append(len(payload.body))
        return reading()

    options = dict(store=store, policy=policy, runner=FakeTools(duration=1), http_transport=transport)
    queued = surface.provide(request, wait=False, operation_key="one-evidence", **options)
    assert surface.job_status(queued.job_id, store=store).status.processing is Processing.NOT_RUN
    assert not ledger.exists()
    first = surface.run(queued.job_id, **options)
    replay = surface.provide(request, operation_key="one-evidence", **options)
    assert first.status.processing is replay.status.processing is Processing.SUCCEEDED
    surface.job_result(queued.job_id, store=store)
    initial, cached = rows(ledger)
    assert len(posted) == 1
    assert (initial["surface"], initial["setup"], initial["bytes_sent"], initial["reported_usd"]) == (
        "job run", "evidence", posted[0], 0.001)
    assert (cached["surface"], cached["reused"], cached["bytes_sent"], cached["reported_usd"]) == ("provide", True, 0, 0)
    assert cached["route"] == ROUTE and cached["audio_seconds"] == 1


def test_exact_id_usage_follows_admitted_posts_and_verified_primary_reading(
        context, public, ledger, capsys, monkeypatch):
    """Reports corroborated exact IDs and keeps a second dispatch or mismatched model out of primary rates."""
    request, policy, store = context
    routes = [f"openrouter:{model}" for model in (FIRST, SECOND)]
    args = [request["source.location"], "--regions", "off", "--model", routes[0], "--json"]
    posted = []
    diagnostics = "fake-provider/private-diagnostic"

    def transport(payload):
        posted.append(json.loads(payload.body)["model"])
        return reading(diagnostics if len(posted) == 2 else FIRST)

    seams = dict(store=store, policy=replace(policy, as_of=date.today().isoformat()),
                 runner=TransportTools(duration=2), http_transport=transport)
    for observed in (FIRST, diagnostics):
        assert commands.run_command([*args, "--retention", "receipt"], **seams) == 0
        reading_result = json.loads(capsys.readouterr().out)
        assert reading_result["route"] == routes[0] and reading_result["reported_model"] == observed

    result_args = [*args, "--retention", "evidence", "--also", SECOND,
                   "--bundle-dir", request["output.bundle_dir"]]
    assert commands.run_command(result_args, **seams) == 0
    result = json.loads(capsys.readouterr().out)
    job = result["bundle"]["job_id"]
    assert len(rows(ledger)) == 3
    before = ledger.read_bytes()
    surface.job_status(job, store=store)
    surface.job_result(job, store=store)
    assert ledger.read_bytes() == before

    def unexpected(*args, **kwargs):
        pytest.fail("usage or replay consulted the network")

    answers, _ = public
    with monkeypatch.context() as patch:
        patch.setattr(openrouter, "_read", unexpected)
        replay = surface.run(job, store=store, http_transport=unexpected)
        assert replay.status.processing is Processing.SUCCEEDED
        before_report = ledger.read_bytes()
        assert cli.main(["usage", "--by", "model", "--model", FIRST, "--json"]) == 0
        group, = json.loads(capsys.readouterr().out)["groups"]
        assert group["calls"] == 3 and group["reused_calls"] == 1
        assert group["reported_usd_per_audio_hour"] == {"value": 1.8, "calls": 1, "audio_seconds": 2}
        assert ledger.read_bytes() == before_report

    answers[openrouter.sources(FIRST)[0]] = endpoints(SECOND, ["0.001"])
    assert commands.run_command([*args, "--retention", "receipt"], **{**seams, "http_transport": unexpected}) != 0
    capsys.readouterr()
    plain, mismatch, multi, cached, refused = rows(ledger)
    assert posted == [FIRST, FIRST, FIRST, SECOND]
    assert all(row["route"] == routes[0] for row in (plain, mismatch, multi, cached))
    assert all(row["reported_model"] == FIRST for row in (plain, multi, cached))
    assert plain["cloud_routes"] == routes[:1] and not plain["other_cloud_route"]
    assert mismatch["cloud_routes"] == routes[:1] and "reported_model" not in mismatch
    assert multi["cloud_routes"] == routes and multi["other_cloud_route"] and multi["reported_usd"] == .002
    assert cached["reused"] and cached["cloud_routes"] == [] and cached["audio_seconds"] == 2
    assert all(cached[key] == 0 for key in ("cloud_posts", "bytes_sent", "estimated_usd", "reported_usd"))
    assert refused["cloud_posts"] == 0 and "route" not in refused and "reported_model" not in refused
    assert diagnostics not in ledger.read_text()


@pytest.mark.parametrize("processing", [Processing.SUCCEEDED, Processing.CANCELLED])
def test_job_run_accounts_for_verified_checkpoint_without_redispatch(context, ledger, monkeypatch, tmp_path, processing):
    """Running a verified checkpoint records its reuse, even when the archived run was interrupted."""
    _, _, store = context
    with tarfile.open(FIXTURES / "checkpoint-6c685d7.tar.gz") as archive:
        archive.extractall(tmp_path, filter="data")
    snapshot = json.loads((tmp_path / "snapshot.json").read_text())
    job = OpaqueId.parse(snapshot["current"]["job_id"])
    saved = dict(snapshot["submission"], bundle_dir=str(tmp_path / "evidence"))
    mint = OpaqueId.mint
    with monkeypatch.context() as patch:
        patch.setattr(OpaqueId, "mint", lambda kind: job if kind is IdKind.JOB else mint(kind))
        assert store.submit(saved).job_id == job
    outcome = AttemptOutcome.from_dict(snapshot["outcome"])
    if processing is Processing.CANCELLED:
        path = tmp_path / "evidence" / "manifest.json"
        manifest = EvidenceManifest.from_bytes(read_bytes(path))
        status = replace(manifest.status, processing=processing, result_kind=ResultKind.PARTIAL)
        path.write_bytes(replace(manifest, status=status).to_bytes())
        outcome = replace(outcome, status=status)
    store.dispatch(job, route="provider-pipeline", request=saved, executor=lambda _: outcome)

    def redispatch(*args, **kwargs):
        pytest.fail("completed job redispatched")

    surface.job_status(job, store=store)
    verified = surface.job_result(job, store=store)
    assert not ledger.exists()
    replay = surface.run(job, store=store, worker=redispatch, http_transport=redispatch)
    assert replay.status.processing is processing
    assert replay.data["manifest_sha256"] == verified.data["manifest_sha256"]
    row, = rows(ledger)
    assert row["surface"] == "job run" and row["outcome"] == processing.value and row["reused"]
    assert row["route"] == "local:faster-whisper:cpu:large-v3"
    assert row["reported_model"] == "large-v3" and row["audio_seconds"] == 1
    assert all(row[key] == 0 for key in ("cloud_posts", "bytes_sent", "estimated_usd", "reported_usd"))
    assert "setup" not in row and "caller_tag" not in row


def test_everyday_reuse_and_render_only(context, ledger, tmp_path, capsys):
    """A new tag labels the current call and leaves the completed evidence reusable."""
    request, policy, store = context
    request = request.with_values({"output.bundle_dir": None, "output.dir": str(tmp_path / "exports"),
                                   "routing.model": ROUTE, "regions.mode": "off"})
    posted = []

    def transport(payload):
        posted.append(len(payload.body))
        return reading()

    options = dict(store=store, policy=policy, runner=FakeTools(duration=1), http_transport=transport)
    first = everyday.transcribe(request, **options)
    second = engine.execute(request.with_values({"output.caller_tag": "tray"}), **options)
    result = engine.result("run", second)
    assert result.reused and first.bundle == second.bundle and result.cost.reported_usd == 0
    assert result.text == "Synthetic text." and len(posted) == 1
    assert cli.main(["evidence", "export", str(second.bundle), "--output-dir", request["output.dir"]]) == 0
    capsys.readouterr()
    initial, cached = rows(ledger)
    assert (initial["surface"], cached["surface"], cached["reused"]) == ("everyday", "run", True)
    assert "caller_tag" not in initial and cached["caller_tag"] == "tray"


def test_multi_pass_call_keeps_primary_attribution_and_total_spend(context, ledger, capsys):
    """Rejects pricing extra paid passes as though the reading's route supplied all of them."""
    request, policy, store = context
    primary, extra = "openrouter:microsoft/mai-transcribe-2", "openai:example-plain"
    request = request.with_values({"routing.for": "technical", "routing.backend": "openrouter",
                                   "routing.also": (extra,), "regions.mode": "off"})
    replies = iter([reading("microsoft/mai-transcribe-2", cost=0.001), reading("example-plain", cost=0.002)])
    result = engine.result("run", engine.execute(request, store=store, policy=policy, runner=FakeTools(duration=1),
                           http_transport=lambda _: next(replies)))
    assert result.route == primary and result.reported_model == "microsoft/mai-transcribe-2"
    row, = rows(ledger)
    assert row["route"] == primary and row["other_cloud_route"] is True
    assert row["cloud_routes"] == [extra, primary] and row["cloud_posts"] == 2
    assert result.cost.reported_usd == row["reported_usd"] == 0.003
    assert cli.main(["usage", "--by", "route", "--json"]) == 0
    group, = json.loads(capsys.readouterr().out)["groups"]
    assert group["key"] == primary and group["route_attribution_excluded"] == 1
    assert group["reported_usd_per_audio_hour"]["value"] is None


def test_usage_groups_and_filters_a_known_new_and_legacy_ledger(ledger, capsys):
    """The known-only numerator and paired audio denominator include legitimate zeros."""
    ledger.parent.mkdir()
    old = dict(time="2026-11-01T00:00:00Z", surface="run", route="openrouter:example/r",
               setup="notes", outcome="succeeded", audio_seconds=60, bytes_sent=100,
               reported_usd=0.03, timings={"total": 3})
    tagged = dict(old, caller_tag="tray", other_cloud_route=False, cloud_posts=1)
    missing = dict(tagged, time="2026-11-02T01:00:00+01:00", audio_seconds=120, reported_usd=None)
    zero = dict(tagged, time="2026-11-03T00:00:00Z", audio_seconds=60, reported_usd=0)
    reused = dict(tagged, time="2026-11-04T00:00:00Z", audio_seconds=900, reported_usd=0, reused=True)
    excluded = dict(tagged, time="2026-12-01T00:00:00Z", reported_usd=9)
    ledger.write_text("".join(json.dumps(row) + "\n" for row in (old, tagged, missing, zero, reused, excluded)))
    ledger.chmod(0o600)
    before = ledger.read_bytes()
    for grouping, count in (("setup", 5), ("route", 5), ("caller", 4)):
        assert cli.main(["usage", "--by", grouping, "--since", "2026-11-01", "--until", "2026-12-01", "--json"]) == 0
        groups = json.loads(capsys.readouterr().out)["groups"]
        group = groups[0]
        assert group["calls"] == count and group["reused_calls"] == 1
        assert group["call_totals"]["reported_usd"]["missing_calls"] == 1
    assert cli.main(["usage", "--by", "caller", "--caller", "tray", "--setup", "notes", "--route", old["route"],
                     "--since", "2026-11-01", "--until", "2026-12-01", "--json"]) == 0
    group, = json.loads(capsys.readouterr().out)["groups"]
    assert group["call_totals"]["reported_usd"] == {"sum": 0.03, "known_calls": 3, "missing_calls": 1}
    assert group["reported_usd_per_audio_hour"] == {"value": 0.9, "calls": 2, "audio_seconds": 120}
    assert group["wall_seconds_per_audio_second"] == {"value": 0.0375, "calls": 3, "audio_seconds": 240}
    assert group["call_totals"]["provider_inference_seconds"]["missing_calls"] == 4
    assert ledger.read_bytes() == before


@pytest.mark.parametrize("input_mode", ["file", "stdin"])
def test_dictation_defaults_to_one_receipt_with_separate_provider_time(
        input_mode, policy, source, ledger, isolated_process, capsys, isolated_lookup_clock):
    """Default dictation accounts for one raw ZDR upload. Explicit none leaves the private roots unchanged."""
    from support.cloud_generation import DATED_MODEL, Transport, metadata

    route = "openrouter:microsoft/mai-transcribe-2"
    source.write_bytes(b"OggS" + AUDIO)

    class OggTools(TransportTools):
        def __call__(self, argv):
            result = super().__call__(argv)
            result.stdout = result.stdout.replace(b"matroska,webm", b"ogg")
            return result

    def args():
        return [str(source) if input_mode == "file" else "-", "--setup", "dictation", "--model", route, "--json"]

    def invoke(retention):
        body = HTTPResponse(200, b'{"text":"Short example."}', headers={"x-generation-id": "gen-unit"})
        transport = Transport([body], lookup=lambda identifier: metadata(identifier, cost=0.001, generation_time=80))

        def post(payload):
            from base64 import b64decode
            document = json.loads(payload.body)
            assert document["provider"]["zdr"] is True
            assert b64decode(document["input_audio"]["data"]) == source.read_bytes()
            return transport(payload)

        post.generation = transport.generation
        tools = OggTools(duration=1)
        assert commands.run_command([*args(), *retention], audio=io.BytesIO(source.read_bytes()),
                                    runner=tools, policy=policy, http_transport=post) == 0
        result = json.loads(capsys.readouterr().out)
        assert transport.events == [("transcription", "openrouter"), ("lookup", "gen-unit")]
        assert not any(argv[0] == "ffmpeg" for argv in tools.argv)
        return result

    result = invoke([])
    assert result["plan"]["retention"] == "receipt" and result["plan"]["processing"] == "raw"
    assert result["reported_model"] == DATED_MODEL and result["provider_inference_seconds"] == 0.08
    assert result["timings"]["total"] > 0 and result["bundle"] is None
    row, = rows(ledger)
    assert row["setup"] == "dictation" and row["route"] == route and row["reported_model"] == DATED_MODEL
    assert row["provider_inference_seconds"] == 0.08 and row["timings"] == result["timings"]

    def snapshot():
        return {path.relative_to(isolated_process.root): path.read_bytes() if path.is_file() else None
                for path in isolated_process.root.rglob("*")}

    before = snapshot()
    assert [key for key, value in before.items() if value is not None] == [ledger.relative_to(isolated_process.root)]
    opted_out = invoke(["--retention", "none"])
    assert opted_out["plan"]["retention"] == "none" and opted_out["cost"] == result["cost"]
    assert snapshot() == before
    assert cli.main(["usage", "--by", "model", "--setup", "dictation", "--route", route, "--json"]) == 0
    group, = json.loads(capsys.readouterr().out)["groups"]
    assert group["key"] == DATED_MODEL
    assert group["provider_seconds_per_audio_second"] == {"value": 0.08, "calls": 1, "audio_seconds": 1}
    assert group["wall_seconds_per_audio_second"]["value"] == result["timings"]["total"]
    assert snapshot() == before


def test_reused_generation_id_keeps_call_charge_unknown(context, ledger, isolated_lookup_clock):
    """A provider identifier repeated across two POSTs cannot establish two independent charges."""
    from support.cloud_generation import Transport, metadata

    request, policy, store = context
    request = request.with_values({"routing.model": "openrouter:microsoft/mai-transcribe-2",
                                  "routing.also": (ROUTE,), "regions.mode": "off"})
    responses = [HTTPResponse(200, b'{"text":"Example","usage":{"cost":0.001}}',
                              headers={"x-generation-id": "gen-repeated"})] * 2
    transport = Transport(responses, lookup=lambda identifier: metadata(identifier, cost=0.001, generation_time=80))
    result = engine.result("run", engine.execute(request, store=store, policy=policy, runner=FakeTools(duration=1),
                                               http_transport=transport))
    assert result.status == "succeeded" and result.cost.reported_usd is None
    assert result.provider_inference_seconds is None
    row, = rows(ledger)
    assert row["cloud_posts"] == 2 and "reported_usd" not in row and "provider_inference_seconds" not in row
