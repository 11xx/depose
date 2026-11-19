"""Caller-visible admission, pricing and evidence with scripted OpenRouter metadata."""
from dataclasses import replace
from datetime import date
import json
import os
from pathlib import Path
import subprocess
import sys
from threading import Event, Thread

import httpx
import pytest

from ai_transcribe import cli, commands, engine
from ai_transcribe.catalog import openrouter, presets, refresh
from ai_transcribe.cloud import HTTPResponse
from ai_transcribe.domain import ErrorCode, Processing, Sha256
from ai_transcribe.evidence import read_bytes, verify_bundle
from ai_transcribe.provider import provide
from support.catalog import OPENROUTER_RELAY, OPENROUTER_STEADY
from support.cloud import TransportTools
from support.provider_surface import records

FIRST = "future/plain-v1"
SECOND = "future/plain-v2"


def endpoints(model, rates, *, output="transcription", completion="0", endpoint_model=None):
    return json.dumps({"data": {
        "id": model,
        "architecture": {"input_modalities": ["audio"], "output_modalities": [output]},
        "endpoints": [{"tag": f"host-{index}", "model_id": endpoint_model or model,
                       "pricing": {"prompt": rate, "completion": completion, "discount": 0}}
                      for index, rate in enumerate(rates)],
    }}).encode()


def page(model, amount, *, extra=None, currency="USD", unit="per second"):
    def offer(name, price, unit):
        return (f'{{"@type":"Offer","priceCurrency":"USD","priceSpecification":'
                f'{{"@type":"UnitPriceSpecification","name":"{name}","price":{price},'
                f'"priceCurrency":"{currency}","unitText":"{unit}"}}}}')

    offers = [offer("Audio Seconds", amount, unit)]
    if extra is not None:
        offers.append(offer(*extra))
    return ('<script type="application/ld+json">'
            '{"@context":"https://schema.org","@type":"SoftwareApplication",'
            f'"url":"{openrouter.sources(model)[1]}","offers":[{",".join(offers)}]}}'
            '</script>').encode()


@pytest.fixture
def public(monkeypatch):
    answers = {}
    reads = []

    def quote_source(url, kind):
        reads.append((url, kind))
        return answers[url]

    monkeypatch.setattr(openrouter, "_read", quote_source)
    for model in (FIRST, SECOND):
        endpoint_url, page_url = openrouter.sources(model)
        answers[endpoint_url] = endpoints(model, ["0.001", "0.002"])
        answers[page_url] = page(model, "0.001")
    return answers, reads


def test_explicit_primary_and_also_pin_the_maximum_quote_through_retry_and_evidence(context, public):
    """Both exact IDs dispatch WAV and retain their highest public quote through a retry."""
    request, policy, store = context
    policy = replace(policy, as_of=date.today().isoformat())
    request = request.with_values({"routing.model": f"openrouter:{FIRST}", "routing.also": (SECOND,),
                                   "cloud.retry_base_seconds": 0})
    runner = TransportTools(duration=2)
    plan = engine.plan(request, policy=policy, runner=runner)
    assert plan.status == "planned" and plan.cost.estimated_usd == .008
    route = plan.plan["passes"][0]["routes"][0]
    assert route["price_evidence"]["public_quote"] == {
        "usd_per": "second", "endpoints": {"host-0": "0.001", "host-1": "0.002"}}
    assert route["price_evidence"]["sources"] == list(openrouter.sources(FIRST))

    uploads = []
    answers, reads = public
    reads.clear()

    def transport(request):
        payload = json.loads(request.body)
        uploads.append(payload)
        if len(uploads) == 1:
            # A retry must use the already planned quote even if the public price changes.
            answers[openrouter.sources(FIRST)[0]] = endpoints(FIRST, ["0.001", "0.05"])
            raise httpx.ConnectError("scripted connection failure")
        return HTTPResponse(200, b'{"text":"Example quote"}')

    result = provide(request, store=store, policy=policy, runner=runner, http_transport=transport)
    assert result.status.processing is Processing.SUCCEEDED
    assert [payload["model"] for payload in uploads] == [FIRST, FIRST, SECOND]
    assert uploads[0] == uploads[1]
    assert all(payload["input_audio"]["format"] == "wav" and "provider" not in payload for payload in uploads)
    assert [url for url, _ in reads] == [*openrouter.sources(FIRST), *openrouter.sources(SECOND)]
    bundle = Path(request["output.bundle_dir"])
    assert verify_bundle(bundle) == ()
    evidence = records(bundle)
    plans = {record.data["route"]: record for record in evidence if record.kind == "route-plan"}
    prices = [record.data for record in evidence if record.kind == "price-evidence"]
    assert len(prices) == 4
    for model in (FIRST, SECOND):
        planned = plans[f"openrouter:{model}"].data
        quote = planned["routes"][0]["route"]["price_evidence"]
        assert quote in prices
        assert quote["sources"] == list(openrouter.sources(model))
        snapshot = read_bytes(bundle / plans[f"openrouter:{model}"].references[0].path)
        assert str(Sha256.of(snapshot)) == planned["catalog_sha256"] == quote["catalog_sha256"]
        row = next(row for row in json.loads(snapshot)["cloud"] if row["model"] == model)
        assert row["public_quote"] == quote["public_quote"] and row["explicit_only"]
        dispatched, = (price for price in prices if "request_estimate_usd" in price and price["sources"] == quote["sources"])
        assert dispatched["public_quote"] == quote["public_quote"]
        assert dispatched["request_estimate_usd"] == .004


def test_exact_ids_share_the_job_ceiling_and_never_enter_automatic_selection(context, public):
    """A second individually affordable exact ID cannot spend the job's remaining budget twice."""
    request, policy, store = context
    policy = replace(policy, as_of=date.today().isoformat())
    runner = TransportTools(duration=2)
    automatic = engine.plan(request, policy=policy, runner=runner)
    assert not public[1]
    assert FIRST not in automatic.to_bytes().decode() and SECOND not in automatic.to_bytes().decode()

    request = request.with_values({"routing.model": FIRST, "routing.also": (SECOND,), "cloud.max_cost_usd": .006})
    plan = engine.plan(request, policy=policy, runner=runner)
    assert plan.cost.estimated_usd == .008
    assert [problem.code for problem in plan.problems] == [ErrorCode.COST_CEILING_EXCEEDED]
    uploaded = []
    result = provide(request, store=store, policy=policy, runner=runner,
                     http_transport=lambda payload: uploaded.append(json.loads(payload.body)["model"]) or
                     HTTPResponse(200, b'{"text":"Example first pass"}'))
    assert uploaded == [FIRST] and result.status.result_kind.value == "partial"
    assert any(problem.code is ErrorCode.COST_CEILING_EXCEEDED for problem in result.problems)
    public[1].clear()
    automatic = engine.plan(context[0], policy=policy, runner=runner)
    assert not public[1] and FIRST not in automatic.to_bytes().decode()


@pytest.mark.landing_cases("offline", "words", "zdr", "token", "text-model")
@pytest.mark.parametrize("mode", ["offline", "cloud-disabled", "words", "optional-feature", "zdr", "token", "ambiguous",
                                  "text-model", "wrong-id", "wrong-endpoint", "wrong-page", "disagree",
                                  "mixed", "duplicate", "currency", "unit", "visible-only"])
def test_exact_id_refusals_name_the_reason(context, public, mode):
    request, policy, _ = context
    answers, reads = public
    endpoint_url, page_url = openrouter.sources(FIRST)
    request = request.with_values({"routing.model": FIRST})
    options = {
        "offline": ({"routing.offline": True}, "disables"),
        "cloud-disabled": ({"routing.cloud": False}, "disables"),
        "words": ({"features.timestamps": "word"}, "only plain text"),
        "optional-feature": ({"features.sound_events": "optional"}, "only plain text"),
        "zdr": ({"routing.zdr": True}, "zero-data-retention"),
    }
    if mode in options:
        flags, reason = options[mode]
        request = request.with_values(flags)
        expected_reads = []
        code = ErrorCode.INVALID_REQUEST
    else:
        expected_reads = [endpoint_url]
        code = ErrorCode.COST_UNVERIFIABLE
        if mode == "token":
            answers[endpoint_url] = endpoints(FIRST, ["0.001"], completion="0.001")
            reason = "token-based"
        elif mode in ("text-model", "wrong-id", "wrong-endpoint"):
            answers[endpoint_url], reason = {
                "text-model": (endpoints(FIRST, ["0.001"], output="text"), "not an audio transcription route"),
                "wrong-id": (endpoints(SECOND, ["0.001"]), "different model ID"),
                "wrong-endpoint": (endpoints(FIRST, ["0.001"], endpoint_model=SECOND), "different endpoint model ID"),
            }[mode]
            code = ErrorCode.INVALID_REQUEST
        else:
            answers[page_url] = {
                "ambiguous": b"<p>$0.001 per token</p>",
                "wrong-page": page(SECOND, "0.001"),
                "disagree": page(FIRST, "0.500"),
                "mixed": page(FIRST, "0.001", extra=("Input Tokens", "0.001", "per token")),
                "duplicate": page(FIRST, "0.001", extra=("Audio Seconds", "0.002", "per second")),
                "currency": page(FIRST, "0.001", currency="EUR"),
                "unit": page(FIRST, "0.001", unit="per hour"),
                "visible-only": f"<code>{FIRST}</code> Modalities Price $0.001/second Released Audio /sec".encode(),
            }[mode]
            expected_reads.append(page_url)
            reason = "disagree" if mode == "disagree" else "does not corroborate"
    result = engine.plan(request, policy=replace(policy, as_of=date.today().isoformat()), runner=TransportTools(duration=2))
    assert [url for url, _ in reads] == expected_reads
    assert result.route is None
    problem, = result.problems
    assert problem.code is code and FIRST in problem.message and reason in problem.message


_CHILD = """
import json
import sys
from ai_transcribe import catalog, cli
from ai_transcribe.catalog import openrouter
from support.catalog import OPENROUTER_RELAY

catalog.PRESETS = {}
catalog.SPECIAL_CANDIDATES = {}
catalog.CATALOG_CANDIDATES = (OPENROUTER_RELAY,)
responses = json.load(sys.stdin)
openrouter._read = lambda url, kind: responses[url].encode()
sys.exit(cli.main(["model", "refresh"]))
"""


def test_model_refresh_is_visible_in_another_process_and_failed_refresh_keeps_the_quote(context, command_timeout, capsys):
    """A public duration refresh updates a stale row across processes; a token tariff cannot replace it."""
    request, policy, _ = context
    environment = {**os.environ, "PYTHONPATH": os.pathsep.join(str(Path(folder).resolve()) for folder in ("src", "tests"))}
    model = OPENROUTER_RELAY.model
    endpoint_url, page_url = openrouter.sources(model)
    argv = [request["source.location"], "--model", model, "--price-max-age-days", "0", "--json"]
    policy = replace(policy, as_of=date.today().isoformat())
    runner = TransportTools(duration=2)

    def command(responses):
        return subprocess.run([sys.executable, "-c", _CHILD], input=json.dumps(responses),
                              env=environment, timeout=command_timeout, text=True, capture_output=True, check=False)

    assert cli.main(["model"]) == 0 and "usage: ai-transcribe model" in capsys.readouterr().out
    assert commands.plan_command(argv, policy=policy, runner=runner) == 4
    problem, = json.loads(capsys.readouterr().out)["problems"]
    assert problem["code"] == "cost-unverifiable"
    assert "ai-transcribe model refresh" in problem["message"]
    success = command({endpoint_url: endpoints(model, ["0.001", "0.002"]).decode(), page_url: page(model, "1e-3").decode()})
    assert success.returncode == 0 and "rate updated" in success.stdout
    assert commands.plan_command(argv, policy=policy, runner=runner) == 0
    plan = json.loads(capsys.readouterr().out)
    price = plan["plan"]["passes"][0]["routes"][0]["price_evidence"]
    assert plan["cost"]["estimated_usd"] == .004 and price["sources"] == [endpoint_url, page_url]
    listing = next(line for line in presets.format_presets().splitlines() if line.split()[:1] == [model])
    assert "$120.00" in listing
    failed = command({endpoint_url: endpoints(model, ["0.003"], completion="0.004").decode()})
    assert failed.returncode == 1 and "token-based" in failed.stdout and "not refreshed" in failed.stdout
    assert commands.plan_command(argv, policy=policy, runner=runner) == 0
    kept = json.loads(capsys.readouterr().out)
    assert kept["plan"] == plan["plan"] and kept["cost"] == plan["cost"]


@pytest.mark.parametrize("retry", [False, True])
def test_curated_dispatch_rechecks_the_committed_overlay(context, public, retry):
    """A curated attempt records its admitted overlay quote and refuses a newer unaffordable rate."""
    request, policy, store = context
    model = OPENROUTER_RELAY.model
    policy = replace(policy, as_of=date.today().isoformat())
    request = request.with_values({"routing.model": f"openrouter:{model}", "regions.mode": "off",
                                   "cloud.retry_base_seconds": 0, "cloud.max_cost_usd": .2})

    def observe(rate, second):
        quote = openrouter.PublicPrice(f"{policy.as_of}T12:00:{second:02d}+00:00", "second", {"relay": rate})
        refresh._merge({model: quote}, {model: OPENROUTER_RELAY})

    def progress(stage, **details):
        if stage == "chunk" and details["chunk"] == 1:
            observe("0.001", 0)

    uploads = []

    def send(payload):
        uploads.append(json.loads(payload.body)["model"])
        observe("0.01", len(uploads))
        if retry:
            raise httpx.ConnectError("scripted connection failure")
        return HTTPResponse(200, b'{"text":"Example"}')

    result = provide(request, store=store, policy=policy, runner=TransportTools(duration=121),
                     progress=progress, http_transport=send)
    assert uploads == [model] and not public[1]
    assert any(problem.code is ErrorCode.COST_CEILING_EXCEEDED for problem in result.problems)
    bundle = Path(request["output.bundle_dir"])
    assert verify_bundle(bundle) == ()
    evidence = records(bundle)
    dispatched, = (item for item in evidence if item.kind == "cloud-request")
    referenced_paths = {ref.path for ref in dispatched.references}
    admitted, = (item for item in evidence if item.kind == "price-evidence"
                 and f"records/{item.id}.json" in referenced_paths)
    assert admitted.data["public_quote"] == {"usd_per": "second", "endpoints": {"relay": "0.001"}}
    snapshot, = admitted.references
    snapshot_bytes = read_bytes(bundle / snapshot.path)
    assert str(Sha256.of(snapshot_bytes)) == admitted.data["catalog_sha256"]
    admitted_row = next(row for row in json.loads(snapshot_bytes)["cloud"] if row["model"] == model)
    assert admitted_row["public_quote"] == admitted.data["public_quote"]
    assert dispatched.data["estimated_cost_usd"] == admitted.data["request_estimate_usd"]


def test_model_dispatch_scrubs_the_key_before_delegating(monkeypatch):
    def model_main(argv):
        assert argv == ["refresh"]
        assert "AI_TRANSCRIBE_OPENROUTER_API_KEY" not in os.environ
        return 1

    monkeypatch.setenv("AI_TRANSCRIBE_OPENROUTER_API_KEY", "example-one-off-key")
    monkeypatch.setattr(refresh, "main", model_main)
    assert cli.main(["model", "refresh"]) == 1


def test_overlapping_refresh_does_not_replace_a_newer_quote_or_drop_a_disjoint_update(monkeypatch):
    """An earlier fetch may finish last, but a newer read wins for overlapping routes."""
    monkeypatch.setattr(refresh, "cloud_candidates", lambda: (OPENROUTER_RELAY, OPENROUTER_STEADY))
    waiting, release = Event(), Event()
    failures = []

    def price(model):
        if model == OPENROUTER_STEADY.model:
            if not (waiting.is_set() and not release.is_set()):
                raise openrouter.PriceUnavailable("scripted unavailable")
            return openrouter.PublicPrice("2026-11-18T00:00:00+00:00", "second", {"host": "0.001"})
        if not waiting.is_set():
            waiting.set()
            assert release.wait(3)
            return openrouter.PublicPrice("2026-11-18T00:00:00+00:00", "second", {"host": "0.002"})
        return openrouter.PublicPrice("2026-11-18T00:00:01+00:00", "second", {"host": "0.003"})

    def older():
        try:
            assert refresh.main(["refresh"]) == 0
        except Exception as exc:
            failures.append(exc)

    monkeypatch.setattr(openrouter, "quote", price)
    thread = Thread(target=older)
    thread.start()
    try:
        assert waiting.wait(3)
        assert refresh.main(["refresh"]) == 0
    finally:
        release.set()
        thread.join(3)
    assert not thread.is_alive() and not failures
    relay, steady = refresh.effective_rows((OPENROUTER_RELAY, OPENROUTER_STEADY))
    assert relay.usd_per_1000min == 180 and steady.usd_per_1000min == 60


def test_public_metadata_has_no_credentials_redirects_or_oversize_body(monkeypatch):
    """The metadata transport stays on the generated public URL and bounds accepted bytes."""
    class Body(httpx.SyncByteStream):
        def __iter__(self):
            yield b"x" * 8
            yield b"y" * 8

    original = httpx.Client
    url, page_url = openrouter.sources(FIRST)
    requests = []
    replies = [httpx.Response(302, headers={"Location": page_url}),
               httpx.Response(200, stream=Body()), httpx.Response(200, stream=Body())]

    def server(request):
        requests.append(request)
        return replies.pop(0)

    def client(**options):
        assert options["trust_env"] is False
        assert options["timeout"] > 0
        return original(**options, transport=httpx.MockTransport(server))

    monkeypatch.setattr(openrouter.httpx, "Client", client)
    monkeypatch.setattr(openrouter, "_LIMIT", 12)
    with pytest.raises(openrouter.PriceUnavailable, match="HTTP 302"):
        openrouter._read(url, "application/json")
    with pytest.raises(openrouter.PriceUnavailable, match="time or size limit"):
        openrouter._read(url, "application/json")
    times = iter((0, 7, 7, 7))
    monkeypatch.setattr(openrouter, "_LIMIT", 32)
    monkeypatch.setattr(openrouter, "monotonic", lambda: next(times))
    with pytest.raises(openrouter.PriceUnavailable, match="time or size limit"):
        openrouter._read(url, "application/json")
    assert [str(request.url) for request in requests] == [url, url, url]
    assert all(request.method == "GET" and not {"authorization", "cookie"} & set(request.headers) for request in requests)
