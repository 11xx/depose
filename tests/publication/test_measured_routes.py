"""Caller-visible qualifications and price decisions from the November synthetic corpus."""
import json
import math
import subprocess
from dataclasses import replace
from fractions import Fraction
from pathlib import Path

import pytest

from ai_transcribe import catalog, commands, engine
from ai_transcribe.adapters.openrouter import OPENROUTER
from ai_transcribe.adapters.openrouter_timing import wire_contract
from ai_transcribe.catalog.openrouter import PublicPrice
from ai_transcribe.cloud import HTTPResponse
from ai_transcribe.domain import Processing, cost_upper_bound
from ai_transcribe.provider import provide
from ai_transcribe.setups import resolve
from support import FIXTURES
from support.cloud import TransportTools
from support.cloud_generation import Transport, metadata
from support.provider_surface import records
from support.settings import configure

pytestmark = pytest.mark.production_catalog

MAI = "openrouter:microsoft/mai-transcribe-2"
GROK = "openrouter:x-ai/grok-stt-2.0"
SCRIBE = "openrouter:elevenlabs/scribe-v2"
DIRECT = "elevenlabs:scribe_v3"
VOXTRAL = "openrouter:mistralai/voxtral-mini-transcribe-3-0"
CREDENTIALS = dict.fromkeys(("openrouter", "openai", "elevenlabs"), True)


def public_plan(context, capsys, *args, duration=8):
    request, policy, _ = context
    code = commands.plan_command([request["source.location"], "--prefer", "cloud", "--json", *args],
        policy=replace(policy, as_of="2026-11-19", credentials=CREDENTIALS),
        runner=TransportTools(duration=duration))
    data = json.loads(capsys.readouterr().out)
    return code, data, [route["route"] for reading in (data.get("plan") or {}).get("passes", ())
                        for route in reading["routes"]]


def test_public_plans_park_direct_and_keep_explicit_choices(context, capsys):
    """Automatic plans never select direct Scribe even when every credential resolves."""
    for name in ("cli", "evidence", "notes", "dictation"):
        code, _, routes = public_plan(context, capsys, "--setup", name)
        assert code == 0 and routes == ([MAI, SCRIBE] if name in ("notes", "dictation") else [MAI, GROK, SCRIBE])
    for name in catalog.PRESETS:
        code, _, routes = public_plan(context, capsys, "--preset", name)
        assert code == 0 and routes and DIRECT not in routes
    for name, route in catalog.use_case_routes().items():
        code, _, routes = public_plan(context, capsys, "--for", name)
        assert code == 0 and routes == [route] and DIRECT not in routes
    code, _, routes = public_plan(context, capsys, "--layer", "words=require")
    assert code == 0 and routes and DIRECT not in routes
    code, _, routes = public_plan(context, capsys, "--backend", "elevenlabs")
    assert code != 0 and not routes
    code, _, routes = public_plan(context, capsys, "--model", DIRECT)
    assert code == 0 and routes == [DIRECT]
    for flag in (("--zdr",), ("--max-cost", "0"), ("--no-cloud",)):
        code, _, routes = public_plan(context, capsys, "--model", DIRECT, *flag)
        assert code != 0 and not routes
    configure('[setups.notes.routing]\nbackend = "local"\nfallback = false\n')
    code, _, routes = public_plan(context, capsys, "--setup", "notes")
    assert code != 0 and not routes


@pytest.mark.parametrize("case, flags, detail", [
    ("grok-words", ("--timestamps", "word"), "word"),
    ("gemini-words", ("--timestamps", "word"), "word"),
    ("voxtral-mini-segments", ("--timestamps", "segment"), "segment"),
    ("voxtral-small-segments", ("--timestamps", "segment"), "segment"),
    ("mai-speakers", ("--speakers",), "speakers"),
    ("scribe-v2-speakers", ("--speakers",), "speakers"),
    ("scribe-v2-clean", ("--text-policy", "clean"), "clean"),
])
def test_public_plan_and_run_preserve_the_qualified_shape(context, capsys, case, flags, detail, isolated_lookup_clock):
    fixture = json.loads((FIXTURES / "cloud" / "2026-11-19" / f"{case}.json").read_bytes())
    route = "openrouter:" + fixture["requested_model"]
    code, _, routes = public_plan(context, capsys, "--model", route, *flags, duration=fixture["audio_seconds"])
    assert code == 0 and routes == [route]
    request, policy, store = context
    options = {"features.timestamps": detail} if detail in ("word", "segment") else (
        {"features.speakers": "require"} if detail == "speakers" else {"features.text_policy": "clean"})
    request = request.with_values({"routing.model": route, **options})
    payloads = []
    generation = fixture["generation"]

    class Measured(Transport):
        def __call__(self, wire):
            body = json.loads(wire.body)
            payloads.append({key: value for key, value in body.items()
                             if key not in ("model", "input_audio")})
            return HTTPResponse(200, json.dumps(fixture["response"]).encode(),
                                headers={"x-generation-id": "gen-synthetic-replay"})

    transport = Measured(lookup=lambda identifier: metadata(identifier, generation["total_cost"],
                         model=generation["model"], provider_name=generation["provider_name"]))
    result = provide(request, store=store, policy=replace(policy, as_of="2026-11-19", credentials=CREDENTIALS),
                     runner=TransportTools(duration=fixture["audio_seconds"]), http_transport=transport)
    assert result.status.processing is Processing.SUCCEEDED, result.to_dict()
    assert payloads == [fixture["request_fields"]]
    observations = records(Path(request["output.bundle_dir"]))
    attempt, = [row.data for row in observations if row.kind == "cloud-generation-request"]
    assert attempt["reported_provider"] == generation["provider_name"]
    report = next(row.data for row in observations if row.kind == "cloud-generation-inference")
    reading, = report["requests"]
    assert reading["timing"]["status"] == "accepted", reading["timing"]
    if detail == "speakers":
        assert reading["speakers"]["forwarded"]["wire"] == {"diarize": True}
        assert reading["speakers"]["observed"] == {"labelled_segments": 1, "unlabelled_segments": 0}
        assert reading["speakers"]["exposed"]


@pytest.mark.parametrize("failure", ["supplier", "missing-supplier", "model", "options", "granularity", "top-level"])
def test_wire_or_identity_changes_cannot_inherit_grok_words(context, monkeypatch, failure, isolated_lookup_clock):
    fixture = json.loads((FIXTURES / "cloud" / "2026-11-19" / "grok-words.json").read_bytes())
    generation = fixture["generation"]
    request, policy, store = context
    request = request.with_values({"routing.model": GROK})
    original = OPENROUTER.request

    def changed(candidate, source, options):
        wire = original(candidate, source, options)
        body = json.loads(wire.body)
        if failure == "granularity":
            body["timestamp_granularities"] = ["segment", "word"]
        if failure == "top-level":
            body["diarize"] = True
        if failure == "options":
            body["provider"] = {"options": {"xai": {"diarize": True}}}
        return replace(wire, body=json.dumps(body).encode(), transcription_controls=wire_contract(body),
                       provider_options=body.get("provider", {}).get("options", {}))

    monkeypatch.setattr(OPENROUTER, "request", changed)
    supplier = {"supplier": "Different supplier", "missing-supplier": None}.get(failure, generation["provider_name"])
    model = "different/model" if failure == "model" else generation["model"]
    transport = Transport([HTTPResponse(200, json.dumps(fixture["response"]).encode(),
        headers={"x-generation-id": "gen-synthetic-replay"})],
        lookup=lambda identifier: metadata(identifier, generation["total_cost"], model=model, provider_name=supplier))
    result = provide(request, store=store, policy=replace(policy, as_of="2026-11-19", credentials=CREDENTIALS),
                     runner=TransportTools(duration=fixture["audio_seconds"]), http_transport=transport)
    assert result.status.processing is Processing.SUCCEEDED
    report = next(row.data for row in records(Path(request["output.bundle_dir"]))
                  if row.kind == "cloud-generation-inference")
    reading, = report["requests"]
    assert reading["timing"]["status"] in ("unqualified", "degraded")
    assert reading["timing"]["basis"] == "chunk-only"


def paid_request(context):
    request, policy, store = context
    return (request.with_values({"routing.model": SCRIBE, "hints.keywords": ("Lorvessa", "Lorvessa"),
                                "output.retention": "none", "output.bundle_dir": None}),
            replace(policy, as_of="2026-11-19", credentials=CREDENTIALS), store)


def test_scribe_cap_admits_exact_wire_rate_and_refuses_one_float_below(context, capsys):
    base, policy, store = paid_request(context)
    below = math.nextafter(.0006, 0)
    runner = TransportTools(duration=8)
    posts = []

    def transport(wire):
        posts.append(json.loads(wire.body))
        return HTTPResponse(200, b'{"text":"Lorvessa"}')

    for cap, count in ((below, 0), (.0006, 1)):
        request = base.with_values({"cloud.max_cost_usd": cap})
        result = engine.result("run", engine.execute(request, policy=policy, store=store,
                               runner=runner, http_transport=transport))
        assert len(posts) == count
        assert result.status == ("succeeded" if count else "unavailable"), result.to_dict()
    assert {key: value for key, value in posts[0].items() if key not in ("model", "input_audio")} == {
        "keyterms": ["Lorvessa"]}
    _, plain, _ = public_plan(context, capsys, "--model", SCRIBE)
    assert plain["cost"]["estimated_usd"] < .0006
    flags = ("--model", SCRIBE, "--keyword", "Lorvessa", "--max-cost")
    code, denied, routes = public_plan(context, capsys, *flags, str(below))
    assert code != 0 and not routes and denied["problems"][0]["code"] == "cost-ceiling-exceeded"
    code, admitted, routes = public_plan(context, capsys, *flags, ".0006")
    assert code == 0 and routes == [SCRIBE] and admitted["cost"]["estimated_usd"] == .0006


@pytest.mark.parametrize("missing", ["addon", "supplier"])
def test_refreshed_base_quote_cannot_pay_for_keyterms(context, monkeypatch, missing):
    request, policy, store = paid_request(context)
    view = catalog.read_view()
    quote = PublicPrice("2026-11-19T12:00:00+00:00", "second",
                        {"elevenlabs" if missing == "addon" else "unknown": "0.0000611111111111"})
    fresh = catalog.CatalogView(tuple(quote.apply(row) if row.model == SCRIBE.split(":", 1)[1] else row
                                     for row in view.rows))
    monkeypatch.setattr(catalog, "read_view", lambda: fresh)
    plan = engine.plan(request, policy=policy, runner=TransportTools(duration=8))
    assert plan.problems[0].code.value == "cost-unverifiable"
    result = engine.result("run", engine.execute(request, policy=replace(policy, catalog_view=view), store=store,
                           runner=TransportTools(duration=8), http_transport=lambda _: pytest.fail("POST")))
    assert result.problems[0].code.value == "cost-unverifiable"


@pytest.mark.parametrize("cap, expected", [(math.nextafter(.0014, 0), 1), (.0014, 2)])
def test_more_expensive_keyterm_retry_crosses_cap_without_second_post(context, monkeypatch, mocked_wait, cap, expected):
    request, policy, store = paid_request(context)
    initial = catalog.read_view()
    tariff = PublicPrice("2026-11-19T12:00:00+00:00", "second",
                         {"elevenlabs": "0.0000611111111111"}, "0.0000388888888889")
    updated = catalog.CatalogView(tuple(tariff.apply(row) if row.model == SCRIBE.split(":", 1)[1] else row
                                       for row in initial.rows))
    posts = []
    monkeypatch.setattr(catalog, "read_view", lambda: updated if posts else initial)

    def transport(wire):
        posts.append(json.loads(wire.body))
        if len(posts) == 1:
            return HTTPResponse(429, b'{"error":{}}', headers={"retry-after": "0"})
        return HTTPResponse(200, b'{"text":"Lorvessa"}')

    result = engine.result("run", engine.execute(
        request.with_values({"cloud.max_cost_usd": cap, "cloud.retry_base_seconds": 0}),
        policy=policy, store=store, runner=TransportTools(duration=8), http_transport=transport))
    assert len(posts) == expected and all(post["keyterms"] == ["Lorvessa"] for post in posts), result.to_dict()
    if expected == 1:
        assert "cost-ceiling-exceeded" in {problem.code.value for problem in result.problems}, result.to_dict()
    else:
        assert result.status == "succeeded"


def test_effective_keyterms_share_the_additional_reading_ceiling(context):
    request, policy, store = paid_request(context)
    request = request.with_values({"routing.model": VOXTRAL, "routing.also": (SCRIBE,),
                                   "output.retention": "evidence",
                                   "output.bundle_dir": context[0]["output.bundle_dir"]})
    runner = TransportTools(duration=8)
    plan = engine.plan(request, policy=policy, runner=runner)
    exact = cost_upper_bound(Fraction("0.0006") + Fraction("0.0005133336"))
    assert plan.cost.estimated_usd == exact
    posts = []

    def transport(wire):
        posts.append(json.loads(wire.body))
        return HTTPResponse(200, b'{"text":"Lorvessa"}')

    cap = math.nextafter(exact, 0)
    # With one floating-point step less than both reservations, the extra pass sends no POST.
    result = provide(request.with_values({"cloud.max_cost_usd": cap}), store=store,
                     policy=policy, runner=runner, http_transport=transport)
    assert [post["model"] for post in posts] == [VOXTRAL.split(":", 1)[1]]
    assert any(problem.code.value == "cost-ceiling-exceeded" for problem in result.problems), result.to_dict()
    posts.clear()
    destination = Path(request["output.bundle_dir"]).with_name("full-budget")
    result = provide(request.with_values({"cloud.max_cost_usd": exact, "output.bundle_dir": str(destination)}),
                     store=store, policy=policy, runner=runner, http_transport=transport)
    assert result.status.processing is Processing.SUCCEEDED, result.to_dict()
    assert [post["model"] for post in posts] == [route.split(":", 1)[1] for route in (VOXTRAL, SCRIBE)]
    assert all(post["keyterms"] == ["Lorvessa"] for post in posts)


@pytest.mark.parametrize("scribe_posts", [1, 2])
def test_continuation_prices_only_authorized_keyterms(context, mocked_wait, scribe_posts):
    from ai_transcribe.dictionary import Dictionary, Entry
    from ai_transcribe.settings import settings_path

    request, policy, store = context
    configure(f'[setups.cli.dictionary]\nrecipients = ["{SCRIBE}"]\n')
    dictionary = settings_path().with_name("dictionary.json")
    dictionary.write_bytes(Dictionary((Entry("Lorvessa"),)).to_bytes())
    dictionary.chmod(0o600)
    # Both MAI reservations are still held when the continuation admits its retry.
    exact = cost_upper_bound(Fraction(".00025000005") + Fraction(".00022222226666666667") + Fraction(".0012"))
    cap = math.nextafter(exact, 0) if scribe_posts == 1 else exact
    request = resolve(setup="cli", call={
        "source.location": request["source.location"], "output.bundle_dir": request["output.bundle_dir"],
        "routing.prefer": "cloud", "routing.fallback": False, "routing.zdr": True,
        "regions.mode": "off", "audio.chunk_seconds": 8, "cloud.max_cost_usd": cap,
        "cloud.retry_rate_limit_max_attempts": 2, "cloud.retry_wait_cap_seconds": 1,
        "cloud.retry_base_seconds": 0, "cloud.pacing_max_interval_seconds": 0,
    })
    posts = []

    def transport(wire):
        payload = json.loads(wire.body)
        posts.append(payload)
        if payload["model"] == MAI.split(":", 1)[1]:
            assert "keyterms" not in payload
            if len(posts) == 1:
                return HTTPResponse(200, b'{"text":"First","cost":0.0002}')
            return HTTPResponse(429, b'{"error":{}}', headers={"retry-after": "2"})
        assert payload["keyterms"] == ["Lorvessa"] and payload["provider"] == {"zdr": True}
        if len(posts) == 3:
            return HTTPResponse(429, b'{"error":{}}', headers={"retry-after": "0"})
        return HTTPResponse(200, b'{"text":"Remaining"}')

    result = provide(request, store=store, policy=replace(policy, as_of="2026-11-19", credentials=CREDENTIALS),
                     runner=TransportTools(duration=15), http_transport=transport)
    attempts = sorted((r.data for r in records(Path(request["output.bundle_dir"]))
                       if r.kind == "cloud-request" and r.data["requested_model"] == SCRIBE.split(":", 1)[1]),
                      key=lambda data: data["attempt_number"])
    charges = [(r["requested_model"], r["estimated_cost_usd"], r["wait_reason"]) for r in attempts]
    assert len(posts) == 2 + scribe_posts, charges
    assert len(attempts) == scribe_posts and all(attempt["estimated_cost_usd"] == .0006 for attempt in attempts), charges
    if scribe_posts == 1:
        assert attempts[-1]["wait_reason"] == "cost-ceiling-exceeded"
        assert result.status.processing is Processing.FAILED
    else:
        assert result.status.processing is Processing.SUCCEEDED, result.to_dict()

def test_dictation_clears_an_inherited_local_region_requirement(context, capsys):
    """A Cohere gate must not prevent ordinary dictation from planning its protected routes."""
    configure('[regions.cohere-transcribe]\nmode = "gate"\nrequires_regions = true\n')
    code, result, routes = public_plan(context, capsys, "--setup", "dictation")
    assert code == 0 and routes == [MAI, SCRIBE], result


@pytest.mark.parametrize(("muxer", "processing"), [("mov", "staged"), ("ipod", "raw")])
def test_aac_raw_admission_uses_the_observed_m4a_container(context, tmp_path, muxer, processing):
    """The shared MOV demuxer name cannot qualify QuickTime bytes as an M4A upload."""
    _, policy, _ = context
    source = tmp_path / "synthetic.audio"
    subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-f", "lavfi", "-i",
                    "sine=frequency=440:duration=1", "-c:a", "aac", "-f", muxer, str(source)], check=True)
    request = resolve(setup="cli", call={"source.location": str(source), "routing.model": "openrouter:x-ai/grok-stt-2.0",
                                         "output.retention": "receipt", "regions.mode": "off"})
    result = engine.plan(request, policy=replace(policy, request=request, as_of="2026-11-19", credentials=CREDENTIALS))
    assert result.status == "planned" and result.plan["processing"] == processing, result.to_dict()
