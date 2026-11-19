"""Direct Scribe through production planning, dispatch and evidence."""
import io
import json
from dataclasses import replace
from email.parser import BytesParser
from email.policy import default
from pathlib import Path

import httpx
import pytest

from ai_transcribe import catalog, cli, commands, engine
from ai_transcribe.cloud import HTTPRequest, HTTPTransport, TransportUnavailable
from ai_transcribe.domain import Processing, ProviderFailure
from ai_transcribe.evidence import read_bytes, verify_bundle
from ai_transcribe.provider import provide
from ai_transcribe.request_payload import reconstruct_request
from ai_transcribe.resolution import resolve_plan
from ai_transcribe.setups import resolve
from support.cloud import TransportTools
from support.isolation import PRIVATE_DIRECTORIES
from support.provider_surface import records
from support.word_observations import bound

ROUTE = "elevenlabs:scribe_v3"
SENTINEL = "synthetic-scribe-sentinel"
pytestmark = pytest.mark.production_catalog


def streamed(status, answer, headers=None):
    return httpx.Response(status, stream=httpx.ByteStream(json.dumps(answer).encode()), headers=headers)


def fields(wire):
    message = BytesParser(policy=default).parsebytes(
        f"Content-Type: {wire.headers['Content-Type']}\r\n\r\n".encode() + wire.content)
    return [(part.get_param("name", header="content-disposition"), part.get_payload(decode=True))
            for part in message.iter_parts()]


@pytest.fixture
def scribe(context, monkeypatch):
    request, policy, store = context
    monkeypatch.setenv("AI_TRANSCRIBE_ELEVENLABS_API_KEY", SENTINEL)
    policy = replace(policy, as_of="2026-11-19", credentials={"elevenlabs": True, "openai": True, "openrouter": True})
    return request.with_values({"routing.model": ROUTE}), policy, store


def dispatch(scribe, respond, *, duration=8, changes=None):
    request, policy, store = scribe
    request = request.with_values(changes or {})
    transport = HTTPTransport(transport=httpx.MockTransport(respond))
    directory = Path(request["output.bundle_dir"])
    return provide(request, store=store, policy=policy, runner=TransportTools(duration=duration),
                   http_transport=transport), directory


@pytest.mark.parametrize("retention", ["full", "digest"])
def test_direct_scribe_dispatches_documented_multipart(scribe, capsysbinary, retention):
    """Reject a missing direct route, bearer auth, or collapsed list fields."""
    requests = []

    def respond(wire):
        requests.append(wire)
        return streamed(200, {"text": "Hello", "language_code": "en", "words": []})

    result, directory = dispatch(scribe, respond, changes={
        "routing.model": "scribe_v3",
        "hints.languages": ("en", "pt", "es"), "hints.keywords": ("Hello", "Green door"),
        "evidence.requests": retention})
    assert len(requests) == 1, result.problems
    wire = requests[0]
    assert str(wire.url) == "https://api.elevenlabs.io/v1/speech-to-text"
    assert wire.headers["xi-api-key"] == SENTINEL
    assert "authorization" not in wire.headers
    form = fields(wire)
    assert form[:-1] == [
        ("model_id", b"scribe_v3"), ("timestamps_granularity", b"word"), ("diarize", b"false"),
        ("language_code", b"en"), ("secondary_language_codes", b"pt"), ("secondary_language_codes", b"es"),
        ("keyterms", b"Hello"), ("keyterms", b"Green door")]
    assert form[-1][0] == "file" and form[-1][1] == b"encoded 0:128000"
    attempt, = [r for r in records(directory) if r.kind == "cloud-request"]
    artifact = attempt.data["request"]["path"]
    assert reconstruct_request(directory, artifact, runner=TransportTools(duration=8),
                               source_path=scribe[0]["source.location"]) == wire.content
    assert SENTINEL.encode() not in (directory / artifact).read_bytes()
    assert verify_bundle(directory) == ()
    assert cli.main(["evidence", "view", str(directory)]) == 0
    reading, = json.loads(capsysbinary.readouterr().out)["readings"]
    assert reading["producer"]["route"] == ROUTE
    assert reading["producer"]["reported_model"] is None
    assert reading["cost"]["actual_cost_usd"] is None


@pytest.mark.parametrize("event_speaker", [None, "speaker_1"])
def test_native_reading_keeps_spacings_events_speakers_and_logprob(scribe, capsysbinary, event_speaker):
    """Reject event-as-word, a manufactured supplier or speaker, or normalized confidence."""
    payload = {"text": "\tHello 你好\n(laugh)\u00a0世界!", "language_code": "eng", "language_probability": .97,
               "usage": {"credits": 23, "cost": 23}, "words": [
        {"type": "word", "text": "Hello", "start": .2, "end": .7, "speaker_id": "speaker_0", "logprob": -.12},
        {"type": "spacing", "text": " "},
        {"type": "word", "text": "你", "start": .7, "end": .75, "speaker_id": "speaker_0"},
        {"type": "word", "text": "好", "start": .75, "end": .8, "speaker_id": "speaker_2"},
        {"type": "audio_event", "text": "(laugh)", "start": .9, "end": 1.2, "speaker_id": event_speaker},
        {"type": "word", "text": "世界!", "start": 1.4, "end": 1.7, "logprob": -2.3},
    ]}
    def respond(wire):
        assert ("diarize", b"true") in fields(wire)
        return streamed(200, payload)

    _, directory = dispatch(scribe, respond, changes={"features.speakers": "optional", "features.word_confidence": "optional"})
    assert verify_bundle(directory) == ()
    assert cli.main(["evidence", "view", str(directory)]) == 0
    view = json.loads(capsysbinary.readouterr().out)
    reading, = view["readings"]
    assert reading["producer"]["reported_model"] is None
    first, second, sound, last = reading["utterances"]
    assert reading["text"] == "".join(u["text"] for u in reading["utterances"]) == payload["text"]
    assert [u["text"] for u in reading["utterances"]] == ["\tHello 你", "好\n", "(laugh)\u00a0", "世界!"]
    assert first["speaker"].endswith("speaker speaker_0") and second["speaker"].endswith("speaker speaker_2")
    assert last["speaker"] is None
    assert sound["source_unit"].get("speaker_id") == event_speaker
    assert sound["words"] == []
    assert [word["text"] for utterance in (first, second, last) for word in utterance["words"]] == ["Hello", "你", "好", "世界!"]
    confidence = [utterance["words"][0]["confidence"] for utterance in (first, last)]
    assert [value["value"] for value in confidence] == [-.12, -2.3]
    assert all(value["native_field"] == "logprob" and value["scale"] == "provider-logprob"
               and value["producer"]["route"] == ROUTE and value["producer"]["model"] is None for value in confidence)
    event, = reading["audio_events"]
    assert event["text"] == "(laugh)" and event["speaker_id"] == event_speaker
    assert (event["start"], event["end"]) == pytest.approx((.9, 1.2))
    attempt, = view["cost"]["attempts"]
    assert event["evidence"] == attempt["evidence"]
    assert (attempt["language"], attempt["language_probability"]) == ("eng", .97)
    assert reading["cost"]["actual_cost_usd"] is None


@pytest.mark.parametrize("payload,kind", [
    ({"text": "", "words": []}, "successful-empty"),
    ({"text": "Text without a lexical layer."}, "nonempty"),
    ({"text": "Authoritative!", "words": [{"type": "word", "text": "Different", "start": 1, "end": 2}]}, "nonempty"),
])
def test_empty_missing_and_inconsistent_observations(scribe, payload, kind):
    result, directory = dispatch(scribe, lambda _: streamed(200, payload))
    assert result.status.result_kind.value == kind
    _, utterances, confidence, _ = bound(directory)
    assert confidence is None
    assert [u["text"] for u in utterances] == ([payload["text"]] if payload["text"] else [])
    assert all(not u["words"] and u["speaker"] is None for u in utterances)


@pytest.mark.parametrize("count,seconds,billable,rate", [
    (0, 8, 8, .20), (1, 8, 8, .25), (100, 8, 8, .25), (101, 8, 20, .25),
    (1000, 22, 22, .25),
])
def test_tariff_controls_actual_post_admission(scribe, count, seconds, billable, rate):
    """Reject admission at a ceiling below the documented tariff and verify its recorded amount."""
    terms = tuple(f"term{n}" for n in range(count))
    quote = billable * rate / 3600
    options = {"hints.keywords": terms}
    request, policy, _ = scribe
    denied = resolve_plan(replace(policy, request=request.with_values({
        **options, "cloud.max_cost_usd": quote - 1e-9})), seconds, route=ROUTE)
    assert not denied.data["routes"]
    calls = []

    def respond(wire):
        calls.append(wire)
        assert len([name for name, _ in fields(wire) if name == "keyterms"]) == count
        return streamed(200, {"text": "Observed"})

    result, directory = dispatch(scribe, respond, duration=seconds, changes={**options, "cloud.max_cost_usd": quote + 1e-9})
    assert result.status.processing is Processing.SUCCEEDED
    assert len(calls) == 1
    attempt, = [r.data for r in records(directory) if r.kind == "cloud-request"]
    assert attempt["estimated_cost_usd"] == pytest.approx(quote)
    assert attempt["provider_reported_cost_usd"] is None


@pytest.mark.parametrize("count,ceiling,uploads", [(100, .0012, 2), (101, .002, 1), (101, .003, 2)])
def test_rate_limit_retry_reserves_every_post(scribe, count, ceiling, uploads):
    """A rate limit is unverified spend, and a second reservation must fit under the same ceiling."""
    calls = []

    def respond(wire):
        calls.append(wire)
        return streamed(429, {"detail": {"status": "too_many_requests"}}) if len(calls) == 1 else streamed(
            200, {"text": "After limit"})

    result, directory = dispatch(scribe, respond, changes={
        "hints.keywords": tuple(f"term{n}" for n in range(count)), "cloud.max_cost_usd": ceiling,
        "cloud.retry_base_seconds": 0, "cloud.retry_max_attempts": 2,
    })
    assert len(calls) == uploads
    attempts = sorted((r.data for r in records(directory) if r.kind == "cloud-request"),
                      key=lambda record: record["attempt_number"])
    assert attempts[0]["billing"] == "unverified"
    assert attempts[0]["retry_scheduled"] is (uploads == 2)
    assert attempts[-1]["estimated_cost_usd"] == pytest.approx((8 if count == 100 else 20) * .25 / 3600)
    if uploads == 1:
        assert attempts[0]["wait_reason"] == "cost-ceiling-exceeded"
    else:
        assert result.status.processing is Processing.SUCCEEDED


@pytest.mark.parametrize("count,seconds,billable,posts",
                         [(100, 15, 17, 2), (101, 15, 40, 2), (101, 9, 20, 1), (1, 23, 27, 3)])
def test_public_quote_covers_fixed_uploads(scribe, count, seconds, billable, posts):
    """A cap below the padded per-upload total sends nothing, and the returned estimate funds every fixed chunk."""
    request, policy, _ = scribe
    changes = {"audio.chunk_seconds": 8, "regions.mode": "off",
               "hints.keywords": tuple(f"term{n}" for n in range(count))}
    runner = TransportTools(duration=seconds)
    quote = engine.plan(request.with_values(changes), policy=policy, runner=runner)
    assert quote.status == "planned"
    cap = quote.cost.estimated_usd
    assert cap == pytest.approx(billable * .25 / 3600)
    denied, _ = dispatch(scribe, lambda _: pytest.fail("Insufficient cap reached HTTP"), duration=seconds,
                         changes={**changes, "cloud.max_cost_usd": cap - 1e-9})
    assert denied.status.processing is Processing.UNAVAILABLE
    calls = []
    def respond(wire):
        calls.append(wire)
        return streamed(200, {"text": "First"})
    result = engine.result("run", engine.execute(
        request.with_values({**changes, "output.retention": "none", "output.bundle_dir": None, "cloud.max_cost_usd": cap}),
        policy=policy, runner=runner, http_transport=HTTPTransport(transport=httpx.MockTransport(respond))))
    assert (result.status, len(calls)) == ("succeeded", posts)


@pytest.mark.parametrize("late,expected_posts", [(False, 0), (True, 1)])
def test_actual_uploads_use_fresh_price(scribe, monkeypatch, late, expected_posts):
    """A higher overlay price refuses an unaffordable transport plan or a later attempt at its new price."""
    request, policy, store = scribe
    initial = catalog.read_view()
    updated = catalog.CatalogView(tuple(replace(row, usd_per_1000min=row.usd_per_1000min * (4 if late else 1.25))
                                        if f"{row.backend}:{row.model}" == ROUTE else row for row in initial.rows))
    calls = []
    monkeypatch.setattr(catalog, "read_view", lambda: updated if calls or not late else initial)

    def respond(wire):
        calls.append(wire)
        return streamed(200, {"text": "First"})

    _, directory = dispatch((request, replace(policy, catalog_view=initial), store), respond, duration=15, changes={
        "audio.chunk_seconds": 8, "regions.mode": "off",
        "hints.keywords": tuple(f"term{n}" for n in range(101)), "cloud.max_cost_usd": .003})
    assert len(calls) == expected_posts
    refused, = [r for r in records(directory) if r.kind == "price-evidence" and r.status.processing is Processing.UNAVAILABLE]
    assert refused.data["tariff"]["request_billable_seconds"] == 20
    if not late:
        assert refused.data["tariff"]["upload_count"] == 2


@pytest.mark.parametrize("detail", ["segment", "word"])
def test_public_timing_basis_and_text(scribe, detail):
    """The plan and result distinguish word-derived segments from native word intervals."""
    request, policy, _ = scribe
    request = request.with_values({"output.retention": "none", "output.bundle_dir": None, "features.timestamps": detail,
                                   "regions.mode": "off"})
    runner = TransportTools(duration=8)
    row = catalog.read_view().candidate("elevenlabs", "scribe_v3")
    assert row.features["timing"].status == "contract"
    assert row.supports_timing("word") and not row.supports_timing("segment")
    route, = engine.plan(request, policy=policy, runner=runner).plan["passes"][0]["routes"]
    assert (route["segment_timing"], route["word_timing"]) == ("cloud-word-derived", "native")
    payload = {"text": "你\tHello", "words": [
        {"type": "word", "text": "你", "start": .1, "end": .2, "speaker_id": "A"},
        {"type": "word", "text": "Hello", "start": .3, "end": .7, "speaker_id": "B"}]}
    result = engine.result("run", engine.execute(request, policy=policy, runner=runner,
        http_transport=HTTPTransport(transport=httpx.MockTransport(lambda _: streamed(200, payload)))))
    assert result.status == "succeeded" and result.text == payload["text"]
    segment, = result.segments
    assert segment.timing_origin.value == "cloud-word-derived"
    assert (segment.start, segment.end) == pytest.approx((.1, .7))


@pytest.mark.parametrize("changes", [
    {"hints.keywords": tuple(f"term{n}" for n in range(1001))},
    {"hints.keywords": ("bad[term]",)}, {"hints.languages": ("en-US",)}, {"hints.prompt": "Free text"},
    {"features.speakers": "require", "features.max_speakers": 2}, {"features.sound_events": "require"},
    {"features.word_confidence": "require"}, {"features.text_policy": "clean"}, {"features.seed": 42},
])
def test_unsupported_requests_refuse_before_upload(scribe, changes):
    with pytest.raises(ProviderFailure, match="Scribe|cannot honor"):
        dispatch(scribe, lambda _: pytest.fail("A refused request reached HTTP"), changes=changes)


@pytest.mark.parametrize("setup", ["cli", "evidence", "dictation", "notes"])
def test_privacy_and_route_selection(scribe, setup):
    request, policy, store = scribe
    request = resolve(setup=setup, call={**dict(request), "routing.zdr": True})
    dispatch((request, policy, store), lambda _: pytest.fail("A ZDR request reached ElevenLabs"))
    planned = resolve_plan(replace(policy, request=request), 8, route=ROUTE)
    assert any("data-policy-denied" in row["eligibility_reasons"] for row in planned.data["skipped"]
               if row["route"]["id"] == ROUTE)
    assert catalog.use_case_route("evidence") != ROUTE


@pytest.mark.parametrize("status", [200, 401, 403])
def test_response_credentials_are_withheld(scribe, status):
    def respond(wire):
        assert wire.headers["xi-api-key"] == SENTINEL
        text = SENTINEL if status == 200 else SENTINEL[:12]
        return streamed(status, {"text": text})
    _, directory = dispatch(scribe, respond)
    attempt, = [r.data for r in records(directory) if r.kind == "cloud-request"]
    assert attempt["response"] is None and attempt["response_withheld"] == "credential"
    assert all(SENTINEL[:12].encode() not in item.read_bytes() for item in directory.rglob("*") if item.is_file())


def test_direct_key_is_withheld_from_another_origin(scribe, monkeypatch):
    transport = HTTPTransport(transport=httpx.MockTransport(lambda _: pytest.fail("Invalid endpoint reached HTTP")))
    monkeypatch.setattr(transport, "key", lambda _: pytest.fail("Invalid endpoint fetched the key"))
    with pytest.raises(TransportUnavailable):
        transport(HTTPRequest("elevenlabs", "https://example.invalid/v1/speech-to-text", "text/plain", b""))


@pytest.mark.parametrize("retention", ["receipt", "none"])
def test_private_public_run_and_usage(scribe, isolated_process, capsys, retention):
    _, policy, _ = scribe
    def respond(wire):
        assert wire.headers["xi-api-key"] == SENTINEL
        return streamed(200, {"text": "Private synthetic text", "usage": {"credits": 12}})
    transport = HTTPTransport(transport=httpx.MockTransport(respond))
    argv = ["--setup", "evidence", "--retention", retention, "--model", ROUTE, "--regions", "off", "--json", "-"]
    assert commands.run_command(argv, policy=policy, runner=TransportTools(duration=8),
                                http_transport=transport, audio=io.BytesIO(b"synthetic")) == 0
    result = json.loads(capsys.readouterr().out)
    assert (result["text"], result["route"], result["reported_model"], result["bundle"]) == (
        "Private synthetic text", ROUTE, None, None)
    assert result["cost"]["reported_usd"] is None
    artifacts = {entry.relative_to(isolated_process.root) for leaf in PRIVATE_DIRECTORIES.values()
                 for entry in (isolated_process.root / leaf).rglob("*") if entry.is_file()}
    ledger = Path("state/ai-transcribe/usage.jsonl")
    assert artifacts == ({ledger} if retention == "receipt" else set())
    if retention == "receipt":
        assert cli.main(["usage", "--by", "route", "--json"]) == 0
        group, = json.loads(capsys.readouterr().out)["groups"]
        assert group["key"] == ROUTE
        row = json.loads((isolated_process.root / ledger).read_text())
        assert row.get("reported_model") is None and row["bytes_sent"] > 0


@pytest.mark.parametrize("ceiling,expected_hosts", [
    (.0018, ["api.openai.com"]),
    (.0030, ["api.openai.com", "api.elevenlabs.io"]),
])
def test_additional_pass_cost_and_key_are_isolated(scribe, monkeypatch, ceiling, expected_hosts, capsysbinary):
    """Another pass shares the remaining budget and uses only its own credential."""
    monkeypatch.setenv("AI_TRANSCRIBE_OPENAI_API_KEY", "synthetic-openai-sentinel")
    hosts = []

    def respond(wire):
        hosts.append(wire.url.host)
        if wire.url.host == "api.openai.com":
            assert wire.headers["authorization"] == "Bearer synthetic-openai-sentinel"
            assert "xi-api-key" not in wire.headers
            return streamed(200, {"text": "First pass", "model": "gpt-transcribe", "usage": {"cost": .0006}})
        assert wire.headers["xi-api-key"] == SENTINEL and "authorization" not in wire.headers
        return streamed(200, {"text": "Second pass", "model_id": "scribe_v3", "usage": {"credits": 12}})

    _, directory = dispatch(scribe, respond, changes={"routing.model": "openai:gpt-transcribe",
        "routing.also": (ROUTE,), "hints.keywords": tuple(f"term{n}" for n in range(101)),
        "cloud.max_cost_usd": ceiling})
    assert hosts == expected_hosts
    assert cli.main(["evidence", "view", str(directory)]) == 0
    view = json.loads(capsysbinary.readouterr().out)
    readings = view["readings"]
    assert readings[0]["producer"]["route"] == "openai:gpt-transcribe"
    assert readings[0]["cost"]["actual_cost_usd"] == .0006
    direct = readings[1]
    assert direct["producer"]["route"] == ROUTE
    assert direct["cost"]["actual_cost_usd"] is None
    if len(expected_hosts) > 1:
        assert direct["producer"]["reported_model"] == "scribe_v3"
        assert direct["cost"]["estimated_cost_usd"] == pytest.approx(20 * .25 / 3600)
    else:
        assert not direct["utterances"] and not direct["cost"]["attempts"]
        assert direct["cost"]["estimated_cost_usd"] is None


@pytest.mark.parametrize("ceiling,expected_scribe_posts", [(.0033, 0), (.006, 2)])
def test_multichunk_additional_pass_checks_the_remaining_job_cap(scribe, monkeypatch, ceiling, expected_scribe_posts):
    """A direct additional pass either fits both uploads under the shared cap or sends neither."""
    monkeypatch.setenv("AI_TRANSCRIBE_OPENAI_API_KEY", "synthetic-openai-sentinel")
    hosts = []

    def respond(wire):
        hosts.append(wire.url.host)
        return streamed(200, {"text": "Observed", "usage": {"cost": .0006}})

    request, policy, _ = scribe
    changes = {"routing.model": "openai:gpt-transcribe", "routing.also": (ROUTE,),
               "audio.chunk_seconds": 8, "regions.mode": "off",
               "hints.keywords": tuple(f"term{n}" for n in range(101)), "cloud.max_cost_usd": ceiling}
    quote = engine.plan(request.with_values(changes), policy=policy, runner=TransportTools(duration=15))
    assert quote.status == ("planned" if expected_scribe_posts else "unavailable")
    dispatch(scribe, respond, duration=15, changes=changes)
    assert hosts == ["api.openai.com"] * 2 + ["api.elevenlabs.io"] * expected_scribe_posts


def test_multichunk_retry_keeps_the_other_upload_in_budget(scribe):
    """One reserved rate-limit response must leave room for the retry and the other upload."""
    calls = []

    def respond(wire):
        calls.append(wire)
        return streamed(429, {"detail": {"status": "too_many_requests"}})

    _, directory = dispatch(scribe, respond, duration=15, changes={
        "audio.chunk_seconds": 8, "regions.mode": "off", "cloud.retry_base_seconds": 0,
        "hints.keywords": tuple(f"term{n}" for n in range(101)), "cloud.max_cost_usd": .003})
    assert len(calls) == 1
    attempt, = [r.data for r in records(directory) if r.kind == "cloud-request"]
    assert attempt["billing"] == "unverified" and attempt["wait_reason"] == "cost-ceiling-exceeded"


def test_cli_and_evidence_can_use_direct_as_last_resort(scribe):
    request, policy, _ = scribe
    for setup in ("cli", "evidence", "notes", "dictation"):
        call = resolve(setup=setup, call={"routing.prefer": "cloud", "hints.languages": ("en",)})
        plan = resolve_plan(replace(policy, request=call), 8)
        routes = [entry["route"]["id"] for entry in plan.data["routes"]]
        if setup in ("cli", "evidence"):
            assert routes[0] == "openrouter:microsoft/mai-transcribe-2" and routes[-1] == ROUTE
        else:
            assert ROUTE not in routes
    plan = resolve_plan(replace(policy, request=request.with_values({"routing.model": None,
                        "routing.backend": "elevenlabs"})), 8)
    assert [entry["route"]["id"] for entry in plan.data["routes"]] == [ROUTE]


def test_layer_quote_preserves_each_scribe_minimum(scribe):
    """A layer quote must fund all fixed uploads, including each keyterm minimum."""
    request, policy, _ = scribe
    changes = {"audio.chunk_seconds": 8, "regions.mode": "off",
               "hints.keywords": [f"term{i}" for i in range(101)], "layers": {"text": "require"}}
    runner = TransportTools(duration=15)
    quote = engine.plan(request.with_values(changes), policy=policy, runner=runner)
    assert quote.status == "planned"
    price = quote.cost.estimated_usd
    assert price == pytest.approx(40 * .25 / 3600)
    posts = []

    def respond(wire):
        posts.append(wire)
        return streamed(200, {"text": "Example"})

    result, _ = dispatch(scribe, respond, duration=15, changes={**changes, "cloud.max_cost_usd": price})
    assert result.status.processing is Processing.SUCCEEDED and len(posts) == 2


def test_layered_scribe_keeps_native_scalar_and_supplier(scribe, capsysbinary):
    """The selected word and speaker layers keep the direct attempt's own observations."""
    response = {"text": "Yes", "words": [{"type": "word", "text": "Yes", "speaker_id": "A",
                                          "start": .1, "end": .4, "logprob": -1.25}]}
    changes = {"layers": {"text": f"require@{ROUTE}", "words": "require", "speakers": "require"},
               "features.word_confidence": "optional"}
    result, directory = dispatch(scribe, lambda _: streamed(200, response), changes=changes)
    assert result.status.processing is Processing.SUCCEEDED, result.to_dict()
    assert cli.main(["evidence", "view", str(directory)]) == 0
    view = json.loads(capsysbinary.readouterr().out)
    reading, = view["readings"]
    unit, = reading["utterances"]
    word, = unit["words"]
    assert unit["speaker"].endswith("speaker A") and unit["timing_origin"] == "cloud-word-derived"
    assert word["confidence"]["value"] == -1.25 and word["confidence"]["producer"]["model"] is None
    decision = next(r.data for r in records(directory) if r.kind == "layer-plan")
    assert [p["route"] for p in decision["passes"]] == [ROUTE]
    assert decision["layers"]["words"]["reading"] == decision["layers"]["speakers"]["reading"] == ROUTE


def test_personal_keyterms_quote_validation_and_post_budget(scribe, monkeypatch, capsysbinary):
    """Only a permitted route's deduplicated effective keyterms affect its wire and per-POST price."""
    from ai_transcribe.dictionary import Dictionary, Entry
    from ai_transcribe.settings import settings_path

    request, policy, store = scribe
    settings = settings_path()
    settings.parent.mkdir(parents=True, exist_ok=True)
    settings.write_text(f'[setups.cli.dictionary]\nrecipients = ["{ROUTE}"]\n')
    terms = tuple(f"Example{i:03}" for i in range(101))
    dictionary = settings.with_name("dictionary.json")
    dictionary.write_bytes(Dictionary(tuple(Entry(term, setups=("cli",)) for term in terms)).to_bytes())
    dictionary.chmod(0o600)
    calls = []

    def respond(wire):
        calls.append(fields(wire))
        return streamed(200, {"text": "Observed"})

    transport = HTTPTransport(transport=httpx.MockTransport(respond))
    runner = TransportTools(duration=15)
    run_command, plan_command = commands.run_command, commands.plan_command
    monkeypatch.setattr(commands, "run_command", lambda argv: run_command(
        argv, store=store, policy=policy, runner=runner, http_transport=transport))
    monkeypatch.setattr(commands, "plan_command", lambda argv: plan_command(argv, policy=policy, runner=runner))
    base = [request["source.location"], "--model", ROUTE, "--set", "regions.mode=off", "--set", "audio.chunk_seconds=8",
            "--retention", "none", "--keyword", terms[0], "--keyword", terms[0], "--json"]

    def invoke(operation, options, code=0):
        assert cli.main([operation, *base, *options]) == code
        return json.loads(capsysbinary.readouterr().out)

    quote = invoke("plan", [])
    cap = quote["cost"]["estimated_usd"]
    assert cap == pytest.approx(40 * .25 / 3600)
    assert quote["plan"]["passes"][0]["routes"][0]["tariff"]["keyterm_count"] == 101
    low = ["--max-cost", str(cap - 1e-9)]
    denied = invoke("plan", low, 4)
    skipped = next(item for item in denied["plan"]["passes"][0]["skipped"] if item["route"] == ROUTE)
    assert skipped["estimated_usd"] == cap
    assert invoke("run", low, 4)["status"] == "unavailable"
    assert calls == []
    assert invoke("run", ["--max-cost", str(cap)])["status"] == "succeeded"
    assert [[value.decode() for key, value in call if key == "keyterms"] for call in calls] == [list(terms)] * 2

    layers = ["--layer", "text=require"]
    layered = invoke("plan", layers)
    assert layered["cost"]["estimated_usd"] == cap
    assert layered["plan"]["layer_plan"]["passes"][0]["estimated_usd"] == cap
    assert invoke("run", [*layers, "--max-cost", str(cap)])["status"] == "succeeded"
    assert [[value.decode() for key, value in call if key == "keyterms"] for call in calls] == [list(terms)] * 4

    # With no recipient permission, explicit one-off hints still reach Scribe.
    settings.write_text('[setups.cli.dictionary]\nrecipients = []\n')
    denied_quote = invoke("plan", [])
    different_cap = denied_quote["cost"]["estimated_usd"]
    assert different_cap == pytest.approx(17 * .25 / 3600)
    assert invoke("run", ["--max-cost", str(different_cap)])["status"] == "succeeded"
    assert [[value for key, value in call if key == "keyterms"] for call in calls[4:]] == [[terms[0].encode()]] * 2

    settings.write_text(f'[setups.cli.dictionary]\nrecipients = ["{ROUTE}"]\n')
    dictionary.write_bytes(Dictionary((Entry("Invalid [keyterm]"),)).to_bytes())
    assert invoke("plan", [], 2)["status"] == "refused"
    assert invoke("run", [], 2)["status"] == "refused"
    assert len(calls) == 6


def test_dictionary_scribe_verbatim_text_and_source_word_evidence(scribe, monkeypatch, capsysbinary):
    """Phrase edits render inside exact speaker/event fragments while native words stay with the source."""
    request, policy, store = scribe
    for term, flag, alias in (("Sevenfold", "--mishearing", "7"), ("Foldmark", "--unambiguous", "fold mark"),
                              ("Café", "--unambiguous", "cafê")):
        assert cli.main(["dictionary", "add", term, "--language", "por", flag, alias]) == 0
    original = "\t7  fold mark!  \n(laugh)\u00a0cafê!  "
    corrected = "\t7  Foldmark!  \n(laugh)\u00a0Café!  "
    payload = {"text": original, "language_code": "por", "words": [
        {"type": kind, "text": text, "start": n, "end": n + .5, "speaker_id": speaker, "logprob": -.25}
        for n, (kind, text, speaker) in enumerate((("word", "7", "A"), ("word", "fold", "A"), ("word", "mark!", "A"),
                                                   ("audio_event", "(laugh)", "A"), ("word", "cafê!", "B")))]}

    transport = HTTPTransport(transport=httpx.MockTransport(lambda _: streamed(200, payload)))
    run_command = commands.run_command
    monkeypatch.setattr(commands, "run_command", lambda argv: run_command(
        argv, store=store, policy=policy, runner=TransportTools(duration=8), http_transport=transport))
    base = ["run", request["source.location"], "--model", ROUTE, "--set", "regions.mode=off",
            "--speakers", "prefer", "--word-confidence", "optional", "--json"]
    capsysbinary.readouterr()
    assert cli.main([*base, "--retention", "none"]) == 0
    simple = json.loads(capsysbinary.readouterr().out)
    assert simple["text"] == "".join(row["text"] for row in simple["segments"]) == corrected
    assert cli.main([*base, "--bundle-dir", request["output.bundle_dir"]]) == 0
    result = json.loads(capsysbinary.readouterr().out)
    assert result["text"] == original
    original_dir = Path(result["bundle"]["path"])
    attempt, = [r.data for r in records(original_dir) if r.kind == "cloud-request"]
    assert json.loads(read_bytes(original_dir / attempt["response"]["path"]))["text"] == original
    contribution = result["dictionary_correction"]
    assert contribution["state"] == "succeeded"
    directory = Path(contribution["bundle"]["path"])
    assert verify_bundle(directory) == ()
    assert cli.main(["evidence", "view", str(directory), "--manifest-sha256",
                     contribution["bundle"]["manifest_sha256"]]) == 0
    view = json.loads(capsysbinary.readouterr().out)
    source, = [r for r in view["readings"] if r["id"] == view["primary_reading_id"]]
    edited, = [r for r in view["readings"] if r["id"] == contribution["projection_id"]]
    assert source["text"] == original and edited["text"] == corrected
    assert source["utterances"][0]["words"][1]["confidence"]["value"] == -.25
    assert all(not row["words"] for row in edited["utterances"])
    transform, = [r.data for r in records(directory) if r.kind == "transcript-correction"]
    assert [item["span"] for item in transform["edits"]] == [[4, 13], [0, 4]]
    assert [item["output_span"] for item in transform["edits"]] == [[4, 12], [0, 4]]
    assert [item["before"] for item in transform["candidates"]] == ["7"]
    assert transform["projection"]["sha256"] == source["member"]["sha256"]

    del payload["language_code"]
    assert cli.main([*base, "--retention", "none", "--language", "por"]) == 0
    assert json.loads(capsysbinary.readouterr().out)["text"] == original


@pytest.mark.parametrize("ceiling,scribe_posts", [(.003, 1), (.004, 2)])
def test_personal_keyterms_continuation_and_retry_share_ceiling(scribe, monkeypatch, mocked_wait, ceiling, scribe_posts):
    """A relay continuation sends personal terms only to Scribe and reserves the minimum on every attempt."""
    from ai_transcribe.dictionary import Dictionary, Entry
    from ai_transcribe.settings import settings_path

    request, policy, _ = scribe
    relay = "openrouter:microsoft/mai-transcribe-2"
    monkeypatch.setenv("AI_TRANSCRIBE_OPENROUTER_API_KEY", "synthetic-openrouter-sentinel")
    view = catalog.read_view()
    routes = tuple(view.candidate(*route.split(":", 1)) for route in (relay, ROUTE))
    monkeypatch.setattr(catalog, "PRESETS", {**catalog.PRESETS,
        "balanced": replace(catalog.PRESETS["balanced"], candidates=routes)})
    settings = settings_path()
    settings.parent.mkdir(parents=True, exist_ok=True)
    settings.write_text(f'[setups.cli.dictionary]\nrecipients = ["{relay}", "{ROUTE}"]\n')
    terms = [f"Synthetic{i:03}" for i in range(101)]
    dictionary = settings.with_name("dictionary.json")
    dictionary.write_bytes(Dictionary(tuple(Entry(term, recipients=(ROUTE,)) for term in terms)).to_bytes())
    dictionary.chmod(0o600)
    calls = []

    def respond(wire):
        calls.append(wire.url.host)
        if wire.url.host == "openrouter.ai":
            assert not any(term.encode() in wire.content for term in terms)
            if len(calls) == 1:
                return streamed(200, {"text": "First reading", "cost": .0006})
            return streamed(429, {"error": {}}, headers={"retry-after": "2"})
        assert [value.decode() for name, value in fields(wire) if name == "keyterms"] == terms
        if len(calls) == 3:
            return streamed(429, {"detail": {"status": "too_many_requests"}})
        return streamed(200, {"text": "Remaining reading"})

    scoped = resolve(setup="cli", call={"source.location": request["source.location"], "output.bundle_dir": request["output.bundle_dir"],
        "regions.mode": "off", "audio.chunk_seconds": 8, "routing.prefer": "cloud", "routing.fallback": False,
        "routing.sort": "preset", "cloud.retry_max_attempts": 2, "cloud.retry_rate_limit_max_attempts": 2,
        "cloud.retry_wait_cap_seconds": 1, "cloud.retry_base_seconds": 0, "cloud.pacing_max_interval_seconds": 0,
        "cloud.max_cost_usd": ceiling})
    result, directory = dispatch((scoped, policy, scribe[2]), respond, duration=15)
    attempts = [r.data for r in records(directory) if r.kind == "cloud-request" and r.data["requested_model"] == "scribe_v3"]
    observed = [(r.get("estimated_cost_usd"), r.get("wait_reason"), r["interval"]["input_start"],
                 r["interval"]["input_end"]) for r in attempts]
    assert calls == ["openrouter.ai"] * 2 + ["api.elevenlabs.io"] * scribe_posts, observed
    assert result.status.processing is (Processing.SUCCEEDED if scribe_posts == 2 else Processing.FAILED)
    assert len(attempts) == scribe_posts
    assert all(r["estimated_cost_usd"] == pytest.approx(20 * .25 / 3600) for r in attempts), observed
    first = min(attempts, key=lambda row: row["attempt_number"])
    assert first["retry_scheduled"] is (scribe_posts == 2)
    if scribe_posts == 1:
        assert first["wait_reason"] == "cost-ceiling-exceeded"
