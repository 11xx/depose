"""Exercise the HTTP entry point, shared accounting and private replay."""
import base64
import io
import json
import os
import socket
import threading
import wave
from contextlib import contextmanager
from http.client import HTTPResponse as ClientResponse
from pathlib import Path
from uuid import uuid4

import httpx
import pytest

from depose import dictation, dictation_metadata, dictionary, keys
from depose.cli import main
from depose.cloud import HTTPResponse
from depose.dictation_http import ENDPOINT
from depose.pipeline import usage

pytestmark = pytest.mark.production_catalog
TOKEN = b"synthetic-private-bearer-for-test-only"
MAI, SCRIBE = (route.partition(":")[2] for route in dictation.DICTATION_ROUTES)


def test_serve_entry_point(capsys):
    try:
        main(["serve", "--help"])
    except SystemExit as exc:
        assert exc.code == 0
    assert "Socket-activated dictation" in capsys.readouterr().out

def wav():
    target = io.BytesIO()
    with wave.open(target, "wb") as writer:
        writer.setparams((1, 2, 44100, 0, "NONE", "not compressed"))
        writer.writeframes(b"\x12\x01" * 44100)
    return target.getvalue()


def call(service, *, token=TOKEN, origin=None, address=None, audio=None, **form):
    multipart = httpx._multipart.MultipartStream(form, {"file": ("audio.wav", wav() if audio is None else audio, "audio/wav")})
    content_type = multipart.content_type
    body = b"".join(multipart)
    headers = [f"POST {ENDPOINT} HTTP/1.1", "Host: 127.0.0.1",
               f"Content-Type: {content_type}", f"Content-Length: {len(body)}"]
    if token is not None:
        headers.append("Authorization: Bearer " + token.decode("ascii"))
    if origin is not None:
        headers.append("Origin: " + origin)

    def request(sock):
        sock.settimeout(10)
        sock.sendall(("\r\n".join(headers) + "\r\n\r\n").encode("ascii") + body)
        with ClientResponse(sock) as reply:
            reply.begin()
            return reply.status, json.loads(reply.read())

    if address is not None:
        with socket.socket(socket.AF_UNIX) as client:
            client.connect(address)
            return request(client)
    left, right = socket.socketpair()
    with left, right:
        with dictation.Server(left.dup(), TOKEN, service) as server:
            thread = threading.Thread(target=server.finish_request, args=(left, ("local", 0)))
            thread.start()
            try:
                return request(right)
            finally:
                thread.join(10)
                assert not thread.is_alive()


class Fake:
    def __init__(self, *responses):
        self.requests = []
        self.responses = iter(responses)

    def __call__(self, request):
        self.requests.append(request)
        return next(self.responses)


@contextmanager
def socket_service(service, release):
    address = "\0depose-test-" + uuid4().hex
    with socket.socket(socket.AF_UNIX) as listener:
        listener.bind(address)
        listener.listen()
        stop = threading.Event()
        thread = threading.Thread(target=dictation.serve, args=(listener, TOKEN, service),
                                  kwargs={"idle_seconds": 0.05, "stopping": stop.is_set})
        thread.start()
        try:
            yield address
        finally:
            stop.set()
            release.set()
            thread.join(6)
            assert not thread.is_alive()


@pytest.mark.parametrize("second", ["separate", "duplicate", "failure", "saturated", "structured"])
def test_metadata_after_socket_replies(service, monkeypatch, second):
    dictionary.update("Acme", entry=dictionary.Entry("Acme", unambiguous=("a say me",)))
    entered, release = threading.Event(), threading.Event()
    first_id = "gen-first"
    second_id = first_id if second == "duplicate" else "gen-second"
    if second == "saturated":
        monkeypatch.setattr(dictation_metadata, "MAX_QUEUED", 1)
    ids = [first_id, second_id, "gen-overflow"] if second == "saturated" else [first_id, second_id]
    model = SCRIBE if second == "structured" else MAI
    body = {"text": "a say me", "usage": {"cost": 0}}
    if second == "structured":
        body.update(segments=[{"text": "a say me", "start": 0, "end": 0.8}],
                    words=[{"word": "a say me", "start": 0, "end": 0.8}])

    class Upstream(Fake):
        ids_seen = []

        def generation(self, identifier, *, timeout):
            self.ids_seen.append(identifier)
            if identifier == first_id:
                entered.set()
                if not release.wait(8):
                    raise RuntimeError("Blocked test lookup was never released")
            if identifier == second_id and second == "failure":
                return HTTPResponse(403, b"{}")
            return HTTPResponse(200, json.dumps({"data": {"id": identifier, "api_type": "stt", "model": model,
                                "generation_time": 42, "total_cost": 0.001 if identifier == first_id else 0.002}}).encode())

    upstream = Upstream(*(HTTPResponse(200, json.dumps(body).encode(),
                          headers={"x-generation-id": identifier}) for identifier in ids))
    server = service(upstream, daily=0.002)
    with socket_service(server, release) as address:
        assert call(server, address=address, model=model) == (200, {"text": "Acme"})
        assert entered.wait(2)
        for _ in ids[1:]:
            assert call(server, address=address, model=model) == (200, {"text": "Acme"})
        assert upstream.ids_seen == [first_id]
        with usage.read_ledger() as rows:
            pending = list(map(json.loads, rows))
        assert len(pending) == len(ids) and all("reported_usd" not in row for row in pending)

    count = len(ids)
    assert server.recovery.list() == []
    with usage.read_ledger() as rows:
        receipts = list(map(json.loads, rows))
    assert len(upstream.requests) == len(receipts) == count
    expected = [0.001, None if second in ("failure", "duplicate") else 0.002, None][:count]
    assert [r.get("reported_usd") for r in receipts] == expected
    assert [r.get("provider_inference_seconds") for r in receipts] == [0.042 if cost else None for cost in expected]
    assert [r.get("reported_model") for r in receipts] == [model if cost else None for cost in expected]
    assert [r["timings"] for r in receipts] == [r["timings"] for r in pending]
    assert all(r["cloud_posts"] == 1 and "reconcile" not in r["timings"] for r in receipts)
    if second in ("separate", "saturated"):
        assert call(service(Fake(), daily=0.002), model=MAI)[0] == 402


def test_confirm_identity_before_dropping_word_outside_dictation_core(service):
    words = [{"word": "first", "start": 0, "end": 0.5}, {"word": "last", "start": 1, "end": 1}]
    body = {"text": "first last", "words": words,
            "segments": [{"text": "first last", "start": 0, "end": 1, "words": words}]}
    generation = {"id": "gen-edge", "api_type": "stt", "model": "elevenlabs/scribe-v2-20260929",
                  "provider_name": "ElevenLabs", "total_cost": 0}

    class Upstream(Fake):
        def generation(self, identifier, *, timeout):
            assert identifier == generation["id"]
            return HTTPResponse(200, json.dumps({"data": generation}).encode())

    upstream = Upstream(HTTPResponse(200, json.dumps(body).encode(), headers={"x-generation-id": generation["id"]}))
    assert call(service(upstream), model=SCRIBE) == (200, {"text": "first"})


def test_unchanged_dispatch_prices_reuse_the_planned_catalog_encoding(service, monkeypatch):
    from functools import cached_property
    from depose import catalog

    rendered = []
    encode = catalog.CatalogView.snapshot.func

    @cached_property
    def snapshot(view):
        rendered.append(view)
        return encode(view)

    snapshot.__set_name__(catalog.CatalogView, "snapshot")
    monkeypatch.setattr(catalog.CatalogView, "snapshot", snapshot)
    assert call(service(Fake(success(model=MAI))), model=MAI)[0] == 200
    assert len(rendered) == 1


def test_canonical_pcm_is_checked_against_spooled_bytes(service, monkeypatch):
    from depose import engine

    spool = engine.spooled_source

    @contextmanager
    def changed(request, audio):
        with spool(request, audio) as source:
            path = Path(source["source.location"])
            path.write_bytes(wav()[:-1] + b"\x00")
            yield source

    upstream = Fake(success())
    server = service(upstream)
    assert call(server, model=MAI, audio=wav()[:-1])[0] == 400
    monkeypatch.setattr(engine, "spooled_source", changed)
    status, result = call(server, model=MAI)
    assert (status, result["error"]) == (422, "invalid-request")
    assert not upstream.requests
    with server.recovery.open(result["recovery_id"]) as recording:
        assert recording.read()[1:] == (wav(), False)


def success(**extra):
    return HTTPResponse(200, json.dumps({"text": "dictated text", **extra}).encode("utf-8"))


@pytest.fixture
def service(monkeypatch):
    environment = keys.BACKENDS["openrouter"].variable
    monkeypatch.setenv(environment, "synthetic-provider-key")
    keys.adopt_environment()

    def make(fake, daily=0.20, cost=0.02):
        return dictation.Dictation(request_usd=cost, daily_usd=daily, transport=fake)
    return make


def test_authorization_and_private_success(service):
    fake = Fake(success(model=MAI))
    server = service(fake)
    assert call(server, token=None)[0] == 401
    assert call(server, token=b"wrong")[0] == 401
    assert call(server, origin="")[0] == 403
    assert not fake.requests
    assert not usage._directory().exists()
    assert call(server, model="dictation", language="en") == (200, {"text": "dictated text"})
    assert len(fake.requests) == 1
    assert fake.requests[0].backend == "openrouter"
    assert base64.b64decode(json.loads(fake.requests[0].body)["input_audio"]["data"]).startswith(b"OggS")
    assert b'"zdr":true' in fake.requests[0].body
    assert server.recovery.list() == []
    with usage.read_ledger() as rows:
        (row,) = map(json.loads, rows)
    assert row["outcome"] == "succeeded" and row["surface"] == "serve"
    assert row["timings"]["total"] > 0 and row["bytes_sent"] == len(fake.requests[0].body)
    assert row["audio_seconds"] == 1
    assert "dictated text" not in json.dumps(row)
    assert TOKEN.decode() not in json.dumps(row)


def test_exact_route_and_none_cannot_escape_policy(service):
    fake = Fake()
    server = service(fake)
    assert call(server, model="elevenlabs:scribe_v3", retention="none")[0] == 422
    assert call(server, model=MAI, retention="none")[0] == 402
    assert not fake.requests
    assert not usage._directory().exists()


def test_budget_counts_unreported_posts_after_restart(service):
    first = Fake(success())
    assert call(service(first, daily=0.00004), model=MAI)[0] == 200
    assert len(first.requests) == 1
    after_restart = Fake()
    assert call(service(after_restart, daily=0.00004), model=MAI)[0] == 402
    assert not after_restart.requests


def test_failure_replay_preserves_bytes_and_requires_explicit_exposure(service, monkeypatch, capsys):
    refused = HTTPResponse(520, b'{}')
    first = Fake(refused)
    server = service(first)
    status, failure = call(server, model=MAI, language="en")
    assert status == 502 and len(first.requests) == 1
    identifier = failure["recovery_id"]
    assert server.recovery.list() == [identifier]
    with server.recovery.open(identifier) as recording:
        form, audio, exposed = recording.read()
    assert (form["model"], audio, exposed) == (MAI, wav(), True)
    assert dictation.replay_main([identifier]) == 1
    fake = Fake(refused, success())
    monkeypatch.setattr(dictation, "HTTPTransport", lambda **_: fake)
    args = [identifier, "--accept-possible-charge"]
    assert dictation.replay_main(args) == 1
    assert server.recovery.list() == [identifier]
    assert dictation.replay_main(args) == 0
    assert capsys.readouterr().out == "dictated text\n"
    assert server.recovery.list() == []
    assert len(fake.requests) == 2
    assert all(request.body == first.requests[0].body for request in fake.requests)


def test_recovery_stores_no_partial_file_or_unrelated_deletion(service):
    recovery = service(Fake()).recovery
    with recovery.publish({"model": MAI}, wav()) as earlier, recovery.publish({"model": MAI}, wav()) as later:
        with pytest.raises(BlockingIOError):
            with recovery.open(earlier.identifier):
                pytest.fail("An active upload was replayable")
        later.delivered()
        assert recovery.list() == [earlier.identifier]
    pending = recovery.path / ("." + "f" * 32)
    pending.write_bytes(b"partial")
    assert recovery.list() == [earlier.identifier]
    assert not pending.exists()
    assert os.stat(recovery.path / earlier.identifier).st_mode & 0o777 == 0o600


def test_429_waits_then_falls_back(service, monkeypatch):
    directory = dictation.settings.settings_path().parent
    directory.mkdir()
    (directory / "config.toml").write_text(
        "[setups.dictation.cloud]\nretry_max_attempts = 2\nretry_rate_limit_max_attempts = 2\npacing_max_interval_seconds = 0\n")
    waits = []
    monkeypatch.setattr("depose.cloud.time.sleep", waits.append)
    limited = HTTPResponse(429, b'{"error":{"message":"limited"}}', headers={"retry-after": "2"})
    fake = Fake(limited, limited, success())
    assert call(service(fake), model="dictation")[0] == 200
    assert waits == [2]
    assert [json.loads(request.body)["model"] for request in fake.requests] == [MAI, MAI, SCRIBE]
    assert all(json.loads(request.body)["provider"]["zdr"] for request in fake.requests)


def test_two_servers_share_pending_exposure(service):
    entered, release = threading.Event(), threading.Event()

    class Pending(Fake):
        def __call__(self, request):
            entered.set()
            assert release.wait(10)
            return super().__call__(request)

    result = []
    first, second = Pending(success()), Fake()
    thread = threading.Thread(target=lambda: result.append(call(service(first, daily=0.00007), model=MAI)))
    thread.start()
    try:
        assert entered.wait(10)
        assert call(service(second, daily=0.00007), model=SCRIBE)[0] == 402
        assert not second.requests
    finally:
        release.set()
        thread.join(10)
    assert result == [(200, {"text": "dictated text"})]


def test_local_success_is_write_free_and_warm_model_expires(service, tmp_path, monkeypatch):
    from support.provider_surface import subprocess_assets

    env, _, _ = subprocess_assets(tmp_path, False)
    for key in ("XDG_DATA_HOME", "XDG_CACHE_HOME", "XDG_CONFIG_HOME", "XDG_STATE_HOME"):
        monkeypatch.setenv(key, env[key])
    fake = Fake()
    server = service(fake)
    directory = dictation.settings.settings_path().parent
    directory.mkdir(exist_ok=True)
    (directory / "config.toml").write_text(
        '[setups.local_dictation.routing]\nmodel = "local:faster-whisper:cpu:large-v3"\n'
        '[setups.local_dictation.service]\nwarm_seconds = 4\n')
    try:
        status, reply = call(server, model="local_dictation", retention="none")
        assert (status, reply) == (200, {"text": "Example"})
        assert server.warm is None
        assert not usage._directory().exists()
        assert call(server, model="local_dictation")[0] == 200
        process = server.warm.process
        assert process is not None and process.poll() is None
        assert call(server, model="local_dictation")[0] == 200
        assert process is server.warm.process
        assert process.wait(timeout=9) == 0
    finally:
        server.close()
    assert not fake.requests


def test_refreshed_tariff_is_checked_before_the_first_post(service, monkeypatch):
    from dataclasses import replace
    from depose import catalog, cloud

    old = catalog.read_view()
    fresh = catalog.CatalogView(tuple(
        replace(row, usd_per_1000min=30000, promotion=None) if row.model == MAI else row for row in old.rows))
    original = cloud.PACER.route

    def refresh(route):
        monkeypatch.setattr(catalog, "read_view", lambda: fresh)
        return original(route)

    monkeypatch.setattr(cloud.PACER, "route", refresh)
    fake = Fake()
    status, failure = call(service(fake), model="dictation")
    assert (status, failure["error"]) == (402, "cost-ceiling-exceeded")
    assert not fake.requests
    with dictation.Recovery().open(failure["recovery_id"]) as recording:
        assert recording.read()[2] is False


def test_positive_charge_raises_daily_exposure(service):
    first = Fake(success(usage={"cost": 0.001}))
    assert call(service(first, daily=0.0002), model=MAI)[0] == 200
    next_call = Fake()
    assert call(service(next_call, daily=0.0002), model=MAI)[0] == 402
    assert not next_call.requests


def test_protected_routes_plan_short_pcm_on_the_raw_media_clock(service, tmp_path):
    path = tmp_path / "audio.wav"
    path.write_bytes(wav())
    request, policy, _ = dictation.resolve({"model": "dictation"}, 0.02)
    planned = dictation.engine.plan(request.with_values({"source.location": str(path)}), policy=policy)
    assert planned.status == "planned" and planned.plan["processing"] == "raw"
    assert [route["route"] for route in planned.plan["passes"][0]["routes"]] == list(dictation.DICTATION_ROUTES)


def test_named_setup_inherits_local_routing_and_write_free_retention(service, tmp_path, monkeypatch):
    from support.provider_surface import subprocess_assets

    env, _, _ = subprocess_assets(tmp_path, False)
    for key in ("XDG_DATA_HOME", "XDG_CACHE_HOME", "XDG_CONFIG_HOME", "XDG_STATE_HOME"):
        monkeypatch.setenv(key, env[key])
    path = dictation.settings.settings_path()
    path.parent.mkdir(exist_ok=True)
    path.write_text('[routing]\nbackend = "local"\nmodel = "local:faster-whisper:cpu:large-v3"\n'
                    '[output]\nretention = "none"\n[setups.personal.regions]\nmode = "off"\n')
    upstream = Fake(success())
    status, result = call(service(upstream), model="personal")
    assert not upstream.requests, "An inherited local-only setup sent audio upstream"
    assert (status, result) == (200, {"text": "Example"})
    assert not usage._directory().exists()


def test_service_limits_are_opt_in_and_isolated_from_evidence_spend(service):
    from datetime import datetime, timezone

    path = dictation.settings.settings_path()
    path.parent.mkdir(exist_ok=True)
    path.write_text("[cloud]\nmax_cost_usd = 0.0\n")
    usage._append({"time": datetime.now(timezone.utc).isoformat(), "surface": "run", "outcome": "succeeded",
                   "estimated_usd": 12.0, "reported_usd": 12.0, "cloud_posts": 12, "reused": False})

    opts = dictation.service_options(dictation.settings.read())
    assert opts["request_usd"] is None and opts["daily_usd"] is None

    # Uncapped by default: ignores top-level [cloud] max_cost_usd and evidence usage receipts.
    uncapped_fake = Fake(success(model=MAI), success(model=MAI))
    uncapped = dictation.Dictation(request_usd=None, daily_usd=None, transport=uncapped_fake)
    assert call(uncapped, model="dictation") == (200, {"text": "dictated text"})
    assert call(uncapped, model=MAI, retention="none") == (200, {"text": "dictated text"})
    assert len(uncapped_fake.requests) == 2

    # Opt-in daily_usd ignores evidence receipts, enforces dictation's own spend, and blocks write-free paid work.
    capped_fake = Fake(success(model=MAI, usage={"cost": 0.001}))
    capped = service(capped_fake, daily=0.001, cost=None)
    assert call(capped, model=MAI, retention="none")[0] == 402
    assert call(capped, model="dictation") == (200, {"text": "dictated text"})
    assert call(service(Fake(), daily=0.001, cost=None), model="dictation")[0] == 402

    # Setup-specific dictation cap applies independently of top-level [cloud] max_cost_usd.
    path.write_text("[cloud]\nmax_cost_usd = 10.0\n[setups.dictation.cloud]\nmax_cost_usd = 0.0\n")
    setup_capped = Fake()
    status, failure = call(dictation.Dictation(request_usd=None, daily_usd=None, transport=setup_capped),
                           model="dictation")
    assert (status, failure["error"]) == (402, "cost-ceiling-exceeded")
    assert not setup_capped.requests


def test_dictation_connection_pool_reauthorizes_each_take(monkeypatch):
    from types import SimpleNamespace

    import httpx

    from depose.cloud import HTTPRequest, HTTPTransport, inference_transport

    authorizations = []
    keys = iter(("synthetic-first-key", "synthetic-second-key"))
    created = []

    def reply(request):
        authorizations.append(request.headers["Authorization"])
        return httpx.Response(200, stream=httpx.ByteStream(b'{"text":"synthetic"}'))

    transport = HTTPTransport(transport=httpx.MockTransport(reply), trust_env=False)
    original = transport.client

    def client(timeout):
        connection = original(timeout)
        created.append(connection)
        return connection

    monkeypatch.setattr("depose.keys.resolve", lambda _: SimpleNamespace(value=next(keys)))
    monkeypatch.setattr(transport, "client", client)
    request = HTTPRequest("openrouter", "https://openrouter.ai/api/v1/audio/transcriptions", "application/json", b"{}")
    with transport.connection_pool():
        for _ in range(2):
            with inference_transport(transport, HTTPTransport) as connection:
                connection.prepare(request)
                assert connection(request).status == 200
    assert authorizations == ["Bearer synthetic-first-key", "Bearer synthetic-second-key"]
    assert len(created) == 1 and created[0].is_closed


def test_upload_duration_limit_reports_specific_reason_before_dispatch(service):
    from depose.dictation_http import MAX_SECONDS

    data = io.BytesIO()
    with wave.open(data, "wb") as output:
        output.setparams((1, 2, 8000, 0, "NONE", "not compressed"))
        output.writeframes(bytes(2 * (8000 * MAX_SECONDS + 1)))
    upstream = Fake()
    status, body = call(service(upstream), model=MAI, audio=data.getvalue())
    assert status == 413 and f"{MAX_SECONDS} seconds" in body["error"]
    assert not upstream.requests


def test_upload_size_limit_is_distinct_from_malformed_audio(service, monkeypatch):
    from depose import dictation_http

    monkeypatch.setattr(dictation_http, "MAX_AUDIO", 1024 * 1024)
    upstream = Fake()
    server = service(upstream)
    status, body = call(server, model=MAI, audio=bytes(dictation_http.MAX_AUDIO + 1))
    assert status == 413 and "1 MiB" in body["error"]
    assert call(server, model=MAI, audio=b"invalid")[0] == 400
    assert not upstream.requests


def test_request_body_deadline_reports_timeout_without_dispatch(service, monkeypatch):
    from depose import dictation_http

    monkeypatch.setattr(dictation_http, "INTAKE_SECONDS", .25)
    upstream = Fake()
    left, right = socket.socketpair()
    with left, right, dictation.Server(left.dup(), TOKEN, service(upstream)) as server:
        thread = threading.Thread(target=server.finish_request, args=(left, ("local", 0)))
        thread.start()
        try:
            right.settimeout(4)
            right.sendall((f"POST {ENDPOINT} HTTP/1.1\r\nHost: localhost\r\n"
                           f"Authorization: Bearer {TOKEN.decode()}\r\nContent-Length: 999\r\n"
                           "Content-Type: multipart/form-data; boundary=test\r\n\r\n--test").encode())
            with ClientResponse(right) as reply:
                reply.begin()
                assert reply.status == 408 and "timed out" in json.loads(reply.read())["error"]
        finally:
            thread.join(4)
            assert not thread.is_alive()
    assert not upstream.requests
