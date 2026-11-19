"""Exercise the HTTP entry point, shared accounting and private replay."""
import base64
import io
import json
import os
import socket
import threading
import wave
from http.client import HTTPResponse as ClientResponse

import httpx
import pytest

from ai_transcribe import dictation, keys
from ai_transcribe.cli import main
from ai_transcribe.cloud import HTTPResponse
from ai_transcribe.dictation_http import ENDPOINT
from ai_transcribe.pipeline import usage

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


def call(service, *, token=TOKEN, origin=None, **form):
    multipart = httpx._multipart.MultipartStream(form, {"file": ("audio.wav", wav(), "audio/wav")})
    content_type = multipart.content_type
    body = b"".join(multipart)
    headers = [f"POST {ENDPOINT} HTTP/1.1", "Host: 127.0.0.1",
               f"Content-Type: {content_type}", f"Content-Length: {len(body)}"]
    if token is not None:
        headers.append("Authorization: Bearer " + token.decode("ascii"))
    if origin is not None:
        headers.append("Origin: " + origin)
    left, right = socket.socketpair()
    with left, right:
        with dictation.Server(left.dup(), TOKEN, service) as server:
            thread = threading.Thread(target=server.finish_request, args=(left, ("local", 0)))
            thread.start()
            try:
                right.settimeout(10)
                right.sendall(("\r\n".join(headers) + "\r\n\r\n").encode("ascii") + body)
                with ClientResponse(right) as reply:
                    reply.begin()
                    return reply.status, json.loads(reply.read())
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
    (directory / "settings.toml").write_text(
        "[setups.dictation.cloud]\nretry_max_attempts = 2\nretry_rate_limit_max_attempts = 2\npacing_max_interval_seconds = 0\n")
    waits = []
    monkeypatch.setattr("ai_transcribe.cloud.time.sleep", waits.append)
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
    (directory / "settings.toml").write_text(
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
    from ai_transcribe import catalog, cloud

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
