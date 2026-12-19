"""Synthetic capture and a transcript-only peer, with no model or desktop access."""
import base64
import json
import queue
import threading
from types import SimpleNamespace
from urllib.parse import parse_qs, urlsplit

import pytest

from depose import live
from depose.intake_client import IntakeError
from depose.intake_controller import Controller
from depose.intake_desktop import Indicator
from depose.intake_route import Routes
from depose.intake_store import History

PCM = b"\x00\x20" * 7200
START = {"message_type": "session_started", "config": {
    "commit_strategy": "manual", "sample_rate": 48000, "audio_format": "pcm_48000"}}


class Capture:
    on_pcm = None

    def __init__(self, path, **callbacks):
        self.path = path

    def start(self):
        self.path.write_bytes(b"synthetic")
        self.path.chmod(0o600)
        self.on_pcm(PCM)

    def finish(self):
        if self.on_pcm is not None:
            self.on_pcm(b"\x01\x02")
        return self.path


class Peer:
    def __init__(self):
        self.frames = []
        self.inbound = queue.Queue()
        self.inbound.put(START)
        self.socket = SimpleNamespace(shutdown=lambda *_: self.inbound.put({"message_type": "error"}))
        self.final = {"message_type": "committed_transcript", "text": "Final words"}

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass

    def send(self, payload):
        frame = json.loads(payload)
        self.frames.append(frame)
        if frame["commit"]:
            self.inbound.put(self.final)
        elif len(self.frames) == 1:
            for text in ("First guess", "Revised words"):
                self.inbound.put({"message_type": "partial_transcript", "text": text})

    def recv(self, timeout):
        try:
            return json.dumps(self.inbound.get(timeout=timeout))
        except queue.Empty:
            raise TimeoutError from None


@pytest.fixture
def recorder(tmp_path, monkeypatch):
    import websockets.sync.client

    config = tmp_path / "settings.toml"
    config.write_text('[dictation]\nkeep_history=true\nlive_zdr_workspace=true\n'
                      '[setups.dictation.routing]\nmodel="openrouter:elevenlabs/scribe-v3-live"\n')
    history = History(tmp_path / "takes")
    routes = Routes(tmp_path / "state", config=config)
    peer = Peer()
    connected, packets, pasted = [], [], []
    indicator = Indicator()
    revised = threading.Event()

    def send(packet, **_):
        packets.append(packet)
        if packet.get("text") == "Revised words":
            revised.set()
        return True

    indicator.warm = lambda: None
    indicator._send = send
    indicator.set_theme(dict(indicator.theme, live_transcript=True))

    def connect(url, **kwargs):
        assert history.read(history.ids()[0]).exposed
        connected.append((url, kwargs))
        return peer

    def paste(text, target):
        assert history.read(history.ids()[0]).text() == text
        pasted.append((text, target))

    monkeypatch.setattr(websockets.sync.client, "connect", connect)
    monkeypatch.setattr(live.keys, "resolve", lambda *_: SimpleNamespace(value="fixture"))
    monkeypatch.setattr(live.adapter, "verify", lambda model, **kwargs: None)
    controller = Controller(history, Capture, None, SimpleNamespace(close=lambda: None, model_status=lambda: {}),
                            indicator, lambda: "target", paste, lambda: True, routes=routes)
    try:
        yield SimpleNamespace(controller=controller, peer=peer, pasted=pasted, packets=packets,
                              connected=connected, revised=revised, config=config, history=history)
    finally:
        controller.close()


def finish(rec, identifier):
    rec.controller.processing.submit(lambda: None).result(timeout=5)
    return rec.history.read(identifier)


@pytest.mark.parametrize("model", live.MODELS)
def test_progressive_revisions_before_release_and_final_only_delivery(recorder, model):
    r = recorder
    r.config.write_text(r.config.read_text().replace(live.MODELS[1], model))
    identifier = r.controller.start()["id"]
    assert r.revised.wait(3)
    r.controller._level(identifier, .2)
    assert [p["text"] for p in r.packets[-3:]] == ["First guess", "Revised words", "Revised words"]
    assert not r.pasted and r.history.read(identifier).text() is None
    assert "Revised" not in str(r.controller.status())
    r.controller.stop()
    take = finish(r, identifier)
    assert take.exposed and take.text() == "Final words" and take.state == "dispatched"
    assert r.pasted == [("Final words", "target")]
    (url, options), = r.connected
    assert url.startswith("wss://openrouter.ai/api/alpha/realtime?")
    query = parse_qs(urlsplit(url).query)
    assert set(query) == {"model", "provider", "audio_format", "commit_strategy"}
    assert query["model"] == [model] and query["audio_format"] == ["pcm_48000"]
    assert json.loads(query["provider"][0]) == {"only": ["elevenlabs"], "allow_fallbacks": False}
    assert options["additional_headers"] == {"Authorization": "Bearer fixture"} and options["proxy"] is None
    frames = r.peer.frames
    assert all(f["message_type"] == "input_audio_chunk" and f["sample_rate"] == 48000 for f in frames)
    assert b"".join(base64.b64decode(f["audio_base_64"]) for f in frames) == PCM + b"\x01\x02"
    assert [f["commit"] for f in frames] == [False, False, False, True]
    receipt = (live.usage._directory() / "usage.jsonl").read_text()
    assert "Revised" not in receipt and "Final words" not in receipt and "fixture" not in receipt
    assert json.loads(receipt)["estimated_usd"] == .0044


@pytest.mark.parametrize("mode", ["cancel", "error", "early", "empty", "seal", "shutdown"])
def test_never_deliver_partial_or_automatically_retry(recorder, mode, monkeypatch):
    r = recorder
    identifier = r.controller.start()["id"]
    assert r.revised.wait(3)
    if mode == "shutdown":
        r.controller.close()
        take = r.history.read(identifier)
    else:
        if mode == "cancel":
            r.controller.cancel()
        else:
            if mode == "early":
                r.peer.inbound.put(r.peer.final)
                r.controller.live[identifier].thread.join(2)
            if mode == "error":
                r.peer.final = {"message_type": "error", "error": "private failure"}
            if mode == "empty":
                r.peer.final["text"] = " "
            if mode == "seal":
                monkeypatch.setattr(Capture, "finish", lambda *_: (_ for _ in ()).throw(OSError()))
            r.controller.stop()
        take = finish(r, identifier)
    if mode == "early":
        assert take.issue == "live-early-commit"
    assert take.exposed and take.audio.exists() and not take.text()
    assert not r.pasted and len(r.connected) == 1 and "private failure" not in str(r.packets)
    with pytest.raises(IntakeError, match="charge"):
        r.controller.submit(identifier, paste_only=False, accept_charge=False)
    with pytest.raises(IntakeError, match="file transcription"):
        r.controller.routes.retry(take)


@pytest.mark.parametrize("limit", ["request_usd", "daily_usd"])
def test_reservation_precedes_connection(recorder, limit):
    r = recorder
    r.config.write_text(r.config.read_text() + f"[service]\n{limit}=0.00439\n")
    identifier = r.controller.start()["id"]
    r.controller.stop()
    take = finish(r, identifier)
    expected = "live-request-budget" if limit == "request_usd" else "live-daily-budget"
    assert not r.connected and not take.exposed and take.issue == expected


@pytest.mark.parametrize("change", ['offline=true', 'cloud=false', 'backend="local"',
                                    '[setups.dictation.hints]\nkeywords=["term"]',
                                    '[setups.dictation.hints]\nprompt="example"'])
def test_live_requires_workspace_zdr_and_supported_setup(recorder, change):
    r = recorder
    original = r.config.read_text()
    for config in (original.replace("workspace=true", "workspace=false"), original + change):
        r.config.write_text(config)
        with pytest.raises(IntakeError):
            r.controller.routes.current()


def test_off_is_private_even_on_meter_updates_and_toggle(recorder):
    indicator = recorder.controller.indicator
    indicator.set_theme(dict(indicator.theme, live_transcript=False))
    indicator.update("recording", text="hidden")
    indicator.update("recording", level=.4)
    assert all(p.get("text", "") == "" for p in recorder.packets if "state" in p)
    indicator.set_theme(dict(indicator.theme, live_transcript=True))
    indicator.update("recording", text="visible")
    assert recorder.packets[-1]["text"] == "visible"
    indicator.set_theme(dict(indicator.theme, live_transcript=False))
    assert recorder.packets[-2]["text"] == ""
    indicator.update("recording", level=.2)
    assert recorder.packets[-1]["text"] == ""


@pytest.mark.parametrize("failure", ["zdr", "unit", "price", "provider", "duplicate", "safety", "unspecified", "conflict", None])
def test_public_admission_needs_exact_session_offer_and_zdr(failure):
    import httpx

    model = live.MODELS[0]
    endpoint = {"tag": "elevenlabs", "status": 0, "model_id": model,
                "pricing": {"prompt": "0.22", "completion": "0", "discount": 0}}
    if failure == "provider":
        endpoint["tag"] = "other"
    if failure == "price":
        endpoint["pricing"]["prompt"] = "0.23"
    api, page = live.adapter.openrouter.sources(model)
    offer = {"@type": "UnitPriceSpecification", "name": "Session Hours", "price": .22,
             "priceCurrency": "USD", "unitText": "per second" if failure == "unit" else "per hour"}
    app = {"url": page, "@type": "SoftwareApplication", "offers": [{"priceSpecification": offer}]}
    listed = dict(endpoint, safety_retention=failure == "safety")
    if failure == "unspecified":
        del listed["safety_retention"]
    if failure == "conflict":
        endpoint["safety_retention"] = True
    responses = {
        api: json.dumps({"data": {"id": model, "architecture": {"modality": "audio->text"},
                                  "endpoints": [endpoint] * (2 if failure == "duplicate" else 1)}}),
        page: f'<script type="application/ld+json">{json.dumps(app)}</script>',
        "https://openrouter.ai/api/v1/endpoints/zdr": json.dumps({"data": [] if failure == "zdr" else [listed]}),
    }

    def respond(request):
        return httpx.Response(200, stream=httpx.ByteStream(responses[str(request.url)].encode()))

    with live.adapter.openrouter.public_client(transport=httpx.MockTransport(respond)) as client:
        if failure:
            with pytest.raises((live.LiveError, ValueError)):
                live.adapter.verify(model, client=client)
        else:
            live.adapter.verify(model, client=client)


def test_storage_barrier_and_overflow_fail_closed(recorder, monkeypatch):
    def fail(*_):
        raise OSError("checkpoint failed")

    r = recorder
    monkeypatch.setattr(r.history, "checkpoint", fail)
    identifier = r.controller.start()["id"]
    r.controller.stop()
    take = finish(r, identifier)
    assert not take.exposed and not r.connected and not r.pasted
    assert take.issue == "capture-checkpoint-failed"
    audio = live.AudioBuffer()
    audio.feed(bytes(live._BUFFER_SECONDS * 96000 + 2))
    with pytest.raises(live.LiveError, match="live-buffer-full"):
        audio.next_frame()


def test_policy_change_during_admission_blocks_upgrade(recorder, monkeypatch):
    r = recorder

    def change(_, **kwargs):
        r.config.write_text(r.config.read_text().replace("workspace=true", "workspace=false"))

    monkeypatch.setattr(live.adapter, "verify", change)
    identifier = r.controller.start()["id"]
    r.controller.stop()
    take = finish(r, identifier)
    assert not r.connected and not take.exposed and not r.pasted and take.issue == "settings"


def test_live_can_finish_without_any_preview(recorder):
    r = recorder
    indicator = r.controller.indicator
    indicator.set_theme(dict(indicator.theme, live_transcript=False))
    identifier = r.controller.start()["id"]
    r.controller.stop()
    take = finish(r, identifier)
    assert take.text() == "Final words" and not r.revised.is_set()
    assert all(not p["text"] for p in r.packets if p.get("state") == "recording")


def test_release_cannot_promote_an_uncommitted_partial(recorder):
    r = recorder
    r.peer.final = {"message_type": "partial_transcript", "text": "Not final"}
    identifier = r.controller.start()["id"]
    assert r.revised.wait(3)
    r.controller.stop()
    r.peer.inbound.put({"message_type": "error"})
    take = finish(r, identifier)
    assert take.exposed and not take.text() and not r.pasted


def test_exact_endpoint_consent_without_workspace_assertion(recorder):
    r = recorder
    model = "openrouter:elevenlabs/scribe-v3-live"
    config = r.config.read_text().replace("live_zdr_workspace=true", f'live_zdr_endpoint="{model}"')
    r.config.write_text(config.replace(model, "openrouter:elevenlabs/scribe-v2-realtime", 1))
    with pytest.raises(IntakeError):
        r.controller.routes.current()
    r.config.write_text(config)
    route, _ = r.controller.routes.current()
    assert route.zdr and route.pinned_route == model
    identifier = r.controller.start()["id"]
    assert r.revised.wait(3)
    r.controller.stop()
    assert finish(r, identifier).text() == "Final words"
    assert len(r.connected) == 1


def test_endpoint_policy_refusal_precedes_key_and_connection(recorder, monkeypatch):
    r = recorder
    r.config.write_text(r.config.read_text().replace(
        "live_zdr_workspace=true", 'live_zdr_endpoint="openrouter:elevenlabs/scribe-v3-live"'))
    checked = []

    def reject(model, **kwargs):
        checked.append(model)
        raise live.LiveError("cost-unverifiable")

    monkeypatch.setattr(live.adapter, "verify", reject)
    monkeypatch.setattr(live.keys, "resolve", lambda *_: pytest.fail("read credential after failed preflight"))
    identifier = r.controller.start()["id"]
    r.controller.stop()
    take = finish(r, identifier)
    assert checked == ["elevenlabs/scribe-v3-live"]
    assert not take.exposed and not r.connected and not r.pasted


def test_delayed_open_and_backlog_preserve_every_sample(recorder, monkeypatch):
    import websockets.sync.client

    r = recorder
    connect = websockets.sync.client.connect
    recv = r.peer.recv
    open_timeouts = []
    startup_timeouts = []
    buffered = bytes(11 * 96000)

    def slow_connect(url, **options):
        open_timeouts.append(options["open_timeout"])
        if options["open_timeout"] <= 6:
            raise TimeoutError("fixture")
        return connect(url, **options)

    def slow_start(timeout):
        if not startup_timeouts:
            startup_timeouts.append(timeout)
            if timeout <= 6:
                raise TimeoutError("fixture")
        return recv(timeout)

    monkeypatch.setattr(websockets.sync.client, "connect", slow_connect)
    monkeypatch.setattr(r.peer, "recv", slow_start)
    monkeypatch.setattr("test_live.PCM", buffered)
    identifier = r.controller.start()["id"]
    r.controller.stop()
    take = finish(r, identifier)
    assert take.text() == "Final words"
    assert len(open_timeouts) == len(startup_timeouts) == 1
    assert b"".join(base64.b64decode(f["audio_base_64"]) for f in r.peer.frames) == buffered + b"\x01\x02"


@pytest.mark.parametrize("failure,issue", [
    ("open", "live-connect-timeout"), ("start", "live-start-timeout"),
    (401, "credential-rejected"), (403, "live-access-denied"), (402, "live-balance"), (504, "live-gateway-timeout"),
    (502, "live-bad-gateway"), (503, "live-service-unavailable"),
    ("error", "live-provider-error"), ("close", "live-disconnected")])
def test_failure_phase_is_actionable_and_content_free(recorder, monkeypatch, failure, issue):
    import websockets.sync.client
    from websockets.exceptions import InvalidStatus

    r = recorder
    notices = []
    r.controller.notifier = SimpleNamespace(credential_failed=lambda *parts: notices.append(parts))
    secret = "untrusted private reply"
    if isinstance(failure, int) or failure == "open":
        def reject(*_, **kwargs):
            if failure == "open":
                raise TimeoutError(secret)
            raise InvalidStatus(SimpleNamespace(status_code=failure, body=secret))
        monkeypatch.setattr(websockets.sync.client, "connect", reject)
    elif failure in ("start", "close"):
        def fail(timeout):
            if failure == "start":
                raise TimeoutError(secret)
            raise OSError(secret)
        monkeypatch.setattr(r.peer, "recv", fail)
    else:
        r.peer.final = {"message_type": "error", "error": secret}
    identifier = r.controller.start()["id"]
    r.controller.stop()
    take = finish(r, identifier)
    assert take.issue == issue
    if failure == 401:
        assert notices == [(identifier, issue, {"backend": "openrouter", "http_status": 401})]
    else:
        assert not notices
    assert take.exposed and take.audio.exists() and not take.text() and not r.pasted
    assert secret not in str(r.packets) + str(take.record()) + (live.usage._directory() / "usage.jsonl").read_text()
    assert "audio saved" in r.packets[-1]["text"] and "reply missing" not in r.packets[-1]["text"]


@pytest.mark.parametrize("extra", [{}, {"commit_strategy": None}])
def test_native_start_can_omit_manual_default(recorder, extra):
    r = recorder
    start = r.peer.inbound.get_nowait()
    config = {"sample_rate": 48000, "audio_format": "pcm_48000", "model_id": "scribe_v3_live",
              "include_timestamps": False, **extra}
    r.peer.inbound.put({**start, "config": config})
    identifier = r.controller.start()["id"]
    r.controller.stop()
    take = finish(r, identifier)
    assert take.text() == "Final words"
    assert r.pasted == [("Final words", "target")]
    assert parse_qs(urlsplit(r.connected[0][0]).query)["commit_strategy"] == ["manual"]


@pytest.mark.parametrize("extra", [
    {"commit_strategy": "vad"}, {"commit_strategy": "turn_prediction"},
    {"commit_strategy": "unrecognized"}, {"audio_format": "pcm_16000"}, {"sample_rate": 16000},
])
def test_contradictory_session_settings_block_audio(recorder, extra):
    r = recorder
    start = r.peer.inbound.get_nowait()
    r.peer.inbound.put({**start, "config": {**start["config"], **extra}})
    identifier = r.controller.start()["id"]
    r.controller.stop()
    take = finish(r, identifier)
    assert take.issue == "live-protocol" and take.exposed
    assert not r.peer.frames and not take.text() and not r.pasted


@pytest.mark.parametrize("missing_final", [True, False])
def test_long_take_accumulates_segments_only_after_requested_commits(recorder, monkeypatch, missing_final):
    r = recorder
    original = r.peer.send
    commits = []
    expected = bytes(24 * 96000)
    monkeypatch.setattr("test_live.PCM", expected)
    ack = threading.Event()

    def respond(payload):
        if json.loads(payload)["commit"]:
            commits.append(True)
            r.peer.final = {"message_type": "committed_transcript",
                            "text": "First segment" if len(commits) == 1 else "Final segment"}
            if missing_final and len(commits) == 2:
                r.peer.final = {"message_type": "error"}
        original(payload)
        if len(commits) == 1:
            ack.set()

    r.peer.send = respond
    identifier = r.controller.start()["id"]
    try:
        assert ack.wait(2)
        assert not r.history.read(identifier).text() and not r.pasted
        r.peer.inbound.put({"message_type": "partial_transcript", "text": "Revised words"})
    finally:
        r.controller.stop()
    take = finish(r, identifier)
    assert len(commits) == 2
    if missing_final:
        assert take.text() is None and not r.pasted and take.exposed
    else:
        assert take.text() == "First segment Final segment"
        assert r.pasted == [(take.text(), "target")]
    assert b"".join(base64.b64decode(f["audio_base_64"]) for f in r.peer.frames) == expected + b"\x01\x02"


def test_segment_boundary_does_not_force_a_short_tail():
    audio = live.AudioBuffer()
    audio.feed(bytes(23 * 96000))
    audio.seal()
    frames = []
    while True:
        block, commit, final = audio.next_frame()
        frames.append((len(block), commit))
        if final:
            break
    assert sum(n for n, _ in frames) == 23 * 96000
    assert sum(commit for _, commit in frames) == 1


def _public_metadata_payloads(model, *, price="0.22", safety_retention=False, zdr_present=True):
    api, page = live.adapter.openrouter.sources(model)
    zdr = f"{live.adapter.openrouter.ORIGIN}/api/v1/endpoints/zdr"
    endpoint = {"tag": "elevenlabs", "status": 0, "model_id": model,
                "pricing": {"prompt": price, "completion": "0", "discount": 0}}
    listed = dict(endpoint, safety_retention=safety_retention)
    offer = {"@type": "UnitPriceSpecification", "name": "Session Hours", "price": float(price),
             "priceCurrency": "USD", "unitText": "per hour"}
    app = {"url": page, "@type": "SoftwareApplication", "offers": [{"priceSpecification": offer}]}
    return {
        api: ("application/json", json.dumps({
            "data": {"id": model, "architecture": {"modality": "audio->text"}, "endpoints": [endpoint]}
        }).encode("utf-8")),
        zdr: ("application/json", json.dumps({"data": [listed] if zdr_present else []}).encode("utf-8")),
        page: ("text/html", f'<script type="application/ld+json">{json.dumps(app)}</script>'.encode("utf-8")),
    }


def test_parallel_public_metadata_overlap_cookie_isolation_and_daemon_reuse(tmp_path, monkeypatch):
    import httpx
    import websockets.sync.client

    model = live.MODELS[1]
    api, page = live.adapter.openrouter.sources(model)
    zdr = f"{live.adapter.openrouter.ORIGIN}/api/v1/endpoints/zdr"
    payloads = _public_metadata_payloads(model)

    # Set proxy env vars to prove trust_env=False ignores them.
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:9")
    monkeypatch.setenv("ALL_PROXY", "http://127.0.0.1:9")

    barrier = threading.Barrier(3, timeout=3.0)
    calls = []
    calls_lock = threading.Lock()
    active_now = 0
    max_concurrent = 0
    clients = []

    class OverlapTransport(httpx.BaseTransport):
        def handle_request(self, request):
            nonlocal active_now, max_concurrent
            url = str(request.url)
            assert "authorization" not in request.headers
            assert "cookie" not in request.headers
            assert request.headers.get("accept-encoding") == "identity"
            expected_accept, body = payloads[url]
            assert request.headers.get("accept") == expected_accept
            with calls_lock:
                active_now += 1
                max_concurrent = max(max_concurrent, active_now)
                calls.append(url)
            try:
                # Barrier fails if the three GETs do not execute concurrently.
                barrier.wait()
                return httpx.Response(
                    200,
                    headers={"Content-Type": expected_accept, "Set-Cookie": "session=must-not-persist; Path=/"},
                    stream=httpx.ByteStream(body),
                )
            finally:
                with calls_lock:
                    active_now -= 1

    transport = OverlapTransport()

    def make_client():
        client = live.adapter.openrouter.public_client(transport=transport)
        clients.append(client)
        return client

    pool = live.adapter.PublicClientPool(factory=make_client)

    config = tmp_path / "settings.toml"
    config.write_text('[dictation]\nkeep_history=true\nlive_zdr_workspace=true\n'
                      f'[setups.dictation.routing]\nmodel="openrouter:{model}"\n')
    history = History(tmp_path / "takes")
    routes = Routes(tmp_path / "state", config=config)
    indicator = Indicator()
    indicator.warm = lambda: None
    indicator._send = lambda *_, **__: True

    peers = []
    connected = []
    pasted = []

    def connect(url, **kwargs):
        peer = Peer()
        peers.append(peer)
        connected.append((url, kwargs))
        return peer

    monkeypatch.setattr(websockets.sync.client, "connect", connect)
    monkeypatch.setattr(live.keys, "resolve", lambda *_: SimpleNamespace(value="fixture-secret"))

    controller = Controller(
        history, Capture, None, SimpleNamespace(close=lambda: None, model_status=lambda: {}),
        indicator, lambda: "target", lambda text, target: pasted.append((text, target)),
        lambda: True, routes=routes, live_http=pool,
    )
    try:
        # Lazy pool: zero HTTP clients created before a live take runs.
        assert clients == [] and calls == []

        # Take 1: all three GETs overlap concurrently on one lazily created client.
        id1 = controller.start()["id"]
        controller.stop()
        controller.processing.submit(lambda: None).result(timeout=5)
        take1 = history.read(id1)
        assert take1.text() == "Final words" and take1.state == "dispatched"
        assert len(clients) == 1 and not clients[0].is_closed
        assert max_concurrent == 3 and set(calls) == {api, zdr, page} and len(calls) == 3

        # Take 2: reuses the exact same HTTP client and performs three fresh parallel GETs.
        barrier.reset()
        id2 = controller.start()["id"]
        controller.stop()
        controller.processing.submit(lambda: None).result(timeout=5)
        take2 = history.read(id2)
        assert take2.text() == "Final words" and take2.state == "dispatched"
        assert len(clients) == 1 and len(calls) == 6
        assert len(connected) == 2 and len(pasted) == 2
    finally:
        controller.close()

    assert clients[0].is_closed


@pytest.mark.parametrize("drift", ["zdr_removed", "safety_retention", "price_changed"])
def test_reused_client_never_caches_stale_metadata_across_takes(tmp_path, monkeypatch, drift):
    import httpx
    import websockets.sync.client

    model = live.MODELS[1]
    state = {"payloads": _public_metadata_payloads(model)}
    clients = []
    requests_seen = []

    class MutatingTransport(httpx.BaseTransport):
        def handle_request(self, request):
            url = str(request.url)
            requests_seen.append(url)
            media, body = state["payloads"][url]
            return httpx.Response(200, headers={"Content-Type": media}, stream=httpx.ByteStream(body))

    transport = MutatingTransport()

    def make_client():
        client = live.adapter.openrouter.public_client(transport=transport)
        clients.append(client)
        return client

    pool = live.adapter.PublicClientPool(factory=make_client)
    config = tmp_path / "settings.toml"
    config.write_text('[dictation]\nkeep_history=true\nlive_zdr_workspace=true\n'
                      f'[setups.dictation.routing]\nmodel="openrouter:{model}"\n')
    history = History(tmp_path / "takes")
    routes = Routes(tmp_path / "state", config=config)
    indicator = Indicator()
    indicator.warm = lambda: None
    indicator._send = lambda *_, **__: True

    key_calls = []
    connected = []
    monkeypatch.setattr(websockets.sync.client, "connect", lambda *a, **kw: (connected.append(a), Peer())[1])
    monkeypatch.setattr(live.keys, "resolve", lambda *a: (key_calls.append(a), SimpleNamespace(value="secret"))[1])

    controller = Controller(
        history, Capture, None, SimpleNamespace(close=lambda: None, model_status=lambda: {}),
        indicator, lambda: "target", lambda *_: None, lambda: True, routes=routes, live_http=pool,
    )
    try:
        id1 = controller.start()["id"]
        controller.stop()
        controller.processing.submit(lambda: None).result(timeout=5)
        assert history.read(id1).text() == "Final words"
        assert len(clients) == 1 and len(key_calls) == 1 and len(connected) == 1

        # Mutate live metadata before take 2 while reusing the exact same client.
        if drift == "zdr_removed":
            state["payloads"] = _public_metadata_payloads(model, zdr_present=False)
        elif drift == "safety_retention":
            state["payloads"] = _public_metadata_payloads(model, safety_retention=True)
        else:
            state["payloads"] = _public_metadata_payloads(model, price="0.25")

        id2 = controller.start()["id"]
        controller.stop()
        controller.processing.submit(lambda: None).result(timeout=5)
        take2 = history.read(id2)
        expected = "live-zdr-unverified" if drift in ("zdr_removed", "safety_retention") else "cost-unverifiable"
        assert take2.issue == expected
        assert not take2.exposed and take2.text() is None
        assert len(clients) == 1 and len(requests_seen) == 6
        assert len(key_calls) == 1 and len(connected) == 1
    finally:
        controller.close()


@pytest.mark.parametrize("mode", ["redirect", "http500", "timeout", "encoding", "oversize"])
def test_parallel_metadata_failure_controls_fail_closed(mode):
    import httpx

    model = live.MODELS[0]
    api, page = live.adapter.openrouter.sources(model)
    zdr = f"{live.adapter.openrouter.ORIGIN}/api/v1/endpoints/zdr"
    payloads = _public_metadata_payloads(model)
    seen = []

    class FaultTransport(httpx.BaseTransport):
        def handle_request(self, request):
            url = str(request.url)
            seen.append(url)
            media, body = payloads[url]
            if url == zdr:
                if mode == "redirect":
                    return httpx.Response(302, headers={"Location": "https://example.invalid/zdr"})
                if mode == "http500":
                    return httpx.Response(500, stream=httpx.ByteStream(b"server error"))
                if mode == "timeout":
                    raise httpx.ReadTimeout("timed out")
                if mode == "encoding":
                    return httpx.Response(200, headers={"Content-Encoding": "gzip"}, stream=httpx.ByteStream(body))
                if mode == "oversize":
                    return httpx.Response(200, headers={"Content-Type": media},
                                          stream=httpx.ByteStream(b"x" * (4 * 1024 * 1024 + 1)))
            return httpx.Response(200, headers={"Content-Type": media}, stream=httpx.ByteStream(body))

    with live.adapter.openrouter.public_client(transport=FaultTransport()) as client:
        with pytest.raises((live.LiveError, live.adapter.openrouter.PriceUnavailable)):
            live.adapter.verify(model, client=client)
    assert "https://example.invalid/zdr" not in seen


def test_parallel_metadata_verify_honors_cancellation():
    import httpx

    model = live.MODELS[0]
    payloads = _public_metadata_payloads(model)
    started = threading.Event()
    cancelled = threading.Event()

    class ChunkedStream(httpx.SyncByteStream):
        def __iter__(self):
            started.set()
            # Yield chunks while waiting for cancellation to interrupt promptly.
            for _ in range(50):
                yield b" "
                if cancelled.wait(0.02):
                    yield b" "
                    return

    class SlowTransport(httpx.BaseTransport):
        def handle_request(self, request):
            url = str(request.url)
            media, body = payloads[url]
            if url.endswith("/zdr"):
                return httpx.Response(200, headers={"Content-Type": media}, stream=ChunkedStream())
            return httpx.Response(200, headers={"Content-Type": media}, stream=httpx.ByteStream(body))

    errors = []

    def run():
        with live.adapter.openrouter.public_client(transport=SlowTransport()) as client:
            try:
                live.adapter.verify(model, client=client, cancelled=cancelled)
            except Exception as exc:
                errors.append(exc)

    worker = threading.Thread(target=run)
    worker.start()
    assert started.wait(2.0)
    cancelled.set()
    worker.join(timeout=3.0)
    assert not worker.is_alive()
    assert len(errors) == 1 and isinstance(errors[0], live.LiveError) and errors[0].code == "cancelled"


def test_file_route_take_never_opens_live_metadata_pool(tmp_path):
    config = tmp_path / "settings.toml"
    config.write_text("[dictation]\nkeep_history=true\n")
    history = History(tmp_path / "takes")
    routes = Routes(tmp_path / "state", config=config)
    indicator = Indicator()
    indicator.warm = lambda: None
    indicator._send = lambda *_, **__: True
    pool_opened = []
    pool = live.adapter.PublicClientPool(factory=lambda: pool_opened.append(True))
    engine = SimpleNamespace(
        transcribe=lambda path, expose, **_: (expose(), "Ordinary file text")[1],
        close=lambda: None,
        model_status=lambda: {},
    )
    pasted = []
    controller = Controller(
        history, Capture, None, engine, indicator, lambda: "target",
        lambda text, target: pasted.append((text, target)), lambda: True,
        routes=routes, live_http=pool,
    )
    try:
        identifier = controller.start()["id"]
        controller.stop()
        controller.processing.submit(lambda: None).result(timeout=5)
        assert history.read(identifier).text() == "Ordinary file text"
        assert pasted == [("Ordinary file text", "target")]
        assert pool_opened == []
    finally:
        controller.close()


@pytest.mark.parametrize("kind,reason,issue,hint", [
    ("pass", "store-locked", "credential-store-locked", "GPG locked"),
    ("secret-service", "store-locked", "credential-store-locked", "Keyring locked"),
    ("pass", "store-timeout", "credential-store-locked", "timed out"),
    ("pass", "store-empty", "credential-unavailable", "key missing"),
    (None, "absent", "credential-unavailable", "key missing"),
])
def test_live_key_failure_guides_recovery_without_replay(recorder, monkeypatch, kind, reason, issue, hint):
    import select

    from depose.intake_notify import CredentialNotifier

    r = recorder
    notices, unlocks, retries = [], [], []

    def resolve(backend):
        source = live.keys.Source(kind, "private-entry", "registry") if kind else None
        raise live.keys.KeyUnavailable(backend, reason, "private diagnostic", source)

    def notify(**notice):
        notices.append(notice)
        return 42

    def unlock(backend):
        unlocks.append(backend)
        if len(unlocks) == 1:
            raise live.keys.KeyUnavailable(backend, reason, "cancelled")

    monkeypatch.setattr(live.keys, "resolve", resolve)
    bus = SimpleNamespace(fileno=lambda: 0, process=lambda: None, close=lambda: None, notify=notify)
    notifier = CredentialNotifier(bus_factory=lambda *_: bus, unlock_backend=unlock, on_unlock_retry=retries.append)
    r.controller.notifier = notifier
    try:
        identifier = r.controller.start()["id"]
        r.controller.stop()
        take = finish(r, identifier)
        assert (take.state, take.issue, take.exposed) == ("failed", issue, False)
        assert take.audio.exists() and not take.text() and not r.connected and not r.pasted
        assert not (live.usage._directory() / "usage.jsonl").exists()
        notifier.process()
        notice, = notices
        assert "OpenRouter" in notice["body"] and hint in r.packets[-1]["text"]
        assert "private" not in str([notices, r.packets, take.record(), notifier._contexts])
        assert not unlocks
        if issue == "credential-unavailable":
            assert not notice["actions"] and "depose key set openrouter" in notice["body"]
            return
        assert "depose key unlock openrouter" in notice["body"]
        assert "depose key unlock openrouter" in r.packets[-1]["text"]
        if kind == "pass" and reason == "store-locked":
            assert "pass" in notice["body"] and "GPG" in notice["body"]
            assert notice["actions"] == [("unlock", "Unlock GPG")]
        for attempt in (1, 2):
            current = notices[-1]
            assert [key for key, _ in current["actions"]] == ["unlock"]
            assert "retry" not in current["body"].lower()
            notifier._handle_action(42, "unlock-retry")
            assert not notifier._unlocking and len(unlocks) == attempt - 1
            notifier._handle_action(42, "unlock")
            assert select.select([notifier.wake_fileno()], [], [], 3)[0]
            notifier.process()
            assert unlocks == ["openrouter"] * attempt
        assert "next" in notices[-1]["body"] and "saved" in notices[-1]["body"]
        assert not retries and not r.connected and not r.pasted
    finally:
        notifier.close()


def test_minute_plus_stream_keeps_one_connection_and_pastes_only_complete_text(recorder, monkeypatch):
    r = recorder
    frames = 0
    commits = []
    chunks = queue.Queue()
    original = r.peer.send

    def reply(payload):
        nonlocal frames
        frame = json.loads(payload)
        frames += len(base64.b64decode(frame["audio_base_64"]))
        if frame["commit"]:
            commits.append(f"Part {len(commits) + 1}")
            r.peer.final = {"message_type": "committed_transcript", "text": commits[-1]}
        original(payload)
        if frame["commit"]:
            chunks.put(True)

    r.peer.send = reply
    block = bytes(24 * 96000)
    monkeypatch.setattr("test_live.PCM", block)
    identifier = r.controller.start()["id"]
    session = r.controller.live[identifier]
    try:
        for _ in range(3):
            assert chunks.get(timeout=3)
            assert not r.pasted and not r.history.read(identifier).text()
            session.audio.feed(block)
        assert chunks.get(timeout=3)
    finally:
        r.controller.stop()
    take = finish(r, identifier)
    assert frames == 4 * len(block) + 2
    assert len(r.connected) == 1 and len(commits) == 5
    assert take.text() == " ".join(commits) and r.pasted == [(take.text(), "target")]


@pytest.mark.parametrize("ceiling", ["request", "daily", "none"])
def test_live_renewal_respects_time_and_both_limits(monkeypatch, ceiling):
    now = [0]
    monkeypatch.setattr(live, "time", SimpleNamespace(monotonic=lambda: now[0]))
    request = ".005" if ceiling == "request" else None
    daily = ".005" if ceiling == "daily" else None
    budget = live._SessionBudget(request, daily)
    budget.daily.reserve(live._RESERVE)
    now[0] = 59
    budget.check()
    assert budget.cost == live._RESERVE
    now[0] = 61
    budget.check()
    if ceiling != "none":
        assert budget.cost == live._RESERVE
        now[0] = 65
        with pytest.raises(live.LiveError, match=f"live-{ceiling}-budget"):
            budget.check()
        return
    assert budget.cost == live.Decimal(".0066")
    for second in range(62, 1793):
        now[0] = second
        budget.check()
    assert budget.cost == live.Decimal(".11")
    now[0] = 1793
    interrupted = []
    budget.watch(lambda: interrupted.append(True))
    assert interrupted == [True]
    with pytest.raises(live.LiveError, match="live-session-limit"):
        budget.check()
    ledger, = (live.usage._directory() / "dictation-exposure").iterdir()
    assert live.Decimal(ledger.read_text()) == budget.cost


@pytest.mark.parametrize("failure,issue", [
    ("session_time_limit_exceeded", "live-provider-duration"),
    ("queue_overflow", "live-provider-queue"),
    ("quota_exceeded", "live-provider-quota"),
    ("chunk_size_exceeded", "live-chunk-size"),
    ("commit_throttled", "live-commit-throttled"),
    ("insufficient_audio_activity", "live-insufficient-audio"),
    ("arbitrary private server message", "live-provider-error"),
    ((1000, "max_session_duration"), "live-provider-duration"),
    ((1000, "idle_timeout"), "live-idle-timeout"),
    ((1008, "budget_exhausted"), "live-provider-budget"),
    ((1011, "buffer_overflow"), "live-relay-buffer"),
    ((1012, "server_restart"), "live-relay-restart"),
    ((1011, "arbitrary private server message"), "live-disconnected"),
])
def test_live_failure_reason_reaches_history_without_provider_text(recorder, failure, issue):
    from websockets.exceptions import ConnectionClosedError
    from websockets.frames import Close

    r = recorder
    identifier = r.controller.start()["id"]
    assert r.revised.wait(3)
    if isinstance(failure, tuple):
        def closed(_payload):
            raise ConnectionClosedError(Close(*failure), None)
        r.peer.send = closed
    else:
        r.peer.final = {"message_type": failure, "error": "arbitrary private server message"}
    r.controller.stop()
    take = finish(r, identifier)
    assert take.issue == issue and not take.text() and not r.pasted
    assert "audio saved" in r.packets[-1]["text"] and "Check saved take" not in str(r.packets)
    assert "private server" not in str(r.packets) + str(take.record())
    assert len(r.connected) == 1


def test_live_has_no_independent_total_sample_cutoff():
    audio = live.AudioBuffer()
    block = bytes(live._FRAME)
    for _ in range(30 * 60 * 20):
        audio.feed(block)
        audio.next_frame()
    audio.seal()
    while not audio.next_frame()[2]:
        pass


def test_local_backlog_is_not_a_provider_outage(recorder, monkeypatch):
    r = recorder
    monkeypatch.setattr(live, "_BUFFER_SECONDS", 0)
    identifier = r.controller.start()["id"]
    r.controller.stop()
    take = finish(r, identifier)
    assert take.issue == "live-buffer-full" and not take.exposed and not r.connected
    assert "buffer" in r.packets[-1]["text"] and not r.pasted


@pytest.mark.parametrize("preview", [False, True])
def test_live_stops_during_capture_without_reporting_saved_audio_early(recorder, preview):
    r = recorder
    indicator = r.controller.indicator
    indicator.set_theme(dict(indicator.theme, live_transcript=preview))
    identifier = r.controller.start()["id"]
    session = r.controller.live[identifier]
    r.peer.inbound.put({"message_type": "session_time_limit_exceeded", "error": "private"})
    session.thread.join(3)
    assert session.error == "live-provider-duration" and r.controller.status()["state"] == "recording"
    r.controller._level(identifier, .4)
    assert r.packets[-1]["text"] == ("Remote session limit reached, still recording locally" if preview else "")
    r.controller.stop()
    take = finish(r, identifier)
    assert take.issue == "live-provider-duration" and not r.pasted
    assert r.packets[-1]["text"] == "Remote session limit reached, audio saved"


def test_failure_vocabulary_is_displayable_and_content_free():
    from depose.intake_issues import TRANSCRIPTION_FAILURES, failure_message, history_label

    for code in (*live.adapter._HTTP_FAILURES.values(), *live.adapter._SCRIBE_FAILURES.values(),
                 *live.adapter._CLOSE_FAILURES.values()):
        assert code in TRANSCRIPTION_FAILURES
    for code in TRANSCRIPTION_FAILURES:
        text = failure_message(code)
        assert len(text.split()) <= 8 and text != "Check saved take"
        assert text.startswith(history_label(code))
    assert history_label("untrusted text") == "Check saved take"


@pytest.mark.parametrize("size,issue", [(1, "live-final-timeout"), (24, "live-segment-timeout")])
def test_timeout_names_the_pending_commit(monkeypatch, size, issue):
    audio = live.AudioBuffer()
    audio.feed(bytes(size * 96000))
    audio.seal()
    now = [0]
    monkeypatch.setattr(live.adapter, "time", SimpleNamespace(monotonic=lambda: now[0]))
    peer = Peer()
    peer.send = lambda payload: None

    def read(timeout):
        if timeout == live.adapter.START_TIMEOUT:
            return json.dumps(START)
        now[0] += 1
        raise TimeoutError

    peer.recv = read
    with pytest.raises(live.LiveError, match=issue):
        live.adapter.transcribe(peer, audio, lambda: None, lambda text: None)


def test_switching_a_live_take_to_audio_ends_the_stream_and_keeps_recording(recorder, tmp_path):
    r = recorder
    files = []
    r.controller.export_audio = lambda take: tmp_path / "note.ogg"
    r.controller.paste_file = lambda path, target: files.append((path.name, target))
    identifier = r.controller.start()["id"]
    assert r.revised.wait(3)
    session = r.controller.live[identifier]
    capture = r.controller.active[1]
    assert r.controller.key("audio", 10)["audio"] is True
    assert session.cancelled.is_set() and capture.on_pcm is None
    session.thread.join(3)
    assert r.packets[-1]["text"] == "Audio note"
    assert r.controller.status()["recording"] == identifier
    r.controller.stop()
    take = finish(r, identifier)
    assert files == [("note.ogg", "target")] and r.pasted == []
    assert take.output == "audio" and take.state == "dispatched" and take.audio.exists() and not take.text()
