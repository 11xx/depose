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
    monkeypatch.setattr(live.adapter, "verify", lambda model: None)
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
    assert not r.connected and not take.exposed and take.issue == "cost-ceiling-exceeded"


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
def test_public_admission_needs_exact_session_offer_and_zdr(monkeypatch, failure):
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
    monkeypatch.setattr(live.adapter.openrouter, "_read", lambda url, _: responses[url].encode())
    if failure:
        with pytest.raises((live.LiveError, ValueError)):
            live.adapter.verify(model)
    else:
        live.adapter.verify(model)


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
    audio.feed(bytes(960002))
    with pytest.raises(live.LiveError, match="partial"):
        audio.next_frame()


def test_policy_change_during_admission_blocks_upgrade(recorder, monkeypatch):
    r = recorder

    def change(_):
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

    def reject(model):
        checked.append(model)
        raise live.LiveError("cost-unverifiable")

    monkeypatch.setattr(live.adapter, "verify", reject)
    monkeypatch.setattr(live.keys, "resolve", lambda *_: pytest.fail("read credential after failed preflight"))
    identifier = r.controller.start()["id"]
    r.controller.stop()
    take = finish(r, identifier)
    assert checked == ["elevenlabs/scribe-v3-live"]
    assert not take.exposed and not r.connected and not r.pasted
