"""The entry points reuse and close their inference client across dispatches."""
from dataclasses import replace

import httpx
import pytest

from ai_transcribe import catalog
from ai_transcribe.cloud import HTTPTransport
from ai_transcribe.generation_reconcile import reconcile_bundle
from ai_transcribe.provider import provide
from support.cloud import TransportTools
from support.cloud_continuation import request_options
from support.cloud_generation import metadata
from support.generation_reconcile import source_bundle
from support.media_stages import FakeTools
from support.provider_list import install_assets
from support.provider_surface import fake_worker

pytestmark = pytest.mark.usefixtures("isolated_lookup_clock")


class Wire(httpx.MockTransport):
    def __init__(self, handler):
        super().__init__(handler)
        self.closed = 0

    def close(self):
        self.closed += 1


def monitored_client(monkeypatch, handler):
    wire = Wire(handler)
    transport = HTTPTransport(transport=wire)
    clients = []
    original = transport.client

    def create(timeout):
        client = original(timeout)
        clients.append(client)
        return client

    monkeypatch.setenv("AI_TRANSCRIBE_OPENAI_API_KEY", "synthetic-direct-key")
    monkeypatch.setenv("AI_TRANSCRIBE_OPENROUTER_API_KEY", "synthetic-router-key")
    monkeypatch.setattr(transport, "client", create)
    monkeypatch.setattr("ai_transcribe.surface.HTTPTransport", lambda: transport)
    monkeypatch.setattr("ai_transcribe.generation_reconcile.HTTPTransport", lambda: transport)
    return wire, clients


def streamed(status, body, **headers):
    return httpx.Response(status, stream=httpx.ByteStream(body), headers=headers)


def test_paid_chunks_retries_continuation_and_lookup_share_client(context, monkeypatch):
    # Distinguishes one run-owned client from per-request clients, inherited timeouts and shared auth/cookies.
    request, policy, store = context
    models = ("microsoft/mai-transcribe-2", "gpt-transcribe")
    candidates = tuple(next(row for row in catalog.cloud_candidates() if row.model == model) for model in models)
    monkeypatch.setattr(catalog, "PRESETS", {**catalog.PRESETS,
        "balanced": replace(catalog.PRESETS["balanced"], candidates=candidates)})
    calls = []

    def handler(req):
        calls.append((req.method, req.url.host))
        assert "cookie" not in req.headers
        if req.method == "GET":
            assert 0 < req.extensions["timeout"]["read"] <= 2
            assert "synthetic-router-key" in req.headers["authorization"]
            return streamed(200, metadata(req.url.params["id"]).body)
        assert req.extensions["timeout"]["read"] == 120 and req.extensions["timeout"]["connect"] == 30
        if req.url.host == "api.openai.com":
            assert req.headers["authorization"] == "Bearer synthetic-direct-key"
            return streamed(200, b'{"text":"Continued."}')
        assert req.headers["authorization"] == "Bearer synthetic-router-key"
        if len(calls) == 1:
            return streamed(200, b'{"text":"First."}', **{
                "X-Generation-Id": "gen-first", "Set-Cookie": "ignored=synthetic; Secure"})
        return streamed(429, b'{"error":{}}')

    wire, clients = monitored_client(monkeypatch, handler)
    request = request_options(request, retry_max_attempts=2, retry_base_seconds=0)
    result = provide(request, store=store, policy=policy, runner=TransportTools(duration=121))
    assert result.status.processing.value == "succeeded", result.to_dict()
    assert calls == [("POST", "openrouter.ai")] * 3 + [("POST", "api.openai.com"),
                                                      ("GET", "openrouter.ai")]
    assert len(clients) == wire.closed == 1 and clients[0].is_closed


@pytest.mark.parametrize("failure,status", [("body", "failed"), ("interrupt", "cancelled")])
def test_dispatch_failure_closes_client(context, monkeypatch, failure, status):
    request, policy, store = context

    def handler(req):
        if failure == "interrupt":
            raise KeyboardInterrupt
        return streamed(200, b"malformed")

    wire, clients = monitored_client(monkeypatch, handler)
    request = request.with_values({"routing.model": "openai:gpt-transcribe"})
    result = provide(request, store=store, policy=policy, runner=TransportTools(duration=1))
    assert result.status.processing.value == status, result.to_dict()
    assert len(clients) == wire.closed == 1 and clients[0].is_closed


def test_standalone_reconciliation_owns_client(context, monkeypatch, tmp_path):
    source = source_bundle(context)
    seen = []

    def handler(req):
        seen.append(req.url.params["id"])
        if len(seen) == 1:
            return streamed(404, b"{}")
        return streamed(200, metadata(seen[-1]).body)

    wire, clients = monitored_client(monkeypatch, handler)
    result = reconcile_bundle(source, bundle_dir=tmp_path / "contribution")
    assert result.status.processing.value == "succeeded"
    assert seen == ["gen-later", "gen-later"]
    assert len(clients) == wire.closed == 1 and clients[0].is_closed


def test_local_work_opens_no_inference_client(context, monkeypatch, tmp_path):
    request, policy, store = context
    install_assets(policy, tmp_path, profile="cpu")
    wire, clients = monitored_client(monkeypatch, lambda _: pytest.fail("local inference attempted HTTP"))
    monkeypatch.setattr("ai_transcribe.cloud.HTTPTransport.client", lambda *a: pytest.fail("opened inference client"))
    result = provide(request.with_values({"routing.offline": True}), store=store, policy=policy,
                     runner=FakeTools(duration=1), worker=fake_worker)
    assert result.status.processing.value == "succeeded"
    assert wire.closed == 0 and clients == []
