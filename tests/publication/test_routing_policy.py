from dataclasses import replace
from pathlib import Path
import httpx
import pytest
from ai_transcribe import cli
from ai_transcribe.cloud import HTTPResponse, TransportUnavailable
from ai_transcribe.domain import ErrorCode, Processing
from ai_transcribe.evidence import verify_bundle
from ai_transcribe.provider import provide
from ai_transcribe.settings import settings_path
from support.media_stages import FakeTools
from support.provider_list import install_assets
from support.provider_surface import records
from support.everyday import transcript, current
from support.routing_policy import one_cloud


@pytest.mark.parametrize("failure,code", [(TransportUnavailable, ErrorCode.CREDENTIAL_UNAVAILABLE),
    (httpx.ConnectError, ErrorCode.CLOUD_UNAVAILABLE)])
def test_later_cloud_unavailability_preserves_partial_output(context, tmp_path, monkeypatch, failure, code):
    request, policy, store = context
    install_assets(policy, tmp_path, profile="cpu")
    one_cloud(monkeypatch)
    calls = []
    def transport(payload):
        calls.append(payload)
        if len(calls) == 1:
            return HTTPResponse(200, b'{"text":"Example", "usage":{"cost":0.001}}')
        raise failure("example later refusal")
    result = provide(replace(request, prefer="cloud"), store=store, policy=policy, runner=FakeTools(duration=121),
                     worker=lambda *a, **k: pytest.fail("partial cloud result fell back"), http_transport=transport)
    assert result.status.processing is Processing.FAILED
    assert result.counts["utterances"] == 1 and len(calls) == (4 if failure is httpx.ConnectError else 2)
    assert code in {p.code for p in result.problems}
    assert not result.data["fallbacks"]
    assert verify_bundle(Path(request.bundle_dir)) == ()


def test_cli_allow_fallback_recovers_disabled_policy(command, tmp_path, capsys):
    argv, request, policy, store, tools, calls = command
    install_assets(policy, tmp_path, profile="cpu")
    path = settings_path()
    path.parent.mkdir(parents=True)
    path.write_text('[routing]\nprefer = "cloud"\nfallback = false\n[cloud]\nmax_cost_usd = 0.0')
    assert cli.main(argv) == 4
    capsys.readouterr()
    assert not calls["worker"] and not calls["http"]
    assert cli.main([*argv, "--fallback"]) == 0
    exported, _ = transcript(capsys)
    _, bundle = current(exported.parent)
    assert calls["worker"] and not calls["http"]
    effective = next(r for r in records(bundle) if r.kind == "route-plan").data["policy"]["routing_policy"]
    assert effective["fallback"] == {"value": True, "source": "request"}


@pytest.mark.parametrize("selection", [{"backend": "openai"}, {"engine": "openai", "model": "gpt-transcribe"},
                                       {"prefer": "cloud", "fallback": False}])
def test_cloud_only_jobs_skip_local_asset_observation(context, monkeypatch, selection):
    request, policy, store = context
    one_cloud(monkeypatch)
    monkeypatch.setattr("ai_transcribe.provider._local_routes", lambda *args: pytest.fail("local assets observed"))
    result = provide(replace(request, **selection), store=store, policy=policy, runner=FakeTools(duration=1),
                     worker=lambda *args, **kwargs: pytest.fail("local worker started"),
                     http_transport=lambda payload: HTTPResponse(200, b'{"text":"Example"}'))
    assert result.status.processing is Processing.SUCCEEDED, result.to_dict()
    assert verify_bundle(Path(request.bundle_dir)) == ()


