from ai_transcribe.evidence import read_bytes
from dataclasses import replace
from pathlib import Path

import httpx
import pytest

from ai_transcribe import catalog, cli
from ai_transcribe.cloud import HTTPResponse, TransportUnavailable
from ai_transcribe.domain import ErrorCode, EvidenceManifest, Processing
from ai_transcribe.evidence import verify_bundle
from ai_transcribe.provider import ProviderQuery, provide
from ai_transcribe.resolution import PlanRequest, RoutePlan, resolve_plan
from ai_transcribe.settings import settings_path
from test_media_stages import FakeTools
from test_provider_list import install_assets, policy
from test_provider_surface import context, fake_worker, records
from test_everyday import command, transcript, current


def one_cloud(monkeypatch, rate=.0075):
    row = next(row for row in catalog.cloud_candidates() if row.backend == "openai" and row.model == "gpt-transcribe")
    row = replace(row, usd_per_1000min=None if rate is None else rate * 1000)
    monkeypatch.setattr(catalog, "cloud_candidates", lambda: (row,))
    monkeypatch.setattr(catalog, "PRESETS", {**catalog.PRESETS,
        "balanced": replace(catalog.PRESETS["balanced"], candidates=(row,))})


def test_preference_orders_kinds_and_no_fallback_restricts_kind(policy, tmp_path):
    install_assets(policy, tmp_path, profile="cpu")
    for prefer in ("local", "cloud"):
        response = resolve_plan(PlanRequest(ProviderQuery(60), prefer=prefer), policy)
        plan = RoutePlan.from_dict(response.data)
        assert (plan.routes[0].route.backend == "local") == (prefer == "local")
        assert plan.policy["routing_policy"]["prefer"] == {"value": prefer, "source": "request"}
        response = resolve_plan(PlanRequest(ProviderQuery(60), prefer=prefer, fallback=False), policy)
        plan = RoutePlan.from_dict(response.data)
        assert all((route.route.backend == "local") == (prefer == "local") for route in plan.routes)
        if prefer == "local":
            assert any(row.reason == "fallback-disabled" for row in plan.skipped)
        else:
            assert all(row.route.backend != "local" for row in plan.skipped)


@pytest.mark.parametrize("trigger,code", [
    ("credentials", ErrorCode.CREDENTIAL_UNAVAILABLE), ("ceiling", ErrorCode.COST_CEILING_EXCEEDED),
    ("unknown-price", ErrorCode.COST_UNVERIFIABLE), ("stale-price", ErrorCode.COST_UNVERIFIABLE),
    ("credential-runtime", ErrorCode.CREDENTIAL_UNAVAILABLE), ("network", ErrorCode.CLOUD_UNAVAILABLE),
    ("provider", ErrorCode.CLOUD_UNAVAILABLE),
])
@pytest.mark.parametrize("fallback", [True, False])
def test_cloud_preferred_refusal_and_fallback_evidence(context, tmp_path, monkeypatch, trigger, code, fallback):
    request, policy, store = context
    install_assets(policy, tmp_path, profile="cpu")
    one_cloud(monkeypatch, rate=None if trigger == "unknown-price" else .0075)
    request = replace(request, prefer="cloud", fallback=fallback, max_cost_usd=0 if trigger == "ceiling" else .2)
    if trigger == "credentials":
        policy = replace(policy, credentials={})
    if trigger == "stale-price":
        policy = replace(policy, as_of="2027-10-05")
    calls = []
    def transport(payload):
        calls.append("cloud")
        if trigger == "network":
            raise httpx.ConnectError("example connection failure")
        if trigger == "credential-runtime":
            raise TransportUnavailable
        return HTTPResponse(503, b'{"error":{"message":"unavailable"}}')
    def worker(*args, **kwargs):
        calls.append("local")
        return fake_worker(*args, **kwargs)
    result = provide(request, store=store, policy=policy, runner=FakeTools(duration=60), worker=worker, http_transport=transport)
    assert result.status.processing is (Processing.SUCCEEDED if fallback else Processing.UNAVAILABLE), result.to_dict()
    assert ("local" in calls) == fallback
    if fallback:
        assert not result.problems
        transition = result.data["fallbacks"][-1]
        assert transition["reason"]["code"] == code.value
        assert transition["from_route"] == "openai:gpt-transcribe"
        assert transition["to_route"].startswith("local:")
        manifest = EvidenceManifest.from_bytes(read_bytes(Path(request.bundle_dir) / "manifest.json"))
        assert manifest.fallbacks[-1].to_dict() == transition
    else:
        assert code in {p.code for p in result.problems}
        problem = next(p for p in result.problems if p.code is code)
        overrides = [r.arguments.get("request_changes", {}) for r in problem.recovery]
        assert any(change.get("fallback") is True for change in overrides)
        assert any(change.get("prefer") == "local" for change in overrides)
    plans = [r for r in records(Path(request.bundle_dir)) if r.kind == "route-plan"]
    assert plans[0].data["policy"]["routing_policy"]["fallback"] == {"value": fallback, "source": "request"}
    assert verify_bundle(Path(request.bundle_dir)) == ()


def test_cloud_success_and_empty_results_do_not_fall_back(context, tmp_path):
    request, policy, store = context
    install_assets(policy, tmp_path, profile="cpu")
    result = provide(replace(request, prefer="cloud"), store=store, policy=policy, runner=FakeTools(duration=1),
                     worker=lambda *a, **k: pytest.fail("unexpected local worker"),
                     http_transport=lambda payload: HTTPResponse(200, b'{"text":""}'))
    assert result.status.processing is Processing.SUCCEEDED and not result.data["fallbacks"]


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


def test_cloud_read_timeout_remains_indeterminate(context, tmp_path):
    request, policy, store = context
    install_assets(policy, tmp_path, profile="cpu")
    def transport(payload):
        raise httpx.ReadTimeout("example ambiguous delivery")
    result = provide(replace(request, prefer="cloud"), store=store, policy=policy, runner=FakeTools(duration=1),
                     worker=lambda *a, **k: pytest.fail("indeterminate fallback"), http_transport=transport)
    assert ErrorCode.DISPATCH_INDETERMINATE in {p.code for p in result.problems}
    assert not result.data["fallbacks"]


@pytest.mark.parametrize("backend", ["local", "openai", "openrouter"])
def test_explicit_backend_never_crosses_kinds(policy, tmp_path, backend):
    install_assets(policy, tmp_path, profile="cpu")
    plan = RoutePlan.from_dict(resolve_plan(PlanRequest(ProviderQuery(60), backend=backend, prefer="cloud"), policy).data)
    assert all(row.route.backend == backend for row in plan.routes)
    assert plan.policy["fallback"] is False
    assert plan.policy["routing_policy"]["fallback"]["source"] == "request"


def test_local_preferred_no_fallback_returns_asset_reason(context):
    request, policy, store = context
    result = provide(replace(request, fallback=False), store=store, policy=policy, runner=FakeTools(duration=1),
                     http_transport=lambda payload: pytest.fail("cloud fallback disabled"))
    assert result.status.processing is Processing.UNAVAILABLE
    assert result.problems[0].code is ErrorCode.ENGINE_NOT_INSTALLED
    assert any(r.arguments.get("request_changes", {}).get("prefer") == "cloud" for r in result.problems[0].recovery)


def test_everyday_settings_ceiling_flag_and_reuse(command, tmp_path, capsys):
    argv, request, policy, store, tools, calls = command
    install_assets(policy, tmp_path, profile="cpu")
    path = settings_path()
    path.parent.mkdir(parents=True)
    path.write_text('[routing]\nprefer = "cloud"\n[cloud]\nmax_cost_usd = 0.0')
    assert cli.main(argv) == 0
    exported, _ = transcript(capsys)
    first, bundle = current(exported.parent)
    assert calls["worker"] and not calls["http"]
    effective = next(r for r in records(bundle) if r.kind == "route-plan").data["policy"]["routing_policy"]
    assert effective["max_cost_usd"] == {"value": 0.0, "source": "settings"}
    assert effective["prefer"] == {"value": "cloud", "source": "settings"}
    assert effective["fallback"] == {"value": True, "source": "default"}
    assert cli.main([*argv, "--max-cost", "0.3"]) == 0
    exported, _ = transcript(capsys)
    second, bundle = current(exported.parent)
    assert first["job_id"] != second["job_id"] and calls["http"]
    effective = next(r for r in records(bundle) if r.kind == "route-plan").data["policy"]["routing_policy"]
    assert effective["max_cost_usd"] == {"value": .3, "source": "request"}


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


def test_runtime_price_refusal_falls_back_before_remote_dispatch(context, tmp_path, monkeypatch):
    from ai_transcribe import cloud
    request, policy, store = context
    install_assets(policy, tmp_path, profile="cpu")
    one_cloud(monkeypatch)
    candidate = catalog.cloud_candidates()[0]
    calls = []
    def price(route):
        calls.append(route)
        return candidate if len(calls) == 1 else replace(candidate, usd_per_1000min=None)
    monkeypatch.setattr(cloud, "_candidate", price)
    result = provide(replace(request, prefer="cloud"), store=store, policy=policy, runner=FakeTools(duration=60),
                     worker=fake_worker, http_transport=lambda payload: pytest.fail("unverifiable cost dispatched"))
    assert result.status.processing is Processing.SUCCEEDED
    assert result.data["fallbacks"][-1]["reason"]["code"] == "cost-unverifiable"
    assert result.data["fallbacks"][-1]["to_route"].startswith("local:")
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
