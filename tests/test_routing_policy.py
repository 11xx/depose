from dataclasses import replace
from pathlib import Path
import httpx
import pytest
from ai_transcribe import catalog, cli
from ai_transcribe.cloud import HTTPResponse
from ai_transcribe.domain import ErrorCode, Processing
from ai_transcribe.evidence import verify_bundle
from ai_transcribe.provider import provide
from ai_transcribe.resolution import RoutePlan, resolve_plan
from ai_transcribe.settings import settings_path
from support.media_stages import FakeTools
from support.provider_list import install_assets
from support.provider_surface import fake_worker, records
from support.everyday import transcript, current
from support.routing_policy import one_cloud
from ai_transcribe.evidence import read_bytes
from ai_transcribe.cloud import TransportUnavailable
from ai_transcribe.domain import EvidenceManifest


def test_preference_orders_kinds_and_no_fallback_restricts_kind(policy, tmp_path):
    install_assets(policy, tmp_path, profile="cpu")
    for prefer in ("local", "cloud"):
        response = resolve_plan(policy.with_values({"routing.prefer": prefer}), 60)
        plan = RoutePlan.from_dict(response.data)
        assert (plan.routes[0].route.backend == "local") == (prefer == "local")
        assert plan.policy["prefer"] == prefer
        response = resolve_plan(policy.with_values({"routing.prefer": prefer, "routing.fallback": False}), 60)
        plan = RoutePlan.from_dict(response.data)
        assert all((route.route.backend == "local") == (prefer == "local") for route in plan.routes)
        if prefer == "local":
            assert any(row.reason == "fallback-disabled" for row in plan.skipped)
        else:
            assert all(row.route.backend != "local" for row in plan.skipped)


def test_cloud_success_and_empty_results_do_not_fall_back(context, tmp_path):
    request, policy, store = context
    install_assets(policy, tmp_path, profile="cpu")
    result = provide(request.with_values({"routing.prefer": "cloud"}), store=store, policy=policy, runner=FakeTools(duration=1),
                     worker=lambda *a, **k: pytest.fail("unexpected local worker"),
                     http_transport=lambda payload: HTTPResponse(200, b'{"text":""}'))
    assert result.status.processing is Processing.SUCCEEDED and not result.data["fallbacks"]


def test_cloud_read_timeout_remains_indeterminate(context, tmp_path):
    request, policy, store = context
    install_assets(policy, tmp_path, profile="cpu")
    def transport(payload):
        raise httpx.ReadTimeout("example ambiguous delivery")
    result = provide(request.with_values({"routing.prefer": "cloud"}), store=store, policy=policy, runner=FakeTools(duration=1),
                     worker=lambda *a, **k: pytest.fail("indeterminate fallback"), http_transport=transport)
    assert ErrorCode.DISPATCH_INDETERMINATE in {p.code for p in result.problems}
    assert not result.data["fallbacks"]


@pytest.mark.parametrize("backend", ["local", "openai", "openrouter"])
def test_explicit_backend_never_crosses_kinds(policy, tmp_path, backend):
    install_assets(policy, tmp_path, profile="cpu")
    plan = RoutePlan.from_dict(resolve_plan(policy.with_values({"routing.backend": backend, "routing.prefer": "cloud"}), 60).data)
    assert all(row.route.backend == backend for row in plan.routes)
    assert plan.policy["fallback"] is False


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
    effective = next(r for r in records(bundle) if r.kind == "route-plan").data["policy"]
    assert (effective["max_cost_usd"], effective["prefer"], effective["fallback"]) == (0.0, "cloud", True)
    assert cli.main([*argv, "--max-cost", "0.3"]) == 0
    exported, _ = transcript(capsys)
    second, bundle = current(exported.parent)
    assert first["job_id"] != second["job_id"] and calls["http"]
    assert next(r for r in records(bundle) if r.kind == "route-plan").data["policy"]["max_cost_usd"] == .3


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
    result = provide(request.with_values({"routing.prefer": "cloud"}), store=store, policy=policy, runner=FakeTools(duration=60),
                     worker=fake_worker, http_transport=lambda payload: pytest.fail("unverifiable cost dispatched"))
    assert result.status.processing is Processing.SUCCEEDED
    assert result.data["fallbacks"][-1]["reason"]["code"] == "cost-unverifiable"
    assert result.data["fallbacks"][-1]["to_route"].startswith("local:")
    assert verify_bundle(Path(request["output.bundle_dir"])) == ()


def test_local_preferred_no_fallback_returns_asset_reason(context):
    request, policy, store = context
    result = provide(request.with_values({"routing.fallback": False}), store=store, policy=policy, runner=FakeTools(duration=1),
                     http_transport=lambda payload: pytest.fail("cloud fallback disabled"))
    assert result.status.processing is Processing.UNAVAILABLE
    assert result.problems[0].code is ErrorCode.ENGINE_NOT_INSTALLED
    assert any(r.arguments.get("request_changes", {}).get("routing.prefer") == "cloud" for r in result.problems[0].recovery)


@pytest.mark.landing_cases("True-ceiling-cost-ceiling-exceeded", "True-provider-cloud-unavailable")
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
    request = request.with_values({"routing.prefer": "cloud", "routing.fallback": fallback, "cloud.max_cost_usd": 0 if trigger == "ceiling" else .2})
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
        manifest = EvidenceManifest.from_bytes(read_bytes(Path(request["output.bundle_dir"]) / "manifest.json"))
        assert manifest.fallbacks[-1].to_dict() == transition
    else:
        assert code in {p.code for p in result.problems}
        problem = next(p for p in result.problems if p.code is code)
        overrides = [r.arguments.get("request_changes", {}) for r in problem.recovery]
        assert any(change.get("routing.fallback") is True for change in overrides)
        assert any(change.get("routing.prefer") == "local" for change in overrides)
    plans = [r for r in records(Path(request["output.bundle_dir"])) if r.kind == "route-plan"]
    assert plans[0].data["policy"]["fallback"] is fallback
    assert verify_bundle(Path(request["output.bundle_dir"])) == ()
