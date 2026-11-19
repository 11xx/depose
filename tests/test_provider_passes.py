import base64
import json
from fractions import Fraction
from pathlib import Path
import pytest
from ai_transcribe import commands
from ai_transcribe.cloud import HTTPResponse
from ai_transcribe.domain import ErrorCode, Processing, ProviderFailure
from ai_transcribe.evidence import read_bytes, verify_bundle
from ai_transcribe.provider import provide, submit
from ai_transcribe.request_payload import assemble
from support.cloud import TransportTools
from support.media_stages import FakeTools
from support.provider_surface import records


@pytest.mark.landing_cases("dictation")
@pytest.mark.parametrize("setup", ["dictation", "notes", "cli", "evidence"])
def test_setup_applies_zdr_to_each_openrouter_pass(context, capsys, mocked_wait, setup):
    request, policy, store = context
    directory = Path(request["output.bundle_dir"])
    calls = []

    def transport(payload):
        calls.append(payload.body)
        if len(calls) == 2:
            return HTTPResponse(429, b'{"error":{}}', headers={"retry-after": "1"})
        return HTTPResponse(200, b'{"text":"Example"}')

    code = commands.run_command([request["source.location"], "--setup", setup, "--regions", "off",
        "--model", "openrouter:microsoft/mai-transcribe-2", "--also", "openrouter:example/steady",
        "--retention", "evidence", "--bundle-dir", str(directory), "--json"], policy=policy, store=store,
        runner=TransportTools(duration=1), http_transport=transport)
    result = json.loads(capsys.readouterr().out)
    assert (code, result["status"]) == (0, "succeeded"), result
    assert len(calls) == 3 and calls[1] == calls[2]
    decoded = [json.loads(body) for body in calls]
    assert [body["model"] for body in decoded] == ["microsoft/mai-transcribe-2", "example/steady", "example/steady"]
    zdr = {"zdr": True} if setup in ("dictation", "notes") else {}
    assert decoded[0]["provider"] == {"options": {"azure": {"diarization": {"enabled": True}}}, **zdr}
    assert decoded[1].get("provider") == (zdr or None)

    expected = {body["model"]: wire for body, wire in zip(decoded, calls)}
    evidence = [r.data for r in records(directory) if r.kind == "cloud-request"]
    assert len(evidence) == 3
    for entry in evidence:
        wire = expected[entry["requested_model"]]
        payload = json.loads(wire)
        recipe = json.loads(read_bytes(directory / entry["request"]["path"]))
        assert assemble(recipe, base64.b64decode(payload["input_audio"]["data"])) == wire
        assert entry["provider_options"] == payload.get("provider", {}).get("options", {})
        assert entry["estimated_cost_usd"] > 0
    assert verify_bundle(directory) == ()


def test_zdr_denies_catalog_ineligible_endpoint_before_dispatch(context, capsys):
    request, policy, store = context
    calls = []
    code = commands.run_command([request["source.location"], "--setup", "dictation", "--regions", "off",
        "--model", "openai:gpt-transcribe", "--json"],
        policy=policy, store=store, runner=TransportTools(duration=1), http_transport=calls.append)
    result = json.loads(capsys.readouterr().out)
    assert code == 4 and result["status"] == "unavailable", json.dumps(result)
    assert "data-policy-denied" in json.dumps(result)
    assert result["bundle"] is None and not Path(request["output.bundle_dir"]).exists() and not calls


@pytest.mark.parametrize("options,flag", [({"hints.prompt": "Example"}, "--prompt"),
    ({"hints.keywords": ("TERM",)}, "--keyword"), ({"hints.languages": ("en", "pt")}, "--language")])
def test_explicit_extra_unsupported_flags_refuse_before_job_or_dispatch(context, options, flag):
    request, _, store = context
    with pytest.raises(ProviderFailure) as error:
        submit(request.with_values({"routing.also": ("openrouter:microsoft/mai-transcribe-2",), **options}), store=store)
    assert error.value.problem.code is ErrorCode.INVALID_REQUEST
    assert flag in error.value.problem.message
    assert "mai-transcribe-2" in error.value.problem.message


def test_plan_quotes_at_least_the_sum_of_the_passes_it_would_charge(context, capsys):
    request, policy, _ = context
    argv = [request["source.location"], "--model", "openai:gpt-transcribe", "--also", "openai:example-timed", "--json"]
    # One sample past two seconds at 48 kHz gives the two estimates different last decimal places.
    assert commands.plan_command(argv, policy=policy, runner=FakeTools(duration=96001 / 48000)) == 0
    result = json.loads(capsys.readouterr().out)
    amounts = [Fraction(str(entry["routes"][0]["estimated_usd"])) for entry in result["plan"]["passes"]]
    assert len(amounts) == 2 and Fraction(str(result["cost"]["estimated_usd"])) >= sum(amounts)


def test_also_shares_cumulative_job_cost_ceiling(context, capsys):
    """No successful preflight or second upload when individually affordable passes exceed one ceiling."""
    request, policy, store = context
    argv = [request["source.location"], "--model", "openai:gpt-transcribe", "--also", "openai:example-timed",
            "--max-cost", "0.009", "--json"]
    code = commands.plan_command(argv, policy=policy, runner=FakeTools(duration=60))
    plan = json.loads(capsys.readouterr().out)
    assert (code, plan["status"], plan["cost"]["estimated_usd"]) == (4, "unavailable", .0105)
    assert [problem["code"] for problem in plan["problems"]] == ["cost-ceiling-exceeded"]
    assert commands.plan_command([*argv, "--max-cost", "0.0105"], policy=policy, runner=FakeTools(duration=60)) == 0
    capsys.readouterr()
    duplicate = [request["source.location"], "--prefer", "cloud", "--preset", "balanced",
                 "--also", "openrouter:microsoft/mai-transcribe-2", "--max-cost", "0.002", "--json"]
    assert commands.plan_command(duplicate, policy=policy, runner=FakeTools(duration=60)) == 0
    plan = json.loads(capsys.readouterr().out)
    assert len(plan["plan"]["passes"]) == 1
    assert plan["cost"]["estimated_usd"] == plan["plan"]["passes"][0]["routes"][0]["estimated_usd"]
    calls = []
    result = provide(request.with_values({"routing.model": "openai:gpt-transcribe", "routing.also": ("openai:example-timed",), "cloud.max_cost_usd": .009}),
        store=store, policy=policy, runner=FakeTools(duration=60),
        http_transport=lambda payload: calls.append(payload) or HTTPResponse(200, b'{"text":"Example"}'))
    assert len(calls) == 1
    assert result.status.processing is Processing.SUCCEEDED
    assert result.status.result_kind.value == "partial"
    assert any(p.code is ErrorCode.COST_CEILING_EXCEEDED for p in result.problems)
    assert verify_bundle(Path(request["output.bundle_dir"])) == ()


def test_cloud_passes_receive_identical_base_core_and_padding_bounds(context):
    request, policy, store = context
    result = provide(request.with_values({"routing.model": "openai:gpt-transcribe", "routing.also": ("openrouter:microsoft/mai-transcribe-2",)}),
        store=store, policy=policy, runner=FakeTools(duration=121),
        http_transport=lambda payload: HTTPResponse(200, b'{"text":"Example"}'))
    evidence = records(Path(request["output.bundle_dir"]))
    plans = [r.data["plan"] for r in evidence if r.kind == "transport-plan"]
    assert len(plans) == 2 and plans[0]["chunks"] == plans[1]["chunks"]
    assert plans[0]["segmentation_id"] == plans[1]["segmentation_id"]
    assert plans[0]["options"]["source_plan_id"] == plans[1]["options"]["source_plan_id"]
    assert result.status.processing is Processing.SUCCEEDED


@pytest.mark.landing_cases("cpu-openai-gpt-transcribe")
@pytest.mark.parametrize("engine,model", [("openai", "gpt-transcribe"), ("openrouter", "microsoft/mai-transcribe-2")])
@pytest.mark.parametrize("profile", ["cpu", "cuda"])
def test_cloud_text_gets_an_explicit_local_alignment_pass(context, tmp_path, monkeypatch, engine, model, profile):
    from support.cohere_route import install, engine_worker
    request, policy, store = context
    install(policy, tmp_path, profile)
    if profile == "cuda":
        from support.gpu_admission import measured
        monkeypatch.setattr("ai_transcribe.local.admission.measure_gpu", lambda: measured(8192))
    calls, uploads = [], []
    aligned_worker = engine_worker(policy, tmp_path, monkeypatch, calls)

    def worker(request_path, output_path, **options):
        planned = [r for r in records(Path(request["output.bundle_dir"])) if r.kind == "pass-plan"]
        assert len(planned) == 1 and planned[0].data["kind"] == "align"
        assert planned[0].data["provider"]["engine"] == "qwen3-align"
        assert any(a["role"] == "evidence-pass" for a in planned[0].data["inputs"])
        return aligned_worker(request_path, output_path, **options)

    result = provide(request.with_values({"routing.model": f"{engine}:{model}", "features.timestamps": "word", "hints.languages": ("pt",)}),
        store=store, policy=policy, runner=FakeTools(duration=121),
        worker=worker,
        http_transport=lambda payload: uploads.append(payload) or HTTPResponse(200, b'{"text":" Example text "}'))
    assert result.status.processing is Processing.SUCCEEDED
    assert calls == ["qwen3-align"] and len(uploads) == 2
    evidence = records(Path(request["output.bundle_dir"]))
    passes = next(r for r in evidence if r.kind == "transcription-passes").data["passes"]
    assert [p["kind"] for p in passes] == ["transcribe", "align"]
    assert passes[0]["route"] == f"{engine}:{model}"
    transport = next(r.data["plan"] for r in evidence if r.kind == "transport-plan")
    assert max(c["input_end"] - c["input_start"] for c in transport["chunks"]) == 62
    assert passes[1]["route"].startswith("local:qwen3-align:")
    selection = next(r for r in evidence if r.kind == "layer-selection"
                     and r.data["projection_id"] == passes[0]["projection_id"])
    assert all(u["text"] != u["timing"] and u["timing_basis"] == "aligned" for u in selection.data["units"])
    align_inference = next(r for r in evidence if r.kind == "inference" and r.data["engine"] == "qwen3-align")
    admission = align_inference.data["gpu_admission"]
    assert admission["input_seconds"] == 62
    if profile == "cuda":
        assert admission["window_scaling"]["input_seconds"] == 62 and admission["model_peak_mb"] > 3072
    assert verify_bundle(Path(request["output.bundle_dir"])) == ()
