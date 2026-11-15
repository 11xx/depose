import pytest
from ai_transcribe import catalog
from dataclasses import replace
from pathlib import Path
from ai_transcribe.domain import ErrorCode, Processing
from ai_transcribe.evidence import verify_bundle
from ai_transcribe.local import admission
from ai_transcribe.local.runtime import install_runtime
from ai_transcribe.provider import provide
from support.media_stages import FakeTools
from support.provider_list import install_assets
from support.provider_surface import fake_worker, records
from support.gpu_admission import measured


@pytest.mark.production_catalog
def test_compute_model_and_unknown_requirements_are_explicit():
    cohere = catalog.gpu_memory_requirement("cohere-transcribe", "bfloat16")
    assert (cohere.peak_mb, cohere.provenance, cohere.units) == (4919, "measured", "MiB")
    assert "35 seconds" in cohere.basis and "RTX 3080" in cohere.basis
    assert catalog.gpu_memory_requirement("large-v3", "int8_float16").peak_mb == 2300
    assert catalog.gpu_memory_requirement("turbo", "float16").provenance == "estimated"
    assert catalog.gpu_memory_requirement("unclassified-model", "float16").peak_mb >= 4200
    assert catalog.gpu_memory_requirement("unclassified-model", "float16").provenance == "estimated"
    assert catalog.catalog_snapshot()["local"][0]["gpu_memory"][0]["units"] == "MiB"


@pytest.mark.production_catalog
def test_alignment_memory_is_measured_only_within_the_sampled_window_and_estimated_beyond():
    for seconds in (None, 0, 12.5, 35):
        sampled = catalog.gpu_memory_requirement("qwen3-align", "bfloat16", input_seconds=seconds)
        assert (sampled.peak_mb, sampled.provenance) == (2560, "measured")
        assert all(term in sampled.basis for term in
                   ("2394 MiB", "2026-10-13", "two stages", "0.2 seconds", "load and inference", "35 seconds"))
        assert "not a guaranteed peak" in sampled.basis
    beyond = catalog.gpu_memory_requirement("qwen3-align", "bfloat16", input_seconds=35.5)
    assert beyond.provenance == "estimated" and beyond.peak_mb > 2560
    assert catalog.aligner_memory_scaling(35.5)["fixed_mb"] + 1024 == 2560


@pytest.mark.parametrize("free,compute,margin,status", [(4712, None, None, "admitted"),
    (None, None, None, "unmeasured"), (2700, "int8_float16", 256, "admitted")])
def test_allowed_unmeasured_and_compute_override_evidence(context, tmp_path, monkeypatch, free, compute, margin, status):
    request, policy, store = context
    install_assets(policy, tmp_path)
    if free is not None:
        monkeypatch.setattr(admission, "measure_gpu", lambda: measured(free))
    calls = []
    def worker(*args, **kwargs):
        calls.append(kwargs)
        return fake_worker(*args, **kwargs)
    request = replace(request, engine="faster-whisper", model="large-v3", profile="cuda",
                      compute_type=compute, gpu_memory_margin_mb=margin)
    result = provide(request, store=store, policy=policy, runner=FakeTools(duration=1), worker=worker)
    assert result.status.processing is Processing.SUCCEEDED
    assert calls[0]["compute_type"] == (compute or "float16")
    value = next(r for r in records(Path(request.bundle_dir)) if r.kind == "inference").data["gpu_admission"]
    assert value["status"] == status and value["free_mb"] == free
    assert value["margin_mb"] == (512 if margin is None else margin)


@pytest.mark.parametrize("completed", [0, 1])
def test_boundary_yield_retains_partial_bundle_and_never_resubmits_audio(context, tmp_path, monkeypatch, completed):
    import json
    from ai_transcribe.evidence import read_bytes
    request, policy, store = context
    install_assets(policy, tmp_path)
    monkeypatch.setattr(admission, "measure_gpu", lambda: measured(8192))
    def yielded(request_path, output_path, **options):
        fake_worker(request_path, output_path, **options)
        rows = [json.loads(line) for line in read_bytes(output_path).splitlines()]
        chunks = json.loads(read_bytes(request_path))["chunks"]
        keep = {c["id"] for c in chunks[:completed]}
        rows = [r for r in rows if r["record"] != "terminal" and
                ("chunk" not in r or r["chunk"]["id"] in keep)]
        rows.append({"schema": "ai-transcribe-worker-output/1", "record": "terminal", "status": "partial",
            "stage": "between-chunks", "completed_chunks": completed,
            "error": {"code": "local-resources-unavailable", "detail": "CUDA chunk boundary: free 127 MiB below 512 MiB"}})
        output_path.write_bytes(b"".join(json.dumps(r).encode() + b"\n" for r in rows))
        return 3
    result = provide(replace(request, prefer="local", fallback=True, region_seconds=2), store=store, policy=policy,
        runner=FakeTools(duration=6), worker=yielded,
        http_transport=lambda *a, **k: pytest.fail("yielded audio was resubmitted"))
    assert result.status.processing is Processing.FAILED
    assert any(p.code is ErrorCode.LOCAL_RESOURCES_UNAVAILABLE for p in result.problems)
    assert result.data["fallbacks"] == []
    directory = Path(request.bundle_dir)
    assert verify_bundle(directory) == ()
    projections = list((directory / "projections").glob("*.jsonl"))
    utterances = [json.loads(line) for path in projections for line in read_bytes(path).splitlines()
                  if json.loads(line).get("kind") == "utterance"]
    assert len(utterances) == completed


def test_transformer_boundary_yield_offers_typed_cpu_and_cloud_recovery(context, tmp_path, monkeypatch):
    """A Cohere worker that yields between chunks ends with typed recovery, never a bare FAILED job."""
    from ai_transcribe.local import gpu
    from support.cohere_route import engine_worker, install
    from support.local_assets import fake_installer
    request, policy, store = context
    install(policy, tmp_path, profile="cuda")
    install_runtime("cpu", paths=policy.paths, engine="cohere-transcribe", installer=fake_installer)
    monkeypatch.setattr(admission, "measure_gpu", lambda: measured(8192))
    boundary = iter([1024, 127])
    monkeypatch.setattr(gpu, "measure_gpu", lambda: measured(next(boundary)))
    request = replace(request, engine="cohere-transcribe", model="cohere-transcribe", profile="cuda",
                      languages=("pt-BR",), prefer="local", fallback=True)
    calls = []
    result = provide(request, store=store, policy=policy, runner=FakeTools(duration=61.25),
                     worker=engine_worker(policy, tmp_path, monkeypatch, calls),
                     http_transport=lambda *a, **k: pytest.fail("yielded audio was resubmitted"))
    assert calls == ["cohere-transcribe"]
    assert result.status.processing is Processing.FAILED and result.data["fallbacks"] == []
    problem = next(p for p in result.problems if p.code is ErrorCode.LOCAL_RESOURCES_UNAVAILABLE)
    changes = [r.arguments["request_changes"] for r in problem.recovery if r.operation == "submit"]
    assert any(c.get("profile") == "cpu" and c.get("engine") == "cohere-transcribe" for c in changes)
    assert any(c.get("prefer") == "cloud" for c in changes)
    assert all(r.arguments["requested_device"] == "cuda" for r in problem.recovery)
    assert verify_bundle(Path(request.bundle_dir)) == ()


def test_admission_uses_settings_margin(context, tmp_path, monkeypatch):
    from ai_transcribe.settings import settings_path
    request, policy, store = context
    install_assets(policy, tmp_path)
    path = settings_path()
    path.parent.mkdir(parents=True)
    path.write_text("[local]\ngpu_memory_margin_mb = 128\n")
    monkeypatch.setattr(admission, "measure_gpu", lambda: measured(4400))
    result = provide(request, store=store, policy=policy, runner=FakeTools(duration=1), worker=fake_worker)
    assert result.status.processing is Processing.SUCCEEDED
    evidence = next(r for r in records(Path(request.bundle_dir)) if r.kind == "inference")
    assert evidence.data["gpu_admission"]["required_mb"] == 4328
    assert evidence.options["routing_policy"]["gpu_memory_margin_mb"] == {"value": 128, "source": "settings"}
