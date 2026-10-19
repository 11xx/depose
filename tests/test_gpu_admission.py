import builtins
import subprocess
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from ai_transcribe import catalog, cli
from ai_transcribe.cloud import HTTPResponse
from ai_transcribe.domain import ErrorCode, Processing
from ai_transcribe.evidence import verify_bundle
from ai_transcribe.local import admission, launch
from ai_transcribe.local.admission import measure_gpu
from ai_transcribe.local.assets import LocalError, write_json
from ai_transcribe.local.runtime import install_runtime
from ai_transcribe.provider import provide
from test_media_stages import FakeTools
from test_provider_list import fake_installer, install_assets
from test_provider_surface import context, fake_worker, records


def measured(free, *, index=0):
    return {"device_selector": str(index), "device_index": index, "device_uuid": "GPU-example",
            "free_mb": free, "total_mb": 10240, "reason": None}


@pytest.mark.parametrize("visible,expected", [(None, "0"), ("2,1", "2"), ("GPU-example", "GPU-example")])
def test_probe_selects_one_visible_device_without_engine_imports(monkeypatch, visible, expected):
    calls = []
    def runner(argv, **options):
        calls.append((argv, options))
        return SimpleNamespace(stdout="2, GPU-example, 4096, 10240\n")
    original = builtins.__import__
    def imports(name, *args, **kwargs):
        if name in ("torch", "ctranslate2", "faster_whisper"):
            pytest.fail("engine imported during admission")
        return original(name, *args, **kwargs)
    monkeypatch.setattr(builtins, "__import__", imports)
    value = measure_gpu(runner=runner, environ={} if visible is None else {"CUDA_VISIBLE_DEVICES": visible})
    assert value["free_mb"] == 4096 and value["device_index"] == 2
    assert f"--id={expected}" in calls[0][0]
    assert calls[0][1]["timeout"] == 5


@pytest.mark.parametrize("output", ["", "0, GPU-example, N/A, 10240", "0, GPU-example, -1, 10240",
    "0, GPU-example, 12000, 10240", "0, GPU-example, 1000, 10240\n1, GPU-other, 1000, 10240"])
def test_malformed_probe_is_unmeasured(output):
    value = measure_gpu(runner=lambda *a, **k: SimpleNamespace(stdout=output), environ={})
    assert value["free_mb"] is None and value["reason"]


@pytest.mark.parametrize("failure", [FileNotFoundError(), subprocess.TimeoutExpired("nvidia-smi", 5),
    subprocess.CalledProcessError(1, "nvidia-smi")])
def test_missing_or_failed_probe_is_unmeasured(failure):
    def runner(*args, **kwargs):
        raise failure
    assert measure_gpu(runner=runner, environ={})["free_mb"] is None


def test_probe_with_fake_nvidia_smi_executable(tmp_path, monkeypatch):
    command = tmp_path / "nvidia-smi"
    command.write_text('#!/bin/sh\nprintf "0, GPU-example, 8192, 10240\\n"\n')
    command.chmod(0o700)
    monkeypatch.setenv("PATH", str(tmp_path))
    assert measure_gpu(environ={})["free_mb"] == 8192


@pytest.mark.parametrize("free,status", [(4711, "refused"), (4712, "admitted"), (8192, "admitted")])
def test_admission_checks_peak_plus_margin_and_retains_refusal(monkeypatch, free, status):
    monkeypatch.setattr(admission, "measure_gpu", lambda: measured(free))
    observed = []
    if status == "refused":
        with pytest.raises(LocalError) as caught:
            admission.admit_gpu("cuda", "large-v3", "float16", 512, observer=observed.append)
        assert caught.value.code == "local-resources-unavailable"
        assert "device 0" in caught.value.detail and "required 4712 MB" in caught.value.detail
        assert "free 4711 MB" in caught.value.detail
    else:
        admission.admit_gpu("cuda", "large-v3", "float16", 512, observer=observed.append)
    assert observed[0]["status"] == status
    assert observed[0]["model_peak_mb"] == 4200 and observed[0]["margin_mb"] == 512
    assert observed[0]["requirement"]["provenance"] == "measured"


def test_unmeasured_admission_proceeds_and_cpu_does_not_probe(monkeypatch):
    value = admission.admit_gpu("cuda", "large-v3", "float16", 512)
    assert value["status"] == "unmeasured" and value["required_mb"] == 4712
    monkeypatch.setattr(admission, "measure_gpu", lambda: pytest.fail("CPU probed GPU"))
    assert admission.admit_gpu("cpu", "large-v3", "int8", 512)["status"] == "not-applicable"


def test_compute_model_and_unknown_requirements_are_explicit():
    cohere = catalog.gpu_memory_requirement("cohere-transcribe", "bfloat16")
    assert (cohere.peak_mb, cohere.provenance, cohere.units) == (4919, "measured", "MiB")
    assert "35 seconds" in cohere.basis and "RTX 3080" in cohere.basis
    assert catalog.gpu_memory_requirement("large-v3", "int8_float16").peak_mb == 2300
    assert catalog.gpu_memory_requirement("turbo", "float16").provenance == "estimated"
    assert catalog.gpu_memory_requirement("unclassified-model", "float16").peak_mb >= 4200
    assert catalog.gpu_memory_requirement("unclassified-model", "float16").provenance == "estimated"
    assert catalog.catalog_snapshot()["local"][0]["gpu_memory"][0]["units"] == "MiB"


def test_alignment_memory_admission_scales_with_padded_window_and_records_estimate(monkeypatch):
    monkeypatch.setattr(admission, "measure_gpu", lambda: measured(8192))
    short = admission.admit_gpu("cuda", "qwen3-align", "bfloat16", 512, input_seconds=35)
    cloud = admission.admit_gpu("cuda", "qwen3-align", "bfloat16", 512, input_seconds=62)
    assert short["model_peak_mb"] == 2560 and short["required_mb"] == 3072
    assert cloud["model_peak_mb"] > short["model_peak_mb"]
    assert cloud["required_mb"] == cloud["model_peak_mb"] + 512
    assert cloud["input_seconds"] == cloud["window_scaling"]["input_seconds"] == 62
    assert cloud["window_scaling"]["method"] == "quadratic-above-reference"
    assert cloud["requirement"]["provenance"] == "estimated"
    observed = []
    with pytest.raises(LocalError) as refused:
        admission.admit_gpu("cuda", "qwen3-align", "bfloat16", 512, input_seconds=300, observer=observed.append)
    assert refused.value.code == "local-resources-unavailable"
    assert observed[0]["window_scaling"]["input_seconds"] == 300
    assert observed[0]["required_mb"] > 8192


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


@pytest.mark.parametrize("fallback", [True, False])
def test_gpu_refusal_never_starts_worker_or_silently_switches_cpu(context, tmp_path, monkeypatch, fallback):
    request, policy, store = context
    install_assets(policy, tmp_path)
    install_runtime("cpu", paths=policy.paths, installer=fake_installer)
    monkeypatch.setattr(admission, "measure_gpu", lambda: measured(2700))
    clouds = []
    def transport(payload):
        clouds.append(payload)
        return HTTPResponse(200, b'{"text":"Example", "usage":{"cost":0.001}}')
    result = provide(replace(request, fallback=fallback), store=store, policy=policy, runner=FakeTools(duration=60),
                     worker=lambda *a, **k: pytest.fail("worker started despite admission refusal"), http_transport=transport)
    assert bool(clouds) == fallback
    assert result.status.processing is (Processing.SUCCEEDED if fallback else Processing.UNAVAILABLE)
    evidence = next(r for r in records(Path(request.bundle_dir)) if r.kind == "inference" and r.data["route_kind"] == "local")
    assert evidence.data["gpu_admission"]["status"] == "refused"
    assert evidence.data["gpu_admission"]["required_mb"] == 4712
    assert evidence.data["gpu_admission"]["free_mb"] == 2700
    assert evidence.options["requested_device"] == "cuda"
    if fallback:
        assert result.data["fallbacks"][-1]["reason"]["code"] == "local-resources-unavailable"
    else:
        problem = next(p for p in result.problems if p.code is ErrorCode.LOCAL_RESOURCES_UNAVAILABLE)
        changes = [r.arguments.get("request_changes", {}) for r in problem.recovery]
        assert any(c.get("compute_type") == "int8_float16" for c in changes)
        assert any(c.get("profile") == "cpu" for c in changes)
        assert any(c.get("prefer") == "cloud" for c in changes)
        assert any(c.get("fallback") is True for c in changes)
    assert verify_bundle(Path(request.bundle_dir)) == ()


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


def test_launcher_refuses_before_popen_and_pins_measured_device(context, tmp_path, monkeypatch):
    request, policy, _ = context
    model = install_assets(policy, tmp_path)
    path = tmp_path / "worker-request.json"
    write_json(path, {"audio_path": str(tmp_path / "reference.wav"), "language": "auto",
                     "decoding": {"vad_filter": False, "temperature": 0.0, "beam_size": 5,
                                  "condition_on_previous_text": False, "word_timestamps": True},
                     "chunks": [{"id": "example", "core_start": 0, "core_end": 1, "input_start": 0, "input_end": 1}]})
    monkeypatch.setattr(admission, "measure_gpu", lambda: measured(2700, index=2))
    monkeypatch.setattr(launch.subprocess, "Popen", lambda *a, **k: pytest.fail("insufficient memory worker"))
    observed = []
    with pytest.raises(LocalError):
        launch.launch_worker(path, tmp_path / "output.jsonl", profile="cuda", model_digest=model["manifest_digest"],
                             model_name="large-v3", compute_type="float16", paths=policy.paths, admission_observer=observed.append)
    assert observed[0]["device_index"] == 2 and not (tmp_path / "output.jsonl").exists()
    calls = []
    class Process:
        def __init__(self, command, **options):
            calls.append((command, options))
        def wait(self):
            return 0
    monkeypatch.setattr(launch.subprocess, "Popen", Process)
    monkeypatch.setattr(admission, "measure_gpu", lambda: measured(8192, index=2))
    assert launch.launch_worker(path, tmp_path / "output.jsonl", profile="cuda", model_digest=model["manifest_digest"],
                               model_name="large-v3", compute_type="float16", paths=policy.paths) == 0
    assert calls[0][1]["env"]["CUDA_VISIBLE_DEVICES"] == "GPU-example"
    assert calls[0][0][-3:] == ["cuda", "--compute-type", "float16"]


def test_device_cpu_cli_alias():
    args = cli._parse_args(["/srv/media/example.webm", "--model", "faster-whisper:large-v3", "--device", "cpu"])
    assert args.profile == "cpu"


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
    from ai_transcribe.local.runtime import install_runtime
    from test_cohere_route import engine_worker, install
    from test_local_assets import fake_installer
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


@pytest.mark.parametrize("selector", ["", "-1", "MIG-example"])
def test_unavailable_visible_device_is_unmeasured(selector):
    result = measure_gpu(runner=lambda *a, **k: pytest.fail("unmeasurable selector queried"),
                         environ={"CUDA_VISIBLE_DEVICES": selector})
    assert result["free_mb"] is None and result["reason"]
