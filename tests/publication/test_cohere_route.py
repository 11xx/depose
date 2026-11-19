from __future__ import annotations

from ai_transcribe.evidence import read_bytes
import json
from pathlib import Path

import pytest

from ai_transcribe.domain import ErrorCode, Processing, ResultKind
from ai_transcribe.evidence import verify_bundle
from ai_transcribe.provider import provider_list, provide
from support.media_stages import FakeTools
from support.provider_surface import records
from support.cohere_route import install, engine_worker


def test_alignment_has_separate_gpu_admission_and_keeps_asr_when_refused(context, tmp_path, monkeypatch):
    request, policy, store = context
    install(policy, tmp_path, "cuda")
    request = request.with_values({"routing.model": "cohere-transcribe:cohere-transcribe", "routing.profile": "cuda", "routing.compute_type": "bfloat16", "hints.languages": ("pt-BR",), "features.timestamps": "word"})
    observations = iter((9000, 3000))
    monkeypatch.setattr("ai_transcribe.local.admission.measure_gpu", lambda: {
        "device_selector": "0", "device_index": 0, "device_uuid": "GPU-example",
        "free_mb": next(observations), "total_mb": 10000, "reason": None})
    calls = []
    result = provide(request, store=store, policy=policy, runner=FakeTools(duration=3),
                     worker=engine_worker(policy, tmp_path, monkeypatch, calls))
    assert calls == ["cohere-transcribe"]
    assert result.status.result_kind is ResultKind.PARTIAL
    rows = [row for row in records(Path(request["output.bundle_dir"])) if row.kind == "inference"]
    admissions = {row.data["engine"]: row.data["gpu_admission"] for row in rows}
    assert admissions["cohere-transcribe"]["required_mb"] == 5431
    assert admissions["cohere-transcribe"]["requirement"]["provenance"] == "measured"
    assert admissions["qwen3-align"]["required_mb"] == 3072
    assert admissions["qwen3-align"]["status"] == "refused"
    assert admissions["qwen3-align"]["requirement"]["provenance"] == "measured"


def test_fractional_source_windows_at_exact_sample_cap_are_alignable(context, tmp_path, monkeypatch):
    request, policy, store = context
    install(policy, tmp_path)
    request = request.with_values({"routing.model": "cohere-transcribe:cohere-transcribe", "routing.profile": "cpu", "hints.languages": ("pt",), "features.timestamps": "word", "audio.chunk_seconds": 60.001})
    calls = []
    result = provide(request, store=store, policy=policy, runner=FakeTools(duration=121.25),
                     worker=engine_worker(policy, tmp_path, monkeypatch, calls))
    assert result.status.processing is Processing.SUCCEEDED, result.to_dict()
    assert calls == ["cohere-transcribe", "qwen3-align"]
    plans = [r.data["plan"] for r in records(Path(request["output.bundle_dir"])) if r.kind == "chunk-plan"]
    assert any(c["input_end"] - c["input_start"] > 35 and
               round(c["input_end"] * 16000) - round(c["input_start"] * 16000) == 560000
               for plan in plans for c in plan["chunks"])


@pytest.mark.parametrize("timing", ["chunk", "word"])
def test_repetition_observation_survives_projection_and_alignment(context, tmp_path, monkeypatch, timing):
    request, policy, store = context
    install(policy, tmp_path)
    request = request.with_values({"routing.model": "cohere-transcribe:cohere-transcribe", "routing.profile": "cpu", "hints.languages": ("pt",), "features.timestamps": timing})
    calls = []
    result = provide(request, store=store, policy=policy, runner=FakeTools(duration=2),
                     worker=engine_worker(policy, tmp_path, monkeypatch, calls, failure="repetition"))
    assert result.status.processing is Processing.SUCCEEDED
    assert calls == (["cohere-transcribe", "qwen3-align"] if timing == "word" else ["cohere-transcribe"])
    projection_path, = (Path(request["output.bundle_dir"]) / "projections").glob("*.jsonl")
    rows = [json.loads(line) for line in read_bytes(projection_path).decode("utf-8").splitlines()]
    utterance = next(row for row in rows if row["kind"] == "utterance")
    assert utterance["text"] == "你好世界" * 3
    assert any(row["kind"] == "review-flag" and row["utterance_id"] == utterance["id"]
               and row["reason"].startswith("repetition-loop:") for row in rows)
    assert verify_bundle(request["output.bundle_dir"]) == ()


@pytest.mark.parametrize("timing", ["chunk", "word"])
def test_generation_truncation_is_typed_and_preserves_partial_projection(context, tmp_path, monkeypatch, timing):
    request, policy, store = context
    install(policy, tmp_path)
    request = request.with_values({"routing.model": "cohere-transcribe:cohere-transcribe", "routing.profile": "cpu", "routing.compute_type": "float32", "hints.languages": ("pt-BR",), "features.timestamps": timing})
    calls = []
    result = provide(request, store=store, policy=policy, runner=FakeTools(duration=61.25),
                     worker=engine_worker(policy, tmp_path, monkeypatch, calls, failure="truncation"))
    assert calls == ["cohere-transcribe"]
    assert result.status.processing is Processing.FAILED and result.status.result_kind is ResultKind.PARTIAL
    problem = next(problem for problem in result.problems if problem.code is ErrorCode.GENERATION_TRUNCATED)
    assert problem.recovery[0].arguments["windows"]
    assert verify_bundle(request["output.bundle_dir"]) == ()
    manifest = json.loads(read_bytes(Path(request["output.bundle_dir"]) / "manifest.json").decode("utf-8"))
    projection = Path(request["output.bundle_dir"]) / manifest["projections"][0]["path"]
    rows = [json.loads(line) for line in read_bytes(projection).decode("utf-8").splitlines()]
    assert any(row.get("kind") == "utterance" and "Example" in row["text"] for row in rows)
    assert any(row.get("kind") == "coverage" and row["state"] == "failed" for row in rows)


@pytest.mark.parametrize("timing", ["chunk", "word"])
def test_generation_truncation_with_completed_windows_is_successful_partial_processing(context, tmp_path, monkeypatch, timing):
    request, policy, store = context
    install(policy, tmp_path)
    request = request.with_values({"routing.model": "cohere-transcribe:cohere-transcribe", "routing.profile": "cpu", "hints.languages": ("pt",), "features.timestamps": timing})
    calls = []
    result = provide(request, store=store, policy=policy, runner=FakeTools(duration=61.25),
                     worker=engine_worker(policy, tmp_path, monkeypatch, calls, failure="mixed-truncation"))
    assert result.status.processing is Processing.SUCCEEDED and result.status.result_kind is ResultKind.PARTIAL
    assert calls == ["cohere-transcribe"]
    assert any(p.code is ErrorCode.GENERATION_TRUNCATED for p in result.problems)
    inventory = next(r for r in records(Path(request["output.bundle_dir"])) if r.kind == "transcription-passes")
    assert inventory.data["passes"][0]["status"]["processing"] == "succeeded"
    assert inventory.data["passes"][0]["status"]["result_kind"] == "partial"
    assert verify_bundle(request["output.bundle_dir"]) == ()


def test_missing_stage_lock_is_a_typed_listing_refusal(context, monkeypatch):
    request, policy, store = context
    from ai_transcribe.local.runtime import load_lock
    def missing(profile, *, engine):
        if engine == "cohere-transcribe":
            raise FileNotFoundError("example missing lock")
        return load_lock(profile, engine=engine)
    monkeypatch.setattr("ai_transcribe.provider.load_lock", missing)
    result = provider_list(policy, 3)
    assert result.status.processing is Processing.UNAVAILABLE
    assert result.problems[0].code is ErrorCode.ENGINE_NOT_INSTALLED
    assert result.problems[0].field == "runtime.lock"
