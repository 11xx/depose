from __future__ import annotations

from ai_transcribe.evidence import read_bytes
import json
from dataclasses import replace
from pathlib import Path

import pytest

from ai_transcribe.domain import ErrorCode, Processing, ResultKind
from ai_transcribe.evidence import verify_bundle
from ai_transcribe.local import transformer_worker
from ai_transcribe.local.assets import LocalError
from ai_transcribe.local.models import import_model, verify_model
from ai_transcribe.local.runtime import install_runtime
from ai_transcribe.provider import ProviderBounds, ProviderQuery, provider_list, provide
from ai_transcribe.resolution import PlanRequest, RoutePlan, resolve_plan
from ai_transcribe.surface import route_selector
from test_local_assets import fake_installer
from test_media_stages import FakeTools
from test_provider_list import install_assets
from test_provider_surface import context, records
from test_transformer_worker import model


def install(policy, tmp_path, profile="cpu"):
    for engine in ("cohere-transcribe", "qwen3-align"):
        root, _ = model(tmp_path, engine)
        import_model(root, paths=policy.paths, name=engine)
        install_runtime(profile, paths=policy.paths, engine=engine, installer=fake_installer)


def engine_worker(policy, tmp_path, monkeypatch, calls, *, failure=None, null=False):
    class Backend:
        def __init__(self, engine):
            self.engine = engine
            self.windows = 0
        def infer(self, audio, language, text=None):
            assert len(audio) <= (35 if self.engine == "cohere-transcribe" else 300) * 16000 and language == "pt"
            if self.engine == "cohere-transcribe":
                self.windows += 1
                native = {"text": " Example text ", "raw": [" Example text "]}
                if failure == "repetition":
                    native = {"text": "你好世界" * 3, "raw": ["你好世界" * 3]}
                if failure == "truncation" or failure == "mixed-truncation" and self.windows == 1:
                    native["generation"] = {"generated_tokens": 1000, "max_new_tokens": 1000,
                                            "limit_reached": True, "eos_reached": False, "stop_reason": "max-new-tokens"}
                return native
            assert text == ("你好世界" * 3 if failure == "repetition" else " Example text ")
            if failure == "repetition":
                units = [{"word": char, "start": i * .05, "end": (i + 1) * .05, "matched": True}
                         for i, char in enumerate(text)]
                return {"text": text, "raw": units, "units": units, "word_lists": [list(text)]}
            if failure == "inference":
                raise RuntimeError("example alignment failure")
            units = [{"word": "Example", "start": .25, "end": .75, "matched": True},
                     {"word": "text", "start": None if null else .8,
                      "end": None if null else 1.1, "matched": not null}]
            if failure == "no-match":
                units = [{**u, "start": None, "end": None, "matched": False} for u in units]
            return {"text": text, "raw": units, "units": units, "word_lists": [["Example", "text"]]}
    monkeypatch.setattr(transformer_worker, "load_backend", lambda engine, *args: Backend(engine))

    def run(request_path, output_path, *, engine, profile, model_digest, compute_type, **options):
        calls.append(engine)
        if engine == "qwen3-align" and failure == "startup":
            raise LocalError("engine-not-installed", "example missing aligner", "Install the aligner explicitly.")
        assets = verify_model(model_digest, paths=policy.paths)
        cache = tmp_path / f"hub-{len(calls)}"
        cache.mkdir()
        return transformer_worker.run_worker(request_path, output_path, engine=engine, device=profile,
            compute_type=compute_type, model_path=Path(assets["path"]), model_manifest_digest=model_digest, hub_cache=cache)
    return run


def test_composed_catalog_declares_stages_without_changing_default(context, tmp_path):
    request, policy, store = context
    install(policy, tmp_path)
    whisper = tmp_path / "whisper"
    whisper.mkdir()
    install_assets(policy, whisper, profile="cpu")
    query = ProviderQuery(60, timing="word", languages=("pt-BR",))
    listed = provider_list(query, policy, bounds=ProviderBounds(100))
    composed = next(row for row in listed.data["routes"] if row["engine"] == "cohere-transcribe" and row["profile"] == "cpu")
    assert composed["eligible"] and composed["word_timing"] == "unavailable"
    assert [stage["engine"] for stage in composed["stages"]] == ["cohere-transcribe"]
    planned = RoutePlan.from_dict(resolve_plan(PlanRequest(query), policy).data)
    assert planned.routes[0].route.engine == "faster-whisper"
    assert all(route.route.engine != "cohere-transcribe" for route in planned.routes)
    explicit = RoutePlan.from_dict(resolve_plan(PlanRequest(query, route="local:cohere-transcribe"), policy).data)
    assert explicit.routes[0].route.engine == "cohere-transcribe"
    assert route_selector("local:cohere-transcribe") == ("cohere-transcribe", "cohere-transcribe", None)
    with pytest.raises(ValueError):
        route_selector("local:cohere+qwen3-align")



@pytest.mark.parametrize("failure,null", [(None, False), ("inference", False), ("startup", False), ("no-match", False), (None, True)])
def test_serial_route_retains_stage_evidence_and_asr_on_alignment_failure(context, tmp_path, monkeypatch, failure, null):
    request, policy, store = context
    install(policy, tmp_path)
    request = replace(request, engine="cohere-transcribe", model="cohere-transcribe", profile="cpu",
                      compute_type="float32", languages=("pt-BR",), timing="word")
    calls = []
    tools = FakeTools(duration=61.25)
    tools.decode_offset = 2.0
    result = provide(request, store=store, policy=policy, runner=tools,
                     worker=engine_worker(policy, tmp_path, monkeypatch, calls, failure=failure, null=null))
    assert calls == ["cohere-transcribe", "qwen3-align"]
    assert verify_bundle(request.bundle_dir) == ()
    manifest = json.loads(read_bytes(Path(request.bundle_dir) / "manifest.json").decode("utf-8"))
    projection = Path(request.bundle_dir) / manifest["projections"][0]["path"]
    utterances = [json.loads(line) for line in read_bytes(projection).decode("utf-8").splitlines() if '"kind":"utterance"' in line]
    assert utterances
    assert all("Example" in row["text"] for row in utterances)
    if failure or null:
        assert result.status.processing is (Processing.FAILED if failure in ("inference", "no-match") else Processing.SUCCEEDED)
        assert result.status.result_kind is ResultKind.PARTIAL
        if failure:
            code = ErrorCode.ALIGNMENT_UNAVAILABLE if failure == "startup" else ErrorCode.ALIGNMENT_FAILED
            assert any(problem.code is code for problem in result.problems)
            assert all(row["timing_origin"] == "chunk-only" for row in utterances)
        else:
            assert not result.problems
    else:
        assert result.status.processing is Processing.SUCCEEDED
        assert utterances[0]["timing_origin"] == "aligned"
        assert utterances[0]["words"][0]["start"] == pytest.approx(2.25)
    inference = [row for row in records(Path(request.bundle_dir)) if row.kind == "inference"]
    assert len(inference) == 2
    inventory = next(row for row in records(Path(request.bundle_dir)) if row.kind == "transcription-passes")
    assert [p["kind"] for p in inventory.data["passes"]] == ["transcribe", "align"]
    assert all(p["inputs"] for p in inventory.data["passes"])
    assert any(item["role"] == "evidence-pass" for item in inventory.data["passes"][1]["inputs"])
    if null:
        aligned = inventory.data["passes"][1]
        assert aligned["status"]["processing"] == "succeeded" and aligned["status"]["result_kind"] == "partial"
        assert aligned["alignment"]["matched_units"] == aligned["alignment"]["unmatched_units"] == 2
        assert any(u["start"] is None for u in aligned["alignment"]["units"])


def test_alignment_has_separate_gpu_admission_and_keeps_asr_when_refused(context, tmp_path, monkeypatch):
    request, policy, store = context
    install(policy, tmp_path, "cuda")
    request = replace(request, engine="cohere-transcribe", model="cohere-transcribe", profile="cuda",
                      compute_type="bfloat16", languages=("pt-BR",), timing="word")
    observations = iter((9000, 3000))
    monkeypatch.setattr("ai_transcribe.local.admission.measure_gpu", lambda: {
        "device_selector": "0", "device_index": 0, "device_uuid": "GPU-example",
        "free_mb": next(observations), "total_mb": 10000, "reason": None})
    calls = []
    result = provide(request, store=store, policy=policy, runner=FakeTools(duration=3),
                     worker=engine_worker(policy, tmp_path, monkeypatch, calls))
    assert calls == ["cohere-transcribe"]
    assert result.status.result_kind is ResultKind.PARTIAL
    rows = [row for row in records(Path(request.bundle_dir)) if row.kind == "inference"]
    admissions = {row.data["engine"]: row.data["gpu_admission"] for row in rows}
    assert admissions["cohere-transcribe"]["required_mb"] == 5431
    assert admissions["cohere-transcribe"]["requirement"]["provenance"] == "measured"
    assert admissions["qwen3-align"]["required_mb"] == 3584
    assert admissions["qwen3-align"]["status"] == "refused"
    assert admissions["qwen3-align"]["requirement"]["provenance"] == "estimated"


def test_fractional_source_windows_at_exact_sample_cap_are_alignable(context, tmp_path, monkeypatch):
    request, policy, store = context
    install(policy, tmp_path)
    request = replace(request, engine="cohere-transcribe", model="cohere-transcribe", profile="cpu",
                      languages=("pt",), timing="word", region_seconds=60.001)
    calls = []
    result = provide(request, store=store, policy=policy, runner=FakeTools(duration=121.25),
                     worker=engine_worker(policy, tmp_path, monkeypatch, calls))
    assert result.status.processing is Processing.SUCCEEDED, result.to_dict()
    assert calls == ["cohere-transcribe", "qwen3-align"]
    plans = [r.data["plan"] for r in records(Path(request.bundle_dir)) if r.kind == "chunk-plan"]
    assert any(c["input_end"] - c["input_start"] > 35 and
               round(c["input_end"] * 16000) - round(c["input_start"] * 16000) == 560000
               for plan in plans for c in plan["chunks"])


def test_unset_language_records_unavailable_identification_without_loading_cohere(context, tmp_path):
    request, policy, store = context
    install(policy, tmp_path)
    request = replace(request, engine="cohere-transcribe", model="cohere-transcribe", profile="cpu")
    result = provide(request, store=store, policy=policy, runner=FakeTools(duration=3),
                     worker=lambda *args, **kwargs: pytest.fail("worker launched without language"))
    assert result.status.processing is Processing.UNAVAILABLE
    assert any(problem.code is ErrorCode.MODEL_NOT_VERIFIED for problem in result.problems)
    inventory = next(r for r in records(Path(request.bundle_dir)) if r.kind == "transcription-passes")
    assert inventory.data["passes"][0]["kind"] == "identify-language"
    assert inventory.data["passes"][0]["status"]["processing"] == "unavailable"


@pytest.mark.parametrize("timing", ["any", "word"])
def test_repetition_observation_survives_projection_and_alignment(context, tmp_path, monkeypatch, timing):
    request, policy, store = context
    install(policy, tmp_path)
    request = replace(request, engine="cohere-transcribe", model="cohere-transcribe", profile="cpu",
                      languages=("pt",), timing=timing)
    calls = []
    result = provide(request, store=store, policy=policy, runner=FakeTools(duration=2),
                     worker=engine_worker(policy, tmp_path, monkeypatch, calls, failure="repetition"))
    assert result.status.processing is Processing.SUCCEEDED
    assert calls == (["cohere-transcribe", "qwen3-align"] if timing == "word" else ["cohere-transcribe"])
    projection_path, = (Path(request.bundle_dir) / "projections").glob("*.jsonl")
    rows = [json.loads(line) for line in read_bytes(projection_path).decode("utf-8").splitlines()]
    utterance = next(row for row in rows if row["kind"] == "utterance")
    assert utterance["text"] == "你好世界" * 3
    assert any(row["kind"] == "review-flag" and row["utterance_id"] == utterance["id"]
               and row["reason"].startswith("repetition-loop:") for row in rows)
    assert verify_bundle(request.bundle_dir) == ()


@pytest.mark.parametrize("timing", ["any", "word"])
def test_generation_truncation_is_typed_and_preserves_partial_projection(context, tmp_path, monkeypatch, timing):
    request, policy, store = context
    install(policy, tmp_path)
    request = replace(request, engine="cohere-transcribe", model="cohere-transcribe", profile="cpu", compute_type="float32",
                      languages=("pt-BR",), timing=timing)
    calls = []
    result = provide(request, store=store, policy=policy, runner=FakeTools(duration=61.25),
                     worker=engine_worker(policy, tmp_path, monkeypatch, calls, failure="truncation"))
    assert calls == ["cohere-transcribe"]
    assert result.status.processing is Processing.FAILED and result.status.result_kind is ResultKind.PARTIAL
    problem = next(problem for problem in result.problems if problem.code is ErrorCode.GENERATION_TRUNCATED)
    assert problem.recovery[0].arguments["windows"]
    assert verify_bundle(request.bundle_dir) == ()
    manifest = json.loads(read_bytes(Path(request.bundle_dir) / "manifest.json").decode("utf-8"))
    projection = Path(request.bundle_dir) / manifest["projections"][0]["path"]
    rows = [json.loads(line) for line in read_bytes(projection).decode("utf-8").splitlines()]
    assert any(row.get("kind") == "utterance" and "Example" in row["text"] for row in rows)
    assert any(row.get("kind") == "coverage" and row["state"] == "failed" for row in rows)


@pytest.mark.parametrize("timing", ["any", "word"])
def test_generation_truncation_with_completed_windows_is_successful_partial_processing(context, tmp_path, monkeypatch, timing):
    request, policy, store = context
    install(policy, tmp_path)
    request = replace(request, engine="cohere-transcribe", model="cohere-transcribe", profile="cpu",
                      languages=("pt",), timing=timing)
    calls = []
    result = provide(request, store=store, policy=policy, runner=FakeTools(duration=61.25),
                     worker=engine_worker(policy, tmp_path, monkeypatch, calls, failure="mixed-truncation"))
    assert result.status.processing is Processing.SUCCEEDED and result.status.result_kind is ResultKind.PARTIAL
    assert calls == ["cohere-transcribe"]
    assert any(p.code is ErrorCode.GENERATION_TRUNCATED for p in result.problems)
    inventory = next(r for r in records(Path(request.bundle_dir)) if r.kind == "transcription-passes")
    assert inventory.data["passes"][0]["status"]["processing"] == "succeeded"
    assert inventory.data["passes"][0]["status"]["result_kind"] == "partial"
    assert verify_bundle(request.bundle_dir) == ()


def test_missing_stage_lock_is_a_typed_listing_refusal(context, monkeypatch):
    request, policy, store = context
    from ai_transcribe.local.runtime import load_lock
    def missing(profile, *, engine):
        if engine == "cohere-transcribe":
            raise FileNotFoundError("example missing lock")
        return load_lock(profile, engine=engine)
    monkeypatch.setattr("ai_transcribe.provider.load_lock", missing)
    result = provider_list(ProviderQuery(3), policy)
    assert result.status.processing is Processing.UNAVAILABLE
    assert result.problems[0].code is ErrorCode.ENGINE_NOT_INSTALLED
    assert result.problems[0].field == "runtime.lock"


@pytest.mark.parametrize("mixed", [False, True])
def test_language_pass_supplies_cohere_windows_and_keeps_unsupported_outcomes(context, tmp_path, monkeypatch, mixed):
    from types import SimpleNamespace
    from ai_transcribe.local import worker as whisper_worker
    request, policy, store = context
    install(policy, tmp_path)
    whisper = tmp_path / "whisper"
    whisper.mkdir()
    install_assets(policy, whisper, profile="cpu")
    request = replace(request, engine="cohere-transcribe", model="cohere-transcribe", profile="cpu", timing="word" if not mixed else "any")
    detected = []

    class Model:
        def __init__(self, *args, **kwargs):
            self.model = SimpleNamespace(device="cpu", compute_type="int8")
            self.feature_extractor = SimpleNamespace(sampling_rate=16000)

        def detect_language(self, *, audio, **kwargs):
            code = "ru" if mixed and detected else "pt"
            detected.append(code)
            return code, .9, [(code, .9), ("en", .1)]

        def transcribe(self, *args, **kwargs):
            pytest.fail("LID pass invoked ASR")

    monkeypatch.setattr(whisper_worker, "load_engine", lambda: SimpleNamespace(WhisperModel=Model))
    calls = []
    transcribe = engine_worker(policy, tmp_path, monkeypatch, calls)

    def run(request_path, output_path, **options):
        if json.loads(read_bytes(request_path)).get("mode") != "identify-language":
            return transcribe(request_path, output_path, **options)
        calls.append("identify-language")
        assets = verify_model(options["model_digest"], paths=policy.paths)
        cache = tmp_path / "lid-cache"
        cache.mkdir()
        return whisper_worker.run_worker(request_path, output_path, model_path=Path(assets["path"]),
            model_manifest_digest=options["model_digest"], hub_cache=cache, device="cpu", compute_type="int8")

    result = provide(request, store=store, policy=policy, runner=FakeTools(duration=61.25), worker=run)
    assert calls == (["identify-language", "cohere-transcribe"] if mixed else ["identify-language", "cohere-transcribe", "qwen3-align"])
    assert result.status.processing is Processing.SUCCEEDED
    assert result.status.result_kind is (ResultKind.PARTIAL if mixed else ResultKind.NONEMPTY)
    assert any(p.code is ErrorCode.LANGUAGE_UNSUPPORTED for p in result.problems) is mixed
    evidence = records(Path(request.bundle_dir))
    passes = next(r for r in evidence if r.kind == "transcription-passes").data["passes"]
    assert [p["kind"] for p in passes] == (["identify-language", "transcribe"] if mixed else ["identify-language", "transcribe", "align"])
    if not mixed:
        plan = next(r for r in evidence if r.kind == "pass-plan" and r.data["kind"] == "align")
        assert passes[0]["record"] in [r.to_dict() for r in plan.references]
        assert any(a["path"] == passes[0]["record"]["path"] for a in passes[-1]["inputs"])
    lid = next(r for r in evidence if r.kind == "language-identification")
    assert len(lid.data["windows"]) == 2 and lid.data["windows"][0]["probability"] == .9
    selection = next(r for r in evidence if r.kind == "layer-selection")
    assert all(u["language"] == passes[0]["record"] and u["source"]["window"] for u in selection.data["units"])
    assert verify_bundle(request.bundle_dir) == ()
