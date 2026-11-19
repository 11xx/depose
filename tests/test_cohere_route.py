from __future__ import annotations
import json
from pathlib import Path

import pytest
from ai_transcribe.domain import ErrorCode, Processing, ResultKind
from ai_transcribe.evidence import read_bytes, verify_bundle
from ai_transcribe.local.models import verify_model
from ai_transcribe.provider import ProviderBounds, provide, provider_list
from ai_transcribe.resolution import RoutePlan, resolve_plan
from ai_transcribe.surface import route_selector
from support.provider_list import install_assets
from support.cohere_route import engine_worker, install
from support.media_stages import FakeTools
from support.provider_surface import records


def test_composed_catalog_declares_stages_without_changing_default(context, tmp_path):
    request, policy, store = context
    install(policy, tmp_path)
    whisper = tmp_path / "whisper"
    whisper.mkdir()
    install_assets(policy, whisper, profile="cpu")
    policy = policy.with_values({"features.timestamps": "word", "hints.languages": ("pt-BR",)})
    listed = provider_list(policy, 60, bounds=ProviderBounds(100))
    composed = next(row for row in listed.data["routes"] if row["engine"] == "cohere-transcribe" and row["profile"] == "cpu")
    assert composed["eligible"] and composed["word_timing"] == "unavailable"
    assert [stage["engine"] for stage in composed["stages"]] == ["cohere-transcribe"]
    planned = RoutePlan.from_dict(resolve_plan(policy, 60).data)
    assert planned.routes[0].route.engine == "faster-whisper"
    assert all(route.route.engine != "cohere-transcribe" for route in planned.routes)
    explicit = RoutePlan.from_dict(resolve_plan(policy, 60, route="local:cohere-transcribe").data)
    assert explicit.routes[0].route.engine == "cohere-transcribe"
    assert route_selector("local:cohere-transcribe") == ("cohere-transcribe", "cohere-transcribe", None)
    with pytest.raises(ValueError):
        route_selector("local:cohere+qwen3-align")


def test_unset_language_records_unavailable_identification_without_loading_cohere(context, tmp_path):
    request, policy, store = context
    install(policy, tmp_path)
    request = request.with_values({"routing.model": "cohere-transcribe:cohere-transcribe", "routing.profile": "cpu"})
    result = provide(request, store=store, policy=policy, runner=FakeTools(duration=3),
                     worker=lambda *args, **kwargs: pytest.fail("worker launched without language"))
    assert result.status.processing is Processing.UNAVAILABLE
    assert any(problem.code is ErrorCode.MODEL_NOT_VERIFIED for problem in result.problems)
    inventory = next(r for r in records(Path(request["output.bundle_dir"])) if r.kind == "transcription-passes")
    assert inventory.data["passes"][0]["kind"] == "identify-language"
    assert inventory.data["passes"][0]["status"]["processing"] == "unavailable"


@pytest.mark.parametrize("mixed", [False, True])
def test_language_pass_supplies_cohere_windows_and_keeps_unsupported_outcomes(context, tmp_path, monkeypatch, mixed):
    from types import SimpleNamespace
    from ai_transcribe.local import worker as whisper_worker
    request, policy, store = context
    install(policy, tmp_path)
    whisper = tmp_path / "whisper"
    whisper.mkdir()
    install_assets(policy, whisper, profile="cpu")
    request = request.with_values({"routing.model": "cohere-transcribe:cohere-transcribe", "routing.profile": "cpu", "features.timestamps": "word" if not mixed else "chunk"})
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
    evidence = records(Path(request["output.bundle_dir"]))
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
    assert verify_bundle(request["output.bundle_dir"]) == ()


@pytest.mark.landing_cases("startup-False")
@pytest.mark.parametrize("failure,null", [(None, False), ("inference", False), ("startup", False), ("no-match", False), (None, True)])
def test_serial_route_retains_stage_evidence_and_asr_on_alignment_failure(context, tmp_path, monkeypatch, failure, null):
    request, policy, store = context
    install(policy, tmp_path)
    request = request.with_values({"routing.model": "cohere-transcribe:cohere-transcribe", "routing.profile": "cpu", "routing.compute_type": "float32", "hints.languages": ("pt-BR",), "features.timestamps": "word"})
    calls = []
    tools = FakeTools(duration=61.25)
    tools.decode_offset = 2.0
    result = provide(request, store=store, policy=policy, runner=tools,
                     worker=engine_worker(policy, tmp_path, monkeypatch, calls, failure=failure, null=null))
    assert calls == ["cohere-transcribe", "qwen3-align"]
    assert verify_bundle(request["output.bundle_dir"]) == ()
    manifest = json.loads(read_bytes(Path(request["output.bundle_dir"]) / "manifest.json").decode("utf-8"))
    projection = Path(request["output.bundle_dir"]) / manifest["projections"][0]["path"]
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
    inference = [row for row in records(Path(request["output.bundle_dir"])) if row.kind == "inference"]
    assert len(inference) == 2
    inventory = next(row for row in records(Path(request["output.bundle_dir"])) if row.kind == "transcription-passes")
    assert [p["kind"] for p in inventory.data["passes"]] == ["transcribe", "align"]
    assert all(p["inputs"] for p in inventory.data["passes"])
    assert any(item["role"] == "evidence-pass" for item in inventory.data["passes"][1]["inputs"])
    if null:
        aligned = inventory.data["passes"][1]
        assert aligned["status"]["processing"] == "succeeded" and aligned["status"]["result_kind"] == "partial"
        assert aligned["alignment"]["matched_units"] == aligned["alignment"]["unmatched_units"] == 2
        assert any(u["start"] is None for u in aligned["alignment"]["units"])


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
