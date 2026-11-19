import json
from dataclasses import replace
from pathlib import Path

import pytest
from ai_transcribe.domain import Coverage, CoverageState, ErrorCode, Processing, ResultKind
from ai_transcribe.evidence import read_bytes, verify_bundle
from ai_transcribe.surface import provide
from support.media_stages import FakeTools
from support.provider_list import install_assets
from support.provider_surface import fake_worker, records
from support.regions import low, region_map_stage, vocal
from support.region_pass import FakeAdapter, projections, register


@pytest.mark.parametrize("mutate", [False, True])
def test_invalid_partition_or_changed_pcm_refuses_inference(context, tmp_path, mutate):
    request, policy, store = context
    install_assets(policy, tmp_path, profile="cpu")
    register(policy, tmp_path)
    adapter = FakeAdapter([low(30)], mutate=mutate)
    if not mutate:
        def invalid_map(reference, executable, **options):
            speech_map = yield from region_map_stage(reference, [low(30)])
            return replace(speech_map, references=()), None
        adapter.observe = invalid_map

    def forbidden(*args, **kwargs):
        pytest.fail("ASR dispatch after region integrity failure")

    result = provide(request.with_values({"regions.mode": "gate"}), store=store, policy=policy,
                     runner=FakeTools(duration=30), worker=forbidden, region_adapter=adapter)
    assert result.status.processing is Processing.FAILED
    assert any(p.code is ErrorCode.INVALID_REQUEST for p in result.problems)


def test_instrumental_control_dispatches_only_padded_edges(context, tmp_path):
    request, policy, store = context
    install_assets(policy, tmp_path, profile="cpu")
    register(policy, tmp_path)
    adapter = FakeAdapter([low(100)])

    chunks = []

    def worker(path, *args, **kwargs):
        chunks.extend(json.loads(read_bytes(path).decode("utf-8"))["chunks"])
        return fake_worker(path, *args, text=None, **kwargs)

    result = provide(request.with_values({"regions.mode": "gate", "regions.requires_regions": True, "features.timestamps": "word"}),
                     store=store, policy=policy, runner=FakeTools(duration=100), worker=worker,
                     region_adapter=adapter)
    assert result.status.processing is Processing.SUCCEEDED
    assert result.status.result_kind is ResultKind.SUCCESSFUL_EMPTY
    assert [(c["core_start"], c["core_end"], c["input_start"], c["input_end"]) for c in chunks] == [
        (0, 1, 0, 2), (99, 100, 98, 100)]
    directory = Path(request["output.bundle_dir"])
    coverage = [Coverage.from_dict(r) for _, rows in projections(directory) for r in rows if r["kind"] == "coverage"]
    assert [(c.start, c.end, c.state) for c in coverage] == [
        (0, 1, CoverageState.TRANSCRIBED_EMPTY), (1, 99, CoverageState.NOT_SELECTED),
        (99, 100, CoverageState.TRANSCRIBED_EMPTY)]
    assert coverage[1].reason == "not-transcribed-non-vocal"
    passes = [r.data for r in records(directory) if r.kind == "evidence-pass"]
    assert {p["kind"] for p in passes} == {"classify-regions", "transcribe"}
    transcription = next(p for p in passes if p["kind"] == "transcribe")
    assert transcription["status"]["processing"] == "succeeded"
    assert transcription["status"]["result_kind"] == "successful-empty"
    assert verify_bundle(directory) == ()


@pytest.mark.landing_cases("0-observe")
@pytest.mark.parametrize("mode", ["off", "observe", "gate"])
@pytest.mark.parametrize("padding", [0, 1, 3])
def test_whisper_unskipped_modes_preserve_fixed_inputs(context, tmp_path, mode, padding):
    request, policy, store = context
    install_assets(policy, tmp_path, profile="cpu")
    register(policy, tmp_path)
    chunks = []

    def worker(path, *args, **kwargs):
        chunks.extend(json.loads(read_bytes(path).decode("utf-8"))["chunks"])
        return fake_worker(path, *args, **kwargs)

    result = provide(request.with_values({"regions.mode": mode, "regions.padding_seconds": padding}), store=store, policy=policy,
                     runner=FakeTools(duration=130), worker=worker, region_adapter=FakeAdapter([vocal(130)]))
    assert result.status.processing is Processing.SUCCEEDED
    expected = [(0, 60), (60, 120), (120, 130)]
    assert [(c["core_start"], c["core_end"]) for c in chunks] == expected
    if mode == "gate":
        plan = next(r.data["plan"] for r in records(Path(request["output.bundle_dir"])) if r.kind == "chunk-plan"
                    and "region_policy" in r.options)
        assert plan["engine_limits"]["max_input_seconds"] is None
        assert not plan["parents"]
    assert [(c["input_start"], c["input_end"]) for c in chunks] == [(0, 61), (59, 121), (119, 130)]
    assert verify_bundle(Path(request["output.bundle_dir"])) == ()
