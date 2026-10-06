from ai_transcribe.evidence import read_bytes
import json
from dataclasses import replace
from pathlib import Path

import pytest

from ai_transcribe.domain import (Classification, Coverage, CoverageState, ErrorCode, EvidenceRecord,
                                 Processing, ResultKind, SpeechMap, TranscriptHeader)
from ai_transcribe.evidence import verify_bundle
from ai_transcribe.local.executable import register_executable
from ai_transcribe.local.assets import LocalError
from ai_transcribe.surface import provide, submit, run
from test_media_stages import FakeTools
from test_provider_surface import context, fake_worker, records
from test_provider_list import install_assets
from test_regions import low, vocal, region_map
from test_cohere_route import install, engine_worker
from ai_transcribe.cloud import HTTPResponse
from ai_transcribe.settings import settings_path


class FakeAdapter:
    def __init__(self, cells, *, failure=None, mutate=False):
        self.cells, self.failure, self.mutate = cells, failure, mutate
        self.calls = []

    def classify(self, reference, executable, *, work_directory, options, writer):
        plans = [r for r in records(work_directory.parent / "bundle") if r.kind == "pass-plan"
                 and r.data["kind"] == "classify-regions"]
        assert len(plans) == 1
        assert plans[0].data["reference_pcm"]["sha256"] == str(reference.content.sha256)
        assert plans[0].data["clock"] == reference.clock.to_dict()
        assert plans[0].data["provider"]["executable"] == executable.identity
        assert all("sha256" in item and "bytes" in item for item in plans[0].data["inputs"])
        assert options == {"device": "cpu", "threads": 1}
        raw = executable.run([]).stdout
        self.calls.append(raw)
        output = writer.add_bytes(raw, extension="txt", role="region-provider-output")
        if self.failure:
            raise self.failure
        if self.mutate:
            reference.path.write_bytes(b"changed reference")
        speech_map = region_map(reference, self.cells, writer=writer)
        return replace(speech_map, references=(*speech_map.references, output))


def register(policy, tmp_path):
    binary = tmp_path / "example-detector"
    binary.write_text('#!/bin/sh\nprintf "example-detector 1\\n"\n')
    binary.chmod(0o755)
    register_executable("phonotope", binary, paths=policy.paths)
    return binary


def projections(directory):
    results = []
    for path in (directory / "projections").glob("*.jsonl"):
        rows = [json.loads(line) for line in read_bytes(path).decode("utf-8").splitlines()]
        results.append((TranscriptHeader.from_dict(rows[0]), rows[1:]))
    return results


def test_pass_precedes_dispatch_binds_inputs_and_is_reused_across_routes(context, tmp_path):
    request, policy, store = context
    install_assets(policy, tmp_path, profile="cpu")
    register(policy, tmp_path)
    adapter = FakeAdapter([vocal(5), low(100)])
    request = replace(request, region_mode="gate", also=("local:faster-whisper:cpu:large-v3",))
    result = provide(request, store=store, policy=policy, runner=FakeTools(duration=100),
                     worker=fake_worker, region_adapter=adapter)
    assert result.status.processing is Processing.SUCCEEDED
    assert len(adapter.calls) == 1
    directory = Path(request.bundle_dir)
    detection = next(r for r in records(directory) if r.kind == "evidence-pass" and r.data["kind"] == "classify-regions")
    assert detection.data["status"]["processing"] == "succeeded"
    assert detection.data["outputs"] and detection.producer.package == "ai-transcribe.passes"
    plans = [r.data["plan"] for r in records(directory) if r.kind == "chunk-plan" and "region_policy" in r.options]
    assert plans and all([(c["core_start"], c["core_end"]) for c in p["chunks"]] == [(0, 6), (99, 100)]
                         for p in plans)
    layers = next(r.data["layers"] for r in records(directory) if r.kind == "evidence-layers")
    assert layers["regions"]["state"] == "available"
    assert verify_bundle(directory) == ()


def test_instrumental_control_dispatches_only_padded_edges(context, tmp_path):
    request, policy, store = context
    install_assets(policy, tmp_path, profile="cpu")
    register(policy, tmp_path)
    adapter = FakeAdapter([low(100)])

    chunks = []

    def worker(path, *args, **kwargs):
        chunks.extend(json.loads(read_bytes(path).decode("utf-8"))["chunks"])
        return fake_worker(path, *args, text=None, **kwargs)

    result = provide(replace(request, region_mode="gate", requires_regions=True, timing="word"),
                     store=store, policy=policy, runner=FakeTools(duration=100), worker=worker,
                     region_adapter=adapter)
    assert result.status.processing is Processing.SUCCEEDED
    assert result.status.result_kind is ResultKind.SUCCESSFUL_EMPTY
    assert [(c["core_start"], c["core_end"], c["input_start"], c["input_end"]) for c in chunks] == [
        (0, 1, 0, 2), (99, 100, 98, 100)]
    directory = Path(request.bundle_dir)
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


def test_missing_provider_disables_default_regions_and_uses_fixed_windows(context, tmp_path):
    request, policy, store = context
    install_assets(policy, tmp_path, profile="cpu")
    seen = []

    def worker(path, *args, **kwargs):
        seen.extend(json.loads(read_bytes(path).decode("utf-8"))["chunks"])
        return fake_worker(path, *args, **kwargs)

    result = provide(replace(request, region_mode=None), store=store, policy=policy,
                     runner=FakeTools(duration=100), worker=worker)
    assert result.status.processing is Processing.SUCCEEDED
    assert result.status.result_kind is ResultKind.NONEMPTY
    assert not result.problems
    assert [(c["core_start"], c["core_end"]) for c in seen] == [(0, 60), (60, 100)]
    layers = next(r.data["layers"] for r in records(Path(request.bundle_dir)) if r.kind == "evidence-layers")
    assert layers["regions"]["state"] == "not-requested" and not layers["regions"]["requested"]
    evidence = records(Path(request.bundle_dir))
    assert not any(r.kind == "evidence-pass" and r.data["kind"] == "classify-regions" for r in evidence)
    resolved = next(r for r in evidence if r.kind == "route-plan").data
    assert resolved["routes"][0]["region_policy"]["mode"] == {
        "value": "off", "source": "default: no region provider registered"}
    assert resolved["request"]["region_policies"]["faster-whisper"]["mode"] == {
        "value": "observe", "source": "default"}
    assert verify_bundle(Path(request.bundle_dir)) == ()


@pytest.mark.parametrize("mode", ["observe", "gate"])
@pytest.mark.parametrize("origin", ["request", "settings", "family-settings"])
def test_missing_explicit_region_provider_is_unavailable_and_partial(context, tmp_path, mode, origin):
    request, policy, store = context
    install_assets(policy, tmp_path, profile="cpu")
    if origin != "request":
        path = settings_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        section = "regions.faster-whisper" if origin == "family-settings" else "regions"
        path.write_text(f'[{section}]\nmode = "{mode}"')
    request = replace(request, region_mode=mode if origin == "request" else None)
    result = provide(request, store=store, policy=policy, runner=FakeTools(duration=100), worker=fake_worker)
    assert result.status.processing is Processing.SUCCEEDED
    assert result.status.result_kind is ResultKind.PARTIAL
    assert any(p.code is ErrorCode.REGIONS_UNAVAILABLE for p in result.problems)
    evidence = records(Path(request.bundle_dir))
    layers = next(r.data["layers"] for r in evidence if r.kind == "evidence-layers")
    assert layers["regions"]["state"] == "unavailable" and layers["regions"]["requested"]
    resolved = next(r for r in evidence if r.kind == "route-plan").data
    assert resolved["routes"][0]["region_policy"]["mode"] == {
        "value": mode, "source": "request" if origin == "request" else "settings"}
    assert verify_bundle(Path(request.bundle_dir)) == ()


@pytest.mark.parametrize("mode", [None, "gate"])
def test_requirement_refuses_with_recovery_before_inference(context, tmp_path, mode):
    request, policy, store = context
    install_assets(policy, tmp_path, profile="cpu")

    def forbidden(*args, **kwargs):
        pytest.fail("ASR dispatch without required region provider")

    result = provide(replace(request, region_mode=mode, requires_regions=True, fallback=False),
                     store=store, policy=policy, runner=FakeTools(duration=10), worker=forbidden)
    assert result.status.processing is Processing.UNAVAILABLE
    problem = next(p for p in result.problems if p.code is ErrorCode.REGIONS_UNAVAILABLE)
    assert any(r.operation == "local register" for r in problem.recovery)
    assert verify_bundle(Path(request.bundle_dir)) == ()


def test_detector_failure_keeps_audio_selected_and_records_unknown(context, tmp_path):
    request, policy, store = context
    install_assets(policy, tmp_path, profile="cpu")
    register(policy, tmp_path)
    adapter = FakeAdapter([low(30)], failure=RuntimeError("fixture detector failure"))
    result = provide(replace(request, region_mode="gate"), store=store, policy=policy,
                     runner=FakeTools(duration=30), worker=fake_worker, region_adapter=adapter)
    assert result.status.processing is Processing.SUCCEEDED
    assert result.status.result_kind is ResultKind.PARTIAL
    assert any(p.code is ErrorCode.REGIONS_FAILED for p in result.problems)
    coverage = [r for _, rows in projections(Path(request.bundle_dir)) for r in rows if r["kind"] == "coverage"]
    assert any(r["state"] == "classification-unknown" for r in coverage)
    assert verify_bundle(Path(request.bundle_dir)) == ()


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

    result = provide(replace(request, region_mode=mode, region_options={"padding_seconds": padding}), store=store, policy=policy,
                     runner=FakeTools(duration=130), worker=worker, region_adapter=FakeAdapter([vocal(130)]))
    assert result.status.processing is Processing.SUCCEEDED
    expected = [(0, 60), (60, 120), (120, 130)]
    assert [(c["core_start"], c["core_end"]) for c in chunks] == expected
    if mode == "gate":
        plan = next(r.data["plan"] for r in records(Path(request.bundle_dir)) if r.kind == "chunk-plan"
                    and "region_policy" in r.options)
        assert plan["engine_limits"]["max_input_seconds"] is None
        assert not plan["parents"]
    assert [(c["input_start"], c["input_end"]) for c in chunks] == [(0, 61), (59, 121), (119, 130)]
    assert verify_bundle(Path(request.bundle_dir)) == ()


@pytest.mark.parametrize("mode,cells", [("off", [vocal(100)]), ("observe", [vocal(10), low(100)]),
                                      ("gate", [vocal(20), low(22), vocal(100)])])
def test_cohere_observation_and_unskipped_gate_match_off_windows(context, tmp_path, monkeypatch, mode, cells):
    request, policy, store = context
    install(policy, tmp_path)
    register(policy, tmp_path)
    calls, chunks = [], []
    transcription = engine_worker(policy, tmp_path, monkeypatch, calls)
    def worker(path, *args, **kwargs):
        chunks.extend(json.loads(read_bytes(path).decode("utf-8"))["chunks"])
        return transcription(path, *args, **kwargs)
    result = provide(replace(request, region_mode=mode, region_options={"padding_seconds": 3},
                             engine="cohere-transcribe", model="cohere-transcribe", languages=("pt",)),
                     store=store, policy=policy, runner=FakeTools(duration=100), worker=worker,
                     region_adapter=FakeAdapter(cells))
    assert result.status.processing is Processing.SUCCEEDED
    assert [(c["id"], c["core_start"], c["core_end"], c["input_start"], c["input_end"]) for c in chunks] == [
        ("chunk-1.1", 0, 33, 0, 34), ("chunk-1.2", 33, 60, 32, 61),
        ("chunk-2.1", 60, 93, 59, 94), ("chunk-2.2", 93, 100, 92, 100)]
    assert verify_bundle(Path(request.bundle_dir)) == ()


def test_changed_binary_is_refused_and_requires_reregistration(context, tmp_path):
    request, policy, store = context
    install_assets(policy, tmp_path, profile="cpu")
    binary = register(policy, tmp_path)
    binary.write_text('#!/bin/sh\nprintf "example-detector 2\\n"\n')
    adapter = FakeAdapter([low(30)])
    result = provide(replace(request, region_mode="gate", requires_regions=True, fallback=False), store=store,
                     policy=policy, runner=FakeTools(duration=30), worker=fake_worker, region_adapter=adapter)
    assert result.status.processing is Processing.UNAVAILABLE and adapter.calls == []
    problem = next(p for p in result.problems if p.code is ErrorCode.EXECUTABLE_CHANGED)
    assert "Re-register" in problem.recovery[0].arguments["recovery"]


@pytest.mark.parametrize("mode", [None, "observe"])
def test_registered_provider_must_supply_a_valid_wire_envelope(context, tmp_path, mode):
    request, policy, store = context
    install_assets(policy, tmp_path, profile="cpu")
    register(policy, tmp_path)
    result = provide(replace(request, region_mode=mode), store=store, policy=policy,
                     runner=FakeTools(duration=10), worker=fake_worker)
    assert result.status.processing is Processing.FAILED
    assert any(p.code is ErrorCode.INVALID_REQUEST for p in result.problems)


@pytest.mark.parametrize("mutate", [False, True])
def test_invalid_partition_or_changed_pcm_refuses_inference(context, tmp_path, mutate):
    request, policy, store = context
    install_assets(policy, tmp_path, profile="cpu")
    register(policy, tmp_path)
    adapter = FakeAdapter([low(30)], mutate=mutate)
    if not mutate:
        def invalid_map(reference, executable, **options):
            speech_map = region_map(reference, [low(30)])
            return replace(speech_map, references=())
        adapter.classify = invalid_map

    def forbidden(*args, **kwargs):
        pytest.fail("ASR dispatch after region integrity failure")

    result = provide(replace(request, region_mode="gate"), store=store, policy=policy,
                     runner=FakeTools(duration=30), worker=forbidden, region_adapter=adapter)
    assert result.status.processing is Processing.FAILED
    assert any(p.code is ErrorCode.INVALID_REQUEST for p in result.problems)


def test_off_never_dispatches_or_requests_region_pass(context, tmp_path):
    request, policy, store = context
    install_assets(policy, tmp_path, profile="cpu")
    adapter = FakeAdapter([low(10)], failure=AssertionError("off dispatched detector"))
    result = provide(replace(request, region_mode="off"), store=store, policy=policy,
                     runner=FakeTools(duration=10), worker=fake_worker, region_adapter=adapter)
    assert result.status.processing is Processing.SUCCEEDED and adapter.calls == []
    assert not any(r.kind == "evidence-pass" and r.data["kind"] == "classify-regions"
                   for r in records(Path(request.bundle_dir)))


def test_registered_provider_observes_all_cohere_audio_by_default(context, tmp_path, monkeypatch):
    request, policy, store = context
    install(policy, tmp_path)
    register(policy, tmp_path)
    adapter, calls = FakeAdapter([low(100)]), []
    request = replace(request, region_mode=None, engine="cohere-transcribe", model="cohere-transcribe",
                      languages=("pt",))
    result = provide(request, store=store, policy=policy, runner=FakeTools(duration=100),
                     worker=engine_worker(policy, tmp_path, monkeypatch, calls), region_adapter=adapter)
    assert result.status.processing is Processing.SUCCEEDED, result.problems
    assert calls == ["cohere-transcribe"] and len(adapter.calls) == 1
    directory = Path(request.bundle_dir)
    evidence = records(directory)
    route = next(r for r in evidence if r.kind == "route-plan").data["routes"][0]
    assert route["region_policy"]["mode"] == {"value": "observe", "source": "default"}
    plans = [r.data["plan"] for r in evidence if r.kind == "chunk-plan" and "region_policy" in r.options]
    assert plans and all(sum(c["core_end"] - c["core_start"] for c in p["chunks"]) == 100 for p in plans)
    assert not any(r.get("state") == "not-selected" for _, rows in projections(directory) for r in rows)
    assert verify_bundle(directory) == ()


def test_mixed_family_policies_share_detection_and_restore_primary_selection(context, tmp_path, monkeypatch):
    request, policy, store = context
    install(policy, tmp_path)
    register(policy, tmp_path)
    settings = settings_path()
    settings.parent.mkdir(parents=True, exist_ok=True)
    settings.write_text('[regions.cohere-transcribe]\nmode = "gate"\nrequires_regions = true')
    adapter, calls, cloud = FakeAdapter([vocal(5), low(100)]), [], []
    worker = engine_worker(policy, tmp_path, monkeypatch, calls)
    request = replace(request, region_mode=None, engine="cohere-transcribe", model="cohere-transcribe",
                      languages=("pt",), also=("openai:gpt-transcribe",))
    result = provide(request, store=store, policy=policy, runner=FakeTools(duration=100), worker=worker,
                     http_transport=lambda payload: cloud.append(payload) or HTTPResponse(200, b'{"text":"Example"}'),
                     region_adapter=adapter)
    assert result.status.processing is Processing.SUCCEEDED and len(adapter.calls) == 1
    assert calls == ["cohere-transcribe"] and len(cloud) == 2
    directory = Path(request.bundle_dir)
    evidence = records(directory)
    plans = [r.data["plan"] for r in evidence if r.kind == "chunk-plan" and "region_policy" in r.options]
    assert {p["options"]["region_policy"]["mode"] for p in plans} == {"gate", "observe"}
    assert all(c["input_end"] - c["input_start"] <= 35 for p in plans
               if p["options"]["region_policy"]["mode"] == "gate" for c in p["chunks"])
    inventory = next(r for r in evidence if r.kind == "transcription-passes")
    primary = next(header for header, _ in projections(directory) if str(header.id) == inventory.options["primary_projection_id"])
    summary = next(r for r in evidence if r.kind == "transcription-summary")
    assert summary.data["projection"]["segmentation_id"] == str(primary.segmentation_id)
    assert verify_bundle(directory) == ()


def test_language_identification_only_consumes_selected_windows(context, tmp_path, monkeypatch):
    request, policy, store = context
    install(policy, tmp_path)
    install_assets(policy, tmp_path, profile="cpu")
    register(policy, tmp_path)
    adapter, calls, lid_windows = FakeAdapter([vocal(5), low(100)]), [], []
    transcription = engine_worker(policy, tmp_path, monkeypatch, calls)

    def worker(request_path, output_path, *, engine="faster-whisper", **options):
        if engine != "faster-whisper":
            return transcription(request_path, output_path, engine=engine, **options)
        request = json.loads(read_bytes(request_path).decode("utf-8"))
        assert request["mode"] == "identify-language"
        rows = [{"record": "audio", "sample_rate": 16000}]
        for chunk in request["chunks"]:
            lid_windows.append(chunk)
            rows.append({"record": "chunk-start", "chunk": {"id": chunk["id"]}, "bounds": chunk,
                         "sample_start": round(chunk["input_start"] * 16000),
                         "sample_end": round(chunk["input_end"] * 16000)})
            rows.append({"record": "language-identification", "chunk": {"id": chunk["id"]},
                         "sample_start": round(chunk["input_start"] * 16000),
                         "sample_end": round(chunk["input_end"] * 16000),
                         "native": {"language": "pt", "probability": .99, "all_language_probs": [["pt", .99]]}})
            rows.append({"record": "chunk-end", "chunk": {"id": chunk["id"]}, "status": "complete"})
        rows.append({"record": "terminal", "status": "complete", "stage": "infer"})
        output_path.write_text("".join(json.dumps({"schema": "ai-transcribe-worker-output/1", **r}) + "\n" for r in rows))
        return 0

    result = provide(replace(request, region_mode="gate", engine="cohere-transcribe", model="cohere-transcribe"),
                     store=store, policy=policy, runner=FakeTools(duration=100), worker=worker, region_adapter=adapter)
    assert result.status.processing is Processing.SUCCEEDED, [p.to_dict() for p in result.problems]
    assert calls == ["cohere-transcribe"]
    assert [(c["core_start"], c["core_end"]) for c in lid_windows] == [(0, 6), (99, 100)]
    assert verify_bundle(Path(request.bundle_dir)) == ()


def test_successful_regions_do_not_mask_unavailable_asr(context, tmp_path):
    request, policy, store = context
    install_assets(policy, tmp_path, profile="cpu")
    register(policy, tmp_path)

    def unavailable(*args, **kwargs):
        raise LocalError("engine-not-installed", "Example unavailable ASR", "Install the ASR runtime.")

    result = provide(replace(request, region_mode="observe", fallback=False), store=store, policy=policy,
                     runner=FakeTools(duration=100), worker=unavailable, region_adapter=FakeAdapter([vocal(100)]))
    assert result.status.processing is Processing.UNAVAILABLE
    assert any(p.code is ErrorCode.ENGINE_NOT_INSTALLED for p in result.problems)


def test_pending_job_uses_frozen_region_policy_without_reading_changed_settings(context, tmp_path):
    request, policy, store = context
    install_assets(policy, tmp_path, profile="cpu")
    register(policy, tmp_path)
    settings = settings_path()
    settings.parent.mkdir(parents=True, exist_ok=True)
    settings.write_text('[regions.faster-whisper]\nmode = "observe"')
    submitted = submit(replace(request, region_mode=None), store=store)
    settings.write_text('[regions]\nmode = "invalid"')
    result = run(submitted.job_id, store=store, policy=policy, runner=FakeTools(duration=100),
                 worker=fake_worker, region_adapter=FakeAdapter([low(100)]))
    assert result.status.processing is Processing.SUCCEEDED
    frozen = store.job_status(result.job_id).submission.request["region_policy_sources"]
    assert frozen["faster-whisper"]["mode"] == {"value": "observe", "source": "settings"}
    assert not any(r.get("state") == "not-selected" for _, rows in projections(Path(request.bundle_dir)) for r in rows)
