import copy
import json

import pytest

from ai_transcribe.evidence import read_bytes
from ai_transcribe.domain import Classification, ErrorCode, Problem, ProviderFailure
from ai_transcribe.local.assets import LocalError, LocalPaths
from ai_transcribe.evidence import verify_bundle
from test_local_benchmark import bench, manifest, load_corpus, no_gpu_sampler, owned, FakeMedia
from test_region_pass import register
from test_phonotope import executable as phonotope_executable, detection
from test_regions import audio, low, vocal, region_map, MapSegmenter
from local_scores import interval_audit


class Adapter:
    def __init__(self, cells, failure=None):
        self.cells, self.failure, self.calls = cells, failure, []

    def classify(self, reference, executable, *, work_directory, options, writer):
        self.calls.append(reference.content.sha256)
        if self.failure:
            raise self.failure
        return region_map(reference, self.cells, writer=writer)


def registered(paths, tmp_path):
    from types import SimpleNamespace
    register(SimpleNamespace(paths=paths), tmp_path)


@pytest.mark.parametrize("cells,options,floor", [
    ([low(100)], {}, 2), ([vocal(100)], {}, 2),
    ([low(40), (41, {}, Classification.UNKNOWN), low(100)], {}, 5),
    ([low(20), (21, {}, Classification.UNKNOWN), low(100)], {}, 23),
    ([low(3), (4, {}, Classification.UNKNOWN),
      low(5.5), (6, {}, Classification.UNKNOWN), low(100)],
     {"min_skip_seconds": 1, "padding_seconds": 0, "bridge_seconds": 2}, 3),
])
def test_control_floor_preserves_uncertainty_minimum_padding_and_bridging(audio, cells, options, floor):
    from ai_transcribe.region_policy import RegionPolicy
    from ai_transcribe.segment import segment_audio
    from local_regions import control_core_metrics

    reference, writer = audio
    detected = segment_audio(reference, writer, segmenter=MapSegmenter(region_map(reference, cells, writer=writer)))
    metrics = control_core_metrics(detected, reference, RegionPolicy(mode="gate", **options), 100 * 16000)
    assert metrics["untrusted_frame_floor_seconds"] == floor
    assert metrics["false_positive_excess_seconds"] == 100 - floor
    assert metrics["control_core_limit_seconds"] == floor
    assert metrics["control_core_passes"] is False


def test_missing_vocal_evidence_does_not_supply_a_zero_floor(audio):
    from ai_transcribe.region_policy import RegionPolicy
    from local_regions import control_core_metrics
    reference, _ = audio
    metrics = control_core_metrics(None, reference, RegionPolicy(mode="gate"), reference.samples)
    assert all(value is None for value in metrics.values())


def test_benchmark_region_defaults_and_arm_overrides():
    settings = {"profile": "cpu", "repeats": 1, "region_policies": ["gate"],
                "arms": [{"id": "whisper", "route": "local:faster-whisper", "models": ["large-v3"]},
                         {"id": "cohere", "route": "local:cohere-transcribe",
                          "region_options": {"vocal_threshold": .1, "min_skip_seconds": 45}}]}
    matrix = bench.variants(settings)
    assert all(v["region_policy"]["vocal_threshold"] == .20 and v["region_policy"]["min_skip_seconds"] == 30
               for v in matrix if v["arm"] != "cohere")
    assert all(v["region_policy"]["vocal_threshold"] == .1 and v["region_policy"]["min_skip_seconds"] == 45
               for v in matrix if v["arm"] == "cohere")
    assert all(v["region_policy"]["bridge_seconds"] == 2 and v["region_policy"]["padding_seconds"] == 1
               for v in matrix)


def test_detector_tail_counts_only_contiguous_uncovered_vocal_evidence():
    from types import SimpleNamespace
    from local_regions import detector_tail_seconds

    def detector(label, spans, status="succeeded"):
        return {"options": {"kind": "detector", "values": {"classes": [{"label": label}]}},
                "outcome": {"status": status}, "uncovered": [{"start": a, "end": b} for a, b in spans]}

    source = SimpleNamespace(speech_map=SimpleNamespace(options={"passes": [
        detector("speech", [(10, 20), (85, 95), (95, 100)]), detector("singing", [(90, 100)]),
        detector("music", [(0, 100)]), detector("speech", [(0, 100)], "failed")]}))
    reference = SimpleNamespace(samples=100, sample_rate=10)
    assert detector_tail_seconds(source, reference) == 1.5
    assert detector_tail_seconds(None, reference) is None


def test_regions_shared_across_engines_and_audited_against_ungated_words(tmp_path, owned):
    paths, install = owned
    install()
    registered(paths, tmp_path)
    path, _ = manifest(tmp_path)
    adapter = Adapter([low(30), vocal(61.25)])
    settings = {"repeats": 1, "region_policies": ["off", "observe", "gate"],
                "arms": [{"id": "whisper", "route": "local:faster-whisper", "models": ["large-v3", "turbo"],
                          "compute_types": ["float16"]}]}
    output = tmp_path / "results"
    reports = bench.run_matrix(load_corpus(path, repository=tmp_path / "repository"), settings, output,
        paths=paths, runner=FakeMedia(), sampler_factory=no_gpu_sampler, region_adapter=adapter)
    assert len(reports) == 6 and len(adapter.calls) == 1
    assert len({json.dumps(r["regions"]["pass"]) for r in reports}) == 1
    for report in reports:
        mode, m = report["variant"]["region_policy"]["mode"], report["region_metrics"]
        assert report["qualification_eligible"]
        assert m["whisper_audit"]["contained_units"] == 0
        assert m["whisper_audit"]["overlapping_units"] == 0
        if mode == "gate":
            assert 0 < m["asr_seconds_dispatched"] < 61.25
            assert m["subtitle_audit"]["contained_units"] == 0
            assert report["regions"]["skipped"] == [{"start": 1, "end": 29, "reason": "not-transcribed-non-vocal"}]
        else:
            assert m["asr_seconds_dispatched"] == 61.25
            assert m["subtitle_audit"]["contained_units"] == 0
    assert verify_bundle(output / "synthetic/media") == ()
    totals = bench.stratum_totals(reports)
    assert len(totals) == 6
    assert all(g["stratum"] == "technical" and g["eligible_clips"] == 1 for g in totals)
    assert len(bench.language_totals(reports)) == 6
    text = read_bytes(output / "summary.md").decode("utf-8")
    assert "Region totals per stratum" in text and "Whisper would skip" in text
    assert "selected core time is at most the untrusted-frame floor per control" in text
    assert "Selected core s" in text and "ASR input dispatched s" in text
    summary = json.loads(read_bytes(output / "summary.json").decode("utf-8"))
    assert summary["schema"] == "ai-transcribe-local-benchmark-summary/3"
    assert len(summary["strata"]) == 6
    assert all(g["whisper_audit"]["available_clips"] == 1 for g in summary["strata"])
    persisted = json.loads(read_bytes(output / "synthetic/run-003/report.json").decode("utf-8"))
    assert persisted["region_metrics"]["whisper_audit"]["contained_units"] == 0


@pytest.mark.parametrize("registered_binary,failure", [
    (False, None), (True, None), (True, RuntimeError("detector failed")),
    (True, ProviderFailure(Problem.make(ErrorCode.INVALID_REQUEST, "Invalid region evidence", field="regions"))),
    (True, LocalError("regions-failed", "Region detection failed", "Retry classification.")),
    (True, LocalError("regions-unavailable", "Region provider unavailable", "Register a provider.")),
])
def test_unavailable_regions_skip_arms_and_automatic_auditor_without_model_preflight(tmp_path, monkeypatch, registered_binary, failure):
    paths = LocalPaths(data=tmp_path / "data", cache=tmp_path / "cache", config=tmp_path / "config")
    if registered_binary:
        registered(paths, tmp_path)
    adapter = Adapter([low(61.25)], failure) if failure else None
    monkeypatch.setattr(bench, "verify_model", lambda *args, **kwargs: pytest.fail("ASR preflight for unavailable regions"))
    monkeypatch.setattr(bench, "preflight", lambda *args, **kwargs: pytest.fail("Model preflight for unavailable regions"))
    path, _ = manifest(tmp_path)
    settings = {"repeats": 1, "region_policies": ["observe", "gate"],
                "arms": [{"id": "cohere", "route": "local:cohere-transcribe", "passes": ["qwen3-align"]}]}
    reports = bench.run_matrix(load_corpus(path, repository=tmp_path / "repository"), settings, tmp_path / "results",
        paths=paths, runner=FakeMedia(), region_adapter=adapter,
        launcher=lambda *args, **kwargs: pytest.fail("ASR started"), sampler_factory=no_gpu_sampler)
    assert len(reports) == 3
    assert all(r["status"] == "skipped" and r["error"] for r in reports)
    assert all(r["region_metrics"]["whisper_audit"] is None for r in reports)
    assert all(r["region_metrics"]["asr_seconds_dispatched"] == 0 for r in reports)
    assert all(r["region_metrics"][key] is None for r in reports for key in
               ("selected_core_seconds", "uncovered_detector_tail_seconds", "control_core_limit_seconds"))
    if not registered_binary:
        code, message, state = "regions-unavailable", "Region executable is not registered", "unavailable"
    elif failure is None:
        code, message, state = "invalid-request", "Region adapter must return a valid map of the unchanged prepared audio", "failed"
    elif isinstance(failure, ProviderFailure):
        code, message, state = failure.problem.code.value, failure.problem.message, "failed"
    elif isinstance(failure, LocalError):
        code, message = failure.code, failure.detail
        state = "failed" if code == "regions-failed" else "unavailable"
    else:
        code, message, state = "regions-failed", "Region detector failed; audio remains selected", "failed"
    for report in reports:
        assert report["error"] == report["regions"]["reason"] == message
        assert report["regions"]["status"] == "unavailable"
        entry = report["regions"]["pass"]
        assert entry["status"]["processing"] == state
        assert entry["problems"][0]["code"] == code
        assert entry["problems"][0]["message"] == message
    assert verify_bundle(tmp_path / "results/synthetic/media") == ()


@pytest.mark.parametrize("mode,skipped", [("three-class", [(6, 60.25)]), ("sparse-spikes", [(1, 39)])])
def test_live_phonotope_bundle_runs_observe_gate_and_automatic_auditor(tmp_path, owned, mode, skipped):
    paths, install = owned
    install()
    phonotope_executable(tmp_path, paths, mode)
    path, _ = manifest(tmp_path)
    settings = {"repeats": 1, "region_policies": ["observe", "gate"],
                "arms": [{"id": "whisper", "route": "local:faster-whisper", "models": ["large-v3"],
                          "compute_types": ["float16"]}]}
    output = tmp_path / "results"
    observe, gate, auditor = bench.run_matrix(load_corpus(path, repository=tmp_path / "repository"), settings, output,
        paths=paths, runner=FakeMedia(), sampler_factory=no_gpu_sampler)
    assert all(r["status"] == "complete" and r["qualification_eligible"] for r in (observe, gate, auditor))
    assert observe["regions"]["pass"] == gate["regions"]["pass"] == auditor["regions"]["pass"]
    assert observe["regions"]["pass"]["status"]["processing"] == "succeeded"
    assert observe["regions"]["pass"]["route"] == "local:phonotope"
    assert observe["asr_seconds_dispatched"] == auditor["asr_seconds_dispatched"] == 61.25
    assert 0 < gate["asr_seconds_dispatched"] < 61.25
    expected = [{"start": a, "end": b, "reason": "not-transcribed-non-vocal"} for a, b in skipped]
    assert gate["regions"]["skipped"] == gate["regions"]["would_skip"] == observe["regions"]["would_skip"] == expected
    assert auditor["variant"]["auditor_only"]
    assert all(r["region_metrics"]["whisper_audit"] is not None for r in (observe, gate, auditor))
    speech_map = detection(output / "synthetic/media")
    assert speech_map.options["schema"] == "phonotope-regions/1"
    assert {"energy.track", "aed.track", "evidence.json", "partition.json"} <= speech_map.options["bundle"]["files"].keys()
    assert verify_bundle(output / "synthetic/media") == ()


@pytest.mark.parametrize("mode,padding,tail", [("music", 1, 0), ("tail", 1, .02), ("music", .5, 0)])
def test_pure_control_reports_selected_core_tail_allowance_and_input_dispatch(tmp_path, owned, mode, padding, tail):
    paths, install = owned
    install()
    phonotope_executable(tmp_path, paths, mode)
    path, clip = manifest(tmp_path)
    clip["tags"] = ["music", "silence-control"]
    clip["reference_segments"] = [{"start": 0, "end": 61.25, "text": ""}]
    clip["word_boundaries"] = []
    manifest(tmp_path, [clip])
    settings = {"repeats": 1, "region_policies": ["off", "gate"], "region_options": {"padding_seconds": padding},
                "arms": [{"id": "whisper", "route": "local:faster-whisper", "models": ["large-v3"],
                          "compute_types": ["float16"]}]}
    output = tmp_path / "results"
    off, gate = bench.run_matrix(load_corpus(path, repository=tmp_path / "repository"), settings, output,
        paths=paths, runner=FakeMedia(), sampler_factory=no_gpu_sampler)
    assert all(r["qualification_eligible"] for r in (off, gate))
    assert off["region_metrics"]["selected_core_seconds"] == 61.25
    metrics = gate["region_metrics"]
    assert metrics["selected_core_seconds"] == pytest.approx(2 * padding + tail)
    assert metrics["uncovered_detector_tail_seconds"] == pytest.approx(tail)
    assert metrics["untrusted_frame_floor_seconds"] == pytest.approx(2 * padding + tail)
    assert metrics["false_positive_excess_seconds"] == 0
    assert metrics["control_core_limit_seconds"] == pytest.approx(2 * padding + tail)
    assert metrics["control_core_passes"] is True
    assert metrics["asr_seconds_dispatched"] == pytest.approx(4 * padding + tail)
    assert metrics["control_inserted_characters"] is not None
    persisted = json.loads(read_bytes(output / "synthetic/run-002/report.json").decode("utf-8"))
    assert persisted["schema"] == "ai-transcribe-local-benchmark/4"
    assert persisted["region_metrics"] == metrics
    groups = [g for g in bench.stratum_totals([gate])]
    assert all(g["selected_core_available_clips"] == 1 and
               g["selected_core_seconds"] == pytest.approx(2 * padding + tail) for g in groups)
    text = read_bytes(output / "summary.md").decode("utf-8")
    assert "Untrusted-frame floor s | False-positive excess s | Uncovered detector tail s" in text
    assert "at least 95% versus ungated" in text
    assert verify_bundle(output / "synthetic/media") == ()


@pytest.mark.parametrize("compact_maps", [False, True])
def test_retained_control_audit_uses_evidence_and_never_overwrites_reports(tmp_path, owned, monkeypatch, compact_maps):
    import hashlib
    import control_audit
    if compact_maps:
        from test_region_attribution import force_compact_maps
        force_compact_maps(monkeypatch)

    paths, install = owned
    install()
    phonotope_executable(tmp_path, paths, "tail")
    path, clip = manifest(tmp_path)
    clip["tags"] = ["silence-control"]
    clip["reference_segments"][0]["text"] = ""
    manifest(tmp_path, [clip])
    output = tmp_path / "results"
    bench.run_matrix(load_corpus(path, repository=tmp_path / "repository"),
        {"models": ["large-v3"], "compute_types": ["float16"], "repeats": 1, "region_policies": ["off", "gate"]},
        output, paths=paths, runner=FakeMedia(), sampler_factory=no_gpu_sampler)
    hashes = {p: hashlib.sha256(read_bytes(p)).hexdigest() for p in output.rglob("*") if p.is_file()}
    destination = tmp_path / "controls.json"
    assert control_audit.main([str(output), "--output", str(destination)]) == 0
    revised = json.loads(read_bytes(destination))
    assert revised["schema"] == "ai-transcribe-control-audit/1"
    off, gate = revised["rows"]
    assert gate["status"] == "recomputed"
    assert gate["metrics"]["untrusted_frame_floor_seconds"] == pytest.approx(2.02)
    assert gate["metrics"]["control_core_limit_seconds"] == pytest.approx(2.02)
    assert gate["metrics"]["false_positive_excess_seconds"] == 0
    assert gate["metrics"]["control_core_passes"] is True
    assert gate["control_inserted_characters_source"]["basis"] == "report-sourced"
    assert off["metrics"]["control_core_passes"] is False
    assert hashes == {p: hashlib.sha256(read_bytes(p)).hexdigest() for p in hashes}
    with pytest.raises(FileExistsError):
        control_audit.main([str(output), "--output", str(destination)])
    track = next((output / "synthetic/media/files").glob("*.track"))
    track.write_bytes(read_bytes(track) + b"corrupt")
    revised = control_audit.recompute_controls(output)
    assert all(row["status"] == "unavailable" for row in revised["rows"])


def test_whisper_unskipped_benchmark_arms_preserve_fixed_plan(tmp_path, owned):
    from test_provider_surface import records

    paths, install = owned
    install()
    registered(paths, tmp_path)
    path, _ = manifest(tmp_path)
    settings = {"repeats": 1, "region_policies": ["off", "observe", "gate"],
                "arms": [{"id": "whisper", "route": "local:faster-whisper", "models": ["large-v3"],
                          "compute_types": ["float16"]}]}
    output = tmp_path / "results"
    off, observe, gate = bench.run_matrix(load_corpus(path, repository=tmp_path / "repository"), settings, output,
        paths=paths, runner=FakeMedia(), sampler_factory=no_gpu_sampler, region_adapter=Adapter([vocal(61.25)]))
    assert all(r["qualification_eligible"] for r in (off, observe, gate))
    plan = next(r.data["plan"] for r in records(output / "synthetic/media") if r.kind == "chunk-plan"
                and r.options.get("region_policy", {}).get("mode") == "gate")
    assert plan["engine_limits"]["max_input_seconds"] is None
    assert [(c["core_start"], c["core_end"]) for c in plan["chunks"]] == [(0, 61.25)]
    assert off["asr_seconds_dispatched"] == observe["asr_seconds_dispatched"] == gate["asr_seconds_dispatched"] == 61.25
    assert not gate["regions"]["skipped"]
    assert verify_bundle(output / "synthetic/media") == ()


@pytest.mark.parametrize("mode,code,reason", [("crash", "regions-failed", "detect failed (exit 101"),
    ("verify-crash", "regions-failed", "verify failed (exit 101"),
    ("verify-execution-failure", "regions-failed", "verify failed (detector)"),
    ("schema", "regions-unavailable", "Unsupported phonotope contract phonotope-regions/2"),
    ("digest", "invalid-request", "valid map of the unchanged prepared audio")])
def test_skipped_phonotope_reports_distinguish_execution_failure_from_invalid_evidence(tmp_path, monkeypatch, mode, code, reason):
    paths = LocalPaths(data=tmp_path / "data", cache=tmp_path / "cache", config=tmp_path / "config")
    phonotope_executable(tmp_path, paths, mode)
    path, _ = manifest(tmp_path)
    monkeypatch.setattr(bench, "verify_model", lambda *args, **kwargs: pytest.fail("ASR preflight after region failure"))
    settings = {"repeats": 1, "region_policies": ["observe", "gate"],
                "arms": [{"id": "whisper", "route": "local:faster-whisper", "models": ["large-v3"],
                          "compute_types": ["float16"]}]}
    output = tmp_path / "results"
    reports = bench.run_matrix(load_corpus(path, repository=tmp_path / "repository"), settings, output,
        paths=paths, runner=FakeMedia(), sampler_factory=no_gpu_sampler,
        launcher=lambda *args, **kwargs: pytest.fail("ASR after region failure"))
    assert len(reports) == 3 and all(r["status"] == "skipped" for r in reports)
    for index, report in enumerate(reports, 1):
        assert reason in report["error"] == report["regions"]["reason"]
        assert report["regions"]["pass"]["problems"][0]["code"] == code
        persisted = json.loads(read_bytes(output / f"synthetic/run-{index:03}/report.json").decode("utf-8"))
        assert persisted["error"] == report["error"]
    assert verify_bundle(output / "synthetic/media") == ()


@pytest.mark.parametrize("failure", [
    ProviderFailure(Problem.make(ErrorCode.INVALID_REQUEST, "Invalid region evidence", field="regions")),
    LocalError("regions-failed", "Region detection failed", "Retry classification."),
])
def test_region_provider_failure_skips_recording_and_matrix_continues(tmp_path, owned, monkeypatch, failure):
    paths, install = owned
    install()
    registered(paths, tmp_path)
    path, clip = manifest(tmp_path)
    manifest(tmp_path, [clip, {**clip, "id": "next"}])

    class IntermittentAdapter(Adapter):
        def classify(self, *args, **kwargs):
            if self.calls:
                self.failure = None
            return super().classify(*args, **kwargs)

    adapter = IntermittentAdapter([low(30), vocal(61.25)], failure)
    verify_model = bench.verify_model

    def verified_after_regions(*args, **kwargs):
        assert len(adapter.calls) == 2
        return verify_model(*args, **kwargs)

    monkeypatch.setattr(bench, "verify_model", verified_after_regions)
    settings = {"repeats": 1, "region_policies": ["observe", "gate"],
                "arms": [{"id": "whisper", "route": "local:faster-whisper", "models": ["large-v3"],
                          "compute_types": ["float16"]}]}
    output = tmp_path / "results"
    reports = bench.run_matrix(load_corpus(path, repository=tmp_path / "repository"), settings, output,
        paths=paths, runner=FakeMedia(), region_adapter=adapter, sampler_factory=no_gpu_sampler)
    assert len(reports) == 6 and len(adapter.calls) == 2
    assert all(r["recording"]["id"] == "synthetic" and r["status"] == "skipped"
               and r["error"] and r["asr_seconds_dispatched"] == 0 for r in reports[:3])
    assert all(r["recording"]["id"] == "next" and r["status"] == "complete"
               and r["qualification_eligible"] for r in reports[3:])
    assert all(r["region_metrics"]["whisper_audit"] is None for r in reports[:3])
    assert verify_bundle(output / "synthetic/media") == verify_bundle(output / "next/media") == ()


def test_gate_on_instrumental_requires_asr_assets_for_padded_edges(tmp_path):
    paths = LocalPaths(data=tmp_path / "data", cache=tmp_path / "cache", config=tmp_path / "config")
    registered(paths, tmp_path)
    path, clip = manifest(tmp_path)
    clip["tags"] = ["music", "silence-control"]
    clip["reference_segments"][0]["text"] = ""
    manifest(tmp_path, [clip])
    settings = {"repeats": 1, "region_policies": ["gate"],
                "arms": [{"id": "cohere", "route": "local:cohere-transcribe", "passes": ["qwen3-align"]}]}
    output = tmp_path / "results"
    reports = bench.run_matrix(load_corpus(path, repository=tmp_path / "repository"), settings, output,
        paths=paths, runner=FakeMedia(), region_adapter=Adapter([low(61.25)]),
        launcher=lambda *args, **kwargs: pytest.fail("worker started"), sampler_factory=no_gpu_sampler)
    gate, auditor = reports
    assert gate["status"] == "skipped" and not gate["qualification_eligible"]
    assert gate["regions"]["skipped"] == [{"start": 1, "end": 60.25, "reason": "not-transcribed-non-vocal"}]
    assert gate["region_metrics"]["asr_seconds_dispatched"] == 0
    assert gate["region_metrics"]["selected_core_seconds"] == 2
    assert gate["region_metrics"]["control_core_limit_seconds"] == 2
    assert gate["region_metrics"]["control_inserted_characters"] is None
    assert gate["region_metrics"]["control_loops"] is None
    assert gate["passes"] == []
    assert auditor["status"] == "skipped" and gate["region_metrics"]["whisper_audit"] is None
    assert {g["stratum"] for g in bench.stratum_totals(reports)} == {"music", "silence-control"}
    assert verify_bundle(output / "synthetic/media") == ()


def test_audits_use_display_intervals_and_preserve_boundary_overlaps():
    items = [{"start": -2, "end": 0, "text": "one two"},
             {"start": 0, "end": 2, "text": "cross boundary"},
             {"start": 3, "end": 4, "text": "outside"}]
    audit = interval_audit(items, [{"start": -2, "end": 1}], "en")
    assert audit["contained_units"] == 2 and audit["overlapping_units"] == 4
    assert audit["reference_units"] == 5
    assert len(audit["findings"]) == 2
    zh = interval_audit([{"start": 0, "end": 1, "text": "傳統简体"}], [{"start": 0, "end": 1}], "zh")
    assert zh["unit_kind"] == "characters" and zh["contained_units"] == 4


def test_stratum_totals_keep_failed_diagnostics_and_missing_audits_separate():
    from local_regions import region_metrics
    v = bench.variants({"repeats": 1, "models": ["large-v3"], "compute_types": ["float16"]})[0]
    base = {"variant": v, "recording": {"language": "en", "tags": ["silence-control"],
            "reference_segments": [{"start": 0, "end": 2, "text": ""}]},
            "status": "failed", "qualification_eligible": False, "asr_seconds_dispatched": 2,
            "regions": {"skipped": [], "would_skip": None},
            "scores": {"controls": {"inserted_characters": 20, "repetition_loops": 2}}}
    base["region_metrics"] = region_metrics(base)
    skip = copy.deepcopy(base)
    skip["status"] = "skipped"
    skip["asr_seconds_dispatched"] = 0
    skip["region_metrics"] = region_metrics(skip)
    group, = bench.stratum_totals([base, skip])
    assert (group["attempted_clips"], group["observed_clips"], group["eligible_clips"]) == (2, 1, 0)
    assert group["control_inserted_characters"] == 20 and group["control_loops"] == 2
    assert group["asr_seconds_dispatched"] == 2
    assert group["selected_core_seconds"] is None and group["selected_core_available_clips"] == 0
    assert group["whisper_audit"]["available_clips"] == 0


def test_cohere_observe_and_gate_dispatch_passes_on_same_map(tmp_path, monkeypatch):
    from ai_transcribe.provider import ProviderPolicy
    from test_cohere_route import install, engine_worker

    paths = LocalPaths(data=tmp_path / "data", cache=tmp_path / "cache", config=tmp_path / "config")
    policy = ProviderPolicy(paths=paths, credentials={})
    install(policy, tmp_path)
    registered(paths, tmp_path)
    path, clip = manifest(tmp_path)
    clip["language"] = "pt-BR"
    clip["tags"] = ["music"]
    clip["reference_segments"][0]["text"] = ""
    manifest(tmp_path, [clip])
    adapter, calls = Adapter([low(61.25)]), []
    settings = {"profile": "cpu", "repeats": 1, "region_policies": ["observe", "gate"],
                "arms": [{"id": "cohere", "route": "local:cohere-transcribe", "passes": ["qwen3-align"]}]}
    reports = bench.run_matrix(load_corpus(path, repository=tmp_path / "repository"), settings, tmp_path / "results",
        paths=paths, runner=FakeMedia(), region_adapter=adapter, sampler_factory=no_gpu_sampler,
        launcher=engine_worker(policy, tmp_path, monkeypatch, calls))
    observe, gate, auditor = reports
    assert len(adapter.calls) == 1 and calls == ["cohere-transcribe", "qwen3-align"] * 2
    assert observe["qualification_eligible"] and observe["region_metrics"]["asr_seconds_dispatched"] > 61.25
    assert observe["region_metrics"]["control_inserted_characters"] > 0
    assert gate["status"] == "complete" and gate["region_metrics"]["control_inserted_characters"] > 0
    assert 0 < gate["region_metrics"]["asr_seconds_dispatched"] < 61.25 and auditor["status"] == "skipped"
    assert gate["region_metrics"]["selected_core_seconds"] == 2
    assert gate["region_metrics"]["uncovered_detector_tail_seconds"] == 0
    assert gate["region_metrics"]["control_core_limit_seconds"] == 2
    assert gate["region_metrics"]["asr_seconds_dispatched"] == 4
    assert gate["regions"]["skipped"] == [{"start": 1, "end": 60.25, "reason": "not-transcribed-non-vocal"}]


def test_selected_region_audits_follow_shifted_source_clock(tmp_path, owned):
    from test_media_stages import FakeTools

    paths, install = owned
    install()
    registered(paths, tmp_path)
    path, clip = manifest(tmp_path)
    clip["source_start"] = -2
    for span in clip["reference_segments"] + clip["word_boundaries"]:
        span["start"] -= 2
        span["end"] -= 2
        for w in span.get("words", []):
            w["start"] -= 2
            w["end"] -= 2
    manifest(tmp_path, [clip])
    tools = FakeTools(duration=61.25)
    tools.decode_offset = -2
    settings = {"repeats": 1, "region_policies": ["off", "gate"],
                "arms": [{"id": "whisper", "route": "local:faster-whisper", "models": ["large-v3"],
                          "compute_types": ["float16"]}]}
    off, gate = bench.run_matrix(load_corpus(path, repository=tmp_path / "repository"), settings, tmp_path / "results",
        paths=paths, runner=tools, region_adapter=Adapter([low(30), vocal(61.25)]), sampler_factory=no_gpu_sampler)
    assert gate["regions"]["skipped"][0]["start"] == -1
    assert gate["regions"]["skipped"][0]["end"] == 27
    assert gate["region_metrics"]["subtitle_audit"]["contained_units"] == 0
    assert gate["region_metrics"]["whisper_audit"]["contained_units"] == 0
    assert gate["region_metrics"]["selected_core_seconds"] == 33.25


@pytest.mark.parametrize("mutate", [False, True])
def test_invalid_regions_prevent_preflight_and_dispatch(tmp_path, monkeypatch, mutate):
    paths = LocalPaths(data=tmp_path / "data", cache=tmp_path / "cache", config=tmp_path / "config")
    registered(paths, tmp_path)
    path, _ = manifest(tmp_path)
    class InvalidAdapter:
        def classify(self, reference, executable, **kwargs):
            if mutate:
                reference.path.write_bytes(b"changed PCM")
            return region_map(reference, [low(30)])
    monkeypatch.setattr(bench, "verify_model", lambda *args, **kwargs: pytest.fail("ASR preflight after invalid regions"))
    settings = {"repeats": 1, "region_policies": ["observe", "gate"],
                "arms": [{"id": "whisper", "route": "local:faster-whisper", "models": ["large-v3"],
                          "compute_types": ["float16"]}]}
    def run():
        return bench.run_matrix(load_corpus(path, repository=tmp_path / "repository"), settings, tmp_path / "results",
            paths=paths, runner=FakeMedia(), region_adapter=InvalidAdapter(), sampler_factory=no_gpu_sampler,
            launcher=lambda *args, **kwargs: pytest.fail("ASR after invalid regions"))

    if mutate:
        with pytest.raises(ProviderFailure, match="Artifact length differs"):
            run()
        reports = [json.loads(read_bytes(tmp_path / f"results/synthetic/run-{index:03}/report.json").decode("utf-8"))
                   for index in range(1, 4)]
    else:
        reports = run()
    assert len(reports) == 3
    assert all(r["status"] == "skipped" and r["asr_seconds_dispatched"] == 0 for r in reports)
    assert all(r["regions"]["pass"]["status"]["processing"] == "failed" for r in reports)
    assert all(r["regions"]["pass"]["problems"][0]["code"] == "invalid-request" for r in reports)


@pytest.mark.parametrize("uncertainty", ["classification", "selection", "vocal"])
def test_control_floor_disables_only_trusted_vocal_presence_vetoes(audio, uncertainty):
    from dataclasses import replace
    from ai_transcribe.domain import Selection
    from ai_transcribe.region_policy import RegionPolicy
    from ai_transcribe.segment import segment_audio
    from local_regions import control_core_metrics

    reference, writer = audio
    source = region_map(reference, [low(40), low(41), low(100)], writer=writer)
    middle = source.regions[1]
    middle = replace(middle, classification=Classification.UNKNOWN if uncertainty == "classification"
        else Classification.SPEECH if uncertainty == "vocal" else middle.classification,
        selection=Selection.UNKNOWN if uncertainty == "selection" else middle.selection)
    source = replace(source, regions=(source.regions[0], middle, source.regions[2]))
    detected = segment_audio(reference, writer, segmenter=MapSegmenter(source))
    metrics = control_core_metrics(detected, reference, RegionPolicy(mode="gate"), 100 * 16000)
    assert metrics["untrusted_frame_floor_seconds"] == (2 if uncertainty == "vocal" else 5)


def test_control_insertion_counts_use_verified_projections_instead_of_report_counts(tmp_path):
    import control_audit
    from ai_transcribe.evidence import _projection
    from test_evidence import bundle

    directory = tmp_path / "media"
    manifest = bundle(directory)
    header, _ = _projection(read_bytes(directory / manifest.projections[0].path))
    report = {"plan_id": str(header.plan_id), "passes": [],
              "recording": {"language": "en", "tags": ["silence-control"],
                            "reference_segments": [{"start": 0, "end": 1, "text": ""}]},
              "region_metrics": {"control_inserted_characters": 999}}
    count, source = control_audit.inserted_characters(report, directory)
    assert count == 13
    assert source["basis"] == "retained-projection"
    assert source["projection"] == manifest.projections[0].to_dict()
    report["region_metrics"]["control_inserted_characters"] = 0
    assert control_audit.inserted_characters(report, directory)[0] == 13
    report["plan_id"] = "unmatched-plan"
    count, source = control_audit.inserted_characters(report, directory)
    assert count == 0 and source["basis"] == "report-sourced" and source["reason"]
