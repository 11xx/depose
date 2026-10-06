import copy
import json

import pytest

from ai_transcribe.local.assets import LocalPaths
from ai_transcribe.evidence import verify_bundle
from test_local_benchmark import bench, manifest, load_corpus, no_gpu_sampler, owned, FakeMedia
from test_region_pass import register
from test_regions import low, vocal, region_map
from local_scores import interval_audit


class Adapter:
    def __init__(self, cells, failure=None):
        self.cells, self.failure, self.calls = cells, failure, []

    def classify(self, reference, executable, *, work_directory, options, writer):
        self.calls.append(reference.content.sha256)
        if self.failure:
            raise self.failure
        return region_map(reference, self.cells)


def registered(paths, tmp_path):
    from types import SimpleNamespace
    register(SimpleNamespace(paths=paths), tmp_path)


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
        assert m["whisper_audit"]["contained_units"] == 1
        assert m["whisper_audit"]["overlapping_units"] == 1
        if mode == "gate":
            assert 0 < m["asr_seconds_dispatched"] < 61.25
            assert m["subtitle_audit"]["contained_units"] == 1
            assert report["regions"]["skipped"] == [{"start": 0, "end": 29, "reason": "not-transcribed-non-vocal"}]
        else:
            assert m["asr_seconds_dispatched"] == 61.25
            assert m["subtitle_audit"]["contained_units"] == 0
    assert verify_bundle(output / "synthetic/media") == ()
    totals = bench.stratum_totals(reports)
    assert len(totals) == 6
    assert all(g["stratum"] == "technical" and g["eligible_clips"] == 1 for g in totals)
    assert len(bench.language_totals(reports)) == 6
    text = (output / "summary.md").read_text()
    assert "Region totals per stratum" in text and "Whisper would skip" in text
    summary = json.loads((output / "summary.json").read_text())
    assert len(summary["strata"]) == 6
    assert all(g["whisper_audit"]["available_clips"] == 1 for g in summary["strata"])
    persisted = json.loads((output / "synthetic/run-003/report.json").read_text())
    assert persisted["region_metrics"]["whisper_audit"]["contained_units"] == 1


@pytest.mark.parametrize("registered_binary,failure", [(False, None), (True, None), (True, RuntimeError("detector failed"))])
def test_unavailable_regions_skip_arms_and_automatic_auditor_without_model_preflight(tmp_path, monkeypatch, registered_binary, failure):
    paths = LocalPaths(data=tmp_path / "data", cache=tmp_path / "cache", config=tmp_path / "config")
    if registered_binary:
        registered(paths, tmp_path)
    adapter = Adapter([low(61.25)], failure) if failure else None
    monkeypatch.setattr(bench, "verify_model", lambda *args, **kwargs: pytest.fail("ASR preflight for unavailable regions"))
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
    if registered_binary and failure is None:
        assert all("wire adapter" in r["error"] for r in reports)


def test_gate_on_instrumental_abstains_without_asr_or_aligner_assets(tmp_path):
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
    assert gate["status"] == "abstained" and gate["qualification_eligible"]
    assert gate["region_metrics"]["asr_seconds_dispatched"] == 0
    assert gate["region_metrics"]["control_inserted_characters"] == 0
    assert gate["region_metrics"]["control_loops"] == 0
    assert [p["kind"] for p in gate["passes"]] == ["transcribe"]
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
    assert group["whisper_audit"]["available_clips"] == 0


def test_cohere_observe_dispatches_passes_and_gate_abstains_on_same_map(tmp_path, monkeypatch):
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
    assert len(adapter.calls) == 1 and calls == ["cohere-transcribe", "qwen3-align"]
    assert observe["qualification_eligible"] and observe["region_metrics"]["asr_seconds_dispatched"] > 61.25
    assert observe["region_metrics"]["control_inserted_characters"] > 0
    assert gate["status"] == "abstained" and gate["region_metrics"]["control_inserted_characters"] == 0
    assert gate["region_metrics"]["asr_seconds_dispatched"] == 0 and auditor["status"] == "skipped"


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
    assert gate["regions"]["skipped"][0]["start"] == -2
    assert gate["regions"]["skipped"][0]["end"] == 27
    assert gate["region_metrics"]["subtitle_audit"]["contained_units"] == 1
    assert gate["region_metrics"]["whisper_audit"]["contained_units"] == 1


@pytest.mark.parametrize("mutate", [False, True])
def test_region_integrity_failure_refuses_even_off_arm(tmp_path, owned, mutate):
    from ai_transcribe.domain import ProviderFailure

    paths, install = owned
    install()
    registered(paths, tmp_path)
    path, _ = manifest(tmp_path)
    class InvalidAdapter:
        def classify(self, reference, executable, **kwargs):
            if mutate:
                reference.path.write_bytes(b"changed PCM")
            return region_map(reference, [low(30)])
    settings = {"repeats": 1, "region_policies": ["off", "gate"],
                "arms": [{"id": "whisper", "route": "local:faster-whisper", "models": ["large-v3"],
                          "compute_types": ["float16"]}]}
    with pytest.raises(ProviderFailure):
        bench.run_matrix(load_corpus(path, repository=tmp_path / "repository"), settings, tmp_path / "results",
            paths=paths, runner=FakeMedia(), region_adapter=InvalidAdapter(), sampler_factory=no_gpu_sampler,
            launcher=lambda *args, **kwargs: pytest.fail("ASR after invalid regions"))
