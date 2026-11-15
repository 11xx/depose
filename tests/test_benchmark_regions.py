import json
import pytest
from ai_transcribe.evidence import read_bytes
from ai_transcribe.local.assets import LocalPaths
from ai_transcribe.evidence import verify_bundle
import local_benchmark as bench
from support.local_benchmark import manifest, no_gpu_sampler, FakeMedia
from local_corpus import load_corpus
from support.phonotope import executable as phonotope_executable


@pytest.mark.landing_cases("schema-regions-unavailable-Unsupported phonotope contract phonotope-regions/2", "verify-execution-failure-regions-failed-verify failed (detector)")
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
