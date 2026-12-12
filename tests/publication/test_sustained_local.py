import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import sustained_local as bench


def item():
    prompts = list(range(len(bench.SENTENCES))) * 3
    source = dict(source="speech.wav", seconds=900, prompts=prompts)
    result = dict(status="succeeded", reused=False, problems=[], partial=False, route=bench.ROUTE,
                  reported_model=bench.MODEL, duration_seconds=900, coverage={
                      "covered": [[0, 900]], "counts": {"transcribed-empty": 0}, "missing": []},
                  text=" ".join(bench.SENTENCES[i] for i in prompts))
    return source, dict(index=1, source="speech.wav", result=result)


@pytest.mark.parametrize("change", [
    dict(reused=True), dict(partial=True), dict(status="failed"), dict(text=" "),
    dict(reported_model="other"), dict(route="other"), dict(duration_seconds=899),
    dict(coverage={"covered": [[0, 450]], "missing": [[450, 900]], "counts": {}}),
    dict(coverage={"covered": [[0, 900]], "missing": [], "counts": {"transcribed-empty": 1}}),
])
def test_only_fresh_complete_fast_results_count(change):
    source, row = item()
    row["result"].update(change)
    with pytest.raises(ValueError):
        bench.check_result(1, source, row)


def test_missing_one_prompt_fails_even_below_file_error_threshold():
    source, row = item()
    assert bench.check_result(1, source, row)["word_errors"] == 0
    row["result"]["text"] = row["result"]["text"].replace(bench.SENTENCES[4], "", 1)
    with pytest.raises(ValueError, match="prompt 5"):
        bench.check_result(1, source, row)


def test_wrong_source_or_position_cannot_substitute_for_a_recording():
    source, row = item()
    with pytest.raises(ValueError):
        bench.check_result(2, source, row)
    with pytest.raises(ValueError):
        bench.check_result(1, {**source, "source": "other.wav"}, row)


def test_worker_requires_nonempty_completion_of_each_planned_window(monkeypatch):
    def inspect(directory, *, records, manifest_sha256):
        records.append(SimpleNamespace(kind="inference", data=dict(
            gpu_admission=dict(status="admitted", phase="resident", resident_mb=2000),
            model_revision="revision", engine_version="version", loaded_model_manifest_digest="digest")))
        return None, SimpleNamespace(files=[SimpleNamespace(path="worker.jsonl")])

    events = [
        dict(record="request", chunks=[dict(id="a", core_start=0, core_end=28),
                                       dict(id="b", core_start=28, core_end=56)]),
        dict(record="audio", samples=56 * 16000, sample_rate=16000),
        dict(record="loaded", device="cuda", model_manifest_digest="digest", load_wall_seconds=.000002),
        dict(record="batch", inference_wall_seconds=.5),
        dict(record="chunk-end", chunk=dict(index=0, id="a"), status="complete", result_kind="nonempty"),
        dict(record="chunk-end", chunk=dict(index=1, id="b"), status="complete", result_kind="nonempty"),
        dict(record="terminal", status="complete", completed_chunks=2),
    ]
    monkeypatch.setattr(bench, "inspect_bundle", inspect)
    monkeypatch.setattr(bench, "read_worker_output", lambda _: events)
    bundle = dict(path="evidence", manifest_sha256="0" * 64)
    assert bench.evidence(bundle, 56)["resident"]
    events[5]["result_kind"] = "successful-empty"
    with pytest.raises(ValueError, match="worker"):
        bench.evidence(bundle, 56)
    del events[5]
    events[-1]["completed_chunks"] = 1
    with pytest.raises(ValueError, match="worker"):
        bench.evidence(bundle, 56)


def test_incomplete_batch_never_reports_speed(tmp_path):
    (tmp_path / "inputs.json").write_text(json.dumps([item()[0]] * bench.FILES))
    (tmp_path / "batch.jsonl").write_text(json.dumps(item()[1]))
    (tmp_path / "metrics.json").write_text('{"returncode": 0}')
    with pytest.raises(ValueError, match="inventory"):
        bench.summarize(tmp_path)


def test_sandbox_copies_only_fast_model_and_rejects_gpu_pressure(monkeypatch, tmp_path):
    paths = bench.LocalPaths()
    paths.config.mkdir(parents=True)
    paths.names.write_text(json.dumps(dict(schema="test", names={bench.MODEL: "a" * 64, "other": "b" * 64})))
    (paths.models / ("a" * 64)).mkdir(parents=True)
    monkeypatch.setenv("DEPOSE_CONFIG", "outside")
    monkeypatch.setenv("OPENAI_API_KEY", "outside")
    env = bench.sandbox(tmp_path)
    assert env["DEPOSE_CONFIG"] == "" and env["ORT_DISABLE_TELEMETRY"] == "1" and "OPENAI_API_KEY" not in env
    assert Path(env["TMPDIR"]).parent == tmp_path
    assert json.loads((tmp_path / "config/depose/model-names.json").read_text())["names"] == {bench.MODEL: "a" * 64}
    monkeypatch.setattr(bench, "sandbox", lambda root: env)
    monkeypatch.setattr(bench, "generate", lambda *args: [])
    monkeypatch.setattr(bench.subprocess, "check_output", lambda *args, **kwargs: "7500")
    with pytest.raises(RuntimeError, match="skipping GPU"):
        bench.run(tmp_path, 60)


def test_summary_counts_residency_separately_from_loader_events(tmp_path, monkeypatch):
    monkeypatch.setattr(bench, "FILES", 2)
    sources, rows = [], []
    for i in range(2):
        source, row = item()
        row["source"] = source["source"] = f"{i}.wav"
        row["index"] = i + 1
        row["result"].update(timings={}, bundle=dict(manifest_sha256=str(i)))
        sources.append(source)
        rows.append(row)
    rows[1]["result"]["text"] = rows[1]["result"]["text"].replace("silver", "silver silver", 1)
    metrics = dict(returncode=0, wall_seconds=90, worker_samples=[[1, 123, 1000], [15, 123, 2000]],
                   free_mib=8000, resources={})
    (tmp_path / "inputs.json").write_text(json.dumps(sources))
    (tmp_path / "metrics.json").write_text(json.dumps(metrics))
    (tmp_path / "batch.jsonl").write_text("\n".join(map(json.dumps, rows)))
    monkeypatch.setattr(bench, "evidence", lambda b, _: dict(
        chunks=33, resident=b["manifest_sha256"] == "1", model_digest="same"))
    result = bench.summarize(tmp_path)
    assert result["sampled_workers"] == result["inferred_loads"] == 1
    assert result["completed"] == 2 and result["speedup"] == 20
    assert result["repeated_insertions"] == result["word_errors"] == 1
    rows[1]["result"]["bundle"] = rows[0]["result"]["bundle"]
    (tmp_path / "batch.jsonl").write_text("\n".join(map(json.dumps, rows)))
    with pytest.raises(ValueError, match="Duplicate"):
        bench.summarize(tmp_path)
