from depose.evidence import read_bytes
import copy
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from depose.domain import SampleClock
from depose.evidence import verify_bundle
from depose.local.assets import LocalPaths

import benchmark as cloud
import local_benchmark as bench
from local_corpus import load_corpus
from local_resources import ResourceSampler, gpu_memory
from local_scores import align, error_counts, normalize, score
from support.local_benchmark import manifest, FakeMedia, no_gpu_sampler
from depose.setups import resolve


def word(text, start, end, timing="word"):
    return {"text": text, "start": start, "end": end, "timing": timing}


def test_normalization_counts_and_chinese_cer():
    assert normalize("Ｃafé, AÇÃO! 42") == "café ação 42"
    assert normalize("cafe") != normalize("café")
    assert error_counts(["one", "two", "three"], ["one", "four", "three", "five"]) == {
        "reference_units": 3, "substitution": 1, "deletion": 0, "insertion": 1}
    assert error_counts(["one", "two"], ["one"])["deletion"] == 1
    assert align([], ["extra"]) == [("insertion", None, 0)]
    clip = {"language": "zh", "reference_segments": [{"start": 0, "end": 2, "text": "你好，世界"}]}
    scores = score(clip, [word("你好世", .1, 1.5)])
    assert scores["wer"] is None
    assert scores["primary_metric"] == "cer"
    assert scores["cer"]["rate"] == .25
    assert scores["omissions"] == 1


def test_partial_annotations_timing_and_controls():
    clip = {"language": "pt-BR", "tags": ["music"],
            "reference_segments": [{"start": 1, "end": 2, "text": "ação"}],
            "word_boundaries": [{"start": 1, "end": 2, "words": [{"start": 1.1, "end": 1.5, "text": "ação"}]}]}
    scores = score(clip, [word("outside", 0, .5), word(" AÇÃO", 1.2, 1.7), word("tail", 3, 4)])
    assert scores["wer"]["rate"] == 0
    assert scores["timestamps"]["matched_units"] == 1
    assert scores["timestamps"]["p50_seconds"] == pytest.approx(.15)
    assert scores["timestamps"]["p95_seconds"] == pytest.approx(.195)
    assert score(clip, [word("ação", 1.2, 1.7, "segment")])["timestamps"]["unmatched_units"] == 1
    control = {"language": "en", "tags": ["silence-control"],
               "reference_segments": [{"start": 0, "end": 4, "text": ""}]}
    silent = score(control, [])
    assert silent["wer"]["rate"] is None
    assert silent["controls"] == {"repetition_loops": 0, "silence_hallucinations": 0, "inserted_characters": 0}
    hallucination = score(control, [word("thank you thank you thank you", 0, 1)])
    assert hallucination["controls"] == {"repetition_loops": 1, "silence_hallucinations": 1, "inserted_characters": 24}
    assert hallucination["insertions"] == 6
    assert score({"language": "en"}, [word("hello", 0, 1)])["wer"] is None


@pytest.mark.parametrize("reference,hypothesis", [
    ("傳統與简体中文，電腦學習", "传统与簡體中文 电脑学习"),
    ("頭髮乾燥，發展科技", "头发干燥 发展科技"),
    ("歡迎 ４２ café", "欢迎 42 café"),
])
def test_mixed_chinese_scripts_fold_before_character_and_timing_scores(reference, hypothesis):
    clip = {"language": "zh", "reference_segments": [{"start": 0, "end": 2, "text": reference}],
            "word_boundaries": [{"start": 0, "end": 2,
                                 "words": [{"start": .2, "end": 1.8, "text": reference}]}]}
    result = score(clip, [word(hypothesis, .2, 1.8)])
    assert result["cer"]["rate"] == 0
    assert result["timestamps"]["unmatched_units"] == 0
    assert result["timestamps"]["p95_seconds"] == 0
    assert result["normalization"] == "nfkc-casefold-letter-number-mark-spaces-opencc-1.4.2-t2s/2"


def test_language_totals_pool_counts_and_exclude_failed_attempts():
    first = {"recording": {"language": "en"},
             "variant": {"model": "large-v3", "compute_type": "float16", "repeat": 1},
             "qualification_eligible": True,
             "scores": score({"language": "en", "reference_segments": [
                 {"start": 0, "end": 2, "text": "one two"}]}, [word("one", 0, 1)])}
    second = copy.deepcopy(first)
    second["scores"] = score({"language": "en", "reference_segments": [
        {"start": 0, "end": 2, "text": "one"}]}, [word("one", 0, 1)])
    failed = copy.deepcopy(first)
    failed["qualification_eligible"] = False
    totals = bench.language_totals([first, second, failed])[0]
    assert totals["eligible_clips"] == 2 and totals["attempted_clips"] == 3
    assert totals["wer"]["reference_units"] == 3
    assert totals["wer"]["rate"] == pytest.approx(1 / 3)
    assert totals["whole_recording"]["wer"]["rate"] == pytest.approx(1 / 3)
    assert totals["whole_recording_clips"] == 2
    del second["scores"]["whole_recording"]
    historical = bench.language_totals([first, second])[0]
    assert historical["wer"]["reference_units"] == 3
    assert historical["whole_recording"]["wer"]["reference_units"] == 2
    assert historical["whole_recording_clips"] == 1


def test_source_clock_overlap_ownership_and_segment_fallback():
    records = [
        {"record": "chunk-start", "chunk": {"id": "a"}, "sample_start": 0,
         "bounds": {"core_start": 0, "core_end": 60}},
        {"record": "segment", "chunk": {"id": "a"}, "native": {"words": [
            {"word": "kept", "start": 59.5, "end": 60.1},
            {"word": "padding", "start": 60.1, "end": 60.3}]}},
        {"record": "chunk-start", "chunk": {"id": "b"}, "sample_start": 5900,
         "bounds": {"core_start": 60, "core_end": 61.25}},
        {"record": "segment", "chunk": {"id": "b"}, "native": {"words": [
            {"word": "duplicate", "start": .5, "end": 1.1},
            {"word": "tail", "start": 1.1, "end": 1.3}]}},
        {"record": "segment", "chunk": {"id": "b"}, "native": {"text": "fallback", "start": 1.5, "end": 2.0}}
    ]
    reference = SimpleNamespace(sample_rate=100, clock=SampleClock(3, .01))
    words = bench.lifted_words(records, reference)
    assert [value["text"] for value in words] == ["kept", "tail", "fallback"]
    assert words[1]["start"] == pytest.approx(63.1)
    assert words[-1]["timing"] == "segment"


@pytest.mark.parametrize("defect", ["duration", "language", "tags", "id", "bounds", "words", "url", "duplicate"])
def test_manifest_rejects_invalid_annotations(tmp_path, defect):
    path, clip = manifest(tmp_path)
    if defect == "duration":
        clip["duration"] = float("nan")
    elif defect == "language":
        clip["language"] = "unknown"
    elif defect == "tags":
        clip["tags"] = ["unknown"]
    elif defect == "id":
        clip["id"] = "../escape"
    elif defect == "bounds":
        clip["reference_segments"][0]["end"] = 70
    elif defect == "words":
        clip["word_boundaries"][0]["words"][0]["end"] = 2
    elif defect == "url":
        clip["path"] = "https://example.com/audio.wav"
    manifest(tmp_path, [clip, clip] if defect == "duplicate" else [clip])
    with pytest.raises(ValueError):
        load_corpus(path, repository=tmp_path / "repository")


def test_manifest_and_recordings_stay_outside_repository(tmp_path):
    path, _ = manifest(tmp_path)
    with pytest.raises(ValueError, match="outside"):
        load_corpus(path, repository=tmp_path)
    repository = tmp_path / "repository"
    repository.mkdir()
    source = repository / "private.wav"
    source.write_bytes(b"private")
    _, clip = manifest(tmp_path)
    clip["path"] = str(source)
    manifest(tmp_path, [clip])
    with pytest.raises(ValueError, match="outside"):
        load_corpus(path, repository=repository)


def test_manifest_source_clock_supports_shifted_annotations(tmp_path):
    path, clip = manifest(tmp_path)
    clip["source_start"] = -2.0
    for span in clip["reference_segments"] + clip["word_boundaries"]:
        span["start"] -= 2.0
        span["end"] -= 2.0
        for value in span.get("words", []):
            value["start"] -= 2.0
            value["end"] -= 2.0
    manifest(tmp_path, [clip])
    corpus = load_corpus(path, repository=tmp_path / "repository")
    assert corpus["recordings"][0]["word_boundaries"][0]["words"][0]["start"] == -1.75


def test_sampler_peaks_and_unavailability(monkeypatch):
    monkeypatch.setattr("local_resources.shutil.which", lambda name: None)
    values = iter([100, 400])
    sampler = ResourceSampler(rss_reader=lambda: next(values))
    sampler.sample()
    sampler.sample()
    assert sampler.report()["rss"]["peak_bytes"] == 400
    assert sampler.report()["vram"]["unavailable_reason"] == "nvidia-smi absent"
    values = iter([200, 500, 300])
    sampler = ResourceSampler(rss_reader=lambda: 100,
                              gpu_reader=lambda: {"0": {"used_bytes": next(values), "total_bytes": 1000}})
    for _ in range(3):
        sampler.sample()
    assert sampler.report()["vram"]["devices"]["0"] == {
        "baseline_bytes": 200, "peak_bytes": 500, "total_bytes": 1000}
    def failed():
        raise OSError("unavailable")
    sampler = ResourceSampler(rss_reader=failed, gpu_reader=failed)
    sampler.sample()
    assert sampler.report()["rss"]["peak_bytes"] is None
    assert sampler.report()["vram"]["unavailable_reason"] == "unavailable"


def test_nvidia_query_uses_mib(monkeypatch):
    def run(command, **kwargs):
        assert command[1:] == ["--query-gpu=index,memory.used,memory.total", "--format=csv,noheader,nounits"]
        assert kwargs["timeout"] == 2
        return subprocess.CompletedProcess(command, 0, "0, 1024, 8192\n1, 50, 4096\n", "")
    monkeypatch.setattr("local_resources.subprocess.run", run)
    assert gpu_memory("fixture-smi")["0"]["used_bytes"] == 1024 ** 3


@pytest.mark.parametrize("model,compute,peak", [("large-v3", "float16", 4200),
    ("large-v3", "int8_float16", 2300), ("turbo", "float16", 3000)])
def test_benchmark_admission_uses_catalog_model(tmp_path, owned, monkeypatch, model, compute, peak):
    from depose.local import admission
    from support.gpu_admission import measured

    paths, install = owned
    install()
    monkeypatch.setattr(admission, "measure_gpu", lambda: measured(6415))
    observed = []
    def launcher(*args, **kwargs):
        assert kwargs["model_name"] == model
        return bench.launch_worker(*args, **kwargs, gpu_memory_margin_mb=512,
                                   admission_observer=observed.append)
    path, _ = manifest(tmp_path)
    reports = bench.run_matrix(load_corpus(path, repository=tmp_path / "repository"),
        {"models": [model], "compute_types": [compute], "repeats": 1}, tmp_path / "results",
        paths=paths, runner=FakeMedia(), launcher=launcher, sampler_factory=no_gpu_sampler)
    assert reports[0]["status"] == "complete"
    assert observed[0]["model"] == model and observed[0]["status"] == "admitted"
    assert observed[0]["model_peak_mb"] == peak
    assert observed[0]["required_mb"] == peak + 512


def test_serial_route_adapter_uses_real_pcm_and_retains_stage_evidence(tmp_path, monkeypatch):
    from support.cohere_route import install as install_stages, engine_worker
    from depose.provider import ProviderPolicy
    from support.media_stages import FakeTools

    paths = LocalPaths(data=tmp_path / "data", cache=tmp_path / "cache", config=tmp_path / "config")
    policy = ProviderPolicy(resolve(), paths=paths, credentials={})
    install_stages(policy, tmp_path)
    path, clip = manifest(tmp_path)
    clip["language"] = "pt-BR"
    clip["reference_segments"][0]["text"] = "Example text"
    manifest(tmp_path, [clip])
    corpus = load_corpus(path, repository=tmp_path / "repository")
    settings = {"arms": [{"id": "cohere-align", "route": "local:cohere-transcribe", "passes": ["qwen3-align"]}],
                "profile": "cpu", "repeats": 1}
    output, calls = tmp_path / "results", []
    reports = bench.run_matrix(corpus, settings, output, paths=paths, runner=FakeTools(duration=61.25),
        launcher=engine_worker(policy, tmp_path, monkeypatch, calls), sampler_factory=no_gpu_sampler)
    assert calls == ["cohere-transcribe", "qwen3-align"]
    report, = reports
    assert report["status"] == "complete" and report["qualification_eligible"]
    assert report["plan_id"] != report["source_plan_id"]
    assert [stage["engine"] for stage in report["stages"]] == ["cohere-transcribe", "qwen3-align"]
    assert [entry["kind"] for entry in report["passes"]] == ["transcribe", "align"]
    assert all(stage["resources"]["rss"]["peak_bytes"] == 1024 ** 2 for stage in report["stages"])
    assert all(word["timing_origin"] == "aligned" for word in report["words"])
    assert verify_bundle(output / "synthetic/media") == ()
    assert (output / "summary.md").is_file()


def test_matrix_appends_explicit_composition_without_reordering_baselines():
    settings = {"repeats": 1}
    before = bench.variants(settings)
    after = bench.variants({**settings, "arms": [{"id": "whisper", "route": "local:faster-whisper"},
        {"id": "cohere-align", "route": "local:cohere-transcribe", "passes": ["qwen3-align"]}]})
    assert after[:-1] == before
    assert after[-1]["compute_type"] == "bfloat16"
    assert after[-1]["passes"] == ["qwen3-align"]


@pytest.mark.parametrize("silent,fail", [(False, False), (True, False), (False, True)])
def test_matrix_through_media_owned_launcher_and_fake_engine(tmp_path, owned, silent, fail):
    paths, install = owned
    install(silent=silent, fail=fail)
    path, clip = manifest(tmp_path)
    if silent:
        clip["tags"] = ["silence-control"]
        clip["reference_segments"][0]["text"] = ""
        manifest(tmp_path, [clip])
    corpus = load_corpus(path, repository=tmp_path / "repository")
    settings = {"models": ["large-v3", "turbo"], "compute_types": ["float16", "int8_float16"], "repeats": 1}
    output = tmp_path / "results"
    reports = bench.run_matrix(corpus, settings, output, paths=paths, runner=FakeMedia(), sampler_factory=no_gpu_sampler)
    assert len(reports) == 4
    assert len({report["plan_id"] for report in reports}) == 1
    assert len({report["reference_sha256"] for report in reports}) == 1
    assert verify_bundle(output / "synthetic/media") == ()
    for report in reports:
        assert report["qualification_eligible"] is (not fail)
        assert report["status"] == ("failed" if fail else "complete")
        assert report["wall_seconds"]["load"] >= 0
        assert report["wall_seconds"]["decode"] >= 0
        assert report["wall_seconds"]["inference"] >= 0
        assert report["rtf"]["worker"] >= report["rtf"]["inference"]
        assert report["loaded"]["device"] == "cuda"
        assert report["loaded"]["compute_type"] == report["variant"]["compute_type"]
        assert report["scores"]["wer"]["rate"] == (None if silent else 0)
        assert report["scores"]["timestamps"]["p95_seconds"] == (None if silent else 0)
        assert report["scores"]["controls"]["silence_hallucinations"] == (0 if silent else None)
    assert len(list(output.glob("synthetic/run-*/worker.jsonl"))) == 4
    assert len(list(output.glob("synthetic/run-*/report.json"))) == 4
    assert "large-v3" in read_bytes(output / "summary.md").decode("utf-8")
    measured = copy.deepcopy(reports)
    measured[0]["resources"]["vram"]["devices"] = {
        "0": {"peak_bytes": 9 * 1024**2, "baseline_bytes": 7 * 1024**2, "total_bytes": 16 * 1024**2}}
    bench.write_summary(output / "delta.md", measured)
    table = read_bytes(output / "delta.md").decode("utf-8")
    assert "Peak VRAM above baseline MiB" in table
    assert "GPU 0: 2.0" in table and "GPU 0: 9.0" not in table
    assert read_bytes(output / "corpus.json") == read_bytes(path)
    with pytest.raises(FileExistsError):
        bench.run_matrix(corpus, settings, output, paths=paths, runner=FakeMedia(), sampler_factory=no_gpu_sampler)


def test_crashed_or_interrupted_worker_is_not_success(tmp_path, owned):
    paths, install = owned
    install()
    path, _ = manifest(tmp_path)
    corpus = load_corpus(path, repository=tmp_path / "repository")
    def interrupted(request_path, output_path, **kwargs):
        return 130
    reports = bench.run_matrix(corpus, {"repeats": 1}, tmp_path / "results", paths=paths,
                              runner=FakeMedia(), launcher=interrupted, sampler_factory=no_gpu_sampler)
    assert len(reports) == 1
    assert reports[0]["status"] == "interrupted"
    assert reports[0]["qualification_eligible"] is False
    assert reports[0]["wall_seconds"]["inference"] is None


@pytest.mark.parametrize("defect", ["missing-terminal", "truncated-json", "wrong-device"])
def test_invalid_worker_evidence_never_qualifies(tmp_path, owned, defect):
    paths, install = owned
    install()
    path, _ = manifest(tmp_path)
    corpus = load_corpus(path, repository=tmp_path / "repository")
    def altered(request_path, output_path, **kwargs):
        code = bench.launch_worker(request_path, output_path, **kwargs)
        records = [json.loads(line) for line in read_bytes(output_path).decode("utf-8").splitlines()]
        if defect == "wrong-device":
            next(record for record in records if record["record"] == "loaded")["device"] = "cpu"
        else:
            records.pop()
        output_path.write_text("".join(json.dumps(record) + "\n" for record in records)
                               + ('{"schema":' if defect == "truncated-json" else ""))
        return code
    settings = {"models": ["large-v3"], "compute_types": ["float16"], "repeats": 1}
    reports = bench.run_matrix(corpus, settings, tmp_path / "results", paths=paths,
                              runner=FakeMedia(), launcher=altered, sampler_factory=no_gpu_sampler)
    report = reports[0]
    assert report["qualification_eligible"] is False
    assert report["status"] == ("complete" if defect == "wrong-device" else "failed")
    assert bench.language_totals(reports)[0]["wer"] is None
    assert report["scores"]["wer"]["rate"] == 0


def test_uninstalled_runtime_refuses_before_output_or_worker(tmp_path, owned):
    paths, _ = owned
    path, _ = manifest(tmp_path)
    from depose.local.assets import LocalError
    with pytest.raises(LocalError, match="engine-not-installed"):
        bench.run_matrix(load_corpus(path, repository=tmp_path / "repository"), {"repeats": 1},
                         tmp_path / "results", paths=paths,
                         launcher=lambda *args, **kwargs: pytest.fail("worker started"))
    assert not (tmp_path / "results").exists()


def test_dry_run_does_not_verify_or_load_and_cloud_preview_still_works(tmp_path, monkeypatch, capsys):
    path, _ = manifest(tmp_path)
    monkeypatch.setattr(bench, "verify_model", lambda *args, **kwargs: pytest.fail("verified on dry run"))
    assert bench.main(["--manifest", str(path), "--output", str(tmp_path / "results")]) == 0
    assert not (tmp_path / "results").exists()
    assert json.loads(capsys.readouterr().out)["attempts"] == 45
    assert cloud.main([]) == 0
    assert "Dry run only" in capsys.readouterr().out


@pytest.mark.parametrize("settings", [{"batch_size": 2}, {"engine": "other"}, {"repeats": 0},
                                      {"sample_interval_seconds": 0}, {"compute_types": ["auto"]}])
def test_matrix_refuses_uncontrolled_settings(settings):
    with pytest.raises(ValueError):
        bench.variants(settings)


def test_cloud_benchmark_counts_native_timing_as_one_pass():
    for mode in ("chunk", "segment", "word"):
        assert cloud.pass_count({"timestamps":mode}) == 1


def test_cloud_benchmark_recognizes_successful_provider_manifest(tmp_path):
    output = tmp_path / "output"
    directory = output / "example"
    bundle = directory / "runs" / "run-example" / "evidence"
    bundle.mkdir(parents=True)
    (directory / "current.json").write_text('{"bundle":"runs/run-example/evidence"}')
    manifest = bundle / "manifest.json"
    manifest.write_text('{"status":{"processing":"failed"}}')
    assert cloud.existing_skip_reason(tmp_path / "run", output, False) is None
    manifest.write_text('{"status":{"processing":"succeeded"}}')
    assert cloud.existing_skip_reason(tmp_path / "run", output, False) == "successful provider bundle exists"
    assert cloud.existing_skip_reason(tmp_path / "run", output, True) is None


@pytest.mark.parametrize("passes", [[], ["qwen3-align"]])
def test_cohere_pass_is_optional_and_retains_text_on_alignment_failure(tmp_path, monkeypatch, passes):
    from support.cohere_route import install, engine_worker
    from support.media_stages import FakeTools
    from depose.provider import ProviderPolicy

    paths = LocalPaths(data=tmp_path / "data", cache=tmp_path / "cache", config=tmp_path / "config")
    policy = ProviderPolicy(resolve(), paths=paths, credentials={})
    install(policy, tmp_path)
    path, clip = manifest(tmp_path)
    clip["language"] = "pt-BR"
    manifest(tmp_path, [clip])
    calls = []
    worker = engine_worker(policy, tmp_path, monkeypatch, calls, failure="inference" if passes else None)
    settings = {"profile": "cpu", "repeats": 1,
                "arms": [{"id": "cohere", "route": "local:cohere-transcribe", "passes": passes}]}
    reports = bench.run_matrix(load_corpus(path, repository=tmp_path / "repository"), settings, tmp_path / "results",
        paths=paths, runner=FakeTools(duration=61.25), launcher=worker, sampler_factory=no_gpu_sampler)
    report, = reports
    assert calls == ["cohere-transcribe", *passes]
    assert report["words"] and "Example" in " ".join(w["text"] for w in report["words"])
    assert report["qualification_eligible"] is (not passes)


@pytest.mark.parametrize("compact_maps", [False, True])
@pytest.mark.parametrize("passes", [[], ["qwen3-align"]])
def test_retained_cloud_arm_reuses_verified_evidence_without_cloud_dispatch(context, tmp_path, monkeypatch, passes, compact_maps):
    from depose.cloud import HTTPResponse
    from depose.provider import provide
    from support.cohere_route import install, engine_worker
    from support.enrich import tree
    from support.media_stages import FakeTools

    request, policy, store = context
    adapter = None
    if compact_maps:
        from support.region_attribution import force_compact_maps
        from support.region_pass import register, FakeAdapter
        from support.regions import vocal
        force_compact_maps(monkeypatch)
        register(policy, tmp_path)
        adapter = FakeAdapter([vocal(61.25, singing=True)])
    install(policy, tmp_path)
    request = request.with_values({"routing.model": "openrouter:microsoft/mai-transcribe-2", "evidence.reference_pcm": True, "hints.languages": ("pt",), "regions.mode": "observe" if compact_maps else "off"})
    provide(request, store=store, policy=policy, runner=FakeTools(duration=61.25),
            http_transport=lambda payload: HTTPResponse(200, b'{"text":" Example text "}'), region_adapter=adapter)
    source = Path(request["output.bundle_dir"])
    before = tree(source)
    if compact_maps:
        import local_route
        from depose.attribution import read_map
        from depose.convert import read_projection
        header, _ = read_projection(source)
        expected = read_map(f"records/{header.segmentation_id}.json", lambda path: read_bytes(source / path))
        assert expected.options["label_regions"]
        original_finish = local_route.finish_attempt
        def finish(*args, **kwargs):
            assert args[9].speech_map == expected
            return original_finish(*args, **kwargs)
        monkeypatch.setattr(local_route, "finish_attempt", finish)
    path, clip = manifest(tmp_path)
    clip["language"] = "pt-BR"
    manifest(tmp_path, [clip])
    calls = []
    settings = {"profile": "cpu", "repeats": 1, "arms": [{"id": "cloud-align", "route": "retained:cloud",
                "passes": passes, "bundles": {"synthetic": str(source)}}]}
    reports = bench.run_matrix(load_corpus(path, repository=tmp_path / "repository"), settings, tmp_path / "results",
        paths=policy.paths, runner=FakeTools(duration=61.25), launcher=engine_worker(policy, tmp_path, monkeypatch, calls),
        sampler_factory=no_gpu_sampler)
    report, = reports
    assert calls == passes
    assert report["qualification_eligible"], report
    assert report["retained_source"]["manifest_sha256"]
    assert report["passes"][0]["retained"]
    assert tree(source) == before
    assert verify_bundle(tmp_path / "results/synthetic/run-001/evidence") == ()


@pytest.mark.parametrize("arm", [
    {"id": "fused", "route": "local:cohere+qwen3-align"},
    {"id": "native", "route": "local:faster-whisper", "passes": ["qwen3-align"]},
])
def test_arm_config_rejects_fused_routes(arm):
    with pytest.raises(ValueError):
        bench.variants({"arms": [arm]})


def test_stage_sampling_has_separate_baselines_and_peaks(monkeypatch):
    import local_route
    samplers = []
    observations = iter([100, 300, 200, 260])
    def factory(interval):
        sampler = ResourceSampler(interval, rss_reader=lambda: 1,
            gpu_reader=lambda: {"0": {"used_bytes": next(observations), "total_bytes": 1000}})
        samplers.append(sampler)
        return sampler
    monkeypatch.setattr(local_route, "_infer", lambda *args, **kwargs: iter(()))
    measured = local_route.MeasuredInference(factory, 100)
    list(measured(SimpleNamespace(engine="cohere-transcribe")))
    list(measured(SimpleNamespace(engine="qwen3-align")))
    cohere = measured.resources["cohere-transcribe"]["vram"]["devices"]["0"]
    aligner = measured.resources["qwen3-align"]["vram"]["devices"]["0"]
    assert (cohere["baseline_bytes"], cohere["peak_bytes"]) == (100, 300)
    assert (aligner["baseline_bytes"], aligner["peak_bytes"]) == (200, 260)


def test_missing_retained_mapping_is_explicitly_skipped(tmp_path):
    path, _ = manifest(tmp_path)
    settings = {"profile": "cpu", "repeats": 1,
                "arms": [{"id": "cloud", "route": "retained:cloud", "passes": []}]}
    reports = bench.run_matrix(load_corpus(path, repository=tmp_path / "repository"), settings, tmp_path / "results",
        runner=FakeMedia(), launcher=lambda *args, **kwargs: pytest.fail("worker started"), sampler_factory=no_gpu_sampler)
    report, = reports
    assert report["status"] == "skipped"
    assert report["error"] == "no retained cloud bundle for recording"
    assert not report["qualification_eligible"]


def test_truncated_cohere_never_dispatches_alignment(tmp_path, monkeypatch):
    from support.cohere_route import install, engine_worker
    from support.media_stages import FakeTools
    from depose.provider import ProviderPolicy

    paths = LocalPaths(data=tmp_path / "data", cache=tmp_path / "cache", config=tmp_path / "config")
    policy = ProviderPolicy(resolve(), paths=paths, credentials={})
    install(policy, tmp_path)
    path, clip = manifest(tmp_path)
    clip["language"] = "pt-BR"
    manifest(tmp_path, [clip])
    calls = []
    settings = {"profile": "cpu", "repeats": 1,
                "arms": [{"id": "cohere", "route": "local:cohere-transcribe", "passes": ["qwen3-align"]}]}
    report, = bench.run_matrix(load_corpus(path, repository=tmp_path / "repository"), settings, tmp_path / "results",
        paths=paths, runner=FakeTools(duration=61.25), sampler_factory=no_gpu_sampler,
        launcher=engine_worker(policy, tmp_path, monkeypatch, calls, failure="truncation"))
    assert calls == ["cohere-transcribe"]
    assert report["status"] == "failed" and not report["qualification_eligible"]
    assert report["words"]


def test_language_totals_keep_normalization_versions_separate():
    report = {"recording": {"language": "zh"},
              "variant": {"model": "large-v3", "compute_type": "float16", "repeat": 1},
              "qualification_eligible": True,
              "scores": score({"language": "zh", "reference_segments": [{"start": 0, "end": 1, "text": "傳統"}]},
                              [word("传统", 0, 1)])}
    older = copy.deepcopy(report)
    older["scores"]["normalization"] = "nfkc-casefold-letter-number-mark-spaces/1"
    assert len(bench.language_totals([report, older])) == 2


def test_summary_keeps_language_text_totals_whole_and_timing_per_basis(tmp_path):
    """Clips of one arm with different word-boundary labelling form one per-language row with the combined WER,
    and timing stays in one group per reference basis instead of splitting the text totals by basis."""
    provisional = {"confidence": "provisional", "producer": {"engine": "qwen3-align", "model": "Qwen", "revision": "pinned"},
                   "text_source": {"sha256": "a" * 64, "kind": "creator-subtitles", "divergent": False}}

    def attempt(name, text, boundaries):
        clip = {"language": "en", "reference_segments": [{"start": 0, "end": 2, "text": text}], "word_boundaries": boundaries}
        return {"recording": {"id": name, "language": "en"}, "status": "complete", "identity_matches_request": True,
                "variant": {"arm": "faster-whisper", "model": "large-v3", "compute_type": "float16", "repeat": 1},
                "qualification_eligible": True, "wall_seconds": {"load": 0., "decode": 0., "inference": 0.},
                "rtf": {"worker": None}, "resources": {"vram": {"devices": {}}, "rss": {"peak_bytes": None}},
                "scores": score(clip, [word("one", .1, .9)], timing_producer="faster-whisper")}
    reports = [attempt("legacy", "one two", [{"start": 0, "end": 1, "words": [word("one", 0, 1)]}]),
               attempt("aligned", "one", [{"start": 0, "end": 1, "reference": provisional, "words": [word("one", .3, .7)]}]),
               attempt("unlabelled", "one", [])]
    group, = bench.language_totals(reports)
    assert group["eligible_clips"] == 3 and group["wer"]["rate"] == pytest.approx(1 / 4)
    assert group["timing_basis"] == group["timestamps"]["basis"] == "mixed-reference-differences"
    assert group["timestamps"]["p50_seconds"] is None and group["timestamps"]["p95_seconds"] is None
    assert sorted(group["timestamps"]["boundary_errors_seconds"]) == pytest.approx([.1, .1, .2, .2])
    assert {basis: (c["matched_units"], c["reference_units"], c["p50_seconds"])
            for basis, c in group["timestamps"]["comparisons"].items()} == {
        "provisional-agreement-with-qwen3-align": (1, 1, pytest.approx(.2)),
        "unverified-reference-difference": (1, 1, pytest.approx(.1))}
    bench.write_summary(tmp_path / "summary.md", reports)
    markdown = read_bytes(tmp_path / "summary.md").decode("utf-8")
    totals = markdown.split("## Per-language totals")[1].split("\n## ")[0]
    row, = [line for line in totals.splitlines() if line.startswith("| en |")]
    assert "| 0.2500 |" in row
    assert "| provisional-agreement-with-qwen3-align; unverified-reference-difference | 1/1; 1/1 | 0.2000/0.2000; 0.1000/0.1000 |" in row
    recording_rows = {line.split("|")[1].strip(): line for line in markdown.split("## Per-language totals")[0].splitlines() if line.startswith("| ")}
    assert "| unverified-reference-difference | 0.1000/0.1000 |" in recording_rows["legacy"]
    assert "| provisional-agreement-with-qwen3-align | 0.2000/0.2000 |" in recording_rows["aligned"]
    assert "| none | unavailable/unavailable |" in recording_rows["unlabelled"]
    summary = json.loads(read_bytes(tmp_path / "summary.json").decode("utf-8"))
    assert [g["wer"]["rate"] for g in summary["languages"]] == [pytest.approx(1 / 4)]
    assert summary["languages"][0]["timestamps"]["p50_seconds"] is None
    assert summary["languages"][0]["timestamps"]["p95_seconds"] is None
    assert list(summary["languages"][0]["timestamps"]["comparisons"]) == [
        "provisional-agreement-with-qwen3-align", "unverified-reference-difference"]


def test_summary_keeps_language_text_totals_withholds_mixed_recording_unmatched_and_cloud_timing(tmp_path):
    """Mixed non-excluded bases withhold top-level percentiles in recording, language and cloud JSON while
    rendering per-basis pairs side by side in Markdown and preserving pure, unmatched and cloud latency controls."""
    base_ref = {"producer": {"engine": "qwen3-align", "model": "Qwen", "revision": "pinned"},
                "text_source": {"sha256": "a" * 64, "kind": "creator-subtitles", "divergent": False}}
    checked = {**base_ref, "confidence": "hand-checked", "checked_by": "fixture"}
    provisional = {**base_ref, "confidence": "provisional"}

    def attempt(name, text, boundaries, hypothesis, *, producer="faster-whisper", variant=None, cloud=None):
        clip = {"language": "en", "reference_segments": [{"start": 0, "end": 2, "text": text}], "word_boundaries": boundaries}
        record = {"recording": {"id": name, "language": "en"}, "status": "complete", "identity_matches_request": True,
                  "variant": variant or {"arm": "whisper", "engine": "faster-whisper", "model": "large-v3",
                                         "route": "local:faster-whisper", "compute_type": "float16", "repeat": 1,
                                         "region_policy": {"mode": "off"}},
                  "qualification_eligible": True, "wall_seconds": {"load": 0., "decode": 0., "inference": 0.},
                  "rtf": {"worker": None}, "resources": {"vram": {"devices": {}}, "rss": {"peak_bytes": None}},
                  "scores": score(clip, hypothesis, timing_producer=producer)}
        if cloud is not None:
            record["cloud"] = cloud
        return record

    mixed = attempt("mixed", "one two", [{"start": 0, "end": 2, "words": [
        {**word("one", .1875, .5625), "reference": checked},
        {**word("two", 1.0, 1.375), "reference": provisional}]}],
        [word("one", .25, .625), word("two", 1.25, 1.625)])
    mixed_timing = mixed["scores"]["timestamps"]
    assert mixed_timing["basis"] == "mixed-reference-differences"
    assert mixed_timing["p50_seconds"] is None and mixed_timing["p95_seconds"] is None
    assert mixed_timing["matched_units"] == mixed_timing["reference_units"] == 2
    assert mixed_timing["unmatched_units"] == 0
    assert sorted(mixed_timing["boundary_errors_seconds"]) == pytest.approx([.0625, .0625, .25, .25])
    assert list(mixed_timing["comparisons"]) == ["hand-checked-boundary-error", "provisional-agreement-with-qwen3-align"]
    assert mixed_timing["comparisons"]["hand-checked-boundary-error"]["p50_seconds"] == pytest.approx(.0625)
    assert mixed_timing["comparisons"]["provisional-agreement-with-qwen3-align"]["p95_seconds"] == pytest.approx(.25)

    # Counting bases still withholds top-level percentiles when one represented basis has zero matched units.
    one_unmatched = attempt("one-unmatched", "one two", [{"start": 0, "end": 2, "words": [
        {**word("one", .1875, .5625), "reference": checked},
        {**word("two", 1.0, 1.375), "reference": provisional}]}],
        [word("one", .25, .625)])
    unmatched_timing = one_unmatched["scores"]["timestamps"]
    assert unmatched_timing["basis"] == "mixed-reference-differences"
    assert unmatched_timing["p50_seconds"] is None and unmatched_timing["p95_seconds"] is None
    assert unmatched_timing["comparisons"]["hand-checked-boundary-error"]["p50_seconds"] == pytest.approx(.0625)
    assert unmatched_timing["comparisons"]["provisional-agreement-with-qwen3-align"]["matched_units"] == 0
    assert unmatched_timing["comparisons"]["provisional-agreement-with-qwen3-align"]["p50_seconds"] is None

    # Excluding one basis leaves a pure single-basis recording with intact percentiles.
    for producer, reason in (("qwen3-align", "self-reference-excluded"), (None, "producer-unattributed-excluded")):
        excluded = attempt("excluded", "one two", [{"start": 0, "end": 2, "words": [
            {**word("one", .1875, .5625), "reference": checked},
            {**word("two", 1.0, 1.375), "reference": provisional}]}],
            [word("one", .25, .625), word("two", 1.25, 1.625)], producer=producer)["scores"]["timestamps"]
        assert excluded["basis"] == "hand-checked-boundary-error"
        assert excluded["excluded_reference_units"] == {reason: 1}
        assert excluded["p50_seconds"] == pytest.approx(.0625) and excluded["p95_seconds"] == pytest.approx(.0625)

    # Cross-recording unmatched basis also withholds top-level language percentiles.
    pure_checked = attempt("pure-checked", "one", [{"start": 0, "end": 2, "words": [
        {**word("one", .1875, .5625), "reference": checked}]}], [word("one", .25, .625)])
    unmatched_provisional = attempt("unmatched-provisional", "two", [{"start": 0, "end": 2, "words": [
        {**word("two", 1.0, 1.375), "reference": provisional}]}], [])
    cross_unmatched, = bench.language_totals([pure_checked, unmatched_provisional])
    assert cross_unmatched["timing_basis"] == cross_unmatched["timestamps"]["basis"] == "mixed-reference-differences"
    assert cross_unmatched["timestamps"]["p50_seconds"] is None and cross_unmatched["timestamps"]["p95_seconds"] is None
    assert cross_unmatched["timestamps"]["comparisons"]["hand-checked-boundary-error"]["p50_seconds"] == pytest.approx(.0625)
    assert cross_unmatched["timestamps"]["comparisons"]["provisional-agreement-with-qwen3-align"]["p50_seconds"] is None

    # Retained score without comparisons/basis mixes into both language and cloud JSON totals without pooling percentiles.
    cloud_variant = {"arm": "cloud-fixture", "engine": "openrouter", "model": "fixture",
                     "route": "openrouter:fixture", "compute_type": "none", "repeat": 1,
                     "region_policy": {"mode": "off"}}
    cloud_legacy = attempt("cloud-legacy", "one two", [{"start": 0, "end": 2, "words": [word("one", .125, .5)]}],
                           [word("one", .25, .625)], variant=cloud_variant,
                           cloud={"requests": [{"provider_reported_cost_usd": .001, "estimate_usd": .002,
                                                "audio_seconds": 2, "wall_seconds": .125}]})
    del cloud_legacy["scores"]["timestamps"]["comparisons"], cloud_legacy["scores"]["timestamps"]["basis"]
    cloud_provisional = attempt("cloud-provisional", "one", [{"start": 0, "end": 2, "words": [
        {**word("one", 0.0, .375), "reference": provisional}]}], [word("one", .25, .625)], variant=cloud_variant,
        cloud={"requests": [{"provider_reported_cost_usd": .001, "estimate_usd": .002,
                             "audio_seconds": 2, "wall_seconds": .25}]})
    cloud_unlabelled = attempt("cloud-unlabelled", "one", [], [word("one", .25, .625)], variant=cloud_variant,
        cloud={"requests": [{"provider_reported_cost_usd": .001, "estimate_usd": .002,
                             "audio_seconds": 2, "wall_seconds": .375}]})

    bench.write_summary(tmp_path / "summary.md", [mixed, one_unmatched, cloud_legacy, cloud_provisional, cloud_unlabelled])
    markdown = read_bytes(tmp_path / "summary.md").decode("utf-8")
    rec_rows = {line.split("|")[1].strip(): line for line in markdown.split("## Per-language totals")[0].splitlines() if line.startswith("| ")}
    assert "| hand-checked-boundary-error; provisional-agreement-with-qwen3-align | 0.0625/0.0625; 0.2500/0.2500 |" in rec_rows["mixed"]
    assert "| hand-checked-boundary-error; provisional-agreement-with-qwen3-align | 0.0625/0.0625; unavailable/unavailable |" in rec_rows["one-unmatched"]
    assert "| unverified-reference-difference | 0.1250/0.1250 |" in rec_rows["cloud-legacy"]
    summary = json.loads(read_bytes(tmp_path / "summary.json").decode("utf-8"))
    assert summary["schema"] == "ai-transcribe-local-benchmark-summary/4"
    cloud_group, = summary["cloud"]
    cloud_lang, = [g for g in summary["languages"] if g["arm"] == "cloud-fixture"]
    for group in (cloud_group, cloud_lang):
        assert group["eligible_clips"] == 3 and group["wer"]["rate"] == pytest.approx(.25)
        assert group["timing_basis"] == group["timestamps"]["basis"] == "mixed-reference-differences"
        assert group["timestamps"]["p50_seconds"] is None and group["timestamps"]["p95_seconds"] is None
        assert group["timestamps"]["comparisons"]["unverified-reference-difference"]["p50_seconds"] == pytest.approx(.125)
        assert group["timestamps"]["comparisons"]["provisional-agreement-with-qwen3-align"]["p50_seconds"] == pytest.approx(.25)
    assert cloud_group["latency_p50_seconds"] == pytest.approx(.25)
    assert cloud_group["latency_p95_seconds"] == pytest.approx(.3625)


def test_retained_suppliers_do_not_pool_accuracy_under_one_model():
    report = {"recording": {"language": "en"},
              "variant": {"arm": "cloud-align", "model": "retained-cloud", "compute_type": "float32", "repeat": 1},
              "qualification_eligible": True,
              "scores": score({"language": "en", "reference_segments": [{"start": 0, "end": 1, "text": "one"}]},
                              [word("one", 0, 1)])}
    first, second = copy.deepcopy(report), copy.deepcopy(report)
    first["retained_source"] = {"route": "openai:example-a"}
    second["retained_source"] = {"route": "openrouter:example-b"}
    groups = bench.language_totals([first, second])
    assert {g["model"] for g in groups} == {"openai:example-a", "openrouter:example-b"}
