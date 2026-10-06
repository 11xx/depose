from dataclasses import replace
from pathlib import Path
import json

import pytest

from ai_transcribe.evidence import read_bytes
from ai_transcribe.domain import ErrorCode, Processing, ProviderFailure, ResultKind
from ai_transcribe.evidence import verify_bundle
from ai_transcribe.provider import enrich, job_result, provide, run
from test_cohere_route import install, engine_worker
from test_media_stages import FakeTools
from test_provider_surface import context, records


def tree(directory):
    return {str(p.relative_to(directory)): p.read_bytes() for p in directory.rglob("*") if p.is_file()}


@pytest.mark.parametrize("aligned,legacy", [("left", False), ("right", False), ("both", False), ("both", True)])
def test_enrich_rebuilds_padded_text_when_neighbour_timing_changes(context, tmp_path, monkeypatch, aligned, legacy):
    from ai_transcribe.cloud import HTTPResponse
    from ai_transcribe.local import transformer_worker
    from ai_transcribe.local.models import verify_model
    import ai_transcribe.surface as surface

    request, policy, store = context
    install(policy, tmp_path)
    request = replace(request, engine="openai", model="gpt-transcribe", languages=("en",),
                      region_seconds=60)
    left, right = "An example telling you what it thinks", "telling you what it thinks next example"
    if legacy:
        original_project = surface.project
        def legacy_project(*args, **kwargs):
            projection = original_project(*args, **kwargs, text_ownership=False)
            options = json.loads(read_bytes(Path(__file__).parent / "fixtures/enrich/legacy-header-options.json").decode("utf-8"))
            return replace(projection, header=replace(projection.header, options=options))
        monkeypatch.setattr(surface, "project", legacy_project)
    responses = iter([left, right])
    original = provide(request, store=store, policy=policy, runner=FakeTools(duration=120),
        http_transport=lambda payload: HTTPResponse(200, json.dumps({"text": next(responses)}).encode()))
    assert original.status.processing is Processing.SUCCEEDED, original.to_dict()
    if legacy:
        monkeypatch.setattr(surface, "project", original_project)
    before = tree(Path(request.bundle_dir))

    class Backend:
        def infer(self, audio, language, text):
            assert language == "en"
            is_left = text == left
            assert text in (left, right)
            starts = [58.5, 58.7, 59, 59.3, 59.6, 60.1, 60.4] if is_left else [.0, .3, .6, 1.1, 1.4, 2, 2.3]
            selected = aligned == "both" or aligned == ("left" if is_left else "right")
            words = [{"word": word, "start": start if selected else None,
                      "end": start + .1 if selected else None, "matched": selected}
                     for word, start in zip(text.split(), starts)]
            return {"text": text, "raw": words, "units": words}

    monkeypatch.setattr(transformer_worker, "load_backend", lambda *args: Backend())
    def worker(request_path, output_path, **options):
        assets = verify_model(options["model_digest"], paths=policy.paths)
        cache = tmp_path / "align-cache"
        cache.mkdir()
        return transformer_worker.run_worker(request_path, output_path, engine="qwen3-align", device="cpu",
            compute_type="float32", model_path=Path(assets["path"]), model_manifest_digest=options["model_digest"], hub_cache=cache)

    result = enrich(original.job_id, align=True, language="en", profile="cpu", store=store, policy=policy,
                    runner=FakeTools(duration=120), worker=worker)
    assert result.status.processing is Processing.SUCCEEDED, result.to_dict()
    destination = Path(result.data["bundle_dir"])
    contribution = next(r for r in records(destination) if r.kind == "contribution")
    header, *rows = map(json.loads, read_bytes(destination / contribution.data["projection"]["path"]).decode("utf-8").splitlines())
    units = [r for r in rows if r["kind"] == "utterance"]
    text = " ".join(u["text"] for u in units)
    assert "it thinks" in text
    assert units[0]["text"] == (left if aligned == "right" else "An example telling you what")
    assert units[1]["text"] == (right if aligned == "left" else "it thinks next example")
    boundary, = header["options"]["chunk_text_overlap"]["boundaries"]
    assert not boundary["merged"] and boundary["reason"] == "missing-incomplete-or-timed-output"
    assert tree(Path(request.bundle_dir)) == before
    assert verify_bundle(destination) == ()


@pytest.mark.parametrize("retain_pcm", [False, True])
def test_later_alignment_binds_source_reuses_pcm_and_replays_job(context, tmp_path, monkeypatch, retain_pcm):
    request, policy, store = context
    install(policy, tmp_path)
    request = replace(request, engine="cohere-transcribe", model="cohere-transcribe", profile="cpu",
                      languages=("pt",), retain_pcm=retain_pcm)
    calls = []
    worker = engine_worker(policy, tmp_path, monkeypatch, calls)
    tools = FakeTools(duration=61.25)
    tools.decode_offset = 2
    original = provide(request, store=store, policy=policy, runner=tools, worker=worker)
    source = Path(request.bundle_dir)
    before = tree(source)
    tools.argv.clear()
    result = enrich(original.job_id, align=True, language="pt", profile="cpu", store=store, policy=policy,
                    runner=tools, worker=worker)
    assert result.status.processing is Processing.SUCCEEDED, result.to_dict()
    assert calls == ["cohere-transcribe", "qwen3-align"]
    assert tree(source) == before
    destination = Path(result.data["bundle_dir"])
    assert verify_bundle(destination) == ()
    contribution = [r for r in records(destination) if r.kind == "contribution"][-1]
    assert contribution.data["source"]["job_id"] == str(original.job_id)
    assert contribution.data["operation_job_id"] == str(result.job_id)
    assert contribution.data["consumed"]
    header, *rows = map(json.loads, read_bytes(destination / contribution.data["projection"]["path"]).decode("utf-8").splitlines())
    units = [r for r in rows if r["kind"] == "utterance"]
    assert units and units[0]["words"][0]["start"] == 2.25
    assert header["job_id"] == str(original.job_id)
    assert all(r["timing_origin"] == "aligned" for r in units)
    assert bool(tools.argv) is not retain_pcm
    again = enrich(original.job_id, align=True, language="pt", profile="cpu", store=store,
                   policy=replace(policy, as_of="2026-10-06"),
                   runner=lambda *args: pytest.fail("replay prepared media"), worker=lambda *args, **kwargs: pytest.fail("replay inferred"))
    assert again.job_id == result.job_id and again.receipt == result.receipt
    assert job_result(result.job_id, store=store).status.processing is Processing.SUCCEEDED


def test_clock_or_sample_changes_refuse_before_alignment(context, tmp_path, monkeypatch):
    request, policy, store = context
    install(policy, tmp_path)
    calls = []
    worker = engine_worker(policy, tmp_path, monkeypatch, calls)
    request = replace(request, engine="cohere-transcribe", model="cohere-transcribe", languages=("pt",))
    provide(request, store=store, policy=policy, runner=FakeTools(duration=3), worker=worker)
    tools = FakeTools(duration=3)
    tools.decode_offset = 10
    result = enrich(request.bundle_dir, align=True, language="pt", store=store, policy=policy, runner=tools, worker=worker)
    assert result.status.processing is Processing.FAILED
    assert result.problems[0].field == "clock" and calls == ["cohere-transcribe"]


def test_corrupt_source_refuses_before_job_or_inference(context, tmp_path, monkeypatch):
    request, policy, store = context
    install(policy, tmp_path)
    request = replace(request, engine="cohere-transcribe", model="cohere-transcribe", languages=("pt",))
    provide(request, store=store, policy=policy, runner=FakeTools(duration=3),
            worker=engine_worker(policy, tmp_path, monkeypatch, []))
    member = next((Path(request.bundle_dir) / "files").iterdir())
    member.write_bytes(b"corrupt")
    with pytest.raises(ProviderFailure) as error:
        enrich(request.bundle_dir, align=True, language="pt", store=store, policy=policy,
               worker=lambda *args, **kwargs: pytest.fail("corrupt evidence reached worker"))
    assert error.value.problem.code is ErrorCode.BUNDLE_INVALID


@pytest.mark.parametrize("failure", ["inference", "no-match"])
def test_failed_later_alignment_publishes_transcript_and_contribution(context, tmp_path, monkeypatch, failure):
    request, policy, store = context
    install(policy, tmp_path)
    request = replace(request, engine="cohere-transcribe", model="cohere-transcribe", languages=("pt",))
    calls = []
    worker = engine_worker(policy, tmp_path, monkeypatch, calls)
    provide(request, store=store, policy=policy, runner=FakeTools(duration=3), worker=worker)
    failing = engine_worker(policy, tmp_path, monkeypatch, calls, failure=failure)
    result = enrich(request.bundle_dir, align=True, language="pt", store=store, policy=policy,
                    runner=FakeTools(duration=3), worker=failing)
    assert result.status.result_kind is ResultKind.PARTIAL
    assert any(p.code is ErrorCode.ALIGNMENT_FAILED for p in result.problems)
    destination = Path(result.data["bundle_dir"])
    assert verify_bundle(destination) == ()
    contribution = next(r for r in records(destination) if r.kind == "contribution")
    assert "Example" in read_bytes(destination / contribution.data["projection"]["path"]).decode("utf-8")


def test_explicit_key_conflicts_and_submitted_enrichment_runs_via_provider(context, tmp_path, monkeypatch):
    request, policy, store = context
    install(policy, tmp_path)
    request = replace(request, engine="cohere-transcribe", model="cohere-transcribe", languages=("pt",))
    calls = []
    worker = engine_worker(policy, tmp_path, monkeypatch, calls)
    provide(request, store=store, policy=policy, runner=FakeTools(duration=3), worker=worker)
    submitted = enrich(request.bundle_dir, align=True, language="pt", operation_key="example", wait=False,
                       store=store, policy=policy)
    assert submitted.status.processing is Processing.NOT_RUN
    with pytest.raises(ProviderFailure) as error:
        enrich(request.bundle_dir, align=True, language="en", operation_key="example", wait=False, store=store, policy=policy)
    assert error.value.problem.code is ErrorCode.OPERATION_KEY_CONFLICT
    completed = run(submitted.job_id, store=store, policy=policy, runner=FakeTools(duration=3), worker=worker)
    assert completed.status.processing is Processing.SUCCEEDED


def test_failed_followup_keeps_prior_aligned_units_and_supplier(context, tmp_path, monkeypatch):
    request, policy, store = context
    install(policy, tmp_path)
    request = replace(request, engine="cohere-transcribe", model="cohere-transcribe", languages=("pt",), timing="word")
    calls = []
    worker = engine_worker(policy, tmp_path, monkeypatch, calls)
    source = provide(request, store=store, policy=policy, runner=FakeTools(duration=3), worker=worker)
    original = records(Path(request.bundle_dir))
    old_selection = next(r for r in original if r.kind == "layer-selection")
    failing = engine_worker(policy, tmp_path, monkeypatch, calls, failure="inference")
    result = enrich(source.job_id, align=True, language="pt", store=store, policy=policy,
                    runner=FakeTools(duration=3), worker=failing)
    destination = Path(result.data["bundle_dir"])
    selected = [r for r in records(destination) if r.kind == "layer-selection"][-1]
    assert selected.data["units"][0]["timing"] == old_selection.data["units"][0]["timing"]
    contribution = next(r for r in records(destination) if r.kind == "contribution")
    rows = [json.loads(line) for line in read_bytes(destination / contribution.data["projection"]["path"]).decode("utf-8").splitlines()]
    assert next(r for r in rows if r["kind"] == "utterance")["timing_origin"] == "aligned"
    assert verify_bundle(destination) == ()


def test_contribution_verifier_checks_consumed_digest_after_valid_closure_hashes(context, tmp_path, monkeypatch):
    from ai_transcribe.domain import Sha256
    request, policy, store = context
    install(policy, tmp_path)
    request = replace(request, engine="cohere-transcribe", model="cohere-transcribe", languages=("pt",))
    worker = engine_worker(policy, tmp_path, monkeypatch, [])
    provide(request, store=store, policy=policy, runner=FakeTools(duration=3), worker=worker)
    result = enrich(request.bundle_dir, align=True, language="pt", store=store, policy=policy,
                    runner=FakeTools(duration=3), worker=worker)
    destination = Path(result.data["bundle_dir"])
    contribution = next(r for r in records(destination) if r.kind == "contribution")
    member = destination / f"records/{contribution.id}.json"
    data = json.loads(read_bytes(member))
    data["data"]["consumed"][0]["sha256"] = "0" * 64
    member.write_text(json.dumps(data))
    manifest = json.loads(read_bytes(destination / "manifest.json"))
    artifact = next(a for a in manifest["records"] if a["path"] == f"records/{contribution.id}.json")
    artifact.update(sha256=str(Sha256.of(read_bytes(member))), bytes=member.stat().st_size)
    (destination / "manifest.json").write_text(json.dumps(manifest))
    assert any("Consumed evidence differs" in p.message for p in verify_bundle(destination))


def test_language_only_contribution_does_not_decode_text(context, tmp_path, monkeypatch):
    from types import SimpleNamespace
    from ai_transcribe.local import worker as whisper_worker
    from ai_transcribe.local.models import verify_model
    from test_provider_list import install_assets
    from test_provider_surface import fake_worker
    request, policy, store = context
    install_assets(policy, tmp_path, profile="cpu")
    original = provide(request, store=store, policy=policy, runner=FakeTools(duration=3), worker=fake_worker)
    calls = []

    class Model:
        def __init__(self, *args, **kwargs):
            self.model = SimpleNamespace(device="cpu", compute_type="int8")
            self.feature_extractor = SimpleNamespace(sampling_rate=16000)

        def detect_language(self, *, audio, **kwargs):
            calls.append(len(audio))
            return "pt", .8, [("pt", .8), ("en", .2)]

        def transcribe(self, *args, **kwargs):
            pytest.fail("language enrichment decoded text")

    monkeypatch.setattr(whisper_worker, "load_engine", lambda: SimpleNamespace(WhisperModel=Model))

    def worker(request_path, output_path, **options):
        assets = verify_model(options["model_digest"], paths=policy.paths)
        cache = tmp_path / "lid-cache"
        cache.mkdir()
        return whisper_worker.run_worker(request_path, output_path, model_path=Path(assets["path"]),
            model_manifest_digest=options["model_digest"], hub_cache=cache, device="cpu", compute_type="int8")

    result = enrich(original.job_id, identify_language=True, profile="cpu", store=store, policy=policy,
                    runner=FakeTools(duration=3), worker=worker)
    assert result.status.processing is Processing.SUCCEEDED and calls == [48000]
    destination = Path(result.data["bundle_dir"])
    contribution = next(r for r in records(destination) if r.kind == "contribution")
    assert [p["kind"] for p in contribution.data["passes"]] == ["identify-language"]
    assert verify_bundle(destination) == ()


def test_indeterminate_enrichment_is_observed_without_redispatch(context, tmp_path, monkeypatch):
    request, policy, store = context
    install(policy, tmp_path)
    request = replace(request, engine="cohere-transcribe", model="cohere-transcribe", languages=("pt",))
    provide(request, store=store, policy=policy, runner=FakeTools(duration=3),
            worker=engine_worker(policy, tmp_path, monkeypatch, []))
    submitted = enrich(request.bundle_dir, align=True, language="pt", wait=False, store=store, policy=policy)

    def interrupted(attempt):
        raise RuntimeError("example interruption without established outcome")

    with pytest.raises(ProviderFailure):
        store.dispatch(submitted.job_id, route="evidence-enrichment", request={}, executor=interrupted)
    result = enrich(request.bundle_dir, align=True, language="pt", store=store, policy=policy,
                    worker=lambda *args, **kwargs: pytest.fail("indeterminate attempt redispatched"))
    assert result.job_id == submitted.job_id and result.status.processing is Processing.INDETERMINATE


@pytest.mark.parametrize("format", ["md", "vtt", "srt", "segments-jsonl"])
def test_conversions_select_contribution_and_retain_unit_suppliers_without_source(context, tmp_path, monkeypatch, format):
    from ai_transcribe.convert import convert, verify_conversion
    request, policy, store = context
    install(policy, tmp_path)
    request = replace(request, engine="cohere-transcribe", model="cohere-transcribe", languages=("pt",))
    worker = engine_worker(policy, tmp_path, monkeypatch, [])
    original = provide(request, store=store, policy=policy, runner=FakeTools(duration=3), worker=worker)
    result = enrich(original.job_id, align=True, language="pt", store=store, policy=policy,
                    runner=FakeTools(duration=3), worker=worker)
    Path(request.bundle_dir).rename(tmp_path / "retired-source")
    destination = Path(result.data["bundle_dir"])
    output = tmp_path / f"export.{format}"
    descriptor = convert(destination, format=format, output=output)
    assert str(descriptor.source.projection_id) == result.data["projection_id"]
    assert descriptor.converter.options["timing_quality"] == ["aligned"]
    from ai_transcribe.convert import unit_provenance
    units = unit_provenance(destination, descriptor)
    assert units and all(u["text"] != u["timing"] and u["language"] for u in units.values())
    assert verify_conversion(destination, output) == ()


def test_alignment_preserves_exact_speaker_text_units(context, tmp_path, monkeypatch):
    from ai_transcribe.cloud import HTTPResponse
    from ai_transcribe.local import transformer_worker
    from ai_transcribe.local.models import verify_model
    from ai_transcribe.convert import convert
    request, policy, store = context
    install(policy, tmp_path)
    from ai_transcribe import catalog
    candidates = catalog.cloud_candidates
    monkeypatch.setattr(catalog, "cloud_candidates", lambda: tuple(replace(c, usd_per_1000min=6)
        if c.model == "gpt-4o-transcribe-diarize" else c for c in candidates()))
    source = provide(replace(request, engine="openai", model="gpt-4o-transcribe-diarize", diarization=True, timing="segment"),
        store=store, policy=policy, runner=FakeTools(duration=3), http_transport=lambda payload: HTTPResponse(200,
            b'{"text":"Example text","segments":[{"text":"Example","start":0.25,"end":0.75,"speaker":"A"},'
            b'{"text":"text","start":0.8,"end":1.1,"speaker":"B"}]}'))
    assert source.status.processing is Processing.SUCCEEDED

    class Backend:
        def infer(self, audio, language, text):
            assert language == "pt" and text == "Example\ntext"
            units = [{"word": "Example", "start": .25, "end": .75, "matched": True},
                     {"word": "text", "start": .8, "end": 1.1, "matched": True}]
            return {"text": text, "raw": units, "units": units}

    monkeypatch.setattr(transformer_worker, "load_backend", lambda *args: Backend())

    def worker(request_path, output_path, **options):
        assets = verify_model(options["model_digest"], paths=policy.paths)
        cache = tmp_path / "align-cache"
        cache.mkdir()
        return transformer_worker.run_worker(request_path, output_path, engine="qwen3-align", device="cpu",
            compute_type="float32", model_path=Path(assets["path"]), model_manifest_digest=options["model_digest"], hub_cache=cache)

    result = enrich(source.job_id, align=True, language="pt", profile="cpu", store=store, policy=policy,
                    runner=FakeTools(duration=3), worker=worker)
    assert result.status.processing is Processing.SUCCEEDED, result.to_dict()
    destination = Path(result.data["bundle_dir"])
    descriptor = convert(destination, format="vtt", output=tmp_path / "speakers.vtt")
    assert "<v chunk chunk-1 speaker A>Example</v>" in read_bytes(tmp_path / "speakers.vtt").decode("utf-8")
    assert "<v chunk chunk-1 speaker B>text</v>" in read_bytes(tmp_path / "speakers.vtt").decode("utf-8")
    from ai_transcribe.convert import unit_provenance
    units = unit_provenance(destination, descriptor)
    assert len(units) == 2 and all(u["source"]["source_utterance_id"] for u in units.values())
    assert all(u["source"]["speaker_scope"] == "chunk-local" for u in units.values())
    assert verify_bundle(destination) == ()


def test_unavailable_later_pass_is_recorded_without_discarding_text(context, tmp_path, monkeypatch):
    from ai_transcribe.local.assets import LocalError
    request, policy, store = context
    install(policy, tmp_path)
    request = replace(request, engine="cohere-transcribe", model="cohere-transcribe", languages=("pt",))
    worker = engine_worker(policy, tmp_path, monkeypatch, [])
    original = provide(request, store=store, policy=policy, runner=FakeTools(duration=3), worker=worker)

    def unavailable(*args, **kwargs):
        raise LocalError("engine-not-installed", "Example absent aligner", "Install the aligner explicitly.")

    monkeypatch.setattr("ai_transcribe.enrich.auxiliary_route", unavailable)
    result = enrich(original.job_id, align=True, language="pt", store=store, policy=policy,
                    runner=FakeTools(duration=3), worker=lambda *args, **kwargs: pytest.fail("unavailable pass ran"))
    assert result.status.result_kind is ResultKind.PARTIAL
    destination = Path(result.data["bundle_dir"])
    contribution = next(r for r in records(destination) if r.kind == "contribution")
    assert contribution.data["passes"][0]["status"]["processing"] == "unavailable"
    assert "Example" in read_bytes(destination / contribution.data["projection"]["path"]).decode("utf-8")
    assert verify_bundle(destination) == ()


@pytest.mark.parametrize("retain_pcm", [False, True])
def test_existing_mai_cloud_windows_align_later_with_exact_text_and_stage_provenance(context, tmp_path, monkeypatch, retain_pcm):
    from ai_transcribe.cloud import HTTPResponse
    request, policy, store = context
    install(policy, tmp_path)
    request = replace(request, engine="openrouter", model="microsoft/mai-transcribe-2", retain_pcm=retain_pcm)
    tools = FakeTools(duration=121)
    calls = []
    original = provide(request, store=store, policy=policy, runner=tools,
        http_transport=lambda payload: HTTPResponse(200, b'{"text":" Example text "}'))
    assert original.status.processing is Processing.SUCCEEDED
    before = tree(Path(request.bundle_dir))
    worker = engine_worker(policy, tmp_path, monkeypatch, calls)
    result = enrich(original.job_id, align=True, language="pt", profile="cpu", store=store, policy=policy,
                    runner=tools, worker=worker)
    assert result.status.processing is Processing.SUCCEEDED, result.to_dict()
    assert calls == ["qwen3-align"] and tree(Path(request.bundle_dir)) == before
    destination = Path(result.data["bundle_dir"])
    evidence = records(destination)
    contribution = next(r for r in evidence if r.kind == "contribution")
    inherited = next(r for r in evidence if r.kind == "transcription-passes").data["passes"]
    assert inherited[0]["route"] == "openrouter:microsoft/mai-transcribe-2"
    assert contribution.data["passes"][0]["kind"] == "align"
    selected = next(r for r in evidence if r.kind == "layer-selection" and
                    r.data["projection_id"] == result.data["projection_id"])
    assert selected.data["units"] and all(u["text"] != u["timing"] for u in selected.data["units"])
    assert verify_bundle(destination) == ()


def test_cloud_window_above_aligner_limit_retains_text_with_unavailable_pass(context, tmp_path, monkeypatch):
    from ai_transcribe.cloud import HTTPResponse
    request, policy, store = context
    install(policy, tmp_path)
    request = replace(request, engine="openrouter", model="microsoft/mai-transcribe-2", region_seconds=301)
    original = provide(request, store=store, policy=policy, runner=FakeTools(duration=301),
        http_transport=lambda payload: HTTPResponse(200, b'{"text":" Example text "}'))
    result = enrich(original.job_id, align=True, language="pt", profile="cpu", store=store, policy=policy,
                    runner=FakeTools(duration=301), worker=lambda *args, **kwargs: pytest.fail("oversized input ran"))
    assert result.status.result_kind is ResultKind.PARTIAL
    destination = Path(result.data["bundle_dir"])
    contribution = next(r for r in records(destination) if r.kind == "contribution")
    assert contribution.data["passes"][0]["status"]["processing"] == "unavailable"
    assert "Example" in read_bytes(destination / contribution.data["projection"]["path"]).decode("utf-8")
    assert verify_bundle(destination) == ()


def test_alignment_resolves_moved_source_and_refuses_different_revision(context, tmp_path, monkeypatch):
    request, policy, store = context
    install(policy, tmp_path)
    worker = engine_worker(policy, tmp_path, monkeypatch, [])
    original = provide(replace(request, engine="cohere-transcribe", model="cohere-transcribe", profile="cpu", languages=("pt",)),
        store=store, policy=policy, runner=FakeTools(duration=61.25),
        worker=worker)
    moved = tmp_path / "moved.webm"
    Path(request.source).rename(moved)
    result = enrich(original.job_id, align=True, language="pt", profile="cpu", source_path=moved,
        store=store, policy=policy, runner=FakeTools(duration=61.25),
        worker=worker)
    assert result.status.processing is Processing.SUCCEEDED, json.dumps(result.to_dict(), indent=2)
    moved.write_bytes(b"different revision")
    refused = enrich(original.job_id, align=True, language="pt", profile="cpu", source_path=moved,
        operation_key="changed-source", bundle_dir=tmp_path / "refused", store=store, policy=policy, runner=FakeTools(duration=61.25),
        worker=lambda *a, **k: pytest.fail("different source reached alignment"))
    assert refused.status.processing is Processing.FAILED
    assert "Source resolution refused" in refused.problems[0].message
