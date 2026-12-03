from dataclasses import replace
from pathlib import Path
import json
import pytest
from depose.evidence import read_bytes
from depose.domain import ErrorCode, Processing, ProviderFailure
from depose.evidence import verify_bundle
from depose.provider import enrich, provide
from support.cohere_route import install, engine_worker
from support.media_stages import FakeTools
from support.provider_surface import records
from depose.provider import job_result
from support.enrich import tree
import support


def test_clock_or_sample_changes_refuse_before_alignment(context, tmp_path, monkeypatch):
    request, policy, store = context
    install(policy, tmp_path)
    calls = []
    worker = engine_worker(policy, tmp_path, monkeypatch, calls)
    request = request.with_values({"routing.model": "cohere-transcribe:cohere-transcribe", "hints.languages": ("pt",)})
    provide(request, store=store, policy=policy, runner=FakeTools(duration=3), worker=worker)
    tools = FakeTools(duration=3)
    tools.decode_offset = 10
    result = enrich(request["output.bundle_dir"], align=True, language="pt", store=store, policy=policy, runner=tools, worker=worker)
    assert result.status.processing is Processing.FAILED
    assert result.problems[0].field == "clock" and calls == ["cohere-transcribe"]


def test_corrupt_source_refuses_before_job_or_inference(context, tmp_path, monkeypatch):
    request, policy, store = context
    install(policy, tmp_path)
    request = request.with_values({"routing.model": "cohere-transcribe:cohere-transcribe", "hints.languages": ("pt",)})
    provide(request, store=store, policy=policy, runner=FakeTools(duration=3),
            worker=engine_worker(policy, tmp_path, monkeypatch, []))
    member = next((Path(request["output.bundle_dir"]) / "files").iterdir())
    member.write_bytes(b"corrupt")
    with pytest.raises(ProviderFailure) as error:
        enrich(request["output.bundle_dir"], align=True, language="pt", store=store, policy=policy,
               worker=lambda *args, **kwargs: pytest.fail("corrupt evidence reached worker"))
    assert error.value.problem.code is ErrorCode.BUNDLE_INVALID


def test_contribution_verifier_checks_source_binding_after_valid_closure_hashes(context, tmp_path, monkeypatch):
    from depose.domain import IdKind, OpaqueId, Sha256, json_bytes
    request, policy, store = context
    install(policy, tmp_path)
    request = request.with_values({"routing.model": "cohere-transcribe:cohere-transcribe", "hints.languages": ("pt",)})
    worker = engine_worker(policy, tmp_path, monkeypatch, [])
    provide(request, store=store, policy=policy, runner=FakeTools(duration=3), worker=worker)
    result = enrich(request["output.bundle_dir"], align=True, language="pt", store=store, policy=policy,
                    runner=FakeTools(duration=3), worker=worker)
    destination = Path(result.data["bundle_dir"])
    contribution = next(r for r in records(destination) if r.kind == "contribution")
    member = destination / f"records/{contribution.id}.json"
    original = read_bytes(member)
    manifest_path = destination / "manifest.json"
    manifest = json.loads(read_bytes(manifest_path))
    artifact = next(a for a in manifest["records"] if a["path"] == f"records/{contribution.id}.json")
    assert verify_bundle(destination) == ()
    for field, value, message in (
        ("manifest_sha256", "0" * 64, "Source manifest digest differs"),
        ("bundle_id", str(OpaqueId.mint(IdKind.BUNDLE)), "Source manifest identities differ"),
        ("job_id", str(OpaqueId.mint(IdKind.JOB)), "Source manifest identities differ"),
        ("consumed", "0" * 64, "Consumed evidence differs"),
    ):
        document = json.loads(original)
        if field == "consumed":
            document["data"]["consumed"][0]["sha256"] = value
        else:
            document["data"]["source"][field] = value
        body = json_bytes(document)
        member.write_bytes(body)
        artifact.update(sha256=str(Sha256.of(body)), bytes=len(body))
        manifest_path.write_bytes(json_bytes(manifest))
        assert any(message in problem.message for problem in verify_bundle(destination)), field


@pytest.mark.landing_cases("left-False", "both-False", "both-True")
@pytest.mark.parametrize("aligned,legacy", [("left", False), ("right", False), ("both", False), ("both", True)])
def test_enrich_rebuilds_padded_text_when_neighbour_timing_changes(context, tmp_path, monkeypatch, aligned, legacy):
    from depose.cloud import HTTPResponse
    from depose.local import transformer_worker
    from depose.local.models import verify_model
    import depose.surface as surface

    request, policy, store = context
    install(policy, tmp_path)
    request = request.with_values({"routing.model": "openai:gpt-transcribe", "hints.languages": ("en",), "audio.chunk_seconds": 60})
    left, right = "An example telling you what it thinks", "telling you what it thinks next example"
    if legacy:
        original_project = surface.project
        def legacy_project(*args, **kwargs):
            projection = original_project(*args, **kwargs, text_ownership=False)
            options = json.loads(read_bytes(support.FIXTURES / "enrich/legacy-header-options.json").decode("utf-8"))
            return replace(projection, header=replace(projection.header, options=options))
        monkeypatch.setattr(surface, "project", legacy_project)
    responses = iter([left, right])
    original = provide(request, store=store, policy=policy, runner=FakeTools(duration=120),
        http_transport=lambda payload: HTTPResponse(200, json.dumps({"text": next(responses)}).encode()))
    assert original.status.processing is Processing.SUCCEEDED, original.to_dict()
    if legacy:
        monkeypatch.setattr(surface, "project", original_project)
    before = tree(Path(request["output.bundle_dir"]))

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
    assert text == "An example telling you what it thinks next example"
    assert units[0]["text"] == "An example telling you what"
    assert units[1]["text"] == "it thinks next example"
    boundary, = header["options"]["chunk_text_overlap"]["boundaries"]
    if aligned == "both":
        assert not boundary["merged"] and boundary["reason"] == "missing-incomplete-or-timed-output"
    else:
        assert boundary["merged"] and boundary["reason"] == "partial-timed-overlap"
        assert boundary["retained_left_units"] == 3
        assert boundary["source_overlap"]["normalized_units"] == ["telling", "you", "what", "it", "thinks"]
    assert tree(Path(request["output.bundle_dir"])) == before
    assert verify_bundle(destination) == ()


@pytest.mark.parametrize("retain_pcm", [False, True])
def test_later_alignment_binds_source_reuses_pcm_and_replays_job(context, tmp_path, monkeypatch, retain_pcm):
    request, policy, store = context
    install(policy, tmp_path)
    request = request.with_values({"routing.model": "cohere-transcribe:cohere-transcribe", "routing.profile": "cpu", "hints.languages": ("pt",), "evidence.reference_pcm": retain_pcm})
    calls = []
    worker = engine_worker(policy, tmp_path, monkeypatch, calls)
    tools = FakeTools(duration=61.25)
    tools.decode_offset = 2
    original = provide(request, store=store, policy=policy, runner=tools, worker=worker)
    source = Path(request["output.bundle_dir"])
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


def test_alignment_preserves_exact_speaker_text_units(context, tmp_path, monkeypatch):
    from depose.cloud import HTTPResponse
    from depose.local import transformer_worker
    from depose.local.models import verify_model
    from depose.convert import convert
    request, policy, store = context
    install(policy, tmp_path)
    from depose import catalog
    candidates = catalog.cloud_candidates
    monkeypatch.setattr(catalog, "cloud_candidates", lambda: tuple(replace(c, usd_per_1000min=6)
        if c.model == "example-speakers" else c for c in candidates()))
    source = provide(request.with_values({"routing.model": "openai:example-speakers", "features.speakers": "require", "features.timestamps": "segment"}),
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
    from depose.convert import unit_provenance
    units = unit_provenance(destination, descriptor)
    assert len(units) == 2 and all(u["source"]["source_utterance_id"] for u in units.values())
    assert all(u["source"]["speaker_scope"] == "chunk-local" for u in units.values())
    assert verify_bundle(destination) == ()


@pytest.mark.landing_cases("False")
@pytest.mark.parametrize("retain_pcm", [False, True])
def test_existing_mai_cloud_windows_align_later_with_exact_text_and_stage_provenance(context, tmp_path, monkeypatch, retain_pcm):
    from depose.cloud import HTTPResponse
    request, policy, store = context
    install(policy, tmp_path)
    request = request.with_values({"routing.model": "openrouter:microsoft/mai-transcribe-2", "evidence.reference_pcm": retain_pcm})
    tools = FakeTools(duration=121)
    calls = []
    original = provide(request, store=store, policy=policy, runner=tools,
        http_transport=lambda payload: HTTPResponse(200, b'{"text":" Example text "}'))
    assert original.status.processing is Processing.SUCCEEDED
    before = tree(Path(request["output.bundle_dir"]))
    worker = engine_worker(policy, tmp_path, monkeypatch, calls)
    result = enrich(original.job_id, align=True, language="pt", profile="cpu", store=store, policy=policy,
                    runner=tools, worker=worker)
    assert result.status.processing is Processing.SUCCEEDED, result.to_dict()
    assert calls == ["qwen3-align"] and tree(Path(request["output.bundle_dir"])) == before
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
