from pathlib import Path
import json
import pytest
from ai_transcribe.evidence import read_bytes
from ai_transcribe.cloud import HTTPResponse
from ai_transcribe.domain import Processing
from ai_transcribe.evidence import verify_bundle
from ai_transcribe.provider import provide
from support.media_stages import FakeTools
from support.provider_list import install_assets
from support.provider_surface import fake_worker, records


def test_local_and_cloud_passes_share_acquisition_map_and_base_plan(context, tmp_path):
    request, policy, store = context
    install_assets(policy, tmp_path, profile="cpu")
    requests = []
    result = provide(request.with_values({"routing.also": ("openai:gpt-transcribe", "openai:gpt-transcribe"), "hints.languages": ("en",)}),
        store=store, policy=policy, runner=FakeTools(duration=121), worker=fake_worker,
        http_transport=lambda payload: requests.append(payload) or HTTPResponse(200, b'{"text":"Other example"}'))
    assert result.status.processing is Processing.SUCCEEDED
    directory = Path(request["output.bundle_dir"])
    assert verify_bundle(directory) == ()
    evidence = records(directory)
    assert len([r for r in evidence if r.kind == "acquisition"]) == 1
    assert len([r for r in evidence if r.kind == "segmentation"]) == 1
    assert len([r for r in evidence if r.kind == "chunk-plan"]) == 1
    inventory = next(r for r in evidence if r.kind == "transcription-passes")
    passes = inventory.data["passes"]
    assert len(passes) == 2
    assert len({p["source_plan_id"] for p in passes}) == len({p["segmentation_id"] for p in passes}) == 1
    assert passes[0]["route"] == "local:faster-whisper:cpu:large-v3"
    assert passes[1]["route"] == "openai:gpt-transcribe"
    assert len(requests) == 2
    worker_request = next(a for a in json.loads(read_bytes(directory / "manifest.json"))["files"] if a["role"] == "worker-request")
    assert json.loads(read_bytes(directory / worker_request["path"]))["language"] == "en"
    assert all(b'name="languages[]"\r\n\r\nen' in r.body for r in requests)


def test_cloud_context_values_reach_exact_request(context):
    request, policy, store = context
    requests = []
    result = provide(request.with_values({"routing.model": "openai:gpt-transcribe", "hints.prompt": "Example context", "hints.keywords": ("AC-42",), "hints.languages": ("en", "pt")}),
        store=store, policy=policy, runner=FakeTools(duration=1),
        http_transport=lambda payload: requests.append(payload) or HTTPResponse(200, b'{"text":"Example"}'))
    assert result.status.processing is Processing.SUCCEEDED
    for name, value in (("prompt", "Example context"), ("keywords[]", "AC-42"), ("languages[]", "pt")):
        assert f'name="{name}"\r\n\r\n{value}'.encode() in requests[0].body


def test_native_word_timing_selects_qualified_mai_without_alignment(context):
    from support.cloud_generation import Transport, metadata
    request, policy, store = context
    calls = []
    class Replay(Transport):
        def __call__(self, payload):
            calls.append(payload)
            return super().__call__(payload)
    transport = Replay([HTTPResponse(200, b'{"text":"Example","segments":[{"text":"Example","start":0.1,"end":0.5}],"words":[{"word":"Example","start":0.1,"end":0.5}]}',
                                    headers={'x-generation-id': 'gen-example'})], metadata)
    result = provide(request.with_values({"features.timestamps": "word"}), store=store, policy=policy, runner=FakeTools(duration=1),
        http_transport=transport)
    assert result.status.processing is Processing.SUCCEEDED
    assert len(calls) == 1 and json.loads(calls[0].body)['model'] == 'microsoft/mai-transcribe-2'
    assert result.counts['words'] == 1
    assert json.loads(calls[0].body)['timestamp_granularities'] == ['segment', 'word']


def test_empty_primary_with_nonempty_extra_is_a_nonempty_job_without_fallback(context, tmp_path):
    from ai_transcribe.domain import ResultKind
    request, policy, store = context
    install_assets(policy, tmp_path, profile="cpu")
    result = provide(request.with_values({"routing.also": ("openai:gpt-transcribe",)}), store=store, policy=policy,
        runner=FakeTools(duration=1), worker=lambda *args, **kwargs: fake_worker(*args, text=None, **kwargs),
        http_transport=lambda payload: HTTPResponse(200, b'{"text":"Extra reading"}'))
    assert result.status.result_kind is ResultKind.NONEMPTY
    assert not result.data["fallbacks"]
    assert verify_bundle(Path(request["output.bundle_dir"])) == ()


def test_chunk_request_defers_word_timing_without_loading_aligner(context, tmp_path, monkeypatch):
    from support.cohere_route import install, engine_worker
    request, policy, store = context
    install(policy, tmp_path)
    calls = []
    result = provide(request.with_values({"routing.model": "cohere-transcribe:cohere-transcribe", "hints.languages": ("pt",)}),
        store=store, policy=policy, runner=FakeTools(duration=3),
        worker=engine_worker(policy, tmp_path, monkeypatch, calls))
    assert result.status.processing is Processing.SUCCEEDED and calls == ["cohere-transcribe"]
    evidence = records(Path(request["output.bundle_dir"]))
    layers = next(r for r in evidence if r.kind == "evidence-layers")
    assert layers.data["layers"]["timing"]["state"] == "deferred"


@pytest.mark.parametrize("later", [False, True])
def test_mai_with_twenty_nine_placements_and_one_null_unit_is_successful_partial(context, tmp_path, monkeypatch, later):
    from ai_transcribe.domain import ResultKind
    from ai_transcribe.local import transformer_worker
    from ai_transcribe.local.models import verify_model
    from ai_transcribe.provider import enrich
    from support.cohere_route import install
    request, policy, store = context
    install(policy, tmp_path)
    words = [f"palavra{i}" for i in range(1, 30)] + ["é"]
    text = " ".join(words)
    calls = []

    class Backend:
        def infer(self, audio, language, supplied):
            assert language == "pt" and supplied == text and len(audio) == 60 * 16000
            units = [{"word": word, "start": (index + 1) * .08 if index < 29 else None,
                      "end": (index + 2) * .08 if index < 29 else None, "matched": index < 29,
                      "reason": None if index < 29 else "missing-null-or-invalid-boundary"}
                     for index, word in enumerate(words)]
            return {"text": supplied, "units": units, "timestamp_segment_time": .08,
                    "raw": [{"text": u["word"], "start_time": u["start"], "end_time": u["end"]} for u in units]}

    monkeypatch.setattr(transformer_worker, "load_backend", lambda *args: Backend())

    def worker(request_path, output_path, **options):
        calls.append(True)
        assets = verify_model(options["model_digest"], paths=policy.paths)
        cache = tmp_path / f"align-cache-{len(calls)}"
        cache.mkdir()
        return transformer_worker.run_worker(request_path, output_path, engine="qwen3-align", device="cpu",
            compute_type="float32", model_path=Path(assets["path"]), model_manifest_digest=options["model_digest"], hub_cache=cache)

    request = request.with_values({"routing.model": "openrouter:microsoft/mai-transcribe-2", "hints.languages": ("pt",), "features.timestamps": "chunk" if later else "word"})
    result = provide(request, store=store, policy=policy, runner=FakeTools(duration=60), worker=worker,
                     http_transport=lambda payload: HTTPResponse(200, json.dumps({"text": text}).encode()))
    if later:
        result = enrich(result.job_id, align=True, language="pt", store=store, policy=policy,
                        runner=FakeTools(duration=60), worker=worker)
    assert result.status.processing is Processing.SUCCEEDED and result.status.result_kind is ResultKind.PARTIAL
    assert not result.problems and len(calls) == 1
    directory = Path(result.data["bundle_dir"])
    evidence = records(directory)
    inventory = next(r for r in evidence if r.kind == ("contribution" if later else "transcription-passes"))
    aligned = next(p for p in inventory.data["passes"] if p["kind"] == "align")
    assert aligned["status"]["processing"] == "succeeded" and aligned["status"]["result_kind"] == "partial"
    assert aligned["alignment"]["matched_units"] == 29 and aligned["alignment"]["unmatched_units"] == 1
    assert aligned["alignment"]["units"][-1]["text"] == "é" and aligned["alignment"]["units"][-1]["start"] is None
    projection_id = inventory.data["projection"]["id"] if later else inventory.options["primary_projection_id"]
    selected = next(r for r in evidence if r.kind == "layer-selection" and r.data["projection_id"] == projection_id)
    assert selected.data["units"][0]["words"][-1]["timing"] == aligned["record"]
    projected = [json.loads(line) for line in read_bytes(directory / f"projections/{projection_id}.jsonl").splitlines()]
    utterance = next(r for r in projected if r["kind"] == "utterance")
    assert utterance["text"] == text and utterance["words"][-1]["timing_origin"] == "untimed"
    assert utterance["words"][-1]["start"] is utterance["words"][-1]["end"] is None
    assert any(r["kind"] == "review-flag" and r["reason"].startswith("alignment-unmatched-unit:") for r in projected)
    assert verify_bundle(directory) == ()
