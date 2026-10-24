from __future__ import annotations

import hashlib
import json
import os
import shlex
import signal
import subprocess
import sys
import time
import wave
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from threading import Barrier, Lock

import pytest

from ai_transcribe.evidence import read_bytes
from ai_transcribe.domain import ErrorCode, EvidenceManifest, EvidenceRecord, Processing, ProviderFailure, ResultKind
from ai_transcribe.evidence import verify_bundle
from ai_transcribe.jobs import JobStore
from ai_transcribe.local.assets import LocalError, LocalPaths, MODEL_MANIFEST, write_json
from ai_transcribe.local.models import build_manifest, import_model
from ai_transcribe.local.runtime import install_runtime
from ai_transcribe.provider import ProviderPolicy, job_result, job_status, provide, run, submit
from ai_transcribe.surface import ProvideRequest
from test_media_stages import FakeTools
from test_provider_list import install_assets


@pytest.fixture
def context(tmp_path, monkeypatch):
    from ai_transcribe.cloud import TransportUnavailable
    def unavailable(request):
        raise TransportUnavailable
    monkeypatch.setattr("ai_transcribe.surface.HTTPTransport", lambda **options: unavailable)
    paths = LocalPaths(data=tmp_path / "data", cache=tmp_path / "cache", config=tmp_path / "config")
    policy = ProviderPolicy(paths=paths, as_of="2026-10-05", credentials={"openai": True, "openrouter": True})
    source = tmp_path / "example.webm"
    source.write_bytes(b"example native opus")
    info = tmp_path / "example.info.json"
    info.write_text('{ "id": "example-video", "title": "Example", "extractor_key": "Example", '
                    '"webpage_url": "https://example.invalid/watch/example-video" }\n')
    request = ProvideRequest(str(source), str(tmp_path / "bundle"), str(info), region_mode="off")
    with JobStore(tmp_path / "jobs") as store:
        yield request, policy, store


def records(directory):
    return [EvidenceRecord.from_bytes(read_bytes(path)) for path in (directory / "records").glob("*.json")]


def summary(directory):
    rows = [r for r in records(directory) if r.kind == "transcription-summary"]
    assert len(rows) == 1
    return rows[0].data


def copied_digests(value):
    if isinstance(value, dict):
        for key, item in value.items():
            if item is not None and (key == "sha256" or key.endswith(("_sha256", "_digest"))):
                yield item
            else:
                yield from copied_digests(item)
    elif isinstance(value, list):
        for item in value:
            yield from copied_digests(item)


@pytest.mark.parametrize("metadata,platform,extractor_key", [
    ({"extractor_key": "Youtube", "extractor": "other"}, "youtube", "Youtube"),
    ({"extractor_key": "YouTube"}, "youtube", "YouTube"),
    ({"extractor": "ExampleExtractor"}, "exampleextractor", None),
    ({}, None, None),
])
def test_summary_platform_token_preserves_raw_extractor_key(context, metadata, platform, extractor_key):
    request, policy, store = context
    info_bytes = json.dumps({"id": "example-video", **metadata}).encode() + b"\n"
    Path(request.info_json).write_bytes(info_bytes)
    result = provide(request, store=store, policy=policy, runner=FakeTools(duration=1))
    assert result.status.processing is Processing.UNAVAILABLE
    directory = Path(request.bundle_dir)
    data = summary(directory)
    assert data["source"]["platform"] == platform
    assert data["source"]["extractor_key"] == extractor_key
    info_path = data["acquisition"]["info_json"]["file"]
    assert info_path in {ref["path"] for ref in data["source"]["references"]}
    assert read_bytes(directory / info_path) == info_bytes


def fake_worker(request_path, output_path, *, status="complete", text=" Example", **options):
    request = json.loads(read_bytes(request_path))
    rows = [{"record": "start"},
            {"record": "loaded", "device": "cpu", "compute_type": "int8", "versions": {"faster-whisper": "example"}},
            {"record": "audio", "sample_rate": 16000}]
    for chunk in request["chunks"]:
        offset = chunk["core_start"] - chunk["input_start"]
        rows.append({"record": "chunk-start", "chunk": {"id": chunk["id"]}, "bounds": chunk,
                     "sample_start": round(chunk["input_start"] * 16000), "sample_end": round(chunk["input_end"] * 16000)})
        rows.append({"record": "chunk-info", "chunk": {"id": chunk["id"]}, "native": {"language": "en"}})
        if text is not None:
            rows.append({"record": "segment", "chunk": {"id": chunk["id"]},
                         "native": {"text": text, "start": offset + .25, "end": offset + .75,
                                    "words": [{"word": text, "start": offset + .25, "end": offset + .75}]}})
        rows.append({"record": "chunk-end", "chunk": {"id": chunk["id"]}, "status": status})
        if status != "complete":
            break
    rows.append({"record": "terminal", "status": status, "stage": "infer"})
    output_path.write_bytes(b"".join(json.dumps({"schema": "ai-transcribe-worker-output/1", **row}).encode() + b"\n" for row in rows))
    return {"complete": 0, "partial": 3, "interrupted": 130}[status]


def test_undeclared_language_reaches_local_and_is_retained(context, tmp_path):
    request, policy, store = context
    install_assets(policy, tmp_path, profile="cpu")
    request = replace(request, languages=("es",))

    def worker(request_path, *args, **kwargs):
        assert json.loads(read_bytes(request_path))["language"] == "es"
        return fake_worker(request_path, *args, **kwargs)

    result = provide(request, store=store, policy=policy, runner=FakeTools(duration=1), worker=worker)
    assert result.status.processing is Processing.SUCCEEDED
    route_plan = next(row for row in records(Path(request.bundle_dir)) if row.kind == "route-plan")
    checks = route_plan.data["routes"][0]["route"]["checks"]
    assert {"dimension": "language", "passed": True, "reason": "undeclared-language"} in checks
    assert all(a.route == "provider-pipeline" for a in store.job_status(result.job_id).attempts)


def test_nonempty_bundle_refuses_before_acquisition_or_cloud(context):
    request, policy, store = context
    directory = Path(request.bundle_dir)
    directory.mkdir()
    (directory / "crash-remnant.bin").write_bytes(b"Example")

    def forbidden(*args, **kwargs):
        pytest.fail("work dispatched into nonempty bundle")

    result = provide(request, store=store, policy=policy, runner=forbidden, http_transport=forbidden)
    assert result.problems[0].code is ErrorCode.PUBLICATION_CONFLICT
    assert list(directory.iterdir()) == [directory / "crash-remnant.bin"]


def test_submit_replay_and_run_are_durable_and_body_free(context, tmp_path):
    request, policy, store = context
    model = install_assets(policy, tmp_path, profile="cpu")
    calls = []

    def worker(*args, **options):
        calls.append(options)
        snapshot = store.job_status(submitted.job_id)
        assert len(snapshot.attempts) == 1 and snapshot.attempts[0].grant is not None
        return fake_worker(*args, **options)

    submitted = submit(request, operation_key="example-key", store=store)
    assert job_status(submitted.job_id, store=store).status.processing is Processing.NOT_RUN
    assert not Path(request.bundle_dir).exists()
    assert submit(request, operation_key="example-key", store=store) == submitted
    result = run(submitted.job_id, store=store, policy=policy, runner=FakeTools(duration=121), worker=worker)
    assert result.status.processing is Processing.SUCCEEDED, result.to_dict()
    assert result.counts["utterances"] == result.counts["words"] == 2
    assert len(calls) == 1 and calls[0]["model_digest"] == model["manifest_digest"]
    assert "native" not in result.to_bytes().decode()
    assert " Example" not in result.to_bytes().decode()
    assert run(submitted.job_id, store=store, worker=lambda *a, **k: pytest.fail("replayed")) == result
    assert provide(request, operation_key="example-key", store=store).receipt == submitted.receipt
    directory = Path(request.bundle_dir)
    assert verify_bundle(directory) == ()
    data = summary(directory)
    assert data["source"]["video_id"] == "example-video" and data["source"]["supplier_asserted"]
    assert data["retained_audio"]["derivation"] == "native"
    assert data["inference"]["model_manifest_digest"] == model["manifest_digest"]
    manifest = EvidenceManifest.from_bytes(read_bytes(directory / "manifest.json"))
    inventory = {a.path: a for a in (*manifest.files, *manifest.records, *manifest.projections)}
    for group in ("source", "acquisition", "retained_audio", "inference", "projection", "status", "coverage"):
        assert data[group]["references"]
        for ref in data[group]["references"]:
            assert ref["path"] in inventory
    assert data["retained_audio"]["file"] is None
    for group in (data["projection"], data["acquisition"]["info_json"]):
        artifact = inventory[group["file"]]
        assert group["sha256"] == str(artifact.sha256) == hashlib.sha256(read_bytes(directory / group["file"])).hexdigest()
    assert data["acquisition"]["info_json"]["sha256"] == hashlib.sha256(read_bytes(Path(request.info_json))).hexdigest()
    assert {k: v for k, v in data["status"].items() if k != "references"} == manifest.status.to_dict()


@pytest.mark.parametrize("codec", ["opus", "aac"])
def test_summary_digests_and_identities_have_direct_evidence(context, tmp_path, codec):
    request, policy, store = context
    install_assets(policy, tmp_path, profile="cpu")
    result = provide(replace(request, retain_source=True), store=store, policy=policy, runner=FakeTools(codec=codec, duration=1), worker=fake_worker)
    assert result.status.processing is Processing.SUCCEEDED
    directory = Path(request.bundle_dir)
    data = summary(directory)
    manifest = EvidenceManifest.from_bytes(read_bytes(directory / "manifest.json"))
    inventory = {a.path: a for a in (*manifest.files, *manifest.records, *manifest.projections)}
    for group_name in ("source", "acquisition", "retained_audio", "inference", "projection", "status", "coverage"):
        group = data[group_name]
        direct = {r["path"]: inventory[r["path"]] for r in group["references"]}
        for digest in copied_digests(group):
            matches = [artifact for artifact in direct.values() if str(artifact.sha256) == digest]
            assert matches, f"{group_name}: copied digest has no direct reference"
            assert all(hashlib.sha256(read_bytes(directory / artifact.path)).hexdigest() == digest for artifact in matches)
        for member in (group, group.get("info_json"), group.get("media")):
            if member and member.get("file"):
                assert member["file"] in direct
    inference_files = {inventory[r["path"]].role: directory / r["path"] for r in data["inference"]["references"]
                       if r["path"].startswith("files/")}
    assert {"model-manifest", "runtime-identity", "worker-output", "worker-request"} <= inference_files.keys()
    model = json.loads(read_bytes(inference_files["model-manifest"]))
    assert data["inference"]["model_repo"] == model["repo"]
    assert data["inference"]["model_revision"] == model["revision"]
    acquisition = json.loads(read_bytes(inference_files["model-acquisition"]))
    assert acquisition == data["inference"]["model_acquisition"]
    assert acquisition["method"] == "supplier-asserted"
    projection_refs = {r["path"] for r in data["projection"]["references"]}
    assert f"projections/{data['projection']['id']}.jsonl" in projection_refs
    assert all(f"records/{data['projection'][key]}.json" in projection_refs for key in ("segmentation_id", "plan_id"))
    summary_record = next(r for r in records(directory) if r.kind == "transcription-summary")
    assert {r.path for r in summary_record.references} == {r["path"] for group in data.values()
                                                        if isinstance(group, dict) for r in group["references"]}
    assert verify_bundle(directory) == ()


def test_remuxed_bitrate_uses_audio_only_probe_with_direct_reference(context):
    request, policy, store = context
    class Tools(FakeTools):
        def __call__(self, argv):
            result = super().__call__(argv)
            if argv[0] == "ffprobe" and argv[1] != "-version":
                probe = json.loads(result.stdout)
                source = argv[-1] == request.source
                if source:
                    probe["streams"].append({"index": 1, "codec_type": "video", "codec_name": "vp9"})
                probe["format"]["bit_rate"] = "900000" if source else "120000"
                result.stdout = json.dumps(probe).encode()
            return result
    result = provide(request, store=store, policy=policy, runner=Tools(duration=1))
    assert result.status.processing is Processing.UNAVAILABLE
    directory = Path(request.bundle_dir)
    data = summary(directory)
    assert data["retained_audio"]["derivation"] == "remux"
    assert data["retained_audio"]["bitrate_kbps"] == 120
    assert data["acquisition"]["media"]["bitrate_kbps"] == 900
    manifest = EvidenceManifest.from_bytes(read_bytes(directory / "manifest.json"))
    probes = {item.path for item in manifest.files if item.role == "ffprobe-observation"}
    assert any(json.loads(read_bytes(directory / ref["path"])).get("format", {}).get("bit_rate") == "120000"
               for ref in data["retained_audio"]["references"] if ref["path"] in probes)
    assert verify_bundle(directory) == ()


@pytest.mark.parametrize("stream_rate,format_rate,expected", [("96000", "112000", 96),
    (None, "112000", 112), ("N/A", "112000", 112), (None, None, None), ("nan", "inf", None)])
def test_native_opus_bitrate_uses_retained_probe_observations(context, stream_rate, format_rate, expected):
    request, policy, store = context

    class Tools(FakeTools):
        def __call__(self, argv):
            result = super().__call__(argv)
            if argv[0] == "ffprobe" and argv[1] != "-version":
                probe = json.loads(result.stdout)
                if stream_rate is not None:
                    probe["streams"][0]["bit_rate"] = stream_rate
                if format_rate is not None:
                    probe["format"]["bit_rate"] = format_rate
                result.stdout = json.dumps(probe).encode()
            return result

    result = provide(request, store=store, policy=policy, runner=Tools(duration=1))
    assert result.status.processing is Processing.UNAVAILABLE
    directory = Path(request.bundle_dir)
    data = summary(directory)
    assert data["retained_audio"]["bitrate_kbps"] == data["acquisition"]["media"]["bitrate_kbps"] == expected
    manifest = EvidenceManifest.from_bytes(read_bytes(directory / "manifest.json"))
    probe_paths = {artifact.path for artifact in manifest.files if artifact.role == "ffprobe-observation"}
    for group_name in ("retained_audio", "acquisition"):
        probes = [ref for ref in data[group_name]["references"] if ref["path"] in probe_paths]
        assert len(probes) == 1


@pytest.mark.parametrize("worker_status,text", [("complete", None), ("complete", "Thanks for watching!"),
                                               ("partial", " Example"), ("interrupted", " Example")])
def test_empty_poor_partial_and_cancelled_results_never_fallback(context, tmp_path, worker_status, text):
    request, policy, store = context
    install_assets(policy, tmp_path, profile="cpu")
    calls = []

    def worker(*args, **kwargs):
        calls.append(1)
        return fake_worker(*args, status=worker_status, text=text, **kwargs)

    result = provide(request, store=store, policy=policy, runner=FakeTools(duration=121), worker=worker)
    assert len(calls) == 1 and not result.data["fallbacks"]
    assert result.status.processing is {"complete": Processing.SUCCEEDED, "partial": Processing.FAILED,
                                        "interrupted": Processing.CANCELLED}[worker_status]
    assert verify_bundle(Path(request.bundle_dir)) == ()
    data = summary(Path(request.bundle_dir))
    if worker_status != "complete":
        assert result.status.result_kind is ResultKind.PARTIAL
        assert data["coverage"]["counts"]["failed"] == 1
        assert data["coverage"]["counts"]["not-attempted"] == 1
        assert data["coverage"]["missing"] == [[0, 121]]


def test_cloud_credentials_unavailable_retains_durable_fallback(context):
    request, policy, store = context
    result = provide(request, store=store, policy=policy, runner=FakeTools(duration=60),
                     worker=lambda *a, **k: pytest.fail("no local engine"))
    assert result.status.processing is Processing.UNAVAILABLE
    assert result.problems[0].code is ErrorCode.CREDENTIAL_UNAVAILABLE
    assert result.problems[0].remaining_capabilities[0].startswith("openai:")
    assert result.data["fallbacks"][0]["to_route"].startswith("openrouter:")
    assert result.data["fallbacks"][0]["reason"]["code"] == "engine-not-installed"
    data = summary(Path(request.bundle_dir))
    assert data["inference"]["route_kind"] == "cloud"
    assert data["inference"]["estimated_cost_usd"] <= .2
    assert data["inference"]["actual_cost_usd"] is None
    assert verify_bundle(Path(request.bundle_dir)) == ()


@pytest.mark.parametrize("as_of,ceiling,code", [("2026-10-05", 0, ErrorCode.COST_CEILING_EXCEEDED),
                                              ("2027-02-01", .2, ErrorCode.COST_UNVERIFIABLE)])
def test_cost_refusals_are_typed(context, as_of, ceiling, code):
    request, policy, store = context
    result = provide(replace(request, max_cost_usd=ceiling), store=store, policy=replace(policy, as_of=as_of),
                     runner=FakeTools(duration=60), worker=lambda *a, **k: pytest.fail("dispatch"))
    assert result.status.processing is Processing.UNAVAILABLE
    assert code in {problem.code for problem in result.problems}
    assert not result.data["fallbacks"]


@pytest.mark.parametrize("reason,expected", [("preflight-unavailable", "preflight-unavailable"),
    ("worker-start-failed", "worker-start-failed"), ("model-not-verified", "model-not-verified"),
    ("runtime-in-use", "worker-start-failed"), ("runtime-lock-invalid", "worker-start-failed"),
    ("runtime-invalid", "worker-start-failed")])
def test_local_unavailability_activates_only_guarded_remaining_routes(context, tmp_path, reason, expected):
    request, policy, store = context
    install_assets(policy, tmp_path, profile="cpu")

    def worker(request_path, output_path, **kwargs):
        if reason == "preflight-unavailable":
            output_path.write_text(json.dumps({"schema": "ai-transcribe-worker-output/1", "record": "terminal",
                                              "status": "partial", "stage": "load", "error": {"message": "example memory failure"}}) + "\n")
            return 3
        raise LocalError(reason, "example availability failure", "local status")

    result = provide(request, store=store, policy=policy, runner=FakeTools(duration=60), worker=worker)
    assert result.status.processing is Processing.UNAVAILABLE
    assert result.data["fallbacks"][0]["reason"]["code"] == expected
    assert summary(Path(request.bundle_dir))["inference"]["fallback_reason"] == expected


def test_explicit_model_does_not_expand_to_cloud_and_request_conflict_is_invalid(context, tmp_path):
    request, policy, store = context
    result = provide(replace(request, engine="faster-whisper", model="large-v3"), store=store,
                     policy=policy, runner=FakeTools(duration=60))
    assert result.status.processing is Processing.UNAVAILABLE and not result.data["fallbacks"]
    submit(request, operation_key="conflict", store=store)
    with pytest.raises(ProviderFailure) as error:
        submit(replace(request, max_cost_usd=.3), operation_key="conflict", store=store)
    assert error.value.problem.code is ErrorCode.OPERATION_KEY_CONFLICT


@pytest.mark.parametrize("missing", [False, True])
def test_result_rechecks_reference_integrity(context, tmp_path, missing):
    request, policy, store = context
    request = replace(request, retain_source=True)
    install_assets(policy, tmp_path, profile="cpu")
    result = provide(request, store=store, policy=policy, runner=FakeTools(duration=1), worker=fake_worker)
    data = summary(Path(request.bundle_dir))
    path = Path(request.bundle_dir) / data["retained_audio"]["file"]
    if missing:
        path.unlink()
    else:
        path.write_bytes(b"corrupt")
    assert job_result(result.job_id, store=store).status.reference_integrity.value == ("missing" if missing else "corrupt")


def test_concurrent_run_starts_one_pipeline(context, tmp_path, monkeypatch):
    request, policy, store = context
    install_assets(policy, tmp_path, profile="cpu")
    submitted = submit(request, store=store)
    original = store.job_status
    barrier, lock = Barrier(2), Lock()
    observations, calls = [], []

    def observe(job_id):
        snapshot = original(job_id)
        with lock:
            observations.append(1)
            first = len(observations) <= 2
        if first:
            barrier.wait(timeout=5)
        return snapshot

    def worker(*args, **kwargs):
        calls.append(1)
        return fake_worker(*args, **kwargs)

    monkeypatch.setattr(store, "job_status", observe)
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(run, submitted.job_id, store=store, policy=policy,
                               runner=FakeTools(duration=1), worker=worker) for _ in range(2)]
        for future in futures:
            future.result(timeout=10)
    assert calls == [1]
    assert len(original(submitted.job_id).attempts) == 1
    assert job_result(submitted.job_id, store=store).status.processing is Processing.SUCCEEDED


def test_wait_false_and_indeterminate_attempt_do_not_dispatch(context):
    request, policy, store = context
    result = provide(request, wait=False, store=store)
    assert result.status.processing is Processing.NOT_RUN and not Path(request.bundle_dir).exists()
    store.register_attempt(result.job_id, route="example", request={})
    observed = run(result.job_id, store=store, worker=lambda *a, **k: pytest.fail("redispatch"))
    assert observed.problems[0].code is ErrorCode.DISPATCH_INDETERMINATE


@pytest.mark.parametrize("age,eligible", [(90, True), (91, False)])
def test_default_price_freshness_boundary(context, monkeypatch, age, eligible):
    from datetime import date, timedelta
    from ai_transcribe import catalog
    from ai_transcribe.cloud import HTTPResponse

    request, policy, store = context
    candidate = catalog.presets.OPENAI_GPT_TRANSCRIBE
    monkeypatch.setattr(catalog, 'PRESETS', {
        'balanced': replace(catalog.PRESETS['balanced'], candidates=(candidate,)),
    })
    as_of = (date.fromisoformat(candidate.price_observed_on) + timedelta(days=age)).isoformat()
    result = provide(request, store=store, policy=replace(policy, as_of=as_of), runner=FakeTools(duration=1),
                     http_transport=lambda _: HTTPResponse(401, b'{}'))
    assert result.status.processing is Processing.UNAVAILABLE
    assert bool(result.data["fallbacks"]) is eligible
    assert (ErrorCode.COST_UNVERIFIABLE in {p.code for p in result.problems}) is not eligible


def test_local_start_failure_cannot_bypass_cost_ceiling(context, tmp_path):
    request, policy, store = context
    install_assets(policy, tmp_path, profile="cpu")

    def worker(*args, **kwargs):
        raise OSError("example launch failure")

    result = provide(replace(request, max_cost_usd=0), store=store, policy=policy,
                     runner=FakeTools(duration=60), worker=worker)
    assert result.status.processing is Processing.UNAVAILABLE and not result.data["fallbacks"]
    assert ErrorCode.COST_CEILING_EXCEEDED in {p.code for p in result.problems}


def test_failure_during_acquisition_has_one_referenced_summary(context):
    request, policy, store = context
    tools = FakeTools()
    tools.failed_tool = "ffprobe"
    result = provide(request, store=store, policy=policy, runner=tools)
    assert result.status.processing is Processing.FAILED
    directory = Path(request.bundle_dir)
    assert verify_bundle(directory) == ()
    data = summary(directory)
    assert data["acquisition"]["acquired_at"] is None
    assert all(data[group]["references"] for group in
               ("source", "acquisition", "retained_audio", "inference", "projection", "status", "coverage"))


def test_cost_estimate_uses_acquired_media_duration(context):
    request, policy, store = context

    class Tools(FakeTools):
        def __call__(self, argv):
            if argv[0] == "ffmpeg" and argv[-1].endswith(".wav"):
                self.duration = 120
            return super().__call__(argv)

    result = provide(request, store=store, policy=policy, runner=Tools(duration=121))
    assert result.data["fallbacks"][0]["estimate"]["duration_seconds"] == 121
    assert summary(Path(request.bundle_dir))["coverage"]["missing"] == [[0, 120]]


FAKE_ENGINE = '''
from dataclasses import dataclass, field
from types import SimpleNamespace
import time
@dataclass
class Word:
    word: str = " Example"
    start: float = 0.25
    end: float = 0.75
@dataclass
class Segment:
    text: str = " Example"
    start: float = 0.25
    end: float = 0.75
    words: list = field(default_factory=lambda: [Word()])
    avg_logprob: float = -0.5
    no_speech_prob: float = 0.1
class WhisperModel:
    def __init__(self, path, device, compute_type, local_files_only, download_root):
        print("example worker diagnostic", flush=True)
        if LOAD_FAIL:
            raise RuntimeError("example load failure")
        assert device == "cpu" and local_files_only
        self.model = SimpleNamespace(device=device, compute_type=compute_type)
        self.feature_extractor = SimpleNamespace(sampling_rate=16000)
    def transcribe(self, audio, **options):
        assert options["vad_filter"] is False
        def segments():
            yield Segment()
            if FAIL:
                raise RuntimeError("example generator failure")
            if PAUSE:
                time.sleep(30)
        return segments(), {"language": "en"}
'''


def subprocess_assets(tmp_path, pause, *, fail=False, load_fail=False):
    env = {**os.environ, **{f"XDG_{key}_HOME": str(tmp_path / key.lower()) for key in ("DATA", "CACHE", "CONFIG", "STATE")}}
    paths = LocalPaths(data=tmp_path / "data" / "ai-transcribe", cache=tmp_path / "cache" / "ai-transcribe",
                       config=tmp_path / "config" / "ai-transcribe")
    root = tmp_path / "model"
    root.mkdir()
    for name, content in {"model.bin": b"example", "config.json": b"{}", "tokenizer.json": b'{"model":{}}',
                          "preprocessor_config.json": b"{}", "vocabulary.json": b"[]"}.items():
        (root / name).write_bytes(content)
    write_json(root / MODEL_MANIFEST, build_manifest(root, repo="example/model", revision="a" * 40))
    import_model(root, paths=paths, name="large-v3")

    def installer(directory, lock, requirements):
        site = directory / "env/lib/python3.12/site-packages"
        site.mkdir(parents=True)
        (site / "faster_whisper.py").write_text(f"PAUSE={pause!r}\nFAIL={fail!r}\nLOAD_FAIL={load_fail!r}\n" + FAKE_ENGINE)
        binary = directory / "env/bin/python"
        binary.parent.mkdir(parents=True)
        bootstrap = f"import sys,runpy;sys.path.insert(0,{str(site)!r});runpy.run_module('ai_transcribe.local.worker',run_name='__main__')"
        binary.write_text("#!/bin/sh\nshift 4\nexec " + shlex.quote(sys.executable) + " -I -B -c " + shlex.quote(bootstrap) + ' "$@"\n')
        binary.chmod(0o700)
        return {"python_path": "env/bin/python", "site_packages": site.relative_to(directory).as_posix(),
                "python_version": lock["python"]["version"], "versions": lock["distributions"]}

    install_runtime("cpu", paths=paths, installer=installer)
    source = tmp_path / "example.wav"
    with wave.open(str(source), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(16000)
        out.writeframes(b"\x00\x00" * 16000)
    info = tmp_path / "info.json"
    info.write_text('{"id":"example-video","title":"Example","extractor_key":"Youtube"}\n')
    return env, source, info


def default_sigint():
    """Reset SIGINT in the child: a background-launched suite passes it down ignored, and Python keeps that."""
    signal.signal(signal.SIGINT, signal.SIG_DFL)


@pytest.mark.parametrize("interrupt,fail,load_fail,expected", [(None, False, False, 0), (None, True, False, 3),
    (None, False, True, 4), (signal.SIGINT, False, False, 130), (signal.SIGTERM, False, False, 130)])
def test_cli_subprocess_acceptance_and_interruption(tmp_path, command_timeout, interrupt, fail, load_fail, expected):
    env, source, info = subprocess_assets(tmp_path, interrupt is not None, fail=fail, load_fail=load_fail)
    directory = tmp_path / "bundle"
    command = [sys.executable, "-m", "ai_transcribe", "provide", str(source), "--bundle-dir", str(directory),
               "--engine", "faster-whisper", "--model", "large-v3", "--info-json", str(info), "--offline", "--json"]
    process = subprocess.Popen(command, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                               preexec_fn=default_sigint)
    try:
        if interrupt:
            deadline = time.monotonic() + command_timeout
            while time.monotonic() < deadline:
                candidates = list(tmp_path.glob(".provider-*/worker-*.jsonl"))
                if candidates and '"record": "segment"' in read_bytes(candidates[0]).decode("utf-8"):
                    process.send_signal(interrupt)
                    break
                if process.poll() is not None:
                    pytest.fail(f"provider exited before worker evidence: {process.communicate()}")
                time.sleep(.02)
            else:
                pytest.fail("provider never reached inference")
        stdout, stderr = process.communicate(timeout=command_timeout)
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()
    assert process.returncode == expected, stderr.decode() + stdout.decode()
    envelope = json.loads(stdout)
    assert envelope["schema"] == "ai-transcribe-provider/1"
    assert envelope["counts"]["utterances"] == envelope["counts"]["words"] == (0 if load_fail else 1)
    assert " Example" not in stdout.decode()
    assert verify_bundle(directory) == ()
    data = summary(directory)
    assert data["source"]["platform"] == "youtube"
    assert data["source"]["extractor_key"] == "Youtube"
    assert data["retained_audio"]["derivation"] == "transcode"
    assert data["projection"]["timing_origins"] == ([] if load_fail else ["engine"])
    assert data["inference"]["device"] == (None if load_fail else "cpu")
    assert any(artifact["role"] == "worker-log" for artifact in envelope["data"]["artifacts"])
    assert envelope["status"]["processing"] == {0: "succeeded", 3: "failed", 4: "unavailable", 130: "cancelled"}[expected]
    status = subprocess.run([sys.executable, "-m", "ai_transcribe", "jobs", "status", envelope["job_id"], "--json"],
                            env=env, capture_output=True, timeout=command_timeout)
    assert json.loads(status.stdout)["status"] == envelope["status"]
    listed = subprocess.run([sys.executable, "-m", "ai_transcribe", "provider", "list", "--json"], env=env,
                            capture_output=True, timeout=command_timeout)
    assert listed.returncode == 0 and json.loads(listed.stdout)["operation"] == "provider list"
    before = read_bytes(directory / "manifest.json")
    conflict = subprocess.run(command, env=env, capture_output=True, timeout=command_timeout)
    assert conflict.returncode == 1
    assert json.loads(conflict.stdout)["problems"][0]["code"] == "publication-conflict"
    assert read_bytes(directory / "manifest.json") == before


def test_cli_invalid_arguments_use_json_envelope(tmp_path, command_timeout):
    command = [sys.executable, "-m", "ai_transcribe", "provide", "example.wav", "--bundle-dir", str(tmp_path / "bundle"),
               "--engine", "faster-whisper", "--json"]
    process = subprocess.run(command, capture_output=True, timeout=command_timeout)
    assert process.returncode == 2
    assert json.loads(process.stdout)["problems"][0]["code"] == "invalid-request"
    assert not (tmp_path / "bundle").exists()


def test_local_worker_receives_merged_tail_in_shared_plan(context, tmp_path):
    request, policy, store = context
    install_assets(policy, tmp_path, profile="cpu")
    cores = []
    def worker(request_path, output_path, **options):
        cores.extend((c["core_start"], c["core_end"]) for c in json.loads(read_bytes(request_path))["chunks"])
        return fake_worker(request_path, output_path, **options)
    result = provide(request, store=store, policy=policy, runner=FakeTools(duration=120.0135), worker=worker)
    assert result.status.processing is Processing.SUCCEEDED
    assert cores == [(0, 60), (60, 120.0135)]
    assert result.counts["utterances"] == 2 and result.counts["coverage"] == 0
    assert summary(Path(request.bundle_dir))["coverage"]["counts"]["classification-unknown"] == 0
    assert verify_bundle(Path(request.bundle_dir)) == ()


def load_failure_worker(message, *, error_type="RuntimeError", error_code=None, stage="load", started=False):
    def worker(request_path, output_path, **options):
        error = {"type": error_type, "message": message}
        if error_code:
            error["code"] = error_code
        rows = [{"record": "start", "requested_device": options["profile"],
                 "requested_compute_type": options["compute_type"]}]
        if started:
            chunk = json.loads(read_bytes(request_path))["chunks"][0]
            rows.extend(({"record": "audio", "sample_rate": 16000},
                {"record": "chunk-start", "chunk": {"id": chunk["id"]}, "bounds": chunk,
                 "sample_start": round(chunk["input_start"] * 16000), "sample_end": round(chunk["input_end"] * 16000)}))
        if stage == "load":
            rows.append({"record": "load-failed", "error": error, "load_wall_seconds": .1})
        rows.append({"record": "terminal", "status": "partial", "stage": stage, "error": error})
        output_path.write_bytes(b"".join(json.dumps({"schema": "ai-transcribe-worker-output/1", **r}).encode() + b"\n" for r in rows))
        return 3
    return worker


@pytest.mark.parametrize("message,error_type", [
    ("CUDA failed with error out of memory", "RuntimeError"),
    ("cuDNN error: CUDNN_STATUS_ALLOC_FAILED", "RuntimeError"),
    ("cuBLAS error: CUBLAS_STATUS_ALLOC_FAILED", "RuntimeError"),
    ("CUDA_ERROR_OUT_OF_MEMORY", "RuntimeError"),
    ("cudaErrorMemoryAllocation", "RuntimeError"),
    ("std::bad_alloc", "RuntimeError"),
    ("CTranslate2 failed to allocate device memory", "RuntimeError"),
    ("Unable to allocate array", "MemoryError"),
])
def test_load_resource_failure_preserves_cause_and_requested_settings(context, tmp_path, message, error_type):
    request, policy, store = context
    install_assets(policy, tmp_path, profile="cuda")
    request = replace(request, engine="faster-whisper", model="large-v3", profile="cuda")
    result = provide(request, store=store, policy=policy, runner=FakeTools(duration=60),
                     worker=load_failure_worker(message, error_type=error_type))
    assert result.status.processing is Processing.UNAVAILABLE
    assert not result.data["fallbacks"]
    problem = next(p for p in result.problems if p.code is ErrorCode.LOCAL_RESOURCES_UNAVAILABLE)
    assert problem.message == message and problem.field == "worker.load"
    assert all(r.arguments["requested_device"] == "cuda" and r.arguments["requested_compute_type"] == "float16"
               for r in problem.recovery)
    assert "local status" not in {r.operation for r in problem.recovery}
    changes = [r.arguments["request_changes"] for r in problem.recovery if r.operation == "submit"]
    assert any(c.get("compute_type") == "int8_float16" for c in changes)
    assert not any(c.get("profile") == "cpu" for c in changes)
    assert any(c.get("preset") == "balanced" and c["max_cost_usd"] == .2 for c in changes)
    action = "free system memory" if error_type == "MemoryError" else "free GPU memory"
    assert any(r.operation == "manual" and r.arguments["action"] == action for r in problem.recovery)
    directory = Path(request.bundle_dir)
    inference = next(r for r in records(directory) if r.kind == "inference")
    for asset in ("runtime_verification", "model_verification"):
        observation = inference.data[asset]
        assert observation["kind"] == "stat-matched-record"
        assert observation["hash_method"] == "sha256"
        assert observation["hashed_at"] <= observation["observed_at"]
    assert inference.data["load_error"]["message"] == message
    assert {key: value for key, value in inference.options.items() if key != "routing_policy"} == {
        "requested_device": "cuda", "requested_compute_type": "float16"}
    assert inference.options["routing_policy"]["fallback"] == {"value": False, "source": "request"}
    assert inference.data["problem"] == problem.to_dict()
    assert summary(directory)["inference"]["device"] is None
    assert summary(directory)["inference"]["compute_type"] is None
    assert verify_bundle(directory) == ()


@pytest.mark.parametrize("code,message", [("model-not-verified", "Model manifest could not be verified"),
    ("engine-not-installed", "Engine installation missing"),
    ("model-not-verified", "Manifest check failed: cannot allocate memory"),
    (None, "CUDA driver library not found")])
def test_load_failures_keep_asset_codes_and_other_causes(context, tmp_path, code, message):
    request, policy, store = context
    install_assets(policy, tmp_path, profile="cuda")
    request = replace(request, engine="faster-whisper", model="large-v3", profile="cuda")
    result = provide(request, store=store, policy=policy, runner=FakeTools(duration=60),
                     worker=load_failure_worker(message, error_code=code))
    assert result.status.processing is Processing.UNAVAILABLE
    problem = result.problems[0]
    assert problem.code is ErrorCode(code) if code else problem.code is ErrorCode.PREFLIGHT_UNAVAILABLE
    assert problem.message == message


@pytest.mark.parametrize("target", ["cuda", "cpu"])
def test_resource_recoveries_are_executable_new_submissions(context, tmp_path, target):
    from test_provider_list import fake_installer
    request, policy, store = context
    model = install_assets(policy, tmp_path, profile="cuda")
    install_runtime("cpu", paths=policy.paths, installer=fake_installer)
    request = replace(request, engine="faster-whisper", model="large-v3", profile="cuda")
    result = provide(request, store=store, policy=policy, runner=FakeTools(duration=60),
                     worker=load_failure_worker("CUDA failed with error out of memory"))
    problem = result.problems[0]
    recovery = next(r for r in problem.recovery if r.operation == "submit" and r.arguments["request_changes"].get("profile") == target)
    assert recovery.arguments["bundle_dir"] == "fresh" and recovery.arguments["operation_key"] == "mint"
    changed = replace(request, **recovery.arguments["request_changes"], bundle_dir=str(tmp_path / "retry-bundle"))
    calls = []
    def worker(*args, **options):
        calls.append(options)
        return fake_worker(*args, **options)
    recovered = provide(changed, store=store, policy=policy, runner=FakeTools(duration=60), worker=worker)
    assert recovered.status.processing is Processing.SUCCEEDED, recovered.to_dict()
    assert recovered.job_id != result.job_id
    assert calls[0]["profile"] == target
    assert calls[0]["compute_type"] == ("int8_float16" if target == "cuda" else "int8")
    assert calls[0]["model_digest"] == model["manifest_digest"]
    assert verify_bundle(Path(changed.bundle_dir)) == ()


def test_new_local_options_preserve_existing_submission_receipts(context):
    request, _, store = context
    legacy = request.to_dict()
    assert "profile" not in legacy and "compute_type" not in legacy
    receipt = store.submit(legacy, operation_key="legacy-receipt")
    assert submit(request, store=store, operation_key="legacy-receipt").receipt == receipt


@pytest.mark.parametrize("changes", [{"profile":"cuda"},
    {"engine":"faster-whisper", "model":"large-v3", "profile":"cpu", "compute_type":"float16"},
    {"engine":"faster-whisper", "model":"large-v3", "compute_type":"int8_float16"},
    {"engine":"openrouter", "model":"microsoft/mai-transcribe-2", "profile":"cuda"}])
def test_invalid_profile_compute_selections_are_typed(context, changes):
    request, _, store = context
    with pytest.raises(ProviderFailure) as error:
        submit({**request.to_dict(), **changes}, store=store)
    assert error.value.problem.code is ErrorCode.INVALID_REQUEST


def test_provider_cli_accepts_local_resource_recovery_options(monkeypatch, capsys):
    from ai_transcribe import provider_cli
    from ai_transcribe.domain import ProviderEnvelope, Status
    calls = []
    def fake_provide(request, **options):
        calls.append(request)
        return ProviderEnvelope("provide", status=Status(Processing.SUCCEEDED))
    monkeypatch.setattr(provider_cli, "provide", fake_provide)
    assert provider_cli.main(["provide", "example.wav", "--bundle-dir", "example-bundle", "--engine", "faster-whisper",
                              "--model", "large-v3", "--profile", "cuda", "--compute-type", "int8_float16", "--json"]) == 0
    assert calls[0].profile == "cuda" and calls[0].compute_type == "int8_float16"
    assert json.loads(capsys.readouterr().out)["operation"] == "provide"


@pytest.mark.parametrize('value,canonical', [('evidence', 'evidence'), ('medical', 'medical'), ('tech', 'technical')])
def test_use_case_cli_entry_points_share_choices_and_canonical_values(monkeypatch, capsys, value, canonical):
    from ai_transcribe import cli, provider_cli
    from ai_transcribe.domain import ProviderEnvelope, Status

    assert cli._parse_args(['example.wav', '--for', value]).for_use_case == canonical
    calls = []

    def fake_provide(request, **options):
        calls.append(request)
        return ProviderEnvelope('provide', status=Status(Processing.SUCCEEDED))

    monkeypatch.setattr(provider_cli, 'provide', fake_provide)
    assert provider_cli.main(['provide', 'example.wav', '--bundle-dir', 'example-bundle',
                              '--for', value, '--json']) == 0
    assert calls[0].use_case == canonical
    capsys.readouterr()


@pytest.mark.parametrize('options,detail', [
    ({'engine': 'openai', 'model': 'gpt-transcribe'}, '--model names another model'),
    ({'engine': 'faster-whisper', 'model': 'large-v3'}, '--model names another model'),
    ({'backend': 'openai'}, '--backend conflicts'), ({'backend': 'local'}, '--backend conflicts'),
    ({'timing': 'segment', 'use_case': 'readable'}, 'gpt-transcribe cannot honor --timestamps'),
    ({'diarization': True, 'use_case': 'readable'}, 'gpt-transcribe cannot honor --diarize'),
    ({'languages': ['en', 'pt'], 'use_case': 'evidence'}, 'scribe-v2 cannot honor --language'),
    ({'keywords': ['TERM']}, 'mai-transcribe-2 cannot honor --keyword'),
    ({'prompt': 'Context'}, 'mai-transcribe-2 cannot honor --prompt'),
])
def test_use_case_refuses_requests_its_designated_model_cannot_serve(options, detail):
    # Rejects a `--for` request that names another model, or reaches acquisition with flags its model cannot honor.
    from ai_transcribe.surface import _request

    with pytest.raises(ProviderFailure) as refused:
        _request({'source': 'example.wav', 'bundle_dir': 'example-bundle', 'use_case': 'tech', **options})
    assert refused.value.problem.code is ErrorCode.INVALID_REQUEST and detail in refused.value.problem.message


def test_use_case_accepts_its_own_model_and_any_preset():
    for options in ({'engine': 'openrouter', 'model': 'microsoft/mai-transcribe-2'}, {'preset': 'cheap'},
                    {'diarization': True}):
        assert ProvideRequest('example.wav', 'example-bundle', use_case='tech', **options).use_case == 'technical'


@pytest.mark.parametrize("offline,allow_cloud", [(True, True), (False, False)])
def test_resource_failure_respects_cloud_recovery_policy(context, tmp_path, offline, allow_cloud):
    request, policy, store = context
    install_assets(policy, tmp_path, profile="cuda")
    request = replace(request, engine="faster-whisper", model="large-v3", profile="cuda",
                      compute_type="int8_float16", offline=offline)
    result = provide(request, store=store, policy=replace(policy, allow_cloud=allow_cloud),
                     runner=FakeTools(duration=60), worker=load_failure_worker("CUDA failed with error out of memory"))
    problem = result.problems[0]
    assert problem.code is ErrorCode.LOCAL_RESOURCES_UNAVAILABLE
    assert all(r.arguments["requested_compute_type"] == "int8_float16" for r in problem.recovery)
    assert not any(r.operation == "submit" for r in problem.recovery)
    assert problem.recovery[0].operation == "manual"


def test_cpu_resource_failure_requests_system_memory_recovery(context, tmp_path):
    request, policy, store = context
    install_assets(policy, tmp_path, profile="cpu")
    request = replace(request, engine="faster-whisper", model="large-v3", profile="cpu", offline=True)
    result = provide(request, store=store, policy=policy, runner=FakeTools(duration=60),
                     worker=load_failure_worker("Unable to allocate array", error_type="MemoryError"))
    problem = result.problems[0]
    assert problem.code is ErrorCode.LOCAL_RESOURCES_UNAVAILABLE
    assert problem.recovery[0].arguments["action"] == "free system memory"
    assert problem.recovery[0].arguments["requested_device"] == "cpu"
    assert problem.recovery[0].arguments["requested_compute_type"] == "int8"


def test_native_load_error_takes_precedence_over_generic_terminal_message(context, tmp_path):
    request, policy, store = context
    install_assets(policy, tmp_path, profile="cuda")
    request = replace(request, engine="faster-whisper", model="large-v3", profile="cuda")
    raw_worker = load_failure_worker("CUDA failed with error out of memory")
    def worker(request_path, output_path, **options):
        code = raw_worker(request_path, output_path, **options)
        rows = [json.loads(line) for line in read_bytes(output_path).splitlines()]
        rows[-1]["error"] = {"message":"Model load failed"}
        output_path.write_bytes(b"".join(json.dumps(r).encode() + b"\n" for r in rows))
        return code
    result = provide(request, store=store, policy=policy, runner=FakeTools(duration=60), worker=worker)
    assert result.problems[0].code is ErrorCode.LOCAL_RESOURCES_UNAVAILABLE
    assert result.problems[0].message == "CUDA failed with error out of memory"


def test_provide_and_job_result_under_symlinked_ancestor(context, tmp_path):
    from ai_transcribe.cloud import HTTPResponse
    from ai_transcribe.cli import main

    request, policy, store = context
    alias = tmp_path / "alias"
    alias.symlink_to(tmp_path, target_is_directory=True)
    request = replace(request, source=str(alias / "example.webm"), info_json=str(alias / "example.info.json"),
                      bundle_dir=str(alias / "bundle"), engine="openai", model="gpt-transcribe")
    result = provide(request, store=store, policy=policy, runner=FakeTools(duration=2),
                     http_transport=lambda payload: HTTPResponse(200, b'{"text":"Example"}'))
    assert result.status.processing is Processing.SUCCEEDED, result.to_dict()
    assert job_result(result.job_id, store=store).status.processing is Processing.SUCCEEDED
    directory = Path(request.bundle_dir)
    assert verify_bundle(directory) == ()
    assert summary(directory)["source"]["title"] == "Example"
    assert main(["evidence", "verify", str(directory)]) == 0


@pytest.mark.parametrize("failure", ["before", "after-member", "diagnostic"])
def test_compression_failure_keeps_valid_job_successful(context, monkeypatch, caplog, failure):
    from ai_transcribe import _archive as archive
    from ai_transcribe.cloud import HTTPResponse
    from ai_transcribe.domain import Sha256

    request, policy, store = context
    request = replace(request, engine="openai", model="gpt-transcribe")
    def interrupted(parent, root, manifest):
        if failure == "after-member":
            folder = os.open("records", os.O_RDONLY | os.O_DIRECTORY, dir_fd=root)
            try:
                archive.compress_member(parent, folder, Path(manifest.records[0].path).name)
            finally:
                os.close(folder)
        raise OSError("Example compression interruption")
    monkeypatch.setattr(archive, "compress_closure", interrupted)
    if failure == "diagnostic":
        real = archive.disk.publish_chunks
        def fail_report(staging, destination, name, chunks):
            if name(Sha256.of(b"" )).endswith(".compression.json"):
                raise OSError("Example diagnostic storage failure")
            return real(staging, destination, name, chunks)
        monkeypatch.setattr(archive.disk, "publish_chunks", fail_report)
    result = provide(request, store=store, policy=policy, runner=FakeTools(duration=2),
                     http_transport=lambda payload: HTTPResponse(200, b'{"text":"Example"}'))
    assert result.status.processing is Processing.SUCCEEDED, result.to_dict()
    assert not result.problems and verify_bundle(Path(request.bundle_dir)) == ()
    assert not store.job_status(result.job_id).problems
    assert job_result(result.job_id, store=store).status.processing is Processing.SUCCEEDED
    assert "Bundle compression deferred" in caplog.text
    report = Path(request.bundle_dir).with_name("bundle.compression.json")
    if failure == "diagnostic":
        assert not report.exists() and "diagnostic could not be stored" in caplog.text
    else:
        record = json.loads(report.read_bytes())
        assert record["event"] == "compression-deferred"
        assert record["manifest_sha256"] == str(Sha256.of(read_bytes(Path(request.bundle_dir) / "manifest.json")))
