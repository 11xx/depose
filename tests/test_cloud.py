import base64
import json
from dataclasses import replace
from pathlib import Path

import httpx
import pytest

from ai_transcribe.evidence import read_bytes
from ai_transcribe.cloud import HTTPResponse, RESPONSE_MAX_BYTES
from ai_transcribe.domain import EvidenceManifest, ErrorCode, Processing, Sha256, json_bytes
from ai_transcribe.evidence import verify_bundle
from ai_transcribe.jobs import AttemptState, DispatchGrant
from ai_transcribe.provider import provide, run
from test_media_stages import FakeTools
from test_provider_surface import context, records, summary


def cloud_request(request, model="gpt-transcribe"):
    return replace(request, engine="openai", model=model)


def test_openai_exact_payload_grant_response_and_summary(context):
    request, policy, store = context
    request = cloud_request(request)
    body = b'{ "text": "Example", "model": "reported-example", "usage": {"cost":0.001, "seconds":1} }\n'
    calls = []

    class Authority:
        def authorize(self, attempt):
            saved = store.job_status(attempt.job_id).attempts[-1]
            assert saved == attempt and saved.grant is None
            calls.append(("grant", attempt.id))
            return DispatchGrant(attempt.id, "example", "example-grant")

    def transport(payload):
        child = store.job_status(job_id).attempts[-1]
        assert child.grant is not None and child.parent_id is not None
        assert "payload_base64" not in child.request
        assert child.request["payload_bytes"] == len(payload.body)
        from ai_transcribe.request_payload import assemble
        saved = json.loads(read_bytes(Path(request.bundle_dir) / child.request["payload_artifact"]["path"]))
        audio = payload.body.split(b'filename="audio.m4a"', 1)[1].split(b"\r\n\r\n", 1)[1].rsplit(b"\r\n--", 1)[0]
        assert assemble(saved, audio) == payload.body
        assert child.request["payload_sha256"] == str(Sha256.of(payload.body))
        assert child.request_sha256 == Sha256.of(json_bytes(child.request))
        assert b'Authorization' not in payload.body and "Authorization" not in child.request["headers"]
        assert b'name="model"\r\n\r\ngpt-transcribe' in payload.body
        calls.append(("http", child.id))
        return HTTPResponse(200, body)

    submitted = provide(request, wait=False, store=store)
    job_id = submitted.job_id
    result = run(job_id, store=store, policy=policy, runner=FakeTools(duration=1),
                 authority=Authority(), http_transport=transport)
    assert result.status.processing is Processing.SUCCEEDED, result.to_dict()
    assert [c[0] for c in calls] == ["grant", "grant", "http"]
    assert calls[1][1] == calls[2][1]
    directory = Path(request.bundle_dir)
    native = next(r for r in records(directory) if r.kind == "cloud-request")
    assert read_bytes(directory / native.data["response"]["path"]) == body
    assert native.data["requested_model"] == "gpt-transcribe"
    assert native.data["reported_model"] == "reported-example"
    assert native.data["provider_reported_cost_usd"] == .001
    data = summary(directory)
    assert data["inference"]["actual_cost_usd"] == .001
    assert data["inference"]["route_kind"] == "cloud" and data["inference"]["fallback_reason"] is None
    assert data["projection"]["timing_origins"] == ["chunk-only"]
    assert verify_bundle(directory) == ()
    assert run(job_id, store=store, http_transport=lambda r: pytest.fail("replayed")) == result


@pytest.mark.parametrize("backend", ["openai", "openrouter"])
@pytest.mark.parametrize("status", [400, 401, 404, 413, 422, 500, 503])
def test_http_error_bodies_are_retained_verbatim(context, status, backend):
    request, policy, store = context
    request = cloud_request(request) if backend == "openai" else replace(
        request, engine="openrouter", model="microsoft/mai-transcribe-2")
    body = b'  <error>Example upstream failure\x00\xff</error>\n'
    result = provide(request, store=store, policy=policy, runner=FakeTools(duration=1),
                     http_transport=lambda r: HTTPResponse(status, body))
    assert result.status.processing is (Processing.UNAVAILABLE if status in (401, 404, 500, 503) else Processing.FAILED)
    directory = Path(request.bundle_dir)
    native = next(r for r in records(directory) if r.kind == "cloud-request")
    if status == 401:  # an authentication failure's body is never retained
        assert native.data["response"] is None and native.data["response_withheld"] == "credential"
        assert native.data["response_bytes"] == len(body)
    else:
        assert read_bytes(directory / native.data["response"]["path"]) == body
    assert store.job_status(result.job_id).attempts[-1].state is AttemptState.COMPLETED
    assert verify_bundle(directory) == ()


def test_timeout_retains_indeterminate_attempt_and_never_resends(context):
    request, policy, store = context
    calls = []
    def timeout(payload):
        calls.append(payload)
        raise httpx.ReadTimeout("Example timeout")
    result = provide(cloud_request(request), store=store, policy=policy, runner=FakeTools(duration=121), http_transport=timeout)
    assert result.status.processing is Processing.FAILED
    snapshot = store.job_status(result.job_id)
    assert len(snapshot.attempts) == 2 and snapshot.attempts[-1].state is AttemptState.INDETERMINATE
    assert ErrorCode.DISPATCH_INDETERMINATE in {p.code for p in result.problems}
    run(result.job_id, store=store, http_transport=timeout)
    assert len(calls) == 1
    assert verify_bundle(Path(request.bundle_dir)) == ()


@pytest.mark.parametrize("interrupted", [False, True])
def test_bounded_or_interrupted_response_declares_gap(context, interrupted):
    request, policy, store = context
    body = b'x' * (RESPONSE_MAX_BYTES + 5) if not interrupted else b'{"text":"torn'
    result = provide(cloud_request(request), store=store, policy=policy, runner=FakeTools(duration=1),
                     http_transport=lambda r: HTTPResponse(200, body, interrupted=interrupted))
    assert result.status.processing is Processing.FAILED
    assert result.status.reference_integrity.value == "missing"
    directory = Path(request.bundle_dir)
    native = next(r for r in records(directory) if r.kind == "cloud-request")
    assert read_bytes(directory / native.data["response"]["path"]) == body[:RESPONSE_MAX_BYTES]
    assert native.data["response_interrupted"] is interrupted
    assert verify_bundle(directory) == ()


@pytest.mark.parametrize("native,origin,words", [
    ({"text":"Example", "segments":[{"text":"Example", "start":.25,"end":.75,"speaker":"A"}]}, "engine", 0),
    ({"text":"Example", "words":[{"word":"Example", "start":.25,"end":.75}]}, "engine", 1),
    ({"text":"Example"}, "chunk-only", 0),
    ({"text":""}, None, 0),
])
def test_cloud_projection_preserves_available_timing(context, native, origin, words):
    request, policy, store = context
    request = cloud_request(request, "whisper-1")
    tools = FakeTools(duration=1)
    tools.decode_offset = 4
    result = provide(request, store=store, policy=policy, runner=tools,
                     http_transport=lambda r: HTTPResponse(200, json.dumps(native).encode()))
    assert result.status.processing is Processing.SUCCEEDED
    assert result.counts["words"] == words
    directory = Path(request.bundle_dir)
    data = summary(directory)
    assert data["projection"]["timing_origins"] == ([origin] if origin else [])
    rows = [json.loads(line) for line in read_bytes(directory / data["projection"]["file"]).splitlines()]
    if origin:
        utterance = next(r for r in rows if r["kind"] == "utterance")
        assert utterance["start"] == (4.25 if origin == "engine" else 4)
        assert utterance["speaker"] is None
    assert verify_bundle(directory) == ()


def test_remote_authority_denial_sends_nothing(context):
    from ai_transcribe.domain import Problem, ProviderFailure
    request, policy, store = context
    class Authority:
        def authorize(self, attempt):
            if attempt.parent_id:
                raise ProviderFailure(Problem.make(ErrorCode.AUTHORITY_MISSING, "Example denied", arguments={"authority":"dispatch"}))
            return DispatchGrant(attempt.id, "example", "example-grant")
    result = provide(cloud_request(request), store=store, policy=policy, runner=FakeTools(duration=1),
                     authority=Authority(), http_transport=lambda r: pytest.fail("unauthorized"))
    assert result.status.processing is Processing.UNAVAILABLE
    assert store.job_status(result.job_id).attempts[-1].state is AttemptState.DENIED


@pytest.mark.parametrize("change,code", [("stale", ErrorCode.COST_UNVERIFIABLE),
                                       ("missing", ErrorCode.COST_UNVERIFIABLE),
                                       ("ceiling", ErrorCode.COST_CEILING_EXCEEDED)])
def test_price_is_rechecked_before_each_request(context, monkeypatch, change, code):
    from ai_transcribe import catalog
    request, policy, store = context
    original = catalog.cloud_candidates
    calls = []
    def transport(payload):
        calls.append(payload)
        if change == "stale":
            monkeypatch.setattr(catalog, "cloud_candidates", lambda: tuple(
                replace(c, price_observed_on="2020-01-01") if c.backend == "openai" and c.model == "gpt-transcribe" else c
                for c in original()))
        else:
            rate = None if change == "missing" else 1000
            monkeypatch.setattr(catalog, "cloud_candidates", lambda: tuple(
                replace(c, usd_per_1000min=rate) if c.backend == "openai" and c.model == "gpt-transcribe" else c
                for c in original()))
        return HTTPResponse(200, b'{"text":"Example"}')
    result = provide(cloud_request(request), store=store, policy=policy, runner=FakeTools(duration=121), http_transport=transport)
    assert len(calls) == 1
    assert code in {p.code for p in result.problems}
    assert result.status.processing is Processing.UNAVAILABLE
    assert result.status.result_kind.value == "partial"
    assert verify_bundle(Path(request.bundle_dir)) == ()


class TransportTools(FakeTools):
    def __call__(self, argv):
        if argv[0] == "ffmpeg" and "-af" in argv and argv[argv.index("-af") + 1].startswith("atrim="):
            import re
            import subprocess
            import wave
            self.argv.append(argv)
            start, end = map(int, re.search(r'start_sample=(\d+):end_sample=(\d+)', argv[argv.index("-af") + 1]).groups())
            output = Path(argv[-1])
            if output.suffix == ".wav":
                with wave.open(argv[argv.index("-i") + 1], "rb") as source:
                    source.setpos(start)
                    audio = source.readframes(end - start)
                with wave.open(str(output), "wb") as target:
                    target.setnchannels(1)
                    target.setsampwidth(2)
                    target.setframerate(16000)
                    target.writeframes(audio)
            else:
                output.write_bytes(f"encoded {start}:{end}".encode())
            return subprocess.CompletedProcess(argv, 0, b"", b"example transport log")
        return super().__call__(argv)


@pytest.mark.parametrize("model,extension,cap", [
    ("microsoft/mai-transcribe-2", "ogg", 10 * 1024 * 1024),
    ("mistralai/voxtral-small-24b-2507-stt", "ogg", 10 * 1024 * 1024),
    ("assemblyai/universal-3-5-pro", "wav", 7 * 1024 * 1024 // 2),
    ("meta/muse-voice-transcribe-1.0", "wav", 10 * 1024 * 1024),
])
def test_openrouter_uses_measured_catalog_contract(context, model, extension, cap):
    request, policy, store = context
    request = replace(request, engine="openrouter", model=model)
    calls = []
    def transport(payload):
        data = json.loads(payload.body)
        assert payload.backend == "openrouter" and payload.content_type == "application/json"
        assert set(data) == {"model", "input_audio", "temperature"} | (
            {"response_format", "timestamp_granularities", "provider"} if model == "microsoft/mai-transcribe-2" else set())
        assert data["model"] == model and data["temperature"] == 0
        assert data["input_audio"]["format"] == extension
        assert len(base64.b64decode(data["input_audio"]["data"])) <= cap
        calls.append(payload)
        return HTTPResponse(200, b'{"text":"Example", "model":"reported-model", "usage":{"cost":0.003}}\n')
    tools = TransportTools(duration=62)
    result = provide(request, store=store, policy=policy, runner=tools, http_transport=transport)
    assert result.status.processing is Processing.SUCCEEDED, result.to_dict()
    assert len(calls) == 2
    directory = Path(request.bundle_dir)
    data = summary(directory)
    assert data["inference"]["actual_cost_usd"] == .006
    assert data["projection"]["timing_origins"] == ["chunk-only"]
    plan_record = next(r for r in records(directory) if r.kind == "transport-plan")
    assert all(a["max_upload_bytes"] == cap and a["format"] == extension for a in plan_record.data["adaptations"])
    assert all("-f" not in argv and "asetpts=PTS-STARTPTS" in argv[argv.index("-af") + 1]
               for argv in tools.argv if "-af" in argv and "atrim=" in argv[argv.index("-af") + 1])
    assert verify_bundle(directory) == ()


def test_upload_subdivision_retains_parent_intervals_and_projection_lineage(context, monkeypatch):
    from ai_transcribe import catalog
    request, policy, store = context
    model = "assemblyai/universal-3-5-pro"
    original = catalog.cloud_candidates
    monkeypatch.setattr(catalog, "cloud_candidates", lambda: tuple(replace(c,
        media_policy=replace(c.media_policy, max_chunk_bytes=70000)) if c.model == model else c for c in original()))
    calls = []
    def transport(payload):
        calls.append(json.loads(payload.body))
        return HTTPResponse(200, b'{"text":"Example", "words":[{"word":"Example", "start":0.1,"end":0.2}]}')
    result = provide(replace(request, engine="openrouter", model=model), store=store, policy=policy,
                     runner=TransportTools(duration=4), http_transport=transport)
    assert result.status.processing is Processing.SUCCEEDED, result.to_dict()
    assert len(calls) == 2 and result.counts["words"] == 0
    directory = Path(request.bundle_dir)
    plan_record = next(r for r in records(directory) if r.kind == "transport-plan")
    plan = plan_record.data["plan"]
    assert [(c["core_start"], c["core_end"]) for c in plan["chunks"]] == [(0, 2), (2, 4)]
    assert plan["parents"][0]["id"] == "chunk-1"
    assert plan_record.data["rejected_adaptations"][0]["bytes"] > 70000
    assert all(c["parent_id"] == "chunk-1" for c in plan["chunks"])
    assert summary(directory)["projection"]["plan_id"] == plan["id"]
    assert all(len(base64.b64decode(c["input_audio"]["data"])) <= 70000 for c in calls)
    assert verify_bundle(directory) == ()


@pytest.mark.parametrize("reason", ["engine-not-installed", "model-not-verified", "preflight-unavailable", "worker-start-failed"])
def test_local_unavailability_executes_cloud_and_fills_summary(context, tmp_path, reason):
    from test_provider_list import install_assets
    from ai_transcribe.local.assets import LocalError
    request, policy, store = context
    if reason != "engine-not-installed":
        model = install_assets(policy, tmp_path, profile="cpu")
        if reason == "model-not-verified":
            from ai_transcribe.local.runtime import install_runtime
            from test_provider_list import fake_installer
            install_runtime("cuda", paths=policy.paths, installer=fake_installer)
            (policy.paths.models / model["manifest_digest"] / "model.bin").write_bytes(b"corrupt")
    def worker(*args, **kwargs):
        raise LocalError(reason, "example unavailable", "local status")
    calls = []
    def transport(payload):
        calls.append(json.loads(payload.body)["model"])
        return HTTPResponse(200, b'{"text":"Example", "usage":{"cost":0.001}}')
    result = provide(request, store=store, policy=policy, runner=TransportTools(duration=60), worker=worker, http_transport=transport)
    assert result.status.processing is Processing.SUCCEEDED, result.to_dict()
    assert calls == ["microsoft/mai-transcribe-2"]
    data = summary(Path(request.bundle_dir))
    assert data["inference"]["route_kind"] == "cloud" and data["inference"]["fallback_reason"] == reason
    assert data["inference"]["estimated_cost_usd"] == pytest.approx(.1 / 60)
    assert data["inference"]["actual_cost_usd"] == .001
    assert result.data["fallbacks"][0]["reason"]["code"] == reason
    assert verify_bundle(Path(request.bundle_dir)) == ()


@pytest.mark.parametrize("status,expected_calls,processing", [(404, 2, Processing.SUCCEEDED),
    (500, 2, Processing.SUCCEEDED), (200, 1, Processing.SUCCEEDED), (None, 1, Processing.FAILED)])
def test_cloud_fallback_order_and_terminal_results(context, status, expected_calls, processing):
    request, policy, store = context
    calls = []
    def transport(payload):
        calls.append(json.loads(payload.body)["model"])
        if status is None:
            raise httpx.ReadTimeout("example timeout")
        return HTTPResponse(status if len(calls) == 1 else 200,
                            b'{"error":{}, "usage":{"cost":0}}' if status == 500 and len(calls) == 1 else b'{"text":"", "usage":{"cost":0}}')
    result = provide(request, store=store, policy=policy, runner=TransportTools(duration=60), http_transport=transport)
    assert result.status.processing is processing, result.to_dict()
    expected = ["microsoft/mai-transcribe-2", "microsoft/mai-transcribe-2" if status == 500
                else "mistralai/voxtral-mini-transcribe"]
    assert calls == expected[:expected_calls]
    assert summary(Path(request.bundle_dir))["inference"]["fallback_reason"] == "engine-not-installed"
    if status in (404, 500):
        assert not result.problems
        assert len(result.data["fallbacks"]) == (1 if status == 500 else 2)
    if status is None:
        run(result.job_id, store=store, http_transport=transport)
        assert len(calls) == 1


def test_404_after_success_does_not_restart_another_route(context):
    request, policy, store = context
    calls = []
    def transport(payload):
        calls.append(json.loads(payload.body)["model"])
        return HTTPResponse(200 if len(calls) == 1 else 404, b'{"text":"Example"}')
    result = provide(request, store=store, policy=policy, runner=TransportTools(duration=121), http_transport=transport)
    assert result.status.processing is Processing.FAILED
    assert calls == ["microsoft/mai-transcribe-2"] * 2
    assert len(result.data["fallbacks"]) == 1
    assert result.counts["utterances"] == 1


def test_cumulative_ceiling_cannot_be_reset_by_fallback(context):
    request, policy, store = context
    calls = []
    def transport(payload):
        calls.append(payload)
        return HTTPResponse(404, b'{"error":{"message":"unavailable"}}')
    result = provide(replace(request, max_cost_usd=.003), store=store, policy=policy,
                     runner=TransportTools(duration=60), http_transport=transport)
    assert len(calls) == 1
    assert ErrorCode.COST_CEILING_EXCEEDED in {p.code for p in result.problems}
    problem = next(p for p in result.problems if p.code is ErrorCode.COST_CEILING_EXCEEDED)
    assert "--max-cost" in problem.message and problem.recovery[0].arguments["committed_usd"] == pytest.approx(.1 / 60)


def test_cloud_word_ownership_keeps_token_separation(context):
    request, policy, store = context
    calls = []
    def transport(payload):
        calls.append(payload)
        raw = {"text":"Before Example Next", "words":[
            {"word":"Before", "start":0, "end":.5},
            {"word":"Example", "start":1.1, "end":1.4},
            {"word":"Next", "start":1.5, "end":1.8}]}
        return HTTPResponse(200, json.dumps(raw).encode())
    result = provide(cloud_request(request, "whisper-1"), store=store, policy=policy,
                     runner=TransportTools(duration=62), http_transport=transport)
    data = summary(Path(request.bundle_dir))
    rows = [json.loads(line) for line in read_bytes(Path(request.bundle_dir) / data["projection"]["file"]).splitlines()]
    utterances = [r for r in rows if r["kind"] == "utterance"]
    assert utterances[1]["text"] == "Example Next"
    assert utterances[1]["start"] == 60.1


@pytest.mark.parametrize("as_of,ceiling,code", [("2026-10-05", 0, ErrorCode.COST_CEILING_EXCEEDED),
                                              ("2027-02-01", .2, ErrorCode.COST_UNVERIFIABLE)])
def test_cost_policy_refuses_without_any_http_request(context, as_of, ceiling, code):
    request, policy, store = context
    result = provide(replace(request, max_cost_usd=ceiling), store=store, policy=replace(policy, as_of=as_of),
                     runner=TransportTools(duration=60), http_transport=lambda r: pytest.fail("cost refusal dispatched"))
    assert result.status.processing is Processing.UNAVAILABLE
    assert code in {p.code for p in result.problems}
    assert len(store.job_status(result.job_id).attempts) == 1


def test_reported_cost_and_padding_guard_later_requests(context):
    request, policy, store = context
    calls = []
    def transport(payload):
        calls.append(payload)
        return HTTPResponse(200, b'{"text":"Example", "usage":{"cost":0.2}}')
    result = provide(request, store=store, policy=policy, runner=TransportTools(duration=121), http_transport=transport)
    assert len(calls) == 1
    assert ErrorCode.COST_CEILING_EXCEEDED in {p.code for p in result.problems}
    assert summary(Path(request.bundle_dir))["inference"]["actual_cost_usd"] == .2


def test_interruption_keeps_partial_cloud_output_and_indeterminate_dispatch(context):
    request, policy, store = context
    calls = []
    def transport(payload):
        calls.append(payload)
        if len(calls) == 2:
            raise KeyboardInterrupt
        return HTTPResponse(200, b'{"text":"Example"}')
    result = provide(request, store=store, policy=policy, runner=TransportTools(duration=121), http_transport=transport)
    assert result.status.processing is Processing.CANCELLED
    assert result.counts["utterances"] == 1
    assert store.job_status(result.job_id).attempts[-1].state is AttemptState.INDETERMINATE
    run(result.job_id, store=store, http_transport=transport)
    assert len(calls) == 2
    assert verify_bundle(Path(request.bundle_dir)) == ()


def test_fallback_crosses_backends_using_the_same_shared_plan(context):
    request, policy, store = context
    calls = []
    def transport(payload):
        model = json.loads(payload.body)["model"] if payload.backend == "openrouter" else "gpt-transcribe"
        calls.append((payload.backend, model))
        return HTTPResponse(404, b'{"error":"unavailable", "usage":{"cost":0}}') if len(calls) < 3 else HTTPResponse(
            200, b'{"text":"Example", "usage":{"cost":0.001}}')
    result = provide(request, store=store, policy=policy, runner=TransportTools(duration=60), http_transport=transport)
    assert result.status.processing is Processing.SUCCEEDED, result.to_dict()
    assert calls == [("openrouter", "microsoft/mai-transcribe-2"),
                     ("openrouter", "mistralai/voxtral-mini-transcribe"), ("openai", "gpt-transcribe")]
    directory = Path(request.bundle_dir)
    plans = [r for r in records(directory) if r.kind == "transport-plan"]
    assert len({r.options["source_plan_id"] for r in plans}) == 1
    assert summary(directory)["inference"]["actual_cost_usd"] is None
    outcome = next(r.data for r in records(directory) if r.kind == "provider-outcome")
    assert outcome["confirmed_cost_usd"] == .001
    assert outcome["no_generation_created_unconfirmed_count"] == 2
    assert not result.problems and verify_bundle(directory) == ()


@pytest.mark.parametrize("backend,model,extension", [("openai", "whisper-1", "m4a"),
    ("openrouter", "microsoft/mai-transcribe-2", "ogg"),
    ("openrouter", "assemblyai/universal-3-5-pro", "wav")])
def test_real_ffmpeg_transports_reference_intervals_with_fake_http(context, tmp_path, command_timeout, backend, model,
                                                                    extension):
    import shutil
    import subprocess
    import wave
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("ffmpeg and ffprobe required")
    request, policy, store = context
    source = tmp_path / "source.wav"
    with wave.open(str(source), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(16000)
        out.writeframes(b"\x00\x00" * 32000)
    request = replace(request, source=str(source), engine=backend, model=model)
    payloads = []
    def transport(request):
        payloads.append(request)
        return HTTPResponse(200, b'{"text":"Example"}')
    result = provide(request, store=store, policy=policy, http_transport=transport)
    assert result.status.processing is Processing.SUCCEEDED, result.to_dict()
    directory = Path(request.bundle_dir)
    plan = next(r for r in records(directory) if r.kind == "transport-plan")
    adaptation = plan.data["adaptations"][0]
    assert adaptation["format"] == extension
    assert "audio" not in adaptation
    assert not any(a.role == "cloud-input" for a in EvidenceManifest.from_bytes(read_bytes(directory / "manifest.json")).files)
    if backend == "openrouter":
        audio = base64.b64decode(json.loads(payloads[0].body)["input_audio"]["data"])
    else:
        audio = payloads[0].body.split(b'filename="audio.' + extension.encode() + b'"\r\n', 1)[1].split(b"\r\n\r\n", 1)[1].rsplit(b"\r\n--", 1)[0]
    assert str(Sha256.of(audio)) == adaptation["audio_sha256"]
    assert len(audio) == adaptation["bytes"]
    encoded = tmp_path / f"uploaded.{extension}"
    encoded.write_bytes(audio)
    probe = json.loads(subprocess.run(["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(encoded)],
                                     capture_output=True, check=True, timeout=command_timeout).stdout)
    assert abs(float(probe["format"]["duration"]) - 2) < .1
    assert float(probe["format"].get("start_time", 0)) == 0
    assert probe["streams"][0]["codec_name"] == adaptation["codec"]
    preparation = next(r for r in records(directory) if r.kind == "preparation")
    from ai_transcribe.custody import reference_audio
    work = tmp_path / "regenerated-reference"
    work.mkdir()
    reference = reference_audio(directory, EvidenceManifest.from_bytes(read_bytes(directory / "manifest.json")),
                                records(directory), preparation, work)
    assert str(Sha256.of(read_bytes(reference))) == preparation.data["output"]["sha256"]
    regenerated = tmp_path / f"regenerated.{extension}"
    subprocess.run(["ffmpeg", "-v", "error", "-i", str(reference), "-map", "0:a:0", "-vn",
                    "-map_metadata", "-1", "-af", adaptation["filters"], "-bitexact", "-flags:a", "+bitexact",
                    *adaptation["codec_args"], str(regenerated)], check=True, timeout=command_timeout)
    assert read_bytes(regenerated) == audio
    from ai_transcribe.request_payload import reconstruct_request, reconstruct_snapshot
    manifest = EvidenceManifest.from_bytes(read_bytes(directory / "manifest.json"))
    artifact = next(a for a in manifest.files if a.role == "http-request-recipe")
    assert reconstruct_request(directory, artifact.path) == payloads[0].body
    child = next(a for a in store.job_status(result.job_id).attempts if a.parent_id is not None)
    assert reconstruct_snapshot(directory, child.request) == payloads[0].body
    assert verify_bundle(directory) == ()


def test_cloud_does_not_dispatch_a_final_sliver(context):
    request, policy, store = context
    request = replace(request, engine="openrouter", model="openai/whisper-large-v3-turbo", max_cost_usd=.01)
    intervals = []
    def transport(payload):
        attempt = store.job_status(job_id).attempts[-1]
        interval = attempt.request["chunk"]
        assert interval["core_end"] - interval["core_start"] >= 2
        intervals.append((interval["core_start"], interval["core_end"]))
        return HTTPResponse(200, b'{"text":"Example"}')
    submitted = provide(request, wait=False, store=store)
    job_id = submitted.job_id
    result = run(job_id, store=store, policy=policy, runner=TransportTools(duration=120.0135), http_transport=transport)
    assert result.status.processing is Processing.SUCCEEDED, result.to_dict()
    assert intervals == [(0, 60), (60, 120.0135)]
    assert result.counts["coverage"] == 0
    assert len(store.job_status(job_id).attempts) == 3
    directory = Path(request.bundle_dir)
    segmentation = next(r for r in records(directory) if r.kind == "segmentation")
    assert [(r["start"], r["end"]) for r in segmentation.data["speech_map"]["regions"]] == intervals
    assert summary(directory)["coverage"]["missing"] == []
    assert verify_bundle(directory) == ()


def test_transport_balances_three_children_above_the_minimum(context, monkeypatch):
    from ai_transcribe import catalog
    request, policy, store = context
    model = "assemblyai/universal-3-5-pro"
    original = catalog.cloud_candidates
    monkeypatch.setattr(catalog, "cloud_candidates", lambda: tuple(replace(c,
        media_policy=replace(c.media_policy, max_chunk_bytes=70000)) if c.model == model else c for c in original()))
    intervals = []
    def transport(payload):
        attempt = store.job_status(job_id).attempts[-1]
        intervals.append(attempt.request["chunk"])
        assert len(base64.b64decode(json.loads(payload.body)["input_audio"]["data"])) <= 70000
        return HTTPResponse(200, b'{"text":"Example"}')
    request = replace(request, engine="openrouter", model=model)
    submitted = provide(request, wait=False, store=store)
    job_id = submitted.job_id
    result = run(job_id, store=store, policy=policy, runner=TransportTools(duration=6.0135), http_transport=transport)
    assert result.status.processing is Processing.SUCCEEDED, result.to_dict()
    assert len(intervals) == 3
    assert all(c["core_end"] - c["core_start"] >= 2 for c in intervals)
    assert intervals[0]["core_start"] == 0 and intervals[-1]["core_end"] == 6.0135
    assert all(left["core_end"] == right["core_start"] for left, right in zip(intervals, intervals[1:]))
    directory = Path(request.bundle_dir)
    plan = next(r for r in records(directory) if r.kind == "transport-plan")
    assert plan.options["min_region_seconds"] == 2 and plan.options["min_region_samples"] == 32000
    assert all(c["parent_id"] == "chunk-1" for c in plan.data["plan"]["chunks"])
    assert verify_bundle(directory) == ()


@pytest.mark.parametrize("duration,cap", [(1, 20000), (3.5, 100000), (4.0135, 64044)])
def test_transport_refuses_uploads_that_require_subminimum_children(context, monkeypatch, duration, cap):
    from ai_transcribe import catalog
    request, policy, store = context
    model = "assemblyai/universal-3-5-pro"
    original = catalog.cloud_candidates
    monkeypatch.setattr(catalog, "cloud_candidates", lambda: tuple(replace(c,
        media_policy=replace(c.media_policy, max_chunk_bytes=cap)) if c.model == model else c for c in original()))
    result = provide(replace(request, engine="openrouter", model=model), store=store, policy=policy,
                     runner=TransportTools(duration=duration), http_transport=lambda r: pytest.fail("sub-minimum upload dispatched"))
    assert result.status.processing is Processing.FAILED
    assert len(store.job_status(result.job_id).attempts) == 1
    problem = next(p for p in result.problems if p.code is ErrorCode.INVALID_REQUEST)
    assert problem.field == "transport" and "sub-minimum" in problem.message
    directory = Path(request.bundle_dir)
    refusal = next(r for r in records(directory) if r.kind == "transport-refusal")
    assert refusal.options["min_region_seconds"] == 2 and refusal.options["min_region_samples"] == 32000
    assert refusal.data["adaptations"] == []
    rejected = refusal.data["rejected_adaptations"][0]
    assert rejected["bytes"] > cap
    assert "audio" not in rejected
    assert len(rejected["audio_sha256"]) == 64
    assert verify_bundle(directory) == ()


@pytest.mark.parametrize("ceiling,expected", [(.2, Processing.SUCCEEDED), (0, Processing.UNAVAILABLE)])
def test_oom_load_failure_is_a_cost_guarded_cloud_fallback(context, tmp_path, ceiling, expected):
    from test_provider_list import install_assets
    from test_provider_surface import load_failure_worker
    request, policy, store = context
    install_assets(policy, tmp_path, profile="cuda")
    calls = []
    def transport(payload):
        calls.append(payload)
        return HTTPResponse(200, b'{"text":"Example"}')
    result = provide(replace(request, max_cost_usd=ceiling), store=store, policy=policy,
                     runner=TransportTools(duration=60), worker=load_failure_worker("CUDA failed with error out of memory"),
                     http_transport=transport)
    assert result.status.processing is expected, result.to_dict()
    assert len(calls) == (1 if ceiling else 0)
    if ceiling:
        reason = result.data["fallbacks"][0]["reason"]
        assert reason["code"] == "local-resources-unavailable" and reason["message"] == "CUDA failed with error out of memory"
        assert summary(Path(request.bundle_dir))["inference"]["fallback_reason"] == "local-resources-unavailable"
    else:
        assert {ErrorCode.LOCAL_RESOURCES_UNAVAILABLE, ErrorCode.COST_CEILING_EXCEEDED} <= {p.code for p in result.problems}
    assert verify_bundle(Path(request.bundle_dir)) == ()


def test_oom_after_chunk_start_is_an_inference_failure_without_cloud_fallback(context, tmp_path):
    from test_provider_list import install_assets
    from test_provider_surface import load_failure_worker
    request, policy, store = context
    install_assets(policy, tmp_path, profile="cuda")
    result = provide(request, store=store, policy=policy, runner=TransportTools(duration=60),
                     worker=load_failure_worker("CUDA failed with error out of memory", stage="infer", started=True),
                     http_transport=lambda r: pytest.fail("inference failure activated fallback"))
    assert result.status.processing is Processing.FAILED
    assert not result.data["fallbacks"]
