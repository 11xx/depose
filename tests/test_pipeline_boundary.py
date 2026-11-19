"""Witness engine stages and dispatch ordering with only a recording sink."""

import json
from contextlib import contextmanager, suppress
from types import SimpleNamespace

import pytest

from ai_transcribe.acquire import acquire_local_stage
from ai_transcribe.cloud import HTTPResponse
from ai_transcribe.domain import (
    Artifact, CostEstimate, EngineLimits, ErrorCode, IdKind, OpaqueId, Problem, Processing,
    Producer, ProviderFailure, Reference, ResultKind, Sha256, json_bytes,
)
from ai_transcribe.local.assets import LocalPaths
from ai_transcribe.pipeline.effects import Bytes, File, Finish, Integrity, Projection, Record, SavedFile
from ai_transcribe.pipeline.runner import Runner
from ai_transcribe.prepare import prepare_audio_stage
from ai_transcribe.provider import ProviderPolicy, RouteObservation
from ai_transcribe.segment import FixedSegmenter, bound_plan_stage, plan_chunks_stage, segment_audio_stage
from ai_transcribe.setups import resolve
from ai_transcribe.surface import _infer_stage, _pipeline
from support.cloud import TransportTools


class RecordingSink:
    def __init__(self, events, *, refuse=None):
        self.events = events
        self.refuse = refuse
        self.status = None

    def retain(self, effect):
        if isinstance(effect, Bytes | File):
            self.events.append(effect.role)
            if effect.role == self.refuse:
                raise ProviderFailure(Problem.make(ErrorCode.STORAGE_FAILURE, "Witness refused publication",
                                                   arguments={"path": effect.role}))
            body = effect.body if isinstance(effect, Bytes) else effect.path.read_bytes()
            digest = Sha256.of(body)
            artifact = Artifact(f"files/sha256-{digest}.{effect.extension}", digest, len(body), effect.role)
            value = Reference(artifact.path) if isinstance(effect, Bytes) else SavedFile(artifact, effect.path)
            return value, artifact
        if isinstance(effect, Record):
            self.events.append(effect.value.kind)
            body = effect.value.to_bytes()
            artifact = Artifact(effect.reference.path, Sha256.of(body), len(body), effect.value.kind)
            return artifact, artifact
        if isinstance(effect, Projection):
            self.events.append("projection")
            body = effect.header.to_bytes() + b"".join(row.to_bytes() for row in effect.rows)
            ref = Reference(f"projections/{effect.header.id}.jsonl")
            return ref, Artifact(ref.path, Sha256.of(body), len(body), "transcript")
        if isinstance(effect, Integrity):
            self.status = effect.status
            return effect.status, None
        if isinstance(effect, Finish):
            self.events.append("finish")
            return self.status, None
        pytest.fail(f"Unexpected checkpoint {effect!r}")

    def dispatch(self, effect, execute):
        self.events.append("admit")
        attempt = SimpleNamespace(id=OpaqueId.mint(IdKind.ATTEMPT), state=SimpleNamespace(value="terminal"),
                                  request_sha256=Sha256.of(b"synthetic request"), grant=None)
        outcome = execute(attempt)
        self.events.append("attempt-outcome")
        return SimpleNamespace(**vars(attempt), outcome=outcome)


@pytest.fixture
def media(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("The stage opened durable storage")
    monkeypatch.setattr("ai_transcribe.evidence.EvidenceWriter.__init__", forbidden)
    monkeypatch.setattr("ai_transcribe.jobs.JobStore.__init__", forbidden)
    source = tmp_path / "synthetic.webm"
    source.write_bytes(b"example native opus")
    work = tmp_path / "scratch"
    work.mkdir()
    return source, work


def test_media_values_can_be_chained_with_scratch_and_publication_receipts(media):
    source, work = media
    events = []
    execution = Runner(RecordingSink(events))
    acquired = execution.run(acquire_local_stage(source, retain_source=True, runner=TransportTools(duration=4)))
    assert acquired.path == source
    assert acquired.observation.data["observation"]["content"] == acquired.facts.content.to_dict()
    with execution.run(prepare_audio_stage(acquired, work_directory=work, retain_pcm=True,
                                           runner=TransportTools(duration=4))) as prepared:
        assert prepared.path.is_relative_to(work)
        segmentation = execution.run(segment_audio_stage(prepared))
        assert segmentation.directory is None
        plan = execution.run(plan_chunks_stage(prepared, segmentation, limits=EngineLimits(Producer("test", "1")),
                                               padding_seconds=0))
        bounded = execution.run(bound_plan_stage(prepared, plan, max_input_seconds=2))
        assert [c.id for c in bounded.plan.chunks] == ["chunk-1.1", "chunk-1.2"]
        assert bounded.plan.reference_sha256 == prepared.content.sha256
    assert events == ["ffprobe-observation", "acquired-media", "acquisition", "retained-audio",
                      "reference-pcm", "ffmpeg-reference-log", "preparation", "segmentation",
                      "chunk-plan", "chunk-plan"]


@pytest.mark.parametrize("refuse", [False, True])
def test_production_pipeline_routes_values_and_admits_only_after_request_publication(media, refuse):
    source, work = media
    request = resolve(call={"source.location": str(source), "routing.model": "openai:gpt-transcribe",
                            "regions.mode": "off", "evidence.requests": "full"})
    policy = ProviderPolicy(request, as_of="2026-10-05", credentials={"openai": True},
                            paths=LocalPaths(data=work / "data", cache=work / "cache", config=work / "config"))
    events = []
    progress = []
    execution = Runner(RecordingSink(events, refuse="http-request-body" if refuse else None))

    def transport(request):
        events.append("provider")
        return HTTPResponse(200, b'{"text":"Stage value.","language":"en","usage":{"cost":0.0001}}')

    def worker(*args, **kwargs):
        pytest.fail("Unexpected local fallback")

    outcome = execution.run(_pipeline(request, policy, OpaqueId.mint(IdKind.JOB), work / "recovery",
                                      TransportTools(duration=1), worker, execution.observations, work, transport,
                                      None, None, lambda phase, **details: progress.append(phase)))
    assert events[-3:] == ["provider-outcome", "transcription-summary", "finish"]
    assert "ffprobe-observation" in events
    assert "source-custody" in events
    assert "preparation" in events
    if refuse:
        assert outcome.status.processing is Processing.FAILED
        assert outcome.problems[0].code is ErrorCode.STORAGE_FAILURE
        assert "admit" not in events and "provider" not in events
    else:
        assert outcome.status.processing is Processing.SUCCEEDED
        assert progress.count("reconcile") == 1
        start = events.index("http-request-body")
        assert events[start:start + 6] == ["http-request-body", "admit", "provider", "http-response-body",
                                          "attempt-outcome", "cloud-request"]
        summary = next(r for r in execution.observations.records.values() if r.kind == "transcription-summary")
        assert summary.data["inference"]["language"] == "en"
        assert summary.data["acquisition"]["media"]["sha256"] == str(Sha256.of(source.read_bytes()))


@pytest.mark.parametrize(("terminal", "error", "window_count", "completed", "exit_code", "foreign", "expected"), [
    ("partial", "generation-truncated", 3, 1, 3, False, Processing.SUCCEEDED),
    ("partial", "language-unsupported", 3, 1, 3, False, Processing.SUCCEEDED),
    ("partial", "generation-truncated", 2, 1, 3, False, Processing.FAILED),
    ("partial", "generation-truncated", 3, 0, 3, False, Processing.FAILED),
    ("partial", "worker-failure", 3, 1, 3, False, Processing.FAILED),
    ("partial", None, 3, 1, 3, False, Processing.FAILED),
    ("interrupted", None, 1, 0, 3, False, Processing.CANCELLED),
    ("partial", "generation-truncated", 3, 1, 1, False, Processing.FAILED),
    ("failed", "generation-truncated", 3, 1, 3, False, Processing.FAILED),
    ("partial", "generation-truncated", 3, 1, 3, True, Processing.FAILED),
], ids=["truncated", "unsupported", "missing-window", "none-complete", "terminal-error",
        "missing-terminal-error", "interrupted", "wrong-exit", "wrong-terminal", "foreign-window"])
def test_local_stage_keeps_worker_evidence_and_classifies_partial_results(
        media, monkeypatch, terminal, error, window_count, completed, exit_code, foreign, expected):
    source, work = media
    request = resolve(call={"source.location": str(source), "regions.mode": "off"})
    policy = ProviderPolicy(request)
    execution = Runner(RecordingSink([]))
    digest = str(Sha256.of(b"model"))
    route = RouteObservation("local:cpu", "local", "faster-whisper", "example", "cpu",
                             digest, None, None, None, "native", "native", None,
                             "unqualified", {}, CostEstimate(0, 0, 0, None), ())
    acquisition = {"source": "synthetic registration"}
    model_verification = {"verified": True, "manifest_digest": digest}
    runtime_verification = {"verified": True, "identity_digest": digest}
    assets = SimpleNamespace(model={"manifest": {}, "acquisition": acquisition, "verification": model_verification},
                             runtime={"record": {"identity_digest": digest}, "verification": runtime_verification})
    monkeypatch.setattr("ai_transcribe.surface.preflight", lambda *args, **kwargs: assets)
    windows = {"chunk-1": {"language": "pt"}}
    progress = []

    @contextmanager
    def follow(path, observe):
        yield
        rows = [{"record": "chunk-start", "chunk": {"id": "unplanned"}},
                *map(json.loads, path.read_bytes().splitlines())]
        for row in rows:
            before = len(progress)
            with suppress(Exception):
                observe(row)
            planned_start = row["record"] == "chunk-start" and row["chunk"]["id"] != "unplanned"
            assert len(progress) == before + planned_start

    def worker(request_path, output_path, **options):
        document = json.loads(request_path.read_bytes())
        assert document["chunks"] == [
            {"id": "chunk-1", "core_start": 0, "core_end": 2, "input_start": 0, "input_end": 3},
            {"id": "chunk-2", "core_start": 2, "core_end": 4, "input_start": 1, "input_end": 5},
            {"id": "chunk-3", "core_start": 4, "core_end": 6, "input_start": 3, "input_end": 6},
        ]
        assert document["window_languages"] == windows
        assert document["mode"] == "identify-language"
        assert options["compute_type"] == "float32"
        options["log_path"].write_text("synthetic worker diagnostic")
        rows = [{"record": "loaded", "device": "cpu", "compute_type": "float32",
                 "versions": {"faster-whisper": "1.0"},
                 "model_manifest_digest": digest}]
        for index, chunk in enumerate(document["chunks"][:window_count]):
            rows.append({"record": "chunk-start", "chunk": {"id": chunk["id"]}})
            status = "complete" if index < completed else "partial"
            rows.append({"record": "chunk-end", "chunk": {"id": chunk["id"]},
                         "status": status, "error": {"code": "generation-truncated"}})
        if foreign:
            rows.append({"record": "chunk-end", "chunk": {"id": "unplanned"}, "status": "complete"})
        rows.append({"record": "terminal", "stage": "infer", "status": terminal,
                     **({"error": {"code": error}} if error is not None else {})})
        output_path.write_bytes(b"".join(json_bytes({"schema": "ai-transcribe-worker-output/1", **row}) for row in rows))
        return exit_code

    monkeypatch.setattr("ai_transcribe.surface.launch_worker", worker)
    monkeypatch.setattr("ai_transcribe.local.launch.following", follow)
    tools = TransportTools(duration=6)
    acquired = execution.run(acquire_local_stage(source, retain_source=False, runner=tools))
    with execution.run(prepare_audio_stage(acquired, work_directory=work, runner=tools)) as prepared:
        segmentation = execution.run(segment_audio_stage(prepared, segmenter=FixedSegmenter(2)))
        planned = execution.run(plan_chunks_stage(prepared, segmentation, limits=EngineLimits(Producer("test", "1"))))
        assert len(planned.plan.chunks) == 3
        failure, ref, rows, status = execution.run(_infer_stage(
            route, policy, worker, work, planned, prepared, planned.record, planned.record,
            None, compute_type="float32", window_languages=windows, mode="identify-language",
            progress=lambda phase, **details: progress.append((phase, details))))
    assert failure is None
    assert status is expected
    assert progress == [("chunk", {"route": route.id, "chunk": index, "chunks": 3})
                        for index in range(1, window_count + 1)]
    assert rows[-1]["status"] == terminal
    evidence = execution.observations.records[ref.path]
    assert evidence.status.processing is expected and evidence.status.result_kind is ResultKind.PARTIAL
    assert evidence.options == {"requested_device": "cpu", "requested_compute_type": "float32"}
    data = evidence.data
    assert data.keys() >= {
        "engine", "engine_version", "model", "model_repo", "model_revision", "model_storage_kind",
        "model_acquisition", "model_verification", "runtime_verification", "model_manifest_digest",
        "loaded_model_manifest_digest", "device", "compute_type", "route_kind",
        "estimated_cost_usd", "actual_cost_usd", "decoding", "started_at", "finished_at",
        "gpu_admission", "load_error", "problem", "language", "fallback_reason",
    }
    assert {field: data[field] for field in (
        "engine", "engine_version", "model", "model_repo", "model_revision", "model_storage_kind",
        "model_acquisition", "model_verification", "runtime_verification", "model_manifest_digest",
        "loaded_model_manifest_digest", "device", "compute_type", "route_kind",
        "estimated_cost_usd", "actual_cost_usd",
    )} == {
        "engine": "faster-whisper", "engine_version": "1.0", "model": "example", "model_repo": None,
        "model_revision": None, "model_storage_kind": "owned", "model_acquisition": acquisition,
        "model_verification": model_verification, "runtime_verification": runtime_verification,
        "model_manifest_digest": digest, "loaded_model_manifest_digest": digest, "device": "cpu",
        "compute_type": "float32", "route_kind": "local", "estimated_cost_usd": 0, "actual_cost_usd": 0,
    }
    assert data["decoding"] == json.loads((work / "request.json").read_bytes())["decoding"]
    assert data["started_at"] <= data["finished_at"]
    assert all(data[field] is None for field in ("gpu_admission", "load_error", "problem", "language", "fallback_reason"))
    retained = {execution.observations.artifacts[ref.path].role for ref in evidence.references}
    assert {"worker-request", "worker-output", "worker-log", "model-acquisition"} <= retained


def test_local_stage_distinguishes_process_status_native_evidence_and_recovery(media, monkeypatch):
    from dataclasses import replace
    from ai_transcribe.local.assets import LocalError
    from ai_transcribe.surface import _infer_stage

    source, work = media
    request = resolve(call={"source.location": str(source), "regions.mode": "off"})
    policy = ProviderPolicy(request)
    execution = Runner(RecordingSink([]))
    tools = TransportTools(duration=2)
    digest = str(Sha256.of(b"verified identity"))
    route = RouteObservation("local:cpu", "local", "faster-whisper", "example", "cpu",
                             digest, None, None, None, "native", "native", None,
                             "unqualified", {}, CostEstimate(0, 0, 0, None), ())
    recovery_route = replace(route, id="local:cuda", profile="cuda")
    text = work / "licence.txt"
    text.write_bytes(b"Synthetic licence text")
    assets = SimpleNamespace(
        model={"manifest": {"licensing": {"text_artifact": "licence.txt"}}, "acquisition": None},
        runtime={"record": {"identity_digest": digest}},
    )
    monkeypatch.setattr("ai_transcribe.surface.preflight", lambda *args, **kwargs: assets)
    monkeypatch.setattr("ai_transcribe.surface.apache_text", lambda: (None, text))
    acquired = execution.run(acquire_local_stage(source, retain_source=False, runner=tools))
    with execution.run(prepare_audio_stage(acquired, work_directory=work, runner=tools)) as prepared:
        segmentation = execution.run(segment_audio_stage(prepared))
        planned = execution.run(plan_chunks_stage(prepared, segmentation, limits=EngineLimits(Producer("test", "1"))))
        [chunk] = planned.plan.chunks
        language_ref = Reference("files/language.json")

        def ending(identifier, status="complete"):
            return {"record": "chunk-end", "chunk": {"id": identifier}, "status": status}

        def terminal(status, stage="infer", error=None):
            return {"record": "terminal", "status": status, "stage": stage, **({"error": error} if error else {})}

        def run(*, code=0, rows=(), error=None, before=False, chosen=route, chosen_policy=policy):
            observed = []

            def worker(request_path, output_path, **options):
                observed.append("launched")
                if not before:
                    output_path.write_bytes(b"".join(
                        json_bytes({"schema": "ai-transcribe-worker-output/1", **row}) for row in rows
                    ))
                if error is not None:
                    raise error
                return code

            try:
                failure, ref, retained, status = execution.run(_infer_stage(
                    chosen, chosen_policy, worker, work, planned, prepared, planned.record, planned.record, None,
                    language_ref=language_ref, recovery_route=recovery_route, compute_type="float32",
                ))
            except (AttributeError, KeyError, TypeError) as error:
                pytest.fail(f"Worker evidence could not establish its typed outcome: {error}")
            evidence = execution.observations.records[ref.path]
            assert {"model_verification", "load_error", "problem"} <= evidence.data.keys()
            assert language_ref in evidence.references
            retained_roles = {execution.observations.artifacts[r.path].role for r in evidence.references
                              if r.path in execution.observations.artifacts}
            assert ("licence-text" in retained_roles) == bool(observed)
            assert [r["record"] for r in retained] == [r["record"] for r in rows]
            return failure, status, evidence, observed

        complete = (ending(chunk.id), terminal("complete"))
        failed = Processing.FAILED
        cancelled = Processing.CANCELLED
        succeeded = Processing.SUCCEEDED
        for code, rows, expected in (
            (0, complete, succeeded),
            (1, complete, failed),
            (0, (complete[0],), failed),
            (3, (complete[0],), failed),
            (0, (complete[0], terminal("failed")), failed),
            (0, (terminal("complete"),), failed),
            (0, (ending(chunk.id, "partial"), terminal("complete")), failed),
            (0, (complete[0], ending("foreign"), complete[-1]), failed),
            (130, (), cancelled),
            (129, complete, failed),
            (131, complete, failed),
            (1, (terminal("interrupted"),), cancelled),
        ):
            failure, status, evidence, _ = run(code=code, rows=rows)
            assert status is expected
            if rows:
                assert failure is None and evidence.status.processing is expected

        no_output, _, _, _ = run(error=OSError("synthetic start failure"), before=True)
        assert no_output.code is ErrorCode.WORKER_START_FAILED
        assert no_output.message == "Local worker could not start"
        started = {"record": "chunk-start", "chunk": {"id": chunk.id}}
        failure, status, _, _ = run(rows=(started,), error=OSError("lost after start"))
        assert failure is None and status is failed
        failure, status, _, _ = run(before=True, error=KeyboardInterrupt())
        assert failure is None and status is cancelled

        failure, _, evidence, launched = run(chosen=replace(route, runtime_digest="different"))
        assert launched == [] and failure.code is ErrorCode.ENGINE_NOT_INSTALLED
        assert evidence.data["problem"]["code"] == "engine-not-installed"

        for stage, code in (("preflight", "model-not-verified"), ("load", "engine-not-installed")):
            generic = {"record": "load-failed", "error": {"code": "load-failure", "message": "generic load"}}
            exact = {"code": code, "message": stage + " identity"}
            failure, status, evidence, _ = run(code=2, rows=(generic, terminal("failed", stage, exact)))
            assert failure is not None
            assert failure.code is ErrorCode(code) and failure.message == exact["message"]
            assert failure.recovery[0].arguments["route"] == recovery_route.id
            assert status is failed and evidence.data["load_error"] == exact

        # A load record after chunk start cannot reopen a fallback.
        generic = {"record": "load-failed", "error": {"code": "load-failure", "message": "generic load"}}
        failure, status, _, _ = run(code=2, rows=(started, generic, terminal("failed", "load")))
        assert failure is None and status is failed

        failure, _, _, _ = run(error=LocalError(
            "engine-not-installed", "worker cannot start: synthetic refusal", "Retry with a fresh job"), before=True,
        )
        assert failure.code is ErrorCode.WORKER_START_FAILED
        refused, _, _, _ = run(error=LocalError(
            "local-resources-unavailable", "synthetic out of memory", "Retry with a fresh job"), before=True,
        )
        assert refused.code is ErrorCode.LOCAL_RESOURCES_UNAVAILABLE
        change = refused.recovery[0].arguments.get("request_changes")
        assert change and change["routing.profile"] == "cuda"

        language = {"record": "chunk-info", "chunk": {"id": chunk.id}, "native": {"language": "pt"}}
        selected = ProviderPolicy(request.with_values({"layers": {"language": "optional"}}))
        verification = {"kind": "full-sha256", "manifest_digest": digest}
        verified = {"record": "model-verified", "verification": verification}
        _, status, evidence, _ = run(rows=(language, verified, *complete), chosen_policy=selected)
        assert status is succeeded
        assert evidence.data["model_verification"] == verification
        assert evidence.data["language_observations"] == [
            {"window": chunk.id, "language": "pt", "sample_start": 0, "sample_end": 32000},
        ]


def test_cloud_dispatch_keeps_http_boundary_status_and_incomplete_response_evidence(media, monkeypatch):
    from ai_transcribe import cloud
    from ai_transcribe.domain import Gap
    from ai_transcribe.pipeline.retention import MemorySink
    from ai_transcribe.surface import _pipeline

    source, temporary = media
    original = b'{"text":"Example"}'
    monkeypatch.setattr("ai_transcribe.cloud.RESPONSE_MAX_BYTES", len(original))

    def execute(label, response, *, altered=None):
        directory = temporary / label
        directory.mkdir()
        request = resolve(call={"source.location": str(source), "routing.model": "openai:gpt-transcribe",
                                "regions.mode": "off", "evidence.requests": "full",
                                "cloud.retry_max_attempts": 1, "routing.fallback": False})
        policy = ProviderPolicy(request, as_of="2026-10-05", credentials={"openai": True},
                                paths=LocalPaths(data=directory / "data", cache=directory / "cache", config=directory / "config"))
        served, gaps = [], []

        class ObservedSink(MemorySink):
            def retain(self, effect):
                if isinstance(effect, Gap):
                    gaps.append(effect)
                return super().retain(effect)

        sink = ObservedSink()
        runner = Runner(sink)
        sink.start(request.stored())

        def transport(request):
            served.append(request)
            return response

        def worker(*args, **kwargs):
            pytest.fail("A direct request cannot dispatch a local fallback")

        def run():
            return runner.run(_pipeline(request, policy, sink.job_id, directory / "recovery",
                              TransportTools(duration=.25), worker, runner.observations, directory, transport,
                              None, None, lambda *args, **kwargs: None))

        if altered is not None:
            plan_transport = cloud.transport_plan

            def changed(route, context):
                planned, adaptations = yield from plan_transport(route, context)
                [adaptation] = adaptations
                selected = directory / f"transport-{adaptation['audio_sha256']}.{adaptation['format']}"
                return planned, [{**adaptation, "path": selected, **altered(adaptation)}]

            with monkeypatch.context() as patch:
                patch.setattr(cloud, "transport_plan", changed)
                refused = run()
            assert not served
            assert refused.status.processing is Processing.FAILED
            assert refused.problems[0].field == "transport"
            assert "Upload bytes differ" in refused.problems[0].message
            return

        result = run()
        assert len(served) == 1
        [retained] = [record for record in runner.observations.records.values() if record.kind == "cloud-request"]
        outcome = next(record for record in runner.observations.records.values() if record.kind == "provider-outcome")
        return result, retained, outcome, gaps

    for integer in (199, 200, 299, 300):
        successful = 200 <= integer <= 299
        result, retained, outcome, gaps = execute(f"visible-{integer}", HTTPResponse(integer, original))
        data = retained.data
        assert data["http_status"] == integer
        assert data["response"] is not None and not data["response_truncated"]
        assert data["status"] == ("succeeded" if successful else "failed")
        assert ("billing" not in data) is successful
        assert result.status.processing is (Processing.SUCCEEDED if successful else Processing.FAILED)
        assert Reference(f"records/{retained.id}.json") in outcome.references
        assert gaps == []

        _, withheld, _, gaps = execute(f"withheld-{integer}", HTTPResponse(integer, original, credential=True))
        assert withheld.data["billing"] == ("indeterminate" if successful else "output-present")
        assert withheld.data["response"] is None and withheld.data["response_withheld"] == "credential"
        assert len(gaps) == 1 and "response-withheld-" in gaps[0].path

    for label, response, flag, billing in (
        ("interrupted", HTTPResponse(200, original, interrupted=True), "response_interrupted", "indeterminate"),
        ("truncated", HTTPResponse(200, original, truncated=True), "response_truncated", None),
        ("oversized", HTTPResponse(200, original + b" "), "response_truncated", None),
    ):
        _, retained, _, gaps = execute(label, response)
        assert retained.data[flag] is True and retained.data["response_bytes"] == len(original)
        assert len(gaps) == 1 and "response-tail-" in gaps[0].path
        if billing is None:
            assert retained.data["status"] == "failed"
            assert retained.data["problems"][0]["code"] == "invalid-request"
        else:
            assert retained.data.get("billing") == billing
            assert retained.data["attempt_id"] and retained.data["attempt_state"] == "indeterminate"

    execute("changed-digest", HTTPResponse(200, original), altered=lambda _: {"audio_sha256": "0" * 64})
    execute("changed-count", HTTPResponse(200, original),
            altered=lambda adaptation: {"bytes": adaptation["bytes"] + 1})


def test_pipeline_records_source_authority_and_only_preserved_recovery_directories(media):
    from pathlib import Path
    from ai_transcribe.pipeline.retention import MemorySink
    from ai_transcribe.surface import _pipeline
    from support.hold_deposit import HoldCLI

    source, scratch = media

    def call(name, location, *, keep=False, held=False, load_error=False, missing_format=False):
        directory = scratch / name
        directory.mkdir()
        work = directory / "work"
        work.mkdir()
        recovery = directory / "recovery"
        cli = HoldCLI(directory / "archive") if held else None
        if cli is not None:
            cli.change_verification = lambda result: {**result, "holdings": []}
        values = {"source.location": str(location), "routing.model": "openai:gpt-transcribe",
                  "routing.fallback": False, "regions.mode": "off", "custody.retain_source": keep,
                  "custody.hold_only": held, "evidence.requests": "full"}
        if cli:
            values.update({f"custody.{key}": value for key, value in cli.config.items()})
        if missing_format:
            data = directory / "metadata.json"
            data.write_text('{"format_id": 234, "title": "fixture"}')
            values["source.info_json"] = str(data)
        request = resolve(call=values)
        policy = ProviderPolicy(request, as_of="2026-10-05", credentials={"openai": True},
                                paths=LocalPaths(data=directory / "data", cache=directory / "cache", config=directory / "config"))
        sink = MemorySink()
        sink.start(request.stored())
        runner = Runner(sink)
        tools = TransportTools(duration=.25)
        dispatched = []
        progress = []

        def transport(request):
            dispatched.append(request)
            return HTTPResponse(500 if load_error else 200, b'{"text":"Fixture", "language":"en"}')

        def worker(*args, **kwargs):
            pytest.fail("A named cloud route started a local fallback")

        outcome = runner.run(_pipeline(request, policy, sink.job_id, recovery, tools, worker, runner.observations,
                             work, transport, None, cli, lambda phase, **options: progress.append(phase)))
        records = tuple(runner.observations.records.values())
        result = next(r for r in records if r.kind == "provider-outcome")
        return outcome, result, records, dispatched, tools, progress, work, recovery

    remote = "http://example.invalid/media"
    outcome, result, records, requests, tools, progress, work, recovery = call("kept", remote, keep=True)
    assert outcome.status.processing is Processing.SUCCEEDED and len(requests) == 1
    assert result.data["source_recovery_directory"] is None
    acquisition = next(r for r in records if r.kind == "provider-acquisition")
    assert acquisition.data["url"] == remote and acquisition.data["tool"] == "yt-dlp"
    tool = next(a for a in tools.argv if a[0] == "yt-dlp" and "-o" in a)
    assert Path(tool[tool.index("-o") + 1]).is_relative_to(recovery)
    assert progress.count("reconcile") == 1

    outcome, result, records, requests, tools, progress, work, recovery = call("ephemeral", remote, load_error=True)
    assert outcome.status.processing is not Processing.SUCCEEDED and len(requests) == 1
    assert result.data["source_recovery_directory"] is None
    tool = next(a for a in tools.argv if a[0] == "yt-dlp" and "-o" in a)
    assert Path(tool[tool.index("-o") + 1]).is_relative_to(work)

    outcome, result, records, requests, tools, progress, work, recovery = call("failed-hold", remote, held=True)
    assert outcome.status.processing is Processing.FAILED and requests == []
    assert result.data["source_recovery_directory"] == str(recovery)
    assert "prepare" not in progress
    custody = result.data["source_custody"]
    assert custody["disposition"] == "not-kept" and custody["hold_state"] == "indeterminate"
    retained = Path(custody["recovery_source"])
    assert retained.is_relative_to(recovery) and retained.read_bytes() == tools.download_bytes

    outcome, result, records, requests, *_ = call("missing", scratch / "absent.webm")
    assert outcome.status.processing is Processing.FAILED and not requests
    assert result.data["source_recovery_directory"] is None

    outcome, result, records, requests, *_ = call("unqualified-format", source, missing_format=True)
    assert outcome.status.processing is Processing.SUCCEEDED and len(requests) == 1
    acquisition = next(r for r in records if r.kind == "provider-acquisition")
    assert acquisition.data["format_id"] is None and acquisition.data["supplier_asserted"] is True


def test_cloud_attempt_history_preserves_retry_limits_and_cancellation(media, monkeypatch):
    import httpx

    from ai_transcribe.pipeline.retention import MemorySink

    source, temporary = media
    transient = HTTPResponse(429, b'{"error":{"message":"busy"}}', headers={"retry-after": "2"})
    bad = HTTPResponse(429, b'{"text":"partial"}', headers={"retry-after": "2"})
    accepted = HTTPResponse(200, b'{"text":"Example"}')
    lost = httpx.ConnectError("synthetic connection unavailable")

    def run(label, responses, *, cancel=False, interrupt=None, options=None):
        directory = temporary / label
        directory.mkdir()
        values = {"source.location": str(source), "routing.model": "openrouter:example/steady",
                  "regions.mode": "off", "evidence.requests": "full", "routing.fallback": False,
                  "cloud.retry_max_attempts": 2, "cloud.retry_rate_limit_max_attempts": 2,
                  "cloud.pacing_max_interval_seconds": 0, "cloud.retry_base_seconds": 0}
        request = resolve(call={**values, **(options or {})})
        policy = ProviderPolicy(request, as_of="2026-10-05", credentials={"openrouter": True},
                                paths=LocalPaths(data=directory / "data", cache=directory / "cache",
                                                 config=directory / "config"))
        calls, sleeps = [], []

        class InterruptibleSink(MemorySink):
            def dispatch(self, effect, execute):
                if interrupt == "before-dispatch":
                    raise KeyboardInterrupt
                if interrupt == "after-registration":
                    self.latest = self._attempt(effect.route, effect.request, self.parent.id)
                    raise KeyboardInterrupt
                attempt = super().dispatch(effect, execute)
                if interrupt == "after-outcome":
                    raise KeyboardInterrupt
                return attempt

        sink = InterruptibleSink()
        runner = Runner(sink)
        sink.start(request.stored())

        def transport(payload):
            calls.append(payload)
            assert len(calls) <= len(responses)
            response = responses[len(calls) - 1]
            if isinstance(response, Exception):
                raise response
            return response

        def sleep(seconds):
            sleeps.append(seconds)
            if cancel:
                raise KeyboardInterrupt

        def worker(*args, **kwargs):
            pytest.fail("A direct request cannot dispatch a local fallback")

        with monkeypatch.context() as patch:
            patch.setattr("ai_transcribe.cloud.time.sleep", sleep)
            try:
                result = runner.run(_pipeline(request, policy, sink.job_id, directory / "recovery",
                                    TransportTools(duration=.25), worker, runner.observations, directory, transport,
                                    None, None, lambda *args, **kwargs: None))
            except (AttributeError, KeyError, TypeError) as error:
                pytest.fail(f"Cloud retry history lost its typed attempt state: {error}")
        records = runner.observations.records.values()
        attempts = [record.data for record in records if record.kind == "cloud-request"]
        waits = [record.data for record in records if record.kind == "cloud-retry-wait"]
        assert len(calls) == len(responses)
        count = max(1, len(responses))
        assert len(attempts) == count
        assert [item["attempt_number"] for item in attempts] == list(range(1, count + 1))
        assert [item["retried"] for item in attempts] == [index != 0 for index in range(count)]
        assert len({item["attempt_id"] for item in attempts}) == count
        return result, attempts, waits, sleeps

    result, (first, second), [wait], sleeps = run("recovers", [transient, accepted])
    assert result.status.processing is Processing.SUCCEEDED
    assert first["billing"] == "documented-unbilled" and first["response_headers"] == {"retry-after": "2"}
    assert first["problems"][0]["code"] == "cloud-unavailable"
    assert first["wait_reason"] == "retry-after" and sleeps == [2]
    assert first["retry_scheduled"] and first["wait_state"] == "completed"
    assert wait["attempt_id"] == first["attempt_id"] and wait["wait_state"] == "scheduled"
    assert first["cumulative_wait_seconds"] == second["cumulative_wait_seconds"] == 2
    assert second["wait_reason"] == "success" and not second["retry_scheduled"]

    _, exhausted, _, sleeps = run("exhausted", [transient, transient])
    assert sleeps == [2]
    assert exhausted[1]["wait_reason"] == "attempt-limit"
    assert exhausted[1]["wait_seconds"] == 0 and not exhausted[1]["retry_scheduled"]

    for option, reason in (("retry_wait_cap_seconds", "retry-after-exceeds-cap"),
                           ("retry_max_wait_seconds", "total-wait-limit"),
                           ("retry_job_max_wait_seconds", "job-wait-limit")):
        _, [bounded], waits, sleeps = run(option, [transient], options={f"cloud.{option}": 1})
        assert bounded["wait_reason"] == reason and bounded["wait_seconds"] == 0
        assert not bounded["retry_scheduled"] and sleeps == waits == []

    _, [unsafe], waits, sleeps = run("possibly-billed", [bad])
    assert unsafe["billing"] == "output-present"
    assert unsafe["wait_reason"] == "billing-output-present" and not unsafe["retry_scheduled"]
    assert sleeps == waits == []

    _, [unavailable, recovered], _, sleeps = run("connect", [lost, accepted])
    assert unavailable["billing"] == "not-dispatched" and unavailable["failure_type"] == "ConnectError"
    assert unavailable["retry_scheduled"] and sleeps == [0]
    assert recovered["status"] == "succeeded"

    result, [cancelled], [wait], sleeps = run("cancel", [transient], cancel=True)
    assert result.status.processing is Processing.CANCELLED
    assert cancelled["status"] == "cancelled" and cancelled["wait_state"] == "cancelled"
    assert not cancelled["retry_scheduled"] and cancelled["problems"] == []
    assert cancelled["dispatch_failure"]["problems"]
    assert wait["attempt_id"] == cancelled["attempt_id"] and sleeps == [2]

    for label, responses in (("before-dispatch", []), ("after-registration", []), ("after-outcome", [transient])):
        result, [cancelled], waits, sleeps = run(label, responses, interrupt=label)
        assert result.status.processing is Processing.CANCELLED
        assert cancelled["status"] == "cancelled" and cancelled["wait_state"] == "not-scheduled"
        assert cancelled["wait_seconds"] == 0 and not cancelled["retry_scheduled"]
        assert sleeps == waits == []
        assert cancelled["wait_reason"] == "nontransient"
        assert bool(cancelled["attempt_id"]) is (label != "before-dispatch")
        assert bool(cancelled["request_sha256"]) is (label != "before-dispatch")
        assert bool(cancelled["authority"]) is bool(responses)
