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
        [passes] = [r for r in execution.observations.records.values() if r.kind == "transcription-passes"]
        [reading] = passes.data["passes"]
        paths = [reference["path"] for reference in reading["references"]]
        assert reading["projection"]["path"] in paths and len(paths) == len(set(paths))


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

    def call(name, location, *, keep=False, held=False, load_error=False, missing_format=False,
             missing_metadata=False):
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
        if missing_metadata:
            values["source.info_json"] = str(directory / "absent-info.json")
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

        try:
            outcome = runner.run(_pipeline(request, policy, sink.job_id, recovery, tools, worker, runner.observations,
                                 work, transport, None, cli, lambda phase, **options: progress.append(phase)))
        except AttributeError as error:
            pytest.fail(f"Pipeline input failure lost its typed refusal: {error}")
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
    outcome, result, records, requests, *_ = call("absent-metadata", source, missing_metadata=True)
    assert outcome.status.processing is Processing.FAILED and not requests
    [problem] = outcome.problems
    assert problem.code is ErrorCode.INVALID_REQUEST and problem.field is None
    assert problem.message == "Pipeline input or stage output is invalid"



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


def test_pipeline_retains_completed_reading_and_accounts_for_interruption(media, monkeypatch):
    from ai_transcribe import surface
    from ai_transcribe.pipeline.retention import MemorySink

    source, temporary = media
    primary = "openrouter:microsoft/mai-transcribe-2"
    extra = "openai:gpt-transcribe"
    followup = "openai:example-mini"

    def execute(boundary):
        directory = temporary / boundary
        directory.mkdir()
        request = resolve(call={"source.location": str(source), "routing.prefer": "cloud", "routing.fallback": False,
                                "routing.also": (primary, extra, followup), "regions.mode": "off",
                                "cloud.generation_lookup_max_seconds": 2})
        local = LocalPaths(data=directory / "data", cache=directory / "cache", config=directory / "config")
        policy = ProviderPolicy(request, as_of="2026-10-05", credentials={"openai": True, "openrouter": True}, paths=local)
        events, phases, calls, reconciliation, scratch, published = [], [], [], [], [], []
        reconcile = surface._reconcile_safely
        prepare = surface.prepare_audio

        class Sink(MemorySink):
            def retain(self, effect):
                if boundary == "source-storage-refused" and isinstance(effect, Record) and effect.value.kind == "acquisition":
                    raise ProviderFailure(Problem.make(ErrorCode.STORAGE_FAILURE, "Source record could not be recorded"))
                if isinstance(effect, Projection):
                    published.append(effect)
                return super().retain(effect)

        sink = Sink()
        runner = Runner(sink)
        sink.start(request.stored())

        def retain_prepare(*args, **kwargs):
            if boundary == "prepared-storage-refused":
                raise ProviderFailure(Problem.make(ErrorCode.STORAGE_FAILURE, "Prepared output could not be recorded"))
            prepared = yield from prepare(*args, **kwargs)
            assert prepared.path.is_file()
            scratch.append(prepared.path)
            return prepared

        def retain_reconcile(budget, transport, *, max_seconds, scaled=False):
            reconciliation.append((max_seconds, len(budget.requests)))
            if boundary == "cancel-after-reference-refusal":
                raise KeyboardInterrupt
            yield from reconcile(budget, transport, max_seconds=max_seconds, scaled=scaled)

        def progress(phase, **fields):
            phases.append(phase)
            if phase == "transcribe":
                events.append(fields["route"])
                if fields["route"] == extra:
                    if boundary == "second-before-dispatch":
                        raise KeyboardInterrupt
                    if boundary in ("reference-changed", "cancel-after-reference-refusal"):
                        scratch[-1].write_bytes(b"changed prepared audio")

        def transport(payload):
            calls.append(payload.backend)
            if boundary == "first-during-dispatch":
                raise KeyboardInterrupt
            return HTTPResponse(200, json_bytes({"text": "Synthetic " + str(len(calls))}))

        with monkeypatch.context() as patch:
            patch.setattr(surface, "prepare_audio", retain_prepare)
            patch.setattr(surface, "_reconcile_safely", retain_reconcile)
            try:
                result = runner.run(surface._pipeline(request, policy, sink.job_id, directory / "recovery",
                    TransportTools(duration=.25), lambda *_: pytest.fail("Unexpected local dispatch"), runner.observations,
                    directory, transport, None, None, progress))
            except (AttributeError, IndexError, KeyError, TypeError, ValueError) as error:
                pytest.fail(f"Pipeline work lost its retained lifecycle evidence: {error}")
        expected_prepared = boundary not in ("source-storage-refused", "prepared-storage-refused")
        assert bool(scratch) is expected_prepared and not any(path.exists() for path in scratch)
        assert phases.count("reconcile") == int(boundary in ("completed", "reference-changed", "cancel-after-reference-refusal"))
        assert source.is_file()
        return result, events, calls, reconciliation, published, tuple(runner.observations.records.values())

    result, events, calls, reconciliation, published, records = execute("completed")
    assert result.status.processing is Processing.SUCCEEDED
    assert events == [primary, extra, followup] and calls == ["openrouter", "openai", "openai"]
    assert reconciliation == [(2, 3)]
    [passes] = [r for r in records if r.kind == "transcription-passes"]
    assert [p["route"] for p in passes.data["passes"]] == events
    assert {p["projection"]["path"] for p in passes.data["passes"]} == {
        f"projections/{effect.header.id}.jsonl" for effect in published
    }
    assert [effect.header.options["route"] for effect in published] == events
    assert len({effect.header.options["source_plan_id"] for effect in published}) == 1
    [outcome] = [r for r in records if r.kind == "provider-outcome"]
    assert outcome.fallbacks == ()

    result, events, calls, reconciliation, published, records = execute("second-before-dispatch")
    assert result.status.processing is Processing.CANCELLED and result.status.result_kind is ResultKind.PARTIAL
    assert events == [primary, extra] and calls == ["openrouter"]
    assert reconciliation == [(0, 1)]
    [kept] = published
    retained_passes = [r for r in records if r.kind == "transcription-passes"]
    assert len(retained_passes) == 1
    [passes] = retained_passes
    assert passes.options["primary_projection_id"] == str(kept.header.id)
    assert [p["route"] for p in passes.data["passes"]] == [primary]
    [cancellation] = [r for r in records if r.kind == "cloud-generation-error"]
    assert cancellation.data == {"failure_type": "KeyboardInterrupt", "user_cancel": True}

    result, events, calls, reconciliation, published, records = execute("first-during-dispatch")
    assert result.status.processing is Processing.CANCELLED and result.status.result_kind is ResultKind.PARTIAL
    assert events == [primary] and calls == ["openrouter"]
    assert reconciliation == [(0, 1)] and len(published) == 1
    [attempt] = [r for r in records if r.kind == "cloud-request"]
    assert attempt.data["status"] == "cancelled" and not attempt.data["retry_scheduled"]


    for boundary, processing in (("reference-changed", Processing.FAILED),
                                 ("cancel-after-reference-refusal", Processing.CANCELLED)):
        result, events, calls, reconciliation, published, records = execute(boundary)
        assert result.status.processing is processing and result.status.result_kind is ResultKind.PARTIAL
        assert events == [primary, extra] and calls == ["openrouter"]
        assert reconciliation == [(2, 1)] and len(published) == 1
        assert any(p.code is ErrorCode.INVALID_REQUEST and p.field == "reference_pcm" for p in result.problems)
        failures = [r for r in records if r.kind == "cloud-generation-error"]
        assert bool(failures) is (processing is Processing.CANCELLED)
        if failures:
            assert failures[0].data["user_cancel"] is True

    for boundary, kind in (("source-storage-refused", ResultKind.NONE), ("prepared-storage-refused", ResultKind.PARTIAL)):
        result, events, calls, reconciliation, published, _ = execute(boundary)
        assert result.status.processing is Processing.FAILED and result.status.result_kind is kind
        assert not events and not calls and not published
        assert reconciliation == [(2, 0)]
        assert [p.code for p in result.problems] == [ErrorCode.STORAGE_FAILURE]


def test_continuation_keeps_completed_windows_and_obeys_exhausted_dispatch_evidence(media, monkeypatch):
    from dataclasses import replace

    from ai_transcribe import cloud
    from ai_transcribe.domain import EvidenceRecord, Status
    from ai_transcribe.engines import EngineContext, EngineResult
    from ai_transcribe.pipeline.effects import record_to
    from ai_transcribe.pipeline.retention import MemorySink
    from ai_transcribe.resolution import RoutePlan, resolve_plan

    source, work = media
    request = resolve(call={"source.location": str(source), "routing.prefer": "cloud", "routing.fallback": False,
                            "regions.mode": "off"})
    policy = ProviderPolicy(request, as_of="2026-10-05", credentials={"openai": True, "openrouter": True},
                            paths=LocalPaths(data=work / "data", cache=work / "cache", config=work / "config"))
    valid = RoutePlan.from_dict(resolve_plan(policy, 4).data)
    first, second, third = (entry.route for entry in valid.routes[:3])
    seed = Runner(MemorySink())
    tools = TransportTools(duration=4)
    acquired = seed.run(acquire_local_stage(source, retain_source=False, runner=tools))
    with seed.run(prepare_audio_stage(acquired, work_directory=work, runner=tools)) as prepared:
        mapped = seed.run(segment_audio_stage(prepared, segmenter=FixedSegmenter(2)))
        planned = seed.run(plan_chunks_stage(prepared, mapped, limits=EngineLimits(Producer("example", "1"))))
        left, right = planned.plan.chunks
        identifier = (left.id, right.id)
        producer = Producer("example", "1")
        price = Reference("records/price.json")
        busy = Problem.make(ErrorCode.CLOUD_UNAVAILABLE, "Rate limit exhausted")
        denied = Problem.make(ErrorCode.CREDENTIAL_UNAVAILABLE, "No credential supplied")
        cost = Problem.make(ErrorCode.COST_CEILING_EXCEEDED, "Continuation admission cannot fit")
        noted = Problem.make(ErrorCode.INVALID_REQUEST, "Qualified diagnostic from second route")

        def native(executing, route, current, *, completed=(), requests=(), unavailable=None, problems=()):
            stream = [{"record": "audio", "sample_rate": prepared.sample_rate}]
            for interval in executing.plan.chunks:
                if interval.id in completed or current is Processing.FAILED:
                    stream.extend((
                        {"record": "chunk-start", "chunk": {"id": interval.id}, "bounds": interval.worker_chunk(),
                         "sample_start": round(interval.input_start * prepared.sample_rate),
                         "sample_end": round(interval.input_end * prepared.sample_rate)},
                        {"record": "chunk-end", "chunk": {"id": interval.id},
                         "status": "complete" if interval.id in completed else "partial"},
                    ))
            rows = tuple(stream)
            record = EvidenceRecord(OpaqueId.mint(IdKind.RECORD), "inference", producer, {}, Status(current),
                                    (executing.record,), {"engine": route.engine, "backend": route.backend,
                                                          "requests": list(requests)})
            return EngineResult(executing, Reference(f"records/{record.id}.json"), rows, current,
                                unavailable, problems, observation=record)

        transient = {"route": first.id, "http_status": 429, "billing": "documented-unbilled"}
        pacing = {"route": first.id, "pacing_refusal": "pacing-wait-exceeds-cap",
                  "pacing": {"rate_limit_eligible": False}}

        def dispatch(transcript, *, remaining=(second, third), next_status=Processing.SUCCEEDED,
                     next_requests=(), next_problem=None, next_warnings=(), options=None):
            runner = Runner(MemorySink())
            context = EngineContext(policy.with_values(options or {}), work, planned, prepared, price, price, runner)
            seen, notices = [], []

            class Engine:
                def infer(self, route, current, fallback):
                    seen.append((route.id, tuple(c.id for c in current.planned.plan.chunks)))
                    assert route.id == second.id, "Continuation dispatched an unneeded additional route"
                    assert current.planned.plan.options["continuation_from_route"] == first.id
                    complete = (right.id,) if next_status is Processing.SUCCEEDED else ()
                    result = native(current.planned, route, next_status, completed=complete, requests=next_requests,
                                    unavailable=next_problem, problems=next_warnings)
                    yield from record_to(result.observation)
                    return result

            def fallback(previous, current, failure, proof):
                notices.append((previous.id, current.id, failure, proof))
                yield from ()

            with monkeypatch.context() as patch:
                patch.setattr(cloud, "cloud_engine", lambda *_: Engine())
                try:
                    result = runner.run(cloud.continue_rate_limited(first, transcript, context,
                        [(route, price) for route in remaining], lambda *_: pytest.fail("Unexpected transport"), fallback))
                except (AttributeError, IndexError, KeyError, TypeError, ValueError) as error:
                    pytest.fail(f"Continuation lost its retained attempt and source-window evidence: {error}")
            return result, seen, notices

        start = native(planned, first, Processing.FAILED, completed=(left.id,), requests=(transient,), unavailable=busy)
        for requests in ((transient,), (transient, pacing),
                         ({**pacing, "pacing": {"rate_limit_eligible": True}},)):
            initial = replace(start, observation=replace(start.observation, data={**start.observation.data,
                                                                                 "requests": list(requests)}))
            result, seen, notices = dispatch(initial)
            assert seen == [(second.id, (right.id,))]
            assert notices == [(first.id, second.id, busy, price)]
            assert result.status is Processing.SUCCEEDED
            assert [row["chunk"]["id"] for row in result.rows if row["record"] == "chunk-end"] == list(identifier)
            assert result.planned.plan.options["source_plan_id"] == str(planned.plan.id)
            assert result.chunk_routes == {left.id: first.id, right.id: second.id}
            assert result.observation.data["requested_model"] == "mixed"
            assert [item["route"] for item in result.observation.data["route_inferences"]] == [first.id, second.id]

        for requests in (({**transient, "retry_scheduled": True},),
                         ({**transient, "http_status": 200, "pacing": {"rate_limit_eligible": True}},)):
            initial = replace(start, observation=replace(start.observation, data={**start.observation.data,
                                                                                 "requests": list(requests)}))
            result, seen, notices = dispatch(initial)
            assert result is initial and not seen and not notices

        result, seen, notices = dispatch(start, remaining=())
        assert result is start and not seen and not notices

        for refusal, requests, warnings, expected in (
            (denied, (), (), denied),
            (cost, ({"route": second.id, "http_status": 503, "billing": "output-present"},), (), cost),
            (denied, (), (noted,), noted),
        ):
            result, seen, notices = dispatch(start, next_status=Processing.UNAVAILABLE, next_requests=requests,
                                             next_problem=refusal, next_warnings=warnings)
            assert seen == [(second.id, (right.id,))]
            assert len(notices) == 1
            assert result.status is Processing.FAILED and result.problems == (expected,)
            assert result.chunk_routes == {left.id: first.id}
            assert result.observation.data["engine"] == first.engine
            assert result.observation.data["requested_model"] == first.model


def test_source_custody_binds_citation_hold_and_fallback_to_the_observed_bytes(media, monkeypatch):
    from ai_transcribe import custody
    from ai_transcribe.pipeline.retention import MemorySink

    source, _ = media
    retains, holds = [], []

    class Sink(MemorySink):
        def retain(self, effect):
            if isinstance(effect, File):
                retains.append(effect)
            return super().retain(effect)

    class HoldInterrupted(RuntimeError):
        indeterminate = True

    runner = Runner(Sink())
    acquired = runner.run(acquire_local_stage(source, retain_source=False, runner=TransportTools(duration=1)))
    identity = acquired.facts.content.to_dict()
    held = {"disposition": "held", "identity": identity, "receipt": {"archive": "synthetic receipt"}}

    def deposit(client, observation, path):
        assert observation == acquired.observation and path == source
        holds.append(client)
        if client == "interrupted":
            raise HoldInterrupted("hold receipt unavailable")
        return held

    monkeypatch.setattr(custody, "deposit_source", deposit)

    def use(value, client, *, keep=False, only_hold=False, reason=None):
        try:
            current, data, ref = runner.run(custody.keep_acquired_stage(
                value, client=client, keep=keep, only_hold=only_hold, reason=reason,
            ))
        except (AttributeError, KeyError, TypeError, ValueError) as error:
            pytest.fail(f"Source custody lost its qualified disposition: {error}")
        record = runner.observations.records[ref.path]
        assert record.data == data
        assert record.options == {"keep_source": keep, "keep_source_in_hold": only_hold}
        assert record.references == tuple(ref for ref in (current.record, current.source) if ref is not None)
        return current, data, record.status.processing

    current, data, status = use(acquired, None)
    assert current is acquired and data == {"disposition": "cited", "identity": identity}
    assert status is Processing.SUCCEEDED and retains == holds == []

    current, data, status = use(acquired, "available", keep=True)
    assert current is acquired and data == held and status is Processing.SUCCEEDED
    assert retains == [] and holds == ["available"]

    current, data, status = use(acquired, "interrupted", keep=True, only_hold=True)
    assert current is acquired and retains == []
    assert data == {"disposition": "not-kept", "identity": identity, "reason": "hold receipt unavailable",
                    "hold_state": "indeterminate", "recovery_source": str(source)}
    assert status is Processing.FAILED

    retained, data, status = use(acquired, "interrupted", keep=True)
    assert len(retains) == 1 and retains[0].expected == acquired.facts.content
    assert retained.source is not None and retained.path == source
    assert data == {"disposition": "retained-locally", "identity": identity, "source": retained.source.to_dict(),
                    "reason": "hold receipt unavailable", "hold_state": "indeterminate"}
    assert status is Processing.SUCCEEDED

    current, data, status = use(retained, None, keep=True, reason="no registered hold")
    assert current is retained and len(retains) == 1
    assert data == {"disposition": "retained-locally", "identity": identity, "source": retained.source.to_dict(),
                    "reason": "no registered hold", "hold_state": "not-deposited"}
    assert status is Processing.SUCCEEDED


def test_region_pass_distinguishes_changed_authority_integrity_and_detector_failure(media, monkeypatch):
    from dataclasses import replace

    from ai_transcribe import region_pass
    from ai_transcribe.domain import Classification, Selection
    from ai_transcribe.local.assets import LocalError
    from ai_transcribe.pipeline.retention import MemorySink

    source, work = media
    paths = LocalPaths(data=work / "data", cache=work / "cache", config=work / "config")
    defaults = LocalPaths(data=work / "default-data", cache=work / "default-cache", config=work / "default-config")
    seed = Runner(MemorySink())
    tools = TransportTools(duration=1)
    acquired = seed.run(acquire_local_stage(source, retain_source=False, runner=tools))
    with seed.run(prepare_audio_stage(acquired, work_directory=work, runner=tools)) as prepared:
        mapped = seed.run(segment_audio_stage(prepared, segmenter=FixedSegmenter()))
        planned = seed.run(plan_chunks_stage(prepared, mapped, limits=EngineLimits(Producer("example", "1"))))

        def run(case, *, supplied=False):
            runner = Runner(MemorySink(), seed.observations)
            verified = []
            identity = {"identity_digest": "sample detector"}

            def verify(provider, *, paths):
                assert provider == "phonotope" and paths == expected_paths
                verified.append(provider)
                if case == "missing":
                    raise LocalError("regions-unavailable", "Missing observed executable", "Register detector")
                selected = {"identity_digest": "foreign detector"} if case == "changed" and len(verified) > 1 else identity
                return SimpleNamespace(identity=selected, verification={"verified": True})

            class Adapter:
                def observe(self, reference, executable, *, work_directory, options):
                    assert reference is prepared and executable.identity == identity and work_directory == work
                    assert options == {"device": "cpu", "threads": 1}
                    if case == "system":
                        raise OSError("failed detector read")
                    if case == "detector":
                        raise LocalError("regions-failed", "Detector refused", "Retry detector")
                    if case == "integrity":
                        return None, None
                    diagnostic = {"passes": [{"outcome": {"status": case}}]} if case in ("failed", "unavailable") else {}
                    yield from ()
                    return replace(mapped.speech_map, options={**mapped.speech_map.options, **diagnostic}), None

            expected_paths = paths if supplied else defaults
            adapter = Adapter()
            before = set(runner.observations.records)
            def default_adapter():
                assert not supplied, "Explicit adapter was ignored"
                return adapter

            with monkeypatch.context() as patch:
                patch.setattr(region_pass, "verify_executable", verify)
                patch.setattr(region_pass, "LocalPaths", lambda: defaults)
                patch.setattr(region_pass, "PhonotopeRegionsAdapter", default_adapter)
                try:
                    result = runner.run(region_pass.classify_regions_stage(
                        runner.observations, prepared, planned, mapped, adapter=adapter if supplied else None,
                        paths=paths if supplied else None,
                        work_directory=work,
                    ))
                except (AttributeError, KeyError, TypeError, ValueError) as error:
                    pytest.fail(f"The detector pass lost its observed authority or integrity evidence: {error}")
            latest = {k: v for k, v in runner.observations.records.items() if k not in before}
            plans = [value for value in latest.values() if value.kind == "pass-plan"]
            assert len(plans) == 1
            [plan] = plans
            evidence = latest[result.record.path]
            assert plan.data["provider"]["id"] == "local:phonotope"
            assert Reference(f"records/{plan.id}.json") in evidence.references
            assert result.entry["status"] == evidence.status.to_dict()
            return result, evidence, len(verified)

        for case, kind in (("healthy", ResultKind.NONEMPTY), ("failed", ResultKind.PARTIAL),
                           ("unavailable", ResultKind.PARTIAL)):
            result, record, checks = run(case, supplied=case != "healthy")
            assert not result.problem and not result.integrity_failure
            assert result.detected.speech_map.options["executable_identity_digest"] == "sample detector"
            assert (record.status.processing, record.status.result_kind, checks) == (Processing.SUCCEEDED, kind, 2)

        for case, code, checks in (("missing", ErrorCode.REGIONS_UNAVAILABLE, 1), ("changed", ErrorCode.EXECUTABLE_CHANGED, 2)):
            result, record, actual = run(case, supplied=True)
            assert result.detected is None and not result.integrity_failure
            assert result.problem.code is code and record.status.processing is Processing.UNAVAILABLE
            assert actual == checks

        for case in ("system", "detector"):
            result, record, checks = run(case, supplied=True)
            assert result.problem.code is ErrorCode.REGIONS_FAILED and not result.integrity_failure
            assert (record.status.processing, record.status.result_kind, checks) == (Processing.FAILED, ResultKind.NONE, 1)
            assert result.detected is not None
            assert all(r.classification is Classification.UNKNOWN and r.selection is Selection.SELECTED
                       for r in result.detected.speech_map.regions)
            assert result.detected.speech_map.options["detector_failure"] == result.problem.to_dict()

        result, record, checks = run("integrity", supplied=True)
        assert result.detected is None and result.integrity_failure
        assert result.problem.code is ErrorCode.INVALID_REQUEST and result.problem.field == "regions"
        assert record.status.processing is Processing.FAILED and checks == 2


def test_generation_enrichment_changes_only_completed_authoritative_attempt_rows(media):
    from dataclasses import replace

    from ai_transcribe.cloud_generation import enrich_result
    from ai_transcribe.domain import EvidenceRecord, Status
    from ai_transcribe.engines import EngineContext, EngineResult, ResponseSource
    from ai_transcribe.pipeline.retention import MemorySink

    source, work = media
    request = resolve(call={"source.location": str(source), "regions.mode": "off",
                            "routing.model": "openrouter:microsoft/mai-transcribe-2"})
    policy = ProviderPolicy(request, as_of="2026-10-05", credentials={"openrouter": True},
                            paths=LocalPaths(data=work / "data", cache=work / "cache", config=work / "config"))
    producer = Producer("example", "1")
    runner = Runner(MemorySink())
    tools = TransportTools(duration=4)
    acquired = runner.run(acquire_local_stage(source, retain_source=False, runner=tools))
    with runner.run(prepare_audio_stage(acquired, work_directory=work, runner=tools)) as prepared:
        mapped = runner.run(segment_audio_stage(prepared, segmenter=FixedSegmenter(2)))
        planned = runner.run(plan_chunks_stage(prepared, mapped, limits=EngineLimits(producer)))
        completed, partial = planned.plan.chunks
        route, other = "openrouter:microsoft/mai-transcribe-2", "openrouter:example/steady"
        response = work / "first-response.json"
        payload = b'{"text":"provider qualified wording"}'
        response.write_bytes(payload)
        body_ref = Reference("files/http-response.bin")

        def request_row(chunk, owner=route, status="succeeded"):
            return {"attempt_id": str(OpaqueId.mint(IdKind.ATTEMPT)), "interval": chunk.to_dict(),
                    "route": owner, "status": status, "identity_source": "generation-lookup",
                    "response": body_ref.to_dict(), "response_bytes": len(payload)}

        winner = request_row(completed)
        prior = request_row(completed, status="failed")
        foreign = request_row(completed, owner=other)
        incomplete = request_row(partial)
        lookup_ref = Reference("records/qualified-generation.json")
        records = (winner, prior, foreign, incomplete)
        original = [{"record": "audio", "sample_rate": prepared.sample_rate}]
        for chunk, state in ((completed, "complete"), (partial, "partial")):
            original.extend((
                {"record": "chunk-start", "chunk": {"id": chunk.id}, "bounds": chunk.worker_chunk(),
                 "sample_start": round(chunk.input_start * prepared.sample_rate),
                 "sample_end": round(chunk.input_end * prepared.sample_rate)},
                {"record": "segment", "chunk": {"id": chunk.id}, "native": {"text": "prior wording"}},
                {"record": "chunk-end", "chunk": {"id": chunk.id}, "status": state},
            ))
        ref = Reference("records/initial-inference.json")
        original_attempts = [{k: v for k, v in row.items() if k != "identity_source"} for row in records]
        observation = EvidenceRecord(OpaqueId.mint(IdKind.RECORD), "inference", producer, {}, Status(Processing.FAILED),
                                     (planned.record,), {"requests": original_attempts})
        base = EngineResult(planned, ref, tuple(original), Processing.FAILED,
                            chunk_routes={completed.id: route, partial.id: route}, observation=observation,
                            response_sources={winner["attempt_id"]: ResponseSource(response, body_ref, Sha256.of(payload))})
        context = EngineContext(policy, work, planned, prepared, ref, ref, runner)
        assert runner.run(enrich_result(base, context)) is base

        def enrich(result):
            try:
                return runner.run(enrich_result(result, context))
            except (AttributeError, KeyError, OSError, TypeError, ValueError) as error:
                pytest.fail(f"Generation enrichment used an unauthorized or incomplete response: {error}")

        for row in records:
            context.budget.reconciled[row["attempt_id"]] = (row, lookup_ref)
        updated = enrich(base)
        rows = [(r["chunk"]["id"], r["native"]["text"]) for r in updated.rows if r["record"] == "segment"]
        assert rows == [(completed.id, "provider qualified wording"), (partial.id, "prior wording")]
        assert updated.observation.kind == "cloud-generation-inference"
        assert [s["route"] for s in updated.observation.data["route_suppliers"]] == [route]
        assert updated.observation.references[:2] == (ref, lookup_ref)
        assert [runner.observations.artifacts[r.path].role for r in updated.observation.references[2:]] == ["engine-output"]

        context.budget.reconciled.clear()
        context.budget.reconciled[prior["attempt_id"]] = (prior, lookup_ref)
        unchanged = enrich(replace(base, response_sources={}))
        assert unchanged.rows == base.rows and unchanged.observation.references == (ref, lookup_ref)


def test_transport_planning_keeps_root_window_and_accepts_exact_upload_cap(media, monkeypatch):
    import re
    from dataclasses import replace
    from pathlib import Path
    from subprocess import CompletedProcess

    from ai_transcribe import catalog
    from ai_transcribe.cloud import transport_plan
    from ai_transcribe.engines import EngineContext
    from ai_transcribe.pipeline.retention import MemorySink
    from ai_transcribe.resolution import RoutePlan, resolve_plan

    source, work = media
    model = "microsoft/mai-transcribe-2"
    limit = 64
    candidates = catalog.cloud_candidates()
    monkeypatch.setattr(catalog, "cloud_candidates", lambda: tuple(
        replace(row, media_policy=replace(row.media_policy, max_chunk_bytes=limit)) if row.model == model else row
        for row in candidates
    ))
    request = resolve(call={"source.location": str(source), "routing.model": f"openrouter:{model}",
                            "regions.mode": "off"})
    policy = ProviderPolicy(request, as_of="2026-10-05", credentials={"openrouter": True},
                            paths=LocalPaths(data=work / "data", cache=work / "cache", config=work / "config"))
    [selected] = RoutePlan.from_dict(resolve_plan(policy, 8, route=f"openrouter:{model}").data).routes
    runner = Runner(MemorySink())
    tools = TransportTools(duration=8)
    acquired = runner.run(acquire_local_stage(source, retain_source=False, runner=tools))

    def encode(argv):
        if "-af" in argv and (match := re.search(r"atrim=start_sample=(\d+):end_sample=(\d+)", argv[argv.index("-af") + 1])):
            first, last = map(int, match.groups())
            count = limit + int(last - first > 32000)
            identity = f"{first}:{last}".encode()
            Path(argv[-1]).write_bytes(identity.ljust(count, b"x"))
            return CompletedProcess(argv, 0, b"", b"synthetic transport log")
        return tools(argv)

    with runner.run(prepare_audio_stage(acquired, work_directory=work, runner=tools)) as prepared:
        mapped = runner.run(segment_audio_stage(prepared, segmenter=FixedSegmenter()))
        plan = runner.run(plan_chunks_stage(prepared, mapped, limits=EngineLimits(Producer("example", "1"))))
        [root] = plan.plan.chunks
        context = EngineContext(policy, work, plan, prepared, plan.record, plan.record, runner)
        context = replace(context, runner=encode)
        try:
            output, adaptations = runner.run(transport_plan(selected.route, context))
        except (AttributeError, KeyError, TypeError, ValueError, ProviderFailure) as error:
            pytest.fail(f"Valid bounded upload intervals did not retain their root ownership: {error}")
        ranges = [(chunk.core_start, chunk.core_end) for chunk in output.plan.chunks]
        assert ranges == [(0, 2), (2, 4), (4, 6), (6, 8)]
        assert output.plan.parents == (root,)
        assert all(chunk.parent_id == root.id for chunk in output.plan.chunks)
        evidence = runner.observations.records[output.record.path]
        assert evidence.data["plan"] == output.plan.to_dict() and evidence.data["adaptations"] == adaptations
        assert [record["interval"]["core_end"] for record in evidence.data["rejected_adaptations"]] == [8, 4, 8]
        assert len(adaptations) == 4 and all(adaptation["bytes"] == limit for adaptation in adaptations)
        for adaptation, interval in zip(adaptations, output.plan.chunks, strict=True):
            assert adaptation["interval"] == interval.to_dict()
            assert adaptation.get("adaptation") == "reference-pcm-reencode"
            assert adaptation.get("min_region_seconds") == 2 and adaptation.get("min_region_samples") == 32000
            log = adaptation.get("log")
            assert log and runner.observations.artifacts[log["path"]].role == "transport-log"


def test_pipeline_retains_only_audio_not_already_held(media):
    from pathlib import Path

    from ai_transcribe.pipeline.retention import MemorySink
    from support.hold_deposit import HoldCLI

    source, temporary = media
    for label, codec, video, keep, hold_only, disposition, retain, file_roles in (
        ("cited", "aac", False, False, False, "cited", False, ()),
        ("local-opus", "opus", False, True, False, "retained-locally", True, ("acquired-media",)),
        ("held-opus", "opus", False, True, False, "held", False, ()),
        ("held-video", "opus", True, True, False, "held", True, ("retained-audio",)),
        ("held-aac", "aac", False, True, False, "held", True, ("retained-audio",)),
        ("hold-only-aac", "aac", False, True, True, "held", False, ()),
    ):
        directory = temporary / label
        directory.mkdir()
        holds = HoldCLI(directory / "archive") if disposition == "held" else None
        call = {"source.location": str(source), "routing.model": "openai:gpt-transcribe", "regions.mode": "off",
                "custody.retain_source": keep, "custody.hold_only": hold_only}
        if holds:
            call.update({f"custody.{key}": value for key, value in holds.config.items()})
        request = resolve(call=call)
        paths = LocalPaths(data=directory / "data", cache=directory / "cache", config=directory / "config")
        policy = ProviderPolicy(request, as_of="2026-10-05", paths=paths, credentials={"openai": True})
        files = []

        class Sink(MemorySink):
            def retain(self, effect):
                if isinstance(effect, File) and effect.role in ("acquired-media", "retained-audio"):
                    files.append((effect.role, Sha256.of(effect.path.read_bytes())))
                return super().retain(effect)

        tools = TransportTools(duration=.25, codec=codec)

        def media_tools(argv):
            result = tools(argv)
            if video and argv[0] == "ffprobe" and Path(argv[-1]) == source:
                data = json.loads(result.stdout)
                data["streams"].append({"index": 1, "codec_type": "video", "codec_name": "vp9"})
                result.stdout = json_bytes(data)
            return result

        sink = Sink()
        sink.start(request.stored())
        execution = Runner(sink)
        result = execution.run(_pipeline(request, policy, sink.job_id, directory / "recovery", media_tools,
            lambda *_: pytest.fail("Unexpected local dispatch"), execution.observations, directory,
            lambda _: HTTPResponse(200, b'{"text":"Retained audio witness."}'), None, holds, lambda *_, **__: None))
        assert result.status.processing is Processing.SUCCEEDED, (label, result.problems)
        records = tuple(execution.observations.records.values())
        [custody] = [record for record in records if record.kind == "source-custody"]
        [prepared] = [record for record in records if record.kind == "preparation"]
        assert custody.data["disposition"] == disposition
        assert custody.data["identity"]["sha256"] == str(Sha256.of(source.read_bytes()))
        assert prepared.options["retain_source"] is retain, label
        digest = Sha256.of(b"derived opus audio") if file_roles == ("retained-audio",) else Sha256.of(source.read_bytes())
        assert files == [(role, digest) for role in file_roles], label
        if holds:
            assert [command for command, _ in holds.calls] == ["resolve", "deposit", "verify"]


def test_pipeline_fallback_keeps_typed_cause_and_only_eligible_profiles(media, monkeypatch):
    from dataclasses import replace

    from ai_transcribe import provider, surface
    from ai_transcribe.domain import EvidenceRecord, Status
    from ai_transcribe.local.assets import LocalError
    from ai_transcribe.pipeline.effects import record_to
    from ai_transcribe.pipeline.retention import MemorySink
    from ai_transcribe.provider import EligibilityCheck

    source, temporary = media
    digest = str(Sha256.of(b"model"))
    local_id = "local:faster-whisper:large-v3:cuda"
    cloud_id = "openai:example-mini"
    cuda = RouteObservation(local_id, "local", "faster-whisper", "large-v3", "cuda",
                            digest, None, None, None, "native", "native", None, "unqualified",
                            {}, CostEstimate(0, 0, 0, .20), ())
    cpu = replace(cuda, id="local:faster-whisper:large-v3:cpu", profile="cpu")
    other = replace(cuda, id="local:faster-whisper:turbo:other", model="turbo", profile="other",
                    model_digest=str(Sha256.of(b"another model")))
    unavailable = replace(cuda, id="local:faster-whisper:large-v3:unavailable", profile="unavailable",
                          checks=(EligibilityCheck("runtime", False, "engine-not-installed"),))
    allowed_cloud_fallback = ErrorCode.LOCAL_RESOURCES_UNAVAILABLE
    denied_cloud_fallback = ErrorCode.EXECUTABLE_CHANGED

    def run(label, prefer, fallback, problem):
        directory = temporary / label
        directory.mkdir()
        request = resolve(call={"source.location": str(source), "routing.prefer": prefer, "routing.fallback": fallback,
                                "routing.preset": "cheap", "regions.mode": "off", "hints.languages": ("en",)})
        paths = LocalPaths(data=directory / "data", cache=directory / "cache", config=directory / "config")
        policy = ProviderPolicy(request, as_of="2026-10-05", paths=paths,
                                credentials={"openai": label != "only-failed-local"})
        sink = MemorySink()
        sink.start(request.stored())
        execution = Runner(sink)
        dispatches, contexts, progress = [], [], []

        def infer(route, policy, worker, work, planned, prepared, route_ref, price_ref, reason, **context):
            contexts.append((route.id, reason, context["available_local_profiles"], context["recovery_preset"]))
            current = problem if route.id == local_id else None
            status = Processing.UNAVAILABLE if current else Processing.SUCCEEDED
            ref = yield from record_to(EvidenceRecord(OpaqueId.mint(IdKind.RECORD), "witness-local-inference",
                Producer("test", "1"), {}, Status(status), (route_ref, price_ref, planned.record), {"route": route.id}))
            return current, ref, (), status

        def transport(request):
            dispatches.append(request.backend)
            if prefer == "cloud":
                return HTTPResponse(403, b'{"error":{"message":"Synthetic cloud refusal"}}')
            return HTTPResponse(200, b'{"text":"Authorized cloud fallback."}')

        def local_routes(*_):
            if label == "observation-refused":
                raise LocalError("engine-not-installed", "Synthetic runtime lock failure", "Restore the lock")
            if label == "no-cloud-escalation":
                return cuda, unavailable
            if label == "only-failed-local":
                return (cuda,)
            return cuda, cpu, other, unavailable

        monkeypatch.setattr(provider, "_local_routes", local_routes)
        monkeypatch.setattr(surface, "_infer_stage", infer)
        try:
            result = execution.run(surface._pipeline(request, policy, sink.job_id, directory / "recovery",
                TransportTools(duration=.25), lambda *_: pytest.fail("Unexpected worker launch"), execution.observations,
                directory, transport, None, None, lambda phase, **fields: progress.append((phase, fields))))
        except AttributeError as error:
            pytest.fail(f"Pipeline lost the typed route decision: {error}")
        [outcome] = [record for record in execution.observations.records.values() if record.kind == "provider-outcome"]
        return result, contexts, dispatches, progress, outcome.fallbacks

    problem = Problem.make(allowed_cloud_fallback, "Synthetic resource shortage")
    result, local, dispatches, progress, fallbacks = run("no-local-capacity", "local", True, problem)
    assert result.status.processing is Processing.SUCCEEDED, result.problems
    assert local == [(local_id, None, ("cuda", "cpu"), "cheap")]
    assert dispatches == ["openai"]
    [fallback] = fallbacks
    assert (fallback.from_route, fallback.to_route, fallback.reason) == (local_id, cloud_id, problem)
    assert fallback.estimate.price_evidence is not None
    assert ("fallback", {"previous": local_id, "route": cloud_id, "reason": problem.code.value}) in progress

    problem = Problem.make(ErrorCode.ENGINE_NOT_INSTALLED, "Synthetic runtime unavailable")
    result, local, dispatches, _, fallbacks = run("try-cpu", "local", True, problem)
    assert result.status.processing is Processing.SUCCEEDED and dispatches == []
    assert local == [(local_id, None, ("cuda", "cpu"), "cheap"), (cpu.id, problem, ("cuda", "cpu"), "cheap")]
    [fallback] = fallbacks
    assert (fallback.from_route, fallback.to_route, fallback.reason) == (local_id, cpu.id, problem)

    problem = Problem.make(denied_cloud_fallback, "Synthetic executable identity changed")
    result, local, dispatches, _, fallbacks = run("no-cloud-escalation", "local", True, problem)
    assert [route for route, *_ in local] == [local_id] and not dispatches
    assert fallbacks == () and result.problems == (problem,)

    result, local, dispatches, _, fallbacks = run("cloud-refusal", "cloud", True, None)
    assert result.status.processing is Processing.SUCCEEDED and dispatches == ["openai"]
    assert len(local) == 1 and local[0][0] == local_id and local[0][1] is not None
    assert local[0][1].code is ErrorCode.CREDENTIAL_UNAVAILABLE
    assert local[0][2:] == (("cuda", "cpu"), "cheap")

    problem = Problem.make(ErrorCode.ENGINE_NOT_INSTALLED, "Synthetic runtime unavailable")
    result, local, dispatches, _, fallbacks = run("only-failed-local", "local", True, problem)
    assert result.problems == (problem,) and fallbacks == () and not dispatches
    assert [identifier for identifier, *_ in local] == [local_id]

    result, local, dispatches, _, fallbacks = run("observation-refused", "local", False, None)
    assert result.status.processing is Processing.FAILED and local == dispatches == []
    assert [(problem.code, problem.field) for problem in result.problems] == [
        (ErrorCode.ENGINE_NOT_INSTALLED, "runtime.lock"),
    ]
    assert fallbacks == ()


def test_chunk_plans_preserve_exact_sample_caps_and_source_lineage(media):
    from dataclasses import replace

    from ai_transcribe.domain import Classification, Selection, SpeechMap, SpeechRegion
    from ai_transcribe.pipeline.retention import MemorySink
    from support.regions import MapSegmenter

    source, work = media
    execution = Runner(MemorySink())
    producer = Producer("sample-planner", "1")
    tools = TransportTools(duration=10)

    def refuse(stage, field, reason):
        with pytest.raises((AttributeError, TypeError, ValueError, ProviderFailure)) as error:
            execution.run(stage)
        assert isinstance(error.value, ProviderFailure)
        assert error.value.problem.field == field and reason in error.value.problem.message

    acquired = execution.run(acquire_local_stage(source, retain_source=False, runner=tools))
    with execution.run(prepare_audio_stage(acquired, work_directory=work, runner=tools)) as reference:
        metadata = {"label_regions": [], "active_labels": {}, "region_observations": {},
                    "disagreements": [], "passes": [], "vocal_track": {"samples": reference.samples, "runs": []}}
        options = {"min_region_seconds": 1, "region_policy": {"mode": "gate"},
                   "region_policy_qualification": {"revision": "example-qualification"}, **metadata}
        regions = tuple(SpeechRegion(OpaqueId.mint(IdKind.RECORD), left, right,
            Classification.UNCLASSIFIED, Selection.SELECTED if keep else Selection.NOT_SELECTED, "synthetic map")
            for left, right, keep in ((0, 2, False), (2, 8, True), (8, 10, False)))
        mapping = SpeechMap(OpaqueId.mint(IdKind.SEGMENTATION), reference.duration, producer, (reference.record,),
                            regions, options)
        try:
            segmented = execution.run(segment_audio_stage(reference, segmenter=MapSegmenter(mapping)))
        except ProviderFailure as error:
            pytest.fail(f"Qualified speech map could not be retained: {error}")
        record = execution.observations.records[segmented.record.path]
        assert record.data["speech_map"] == mapping.to_dict()
        assert record.options == {**{key: value for key, value in options.items() if key not in metadata},
                                  "options_from": "data.speech_map"}

        shorter = replace(mapping, duration=8, regions=regions[:2])
        for invalid_map in (shorter, replace(mapping, references=()),
                            replace(mapping, regions=(regions[0], replace(regions[1], id=regions[0].id), regions[2]))):
            refuse(segment_audio_stage(reference, segmenter=MapSegmenter(invalid_map)), "segmentation", "full-duration map")
        refuse(plan_chunks_stage(reference, replace(segmented, speech_map=shorter), limits=EngineLimits(producer)),
               "segmentation", "duration differs")
        refuse(plan_chunks_stage(reference, segmented, limits=EngineLimits(producer, max_input_seconds=.000001)),
               "engine_limits", "contains no reference samples")
        corrupt = SimpleNamespace(to_bytes=lambda: b'{"engine":false}')
        refuse(plan_chunks_stage(reference, segmented, limits=corrupt), "engine_limits", "valid recorded engine limits")
        fractional = .5 / (reference.sample_rate * 1_000_000)
        zero_width = replace(mapping, regions=(replace(regions[1], start=0, end=fractional),
            replace(regions[0], start=fractional, end=10)))
        refuse(plan_chunks_stage(reference, replace(segmented, speech_map=zero_width), limits=EngineLimits(producer)),
               "segmentation", "must contain reference samples")

        def retained(stage):
            try:
                value = execution.run(stage)
            except (AttributeError, KeyError, TypeError, ValueError, ProviderFailure) as error:
                pytest.fail(f"Qualified chunk limits did not retain a usable plan: {error}")
            evidence = execution.observations.records[value.record.path]
            assert evidence.data["plan"] == value.plan.to_dict()
            assert evidence.references == value.plan.references and evidence.options == value.plan.options
            return value

        def geometry(plan):
            rate = reference.sample_rate
            return [(item.id, item.parent_id, *(round(getattr(item, name) * rate) for name in (
                        "core_start", "core_end", "input_start", "input_end"))) for item in plan.chunks]

        exact = retained(plan_chunks_stage(reference, segmented, limits=EngineLimits(producer, max_input_seconds=8)))
        rate = reference.sample_rate
        assert geometry(exact.plan) == [("chunk-2", None, 2 * rate, 8 * rate, rate, 9 * rate)]
        assert exact.plan.parents == ()
        assert exact.vocal_track == metadata["vocal_track"]
        assert exact.plan.options | {"region_policy": options["region_policy"],
            "region_policy_qualification": options["region_policy_qualification"],
            "vocal_track_reference": segmented.record.to_dict()} == exact.plan.options

        limits = EngineLimits(producer, max_input_seconds=6, max_input_samples=5 * rate)
        split = retained(plan_chunks_stage(reference, segmented, limits=limits))
        assert geometry(split.plan) == [
            ("chunk-2.1", "chunk-2", 2 * rate, 5 * rate, rate, 6 * rate),
            ("chunk-2.2", "chunk-2", 5 * rate, 8 * rate, 4 * rate, 9 * rate),
        ]
        assert split.plan.parents == exact.plan.chunks
        narrow = retained(plan_chunks_stage(reference, segmented, limits=EngineLimits(
            producer, max_input_samples=8 * rate - 1)))
        assert len(narrow.plan.chunks) == 2 and narrow.plan.parents == exact.plan.chunks

        rebound = retained(bound_plan_stage(reference, exact, max_input_seconds=5))
        assert geometry(rebound.plan) == geometry(split.plan)
        assert rebound.plan.parents == exact.plan.chunks
        assert rebound.plan.references == (*exact.plan.references, exact.record)
        assert rebound.plan.options["source_plan_id"] == str(exact.plan.id)

        old_options = {key: value for key, value in split.plan.options.items() if key != "vocal_track_reference"}
        legacy = replace(split, plan=replace(split.plan, options={**old_options, "vocal_track": split.vocal_track}))
        unchanged = retained(bound_plan_stage(reference, legacy, max_input_seconds=5))
        assert unchanged.plan.chunks == split.plan.chunks and unchanged.plan.parents == split.plan.parents
        assert "vocal_track" not in unchanged.plan.options
        assert unchanged.plan.options.get("vocal_track_reference") == segmented.record.to_dict()
        assert unchanged.vocal_track == split.vocal_track

        narrower = retained(bound_plan_stage(reference, split, max_input_seconds=4))
        assert geometry(narrower.plan) == [
            ("chunk-2.1.1", "chunk-2", 2 * rate, 4 * rate, rate, 5 * rate),
            ("chunk-2.1.2", "chunk-2", 4 * rate, 5 * rate, 3 * rate, 6 * rate),
            ("chunk-2.2.1", "chunk-2", 5 * rate, 7 * rate, 4 * rate, 8 * rate),
            ("chunk-2.2.2", "chunk-2", 7 * rate, 8 * rate, 6 * rate, 9 * rate),
        ]
        assert narrower.plan.parents == split.plan.parents

    tools = TransportTools(duration=1 / 16000)
    acquired = execution.run(acquire_local_stage(source, retain_source=False, runner=tools))
    with execution.run(prepare_audio_stage(acquired, work_directory=work, runner=tools)) as reference:
        segmented = execution.run(segment_audio_stage(reference))
        tiny = retained(plan_chunks_stage(reference, segmented, limits=EngineLimits(producer, max_input_samples=1),
                                          padding_seconds=0))
        assert tiny.plan.samples == 1
        assert tiny.plan.options["min_region_seconds"] == 2
        assert geometry(tiny.plan) == [("chunk-1", None, 0, 1, 0, 1)]


def test_detector_selection_binds_sample_partition_and_each_qualifying_supplier(media):
    from dataclasses import replace

    from ai_transcribe.domain import Classification, Selection
    from ai_transcribe.pipeline.retention import MemorySink
    from ai_transcribe.region_policy import DEFAULT_QUALIFICATION, RegionPolicy
    from ai_transcribe.regions import RegionSegmenter
    from ai_transcribe.segment import SegmentedAudio
    from support.regions import low, region_map_stage, vocal

    source, work = media
    execution = Runner(MemorySink())
    tools = TransportTools(duration=10)
    acquired = execution.run(acquire_local_stage(source, retain_source=False, runner=tools))

    with execution.run(prepare_audio_stage(acquired, work_directory=work, runner=tools)) as reference:
        rate = reference.sample_rate
        suppliers = {name: Producer(f"synthetic-{name}", "1") for name in ("speech", "singing", "music")}

        def detected(cells, name):
            path = work / name
            mapping = execution.run(region_map_stage(reference, cells, keep_track=True, track_path=path))
            regions = tuple(replace(region, labels=tuple(replace(label, detector=suppliers[label.label])
                for label in region.labels)) for region in mapping.regions)
            mapping = replace(mapping, regions=regions)
            return SegmentedAudio(mapping, Reference(f"records/{mapping.id}.json"), reference.content.sha256,
                                  vocal_path=path)

        observed = detected([vocal(2), low(8), vocal(10, singing=True)], "mixed.track")
        outside = detected([low(3), vocal(6), low(10)], "edges.track")
        partial = detected([low(3), (6, {}, Classification.UNKNOWN), vocal(10)], "partial.track")

        def select(source, policy):
            try:
                return RegionSegmenter(source, policy).segment(reference)
            except (AttributeError, TypeError, ValueError, ProviderFailure) as error:
                pytest.fail(f"Qualified region map did not retain a closed selection: {error}")

        by_default = select(observed, RegionPolicy())
        assert by_default.options.get("region_policy_qualification") == DEFAULT_QUALIFICATION
        assert by_default.references == (reference.record, observed.record)
        assert [region.classification for region in by_default.regions] == [Classification.UNCLASSIFIED]
        assert by_default.regions[0].selection_reason == "observe: full-duration selection"
        absent = select(None, RegionPolicy())
        assert absent.references == (reference.record,)
        assert [region.classification for region in absent.regions] == [Classification.UNCLASSIFIED]
        observed_partial = select(partial, RegionPolicy())
        assert [region.classification for region in observed_partial.regions] == [Classification.UNKNOWN]

        off = select(observed, RegionPolicy(mode="off"))
        assert off.references == (reference.record,)
        assert off.options["region_policy"]["mode"] == "off" and "vocal_track" not in off.options

        spaces = RegionPolicy(mode="gate", min_skip_seconds=2, bridge_seconds=0, padding_seconds=0)
        for wrong in (replace(observed.speech_map, references=(observed.record,)),
                      replace(observed.speech_map, duration=8, regions=observed.speech_map.regions[:2])):
            with pytest.raises(ValueError, match="region partition must describe the prepared reference"):
                RegionSegmenter(replace(observed, speech_map=wrong), spaces).segment(reference)

        gated_partial = select(partial, spaces)
        assert [(r.start, r.end, r.classification) for r in gated_partial.regions] == [
            (0, 3, Classification.NON_SPEECH), (3, 10, Classification.UNKNOWN),
        ]

        for detector, geometry, frame_spans, counts in (
            (observed, [(0, 2, True), (2, 8, False), (8, 10, True)], [(200, 800)], [6 * rate]),
            (outside, [(0, 3, False), (3, 6, True), (6, 10, False)], [(0, 300), (600, 1000)], [3 * rate, 4 * rate]),
        ):
            choice = select(detector, spaces)
            assert [(region.start, region.end, region.selection is Selection.SELECTED)
                    for region in choice.regions] == geometry
            assert choice.references == (reference.record, detector.record)
            assert choice.options.get("region_policy") == spaces.to_dict()
            assert "region_policy_qualification" not in choice.options
            decisions = choice.options["selection_decisions"]
            omitted = [decisions[str(region.id)] for region in choice.regions if region.selection is Selection.NOT_SELECTED]
            assert [item.get("frame_range") for item in omitted] == [list(bounds) for bounds in frame_spans]
            assert [item.get("candidate_frame_range") for item in omitted] == [list(bounds) for bounds in frame_spans]
            assert [item.get("vocal_score_statistics", {}).get("samples") for item in omitted] == counts
            assert [item.get("candidate_span") for item in omitted] == [
                {"start": a * (rate // 100), "end": b * (rate // 100)} for a, b in frame_spans
            ]
            assert all(item["detectors"] == [suppliers[member].to_dict() for member in ("speech", "singing")]
                       for item in omitted)
            assert all(region.classification is (Classification.NON_SPEECH if region.selection is Selection.NOT_SELECTED
                                                  else Classification.UNCLASSIFIED) for region in choice.regions)


def test_production_pipeline_reuses_only_matching_region_maps_and_abstains_without_cores(media, monkeypatch):
    from dataclasses import replace

    from ai_transcribe import provider, surface
    from ai_transcribe.domain import CoverageState, EvidenceRecord, Status
    from ai_transcribe.pipeline.effects import record_to
    from ai_transcribe.pipeline.retention import MemorySink
    from support.region_pass import register
    from support.regions import low, region_map_stage, vocal

    source, temporary = media
    local_id = "local:faster-whisper:cpu:large-v3"
    local = RouteObservation(local_id, "local", "faster-whisper", "large-v3", "cpu",
        str(Sha256.of(b"synthetic model")), None, None, None, "native", "native", ("en",),
        "unqualified", {}, CostEstimate(10, 0, 0), ())
    monkeypatch.setattr(provider, "_local_routes", lambda *_: (local,))

    for label, selected, follow, expected in (
        ("different-policy", [vocal(2), low(7), vocal(10)], True, Processing.SUCCEEDED),
        ("all-omitted", [low(10)], False, Processing.SUCCEEDED),
        ("all-omitted-composed", [low(10)], False, Processing.SUCCEEDED),
        ("detector-refused", None, False, Processing.SUCCEEDED),
    ):
        folder = temporary / label
        folder.mkdir()
        composed = label == "all-omitted-composed"
        selected_local = local if not composed else replace(
            local, id="local:cohere-transcribe:cpu:cohere-transcribe", engine="cohere-transcribe", model="cohere-transcribe")
        monkeypatch.setattr(provider, "_local_routes", lambda *_: (selected_local,))
        call = {"source.location": str(source), "routing.model": selected_local.id,
                "hints.languages": () if composed else ("en",), "regions.mode": "gate", "regions.padding_seconds": 0,
                "regions.min_skip_seconds": 2, "features.speakers": "prefer"}
        if follow:
            call.update({"routing.also": ("openai:gpt-transcribe",), "regions.cloud.mode": "observe"})
        request = resolve(call=call)
        paths = LocalPaths(data=folder / "data", cache=folder / "cache", config=folder / "config")
        policy = ProviderPolicy(request, as_of="2026-10-05", credentials={"openai": True}, paths=paths)
        register(policy, folder)
        projections, native, invocations, cloud_calls = [], [], [], []

        class Sink(MemorySink):
            def retain(self, effect):
                if isinstance(effect, Projection):
                    projections.append(effect)
                return super().retain(effect)

        sink = Sink()
        runner = Runner(sink)
        sink.start(request.stored())

        def observe(reference, executable, *, work_directory, options):
            invocations.append((executable.identity["identity_digest"], options))
            if selected is None:
                raise RuntimeError("Synthetic detector could not classify")
            path = work_directory / "detector.track"
            mapping = yield from region_map_stage(reference, selected, keep_track=True, track_path=path)
            return mapping, path

        def infer(route, policy, worker, work, planned, prepared, route_ref, price_ref, reason, **options):
            assert route.id == local_id
            if label.startswith("all-omitted"):
                pytest.fail("No selected source core should start inference")
            native.append([(chunk.core_start, chunk.core_end) for chunk in planned.plan.chunks])
            ref = yield from record_to(EvidenceRecord(OpaqueId.mint(IdKind.RECORD), "inference", Producer("test", "1"),
                {}, Status(Processing.SUCCEEDED), (planned.record, route_ref, price_ref), {"route_kind": "local"}))
            return None, ref, (), Processing.SUCCEEDED

        def transport(request):
            cloud_calls.append(request.backend)
            return HTTPResponse(200, b'{"text":"Full observed window."}')

        monkeypatch.setattr(surface, "_infer_stage", infer)
        monkeypatch.setattr(surface, "identify_language_stage",
                            lambda *_a, **_k: pytest.fail("No selected source core should start language detection"))
        result = runner.run(surface._pipeline(request, policy, sink.job_id, folder / "recovery",
            TransportTools(duration=10), lambda *_: pytest.fail("Unexpected worker launch"), runner.observations,
            folder, transport, SimpleNamespace(observe=observe), None, lambda *_, **__: None))
        assert result.status.processing is expected, (label, result.problems)
        assert len(invocations) == 1 and invocations[0][0]
        assert invocations[0][1] == {"device": "cpu", "threads": 1}
        assert len(projections) == 1 + follow
        output_records = tuple(runner.observations.records.values())
        [retention] = [record for record in output_records if record.kind == "request-retention"]
        assert retention.data["representation"] == "audio-free-recipe"
        assert retention.data["job_store_payload_storage"] == "artifact-reference"

        [layers] = [record for record in output_records if record.kind == "evidence-layers"]
        speakers = layers.data["layers"]["speakers"]
        if not follow:
            assert speakers["reason"] == ("text-unavailable" if label.startswith("all-omitted") else "route-unsupported")
        if follow:
            assert native == [[(0, 2), (7, 10)]] and cloud_calls == ["openai"]
            assert projections[0].header.segmentation_id != projections[1].header.segmentation_id
            assert [row.text for row in projections[1].rows if getattr(row, "kind", None) == "utterance"] == [
                "Full observed window."]
            assert all(getattr(row, "state", None) is not CoverageState.NOT_SELECTED for row in projections[1].rows)
        elif label.startswith("all-omitted"):
            assert native == cloud_calls == []
            [abstention] = [record for record in output_records if record.kind == "transcription-abstention"]
            assert abstention.data == {"reason": "no selected cores"}
            [pass_record] = [record for record in output_records if record.kind == "transcription-passes"]
            [text] = [entry for entry in pass_record.data["passes"] if entry["kind"] == "transcribe"]
            assert text["status"]["processing"] == "abstained" and result.status.result_kind is ResultKind.SUCCESSFUL_EMPTY
            assert [row.state for row in projections[0].rows if getattr(row, "kind", None) == "coverage"] == [
                CoverageState.NOT_SELECTED]
        else:
            assert native == [[(0, 10)]] and not cloud_calls
            [fallback] = [record for record in output_records if record.kind == "segmentation"
                          and record.producer.package == "ai-transcribe.region-fallback"]
            assert projections[0].header.segmentation_id == fallback.id
            assert len([record for record in output_records if record.kind == "segmentation"]) == 2
            assert [problem.code for problem in result.problems] == [ErrorCode.REGIONS_FAILED]


def test_enriched_projection_keeps_primary_language_and_continued_window_authority(media, monkeypatch):
    from dataclasses import replace

    from ai_transcribe import surface
    from ai_transcribe.pipeline.effects import record_to
    from ai_transcribe.pipeline.retention import MemorySink
    from support.cloud_continuation import request_options
    from support.cloud_retry import two_clouds

    source, work = media
    first, alternate = two_clouds(monkeypatch)
    primary = f"openrouter:{first}"
    continuation = f"openrouter:{alternate}"
    secondary = "openai:gpt-transcribe"
    request = request_options(resolve(call={"source.location": str(source), "regions.mode": "off",
        "hints.languages": ("en",), "audio.chunk_seconds": 2, "routing.also": (secondary,)}),
        retry_max_attempts=1, retry_rate_limit_max_attempts=1)
    policy = ProviderPolicy(request, as_of="2026-10-05", credentials={"openai": True, "openrouter": True},
                            paths=LocalPaths(data=work / "data", cache=work / "cache", config=work / "config"))
    projections, dispatched, enriched = [], [], {}

    class Sink(MemorySink):
        def retain(self, effect):
            if isinstance(effect, Projection):
                projections.append(effect)
            return super().retain(effect)

    sink = Sink()
    execution = Runner(sink)
    sink.start(request.stored())

    def transport(payload):
        model = json.loads(payload.body)["model"] if payload.backend == "openrouter" else "gpt-transcribe"
        dispatched.append(model)
        if model == first and dispatched.count(first) > 1:
            return HTTPResponse(429, b'{"error":{}}')
        value = {first: "Initial clause.", alternate: "Continued clause.", "gpt-transcribe": "Separate reading."}[model]
        return HTTPResponse(200, json_bytes({"text": value, "language": "en", "cost": .0001}))

    def enrich(result, context):
        proof = (primary if result.chunk_routes else secondary)
        assert result.observation and context.prepared.path.is_file()
        native = result.rows
        if result.chunk_routes:
            native = tuple({**row, "native": {**row["native"], "text": "Qualified initial clause."}}
                           if row["record"] == "segment" and row["chunk"]["id"] == "chunk-1"
                           else row for row in result.rows)
        record = replace(result.observation, id=OpaqueId.mint(IdKind.RECORD), kind="cloud-generation-inference",
                         references=(result.evidence,), data={**result.observation.data, "qualified_route": proof})
        ref = yield from record_to(record)
        enriched[proof] = ref
        return replace(result, rows=native, evidence=ref, observation=record)

    monkeypatch.setattr(surface, "enrich_result", enrich)
    result = execution.run(surface._pipeline(request, policy, sink.job_id, work / "recovery",
        TransportTools(duration=4), lambda *_: pytest.fail("Unexpected local execution"), execution.observations,
        work, transport, None, None, lambda *_, **__: None))
    assert result.status.processing is Processing.SUCCEEDED, result.problems
    assert dispatched == [first, first, alternate, "gpt-transcribe", "gpt-transcribe"]
    original, separate, qualified = projections
    assert original.header.options["route"] == primary and separate.header.options["route"] == secondary
    assert qualified.header.options.get("route") == primary
    assert qualified.header.options.get("source_plan_id") == original.header.options["source_plan_id"]
    assert qualified.header.options.get("chunk_routes") == original.header.options["chunk_routes"] == {
        "chunk-1": primary, "chunk-2": continuation,
    }
    assert [row.text for row in qualified.rows if getattr(row, "kind", None) == "utterance"] == [
        "Qualified initial clause.", "Continued clause.",
    ]
    for projection in (original, separate, qualified):
        choices = execution.observations.records[projection.header.options["layer_selection"]["path"]]
        assert choices.data["units"]
        assert all(unit["language_basis"] == "supplier-hint" and unit["language"] == unit["text"]
                   for unit in choices.data["units"])
    [passes] = [record for record in execution.observations.records.values() if record.kind == "transcription-passes"]
    assert passes.options["primary_projection_id"] == str(qualified.header.id)
    by_route = {entry["route"]: entry for entry in passes.data["passes"]}
    for entry in by_route.values():
        assert entry["projection"] in entry["references"]
    assert by_route[primary]["inference"] == enriched[primary].to_dict()
    assert by_route[secondary]["inference"] == enriched[secondary].to_dict()
    [summary] = [record for record in execution.observations.records.values() if record.kind == "transcription-summary"]
    assert summary.data["inference"]["references"][0]["path"] == enriched[primary].path


def test_pipeline_reports_each_distinct_price_refusal_before_any_dispatch(media, monkeypatch):
    from dataclasses import replace

    from ai_transcribe import catalog, surface
    from ai_transcribe.pipeline.retention import MemorySink

    source, work = media
    table = {row.model: row for row in catalog.cloud_candidates() if row.backend == "openai"}
    known = table["gpt-transcribe"]
    unknown = replace(table["example-mini"], usd_per_1000min=None)
    monkeypatch.setattr(catalog, "PRESETS", {**catalog.PRESETS,
        "balanced": replace(catalog.PRESETS["balanced"], candidates=(known, unknown))})
    request = resolve(call={"source.location": str(source), "regions.mode": "off", "routing.prefer": "cloud",
                            "routing.fallback": False, "cloud.max_cost_usd": 0})
    policy = ProviderPolicy(request, as_of="2026-10-05", credentials={"openai": True},
        catalog_view=catalog.CatalogView((known, unknown)),
        paths=LocalPaths(data=work / "data", cache=work / "cache", config=work / "config"))
    sink = MemorySink()
    execution = Runner(sink)
    sink.start(request.stored())

    def unexpected(*args, **kwargs):
        pytest.fail("A disqualified price admitted an inference dispatch")

    outcome = execution.run(surface._pipeline(request, policy, sink.job_id, work / "recovery", TransportTools(duration=1),
        unexpected, execution.observations, work, unexpected, None, None, lambda *_, **__: None))
    assert outcome.status.processing is Processing.UNAVAILABLE
    assert [issue.code for issue in outcome.problems] == [ErrorCode.COST_CEILING_EXCEEDED, ErrorCode.COST_UNVERIFIABLE]
    expensive, unknown_price = outcome.problems
    assert "Cloud estimate exceeds" in expensive.message
    assert "has no per-minute price" in unknown_price.message
    assert expensive.recovery[0].arguments["route"] == "openai:gpt-transcribe"
    assert unknown_price.recovery[0].arguments["route"] == "openai:example-mini"


def test_cloud_wire_boundaries_and_pacing_need_the_current_documented_refusal(media, monkeypatch):
    from ai_transcribe import cloud
    from ai_transcribe.cloud_pacing import RoutePacer
    from ai_transcribe.pipeline.retention import MemorySink

    source, temporary = media
    model = "openrouter:microsoft/mai-transcribe-2"
    requests = (
        ("accepted", 200, b'{"text":"Qualified response."}', False, True, False, None, None),
        ("interim", 199, b'{"text":"Wrong status."}', False, True, False, "route-exhausted", None),
        ("redirect", 300, b'{"text":"Wrong status."}', False, True, False, "route-exhausted", None),
        ("malformed", 200, b'{"text":', False, True, False, "invalid-request", "response"),
        ("bad-native", 200, b'{"text":"Wrong native shape."}', False, True, False, "invalid-request", None),
        ("limited", 429, b'{"error":{}}', False, False, True, "cloud-unavailable", None),
        ("newer-basis", 429, b'{"error":{}}', True, True, False, "cloud-unavailable", None),
        ("could-be-billed", 429, b'{"text":"Possibly billed."}', False, True, False, "route-exhausted", None),
        ("other-unbilled", 503, b'{"error":{}}', False, False, False, "cloud-unavailable", None),
    )
    for label, status, body, newer, sent, safe, code, field in requests:
        directory = temporary / label
        directory.mkdir()
        request = resolve(call={"source.location": str(source), "routing.model": model, "regions.mode": "off",
                                "cloud.retry_max_attempts": 1, "cloud.retry_rate_limit_max_attempts": 1,
                                "cloud.pacing_max_interval_seconds": 2})
        paths = LocalPaths(data=directory / "data", cache=directory / "cache", config=directory / "config")
        policy = ProviderPolicy(request, as_of="2026-10-05", credentials={"openrouter": True}, paths=paths)
        pacer = RoutePacer()
        sink = MemorySink()
        runner = Runner(sink)
        sink.start(request.stored())
        dispatched = []

        def transport(payload):
            dispatched.append(payload)
            return HTTPResponse(status, body, headers={"x-ratelimit-limit-requests": "1",
                "x-ratelimit-reset-requests": "250ms"}, request_body_sent=sent)

        def invalid_read(*args, **options):
            raise ValueError("fixture returned unqualified native fields")

        original = cloud.CloudEngine.paced_transport

        def after_dispatch(engine, *args, **options):
            response = yield from original(engine, *args, **options)
            pace = pacer.route(model)
            pace.observe(200, {"x-ratelimit-limit-requests": "1", "x-ratelimit-reset-requests": "300ms"},
                         policy.cloud_retry, monotonic=cloud.time.monotonic(), wall=cloud.time.time())
            return response

        with monkeypatch.context() as patch:
            patch.setattr(cloud, "PACER", pacer)
            if newer:
                patch.setattr(cloud.CloudEngine, "paced_transport", after_dispatch)
            if label == "bad-native":
                patch.setattr(type(cloud.OPENROUTER), "read", invalid_read)
            try:
                result = runner.run(_pipeline(request, policy, sink.job_id, directory / "recovery",
                    TransportTools(duration=.25), lambda *_: pytest.fail("Unexpected local execution"),
                    runner.observations, directory, transport, None, None, lambda *_, **__: None))
            except (AttributeError, KeyError, TypeError, ValueError) as error:
                pytest.fail(f"Qualified cloud wire observation lost the typed response decision: {error}")

        assert len(dispatched) == 1
        pace = pacer.route(model)
        assert pace.interval == (.3 if newer else .25)
        assert pace.rate_limit_eligible is safe
        records = tuple(runner.observations.records.values())
        [attempt] = [record for record in records if record.kind == "cloud-request"]
        assert attempt.data["http_status"] == status
        if code is None:
            assert result.status.processing is Processing.SUCCEEDED
            assert attempt.data["status"] == "succeeded"
        else:
            assert attempt.data["status"] in ("failed", "unavailable")
            assert attempt.data["problems"][0]["code"] == code
            assert attempt.data["problems"][0].get("field") == field
        if not sent:
            [outcome] = [record for record in records if record.kind == "provider-outcome"]
            assert attempt.data["billing"] == "documented-unbilled"
            assert Reference(f"records/{attempt.id}.json") in outcome.references


def test_paid_cloud_result_keeps_completed_core_when_next_price_cannot_be_admitted(media):
    from ai_transcribe import cloud
    from ai_transcribe.engines import EngineContext
    from ai_transcribe.pipeline.retention import MemorySink
    from ai_transcribe.resolution import RoutePlan, resolve_pass

    source, work = media
    route_id = "openrouter:microsoft/mai-transcribe-2"
    request = resolve(call={"source.location": str(source), "routing.model": route_id, "regions.mode": "off",
                            "audio.chunk_seconds": 2, "cloud.max_cost_usd": .01,
                            "cloud.pacing_max_interval_seconds": 0})
    paths = LocalPaths(data=work / "data", cache=work / "cache", config=work / "config")
    policy = ProviderPolicy(request, as_of="2026-10-05", credentials={"openrouter": True}, paths=paths)
    resolved, pinned = resolve_pass(policy, 4, route=route_id)
    assert resolved.data is not None
    [selected] = RoutePlan.from_dict(resolved.data).routes
    sink = MemorySink()
    execution = Runner(sink)
    sink.start(request.stored())
    tools = TransportTools(duration=4)
    calls = []

    def transport(value):
        calls.append(value)
        return HTTPResponse(200, b'{"text":"Completed before the refusal.","cost":0.025}')

    acquired = execution.run(acquire_local_stage(source, retain_source=False, runner=tools))
    with execution.run(prepare_audio_stage(acquired, work_directory=work, runner=tools)) as prepared:
        segmented = execution.run(segment_audio_stage(prepared, segmenter=FixedSegmenter(2)))
        planned = execution.run(plan_chunks_stage(prepared, segmented, limits=EngineLimits(Producer("synthetic", "1"))))
        context = EngineContext(pinned, work, planned, prepared, planned.record, planned.record, tools)
        observed = execution.run(cloud.cloud_engine("openrouter", transport).infer(selected.route, context, None))

    assert len(calls) == 1 and observed.status is Processing.UNAVAILABLE
    assert observed.unavailable is None
    [refusal] = observed.problems
    assert refusal.code is ErrorCode.COST_CEILING_EXCEEDED
    assert refusal.recovery[0].arguments["committed_usd"] == .025
    [complete] = [row for row in observed.rows if row["record"] == "chunk-end"]
    assert complete["chunk"]["id"] == "chunk-1" and complete["status"] == "complete"
    [segment] = [row for row in observed.rows if row["record"] == "segment"]
    assert segment["native"]["text"] == "Completed before the refusal."


def test_partial_cloud_continuation_preserves_completed_work_without_crossing_to_local(media, monkeypatch):
    from dataclasses import replace

    from ai_transcribe import catalog, provider, surface
    from ai_transcribe.pipeline.retention import MemorySink

    source, work = media
    catalog_row = next(row for row in catalog.cloud_candidates() if row.model == "microsoft/mai-transcribe-2")
    monkeypatch.setattr(catalog, "PRESETS", {**catalog.PRESETS,
        "balanced": replace(catalog.PRESETS["balanced"], candidates=(catalog_row,))})
    local = RouteObservation("local:faster-whisper:cpu:large-v3", "local", "faster-whisper", "large-v3", "cpu",
        str(Sha256.of(b"synthetic model")), None, None, None, "native", "native", ("en",),
        "unqualified", {}, CostEstimate(4, 0, 0), ())
    monkeypatch.setattr(provider, "_local_routes", lambda *_: (local,))
    request = resolve(call={"source.location": str(source), "regions.mode": "off", "routing.prefer": "cloud",
        "routing.fallback": True, "audio.chunk_seconds": 2, "cloud.pacing_max_interval_seconds": 0,
        "cloud.retry_max_attempts": 1, "cloud.retry_rate_limit_max_attempts": 1})
    paths = LocalPaths(data=work / "data", cache=work / "cache", config=work / "config")
    policy = ProviderPolicy(request, as_of="2026-10-05", credentials={"openrouter": True}, paths=paths)
    sink = MemorySink()
    execution = Runner(sink)
    sink.start(request.stored())
    calls = []

    def transport(payload):
        calls.append(payload)
        if len(calls) == 1:
            return HTTPResponse(200, b'{"text":"Qualified first window."}')
        return HTTPResponse(429, b'{"error":{}}')

    result = execution.run(surface._pipeline(request, policy, sink.job_id, work / "recovery", TransportTools(duration=4),
        lambda *_: pytest.fail("Partial cloud continuation attempted local inference"), execution.observations,
        work, transport, None, None, lambda *_, **__: None))
    assert [payload.backend for payload in calls] == ["openrouter", "openrouter"]
    assert result.status.processing is Processing.FAILED and result.status.result_kind is ResultKind.PARTIAL
    assert [problem.code for problem in result.problems] == [ErrorCode.ROUTE_EXHAUSTED]
    assert result.problems[0].recovery[0].arguments.get("http_status") == 429
    values = tuple(execution.observations.records.values())
    assert not any(record.kind == "cloud-continuation-plan" for record in values)
    [passes] = [record for record in values if record.kind == "transcription-passes"]
    assert [entry["status"]["result_kind"] for entry in passes.data["passes"]] == ["partial"]


def test_pipeline_aligns_only_qualified_text_and_preserves_language_pass_authority(media, monkeypatch):
    from dataclasses import replace

    from ai_transcribe import catalog, provider, surface
    from ai_transcribe.adapters.openrouter import OPENROUTER
    from ai_transcribe.domain import EvidenceRecord, Status
    from ai_transcribe.engines import EngineResult
    from ai_transcribe.passes import record_pass
    from ai_transcribe.pipeline.effects import record_to
    from ai_transcribe.pipeline.retention import MemorySink
    from support.cloud_timing import qualified

    source, work = media
    local_id = "local:faster-whisper:cpu:large-v3"
    local = RouteObservation(local_id, "local", "faster-whisper", "large-v3", "cpu",
        str(Sha256.of(b"synthetic model")), None, None, None, "native", "native", ("en",),
        "unqualified", {}, CostEstimate(1, 0, 0), ())
    monkeypatch.setattr(provider, "_local_routes", lambda *_: (local,))
    monkeypatch.setattr(provider, "_aligner_available", lambda _: True)

    for label, cloud, hinted, shape, state, expected in (
        ("local-identify", False, False, "text", Processing.SUCCEEDED, ("identify", "align")),
        ("local-hint", False, True, "text", Processing.SUCCEEDED, ("align",)),
        ("local-empty", False, True, "blank", Processing.SUCCEEDED, ()),
        ("local-timed", False, True, "words", Processing.SUCCEEDED, ()),
        ("local-failure", False, True, "text", Processing.FAILED, ()),
        ("cloud-identify", True, False, "text", Processing.SUCCEEDED, ("identify", "align")),
        ("cloud-failure", True, True, "text", Processing.FAILED, ()),
        ("cloud-enriched-empty", True, True, "enriched-empty", Processing.SUCCEEDED, ()),
    ):
        directory = work / label
        directory.mkdir()
        candidate = qualified(("word",)) if shape == "enriched-empty" else None
        route_id = "openai:gpt-transcribe" if cloud else local_id
        if candidate:
            route_id = f"openrouter:{candidate.model}"
        request = resolve(call={"source.location": str(source), "routing.model": route_id,
            "regions.mode": "off", "features.timestamps": "word", "hints.languages": ("en",) if hinted else (),
            "audio.chunk_seconds": 2})
        policy = ProviderPolicy(request, as_of="2026-10-05", credentials={"openai": True, "openrouter": True},
            catalog_view=catalog.CatalogView((candidate,)) if candidate else None,
            paths=LocalPaths(data=directory / "data", cache=directory / "cache", config=directory / "config"))
        sink = MemorySink()
        sink.start(request.stored())
        execution = Runner(sink)
        activities, identifies = [], []
        raw = {"text": "Qualified text.", "segments": [{"text": " "}],
               "words": [{"word": "Qualified", "start": .1, "end": .2},
                         {"word": "text.", "start": .2, "end": .3}]}

        def stage(planned, route_ref, price_ref):
            chunk = planned.plan.chunks[0]
            sample_rate = planned.plan.sample_rate
            reference = yield from record_to(EvidenceRecord(OpaqueId.mint(IdKind.RECORD), "inference",
                Producer("fixture", "1"), {}, Status(state), (planned.record, route_ref, price_ref),
                {"route_kind": "cloud" if cloud else "local"}))
            native = {"text": "" if shape == "blank" else "Recorded text.", "start": .1, "end": .3}
            if shape == "words":
                native["words"] = [{"word": "Recorded", "start": .1, "end": .2},
                                   {"word": "text.", "start": .2, "end": .3}]
            rows = [{"record": "audio", "sample_rate": sample_rate},
                    {"record": "chunk-start", "chunk": {"id": chunk.id}, "bounds": chunk.worker_chunk(),
                     "sample_start": 0, "sample_end": round(chunk.input_end * sample_rate)},
                    {"record": "segment", "chunk": {"id": chunk.id}, "native": native},
                    {"record": "chunk-end", "chunk": {"id": chunk.id}, "status": "complete"}]
            if state is Processing.FAILED and cloud:
                second = planned.plan.chunks[1]
                rows.extend((
                    {"record": "chunk-start", "chunk": {"id": second.id}, "bounds": second.worker_chunk(),
                     "sample_start": round(second.input_start * sample_rate),
                     "sample_end": round(second.input_end * sample_rate)},
                    {"record": "chunk-end", "chunk": {"id": second.id}, "status": "partial"},
                ))
            if candidate:
                initial = OPENROUTER.read(route_id, raw, candidate=candidate, interval=chunk, request_data={})
                assert initial.segment_rows(chunk) == []
                rows.pop(2)
            return reference, tuple(rows)

        def infer(route, policy, worker, work, planned, prepared, route_ref, price_ref, reason, **options):
            assert not cloud and route.id == local_id
            reference, rows = yield from stage(planned, route_ref, price_ref)
            return None, reference, rows, state

        class Script:
            def infer(self, route, context, reason):
                assert cloud and route.id == route_id
                reference, rows = yield from stage(context.planned, context.route_ref, context.price_ref)
                return EngineResult(context.planned, reference, rows, state)

        def identify(observations, planned, segmentation, prepared, **options):
            activities.append("identify")
            entry, reference = yield from record_pass(observations, "identify-language", "local:language-probe",
                planned, segmentation, status=Status(Processing.SUCCEEDED), consumed=(prepared.record,))
            windows = {planned.plan.chunks[0].id: {"language": "en", "probability": .9, "source": reference.to_dict()}}
            identifies.append(reference)
            return windows, entry, reference, ()

        def align(observations, planned, segmentation, prepared, rows, *, profile=None, language=(), window_languages=None,
                  text_ref, **options):
            activities.append("align")
            assert profile == (None if cloud else "cpu")
            assert language == (("en",) if hinted else ())
            assert bool(window_languages) is not hinted
            entry, reference = yield from record_pass(observations, "align", "local:alignment",
                planned, segmentation, status=Status(Processing.SUCCEEDED), consumed=(prepared.record, text_ref))
            return rows, entry, reference, ()

        def enrich(result, context):
            if candidate:
                chunk = result.planned.plan.chunks[0]
                qualification = candidate.structured_timing
                reading = OPENROUTER.read(route_id, raw, candidate=candidate, interval=chunk,
                    request_data={"identity_source": "generation-lookup", "reported_model": qualification.reported_model,
                                  "reported_provider": qualification.reported_provider})
                assert reading.evidence["timing"]["status"] == "accepted"
                [row] = reading.segment_rows(chunk)
                evidence = replace(execution.observations.records[result.evidence.path],
                    id=OpaqueId.mint(IdKind.RECORD), kind="cloud-generation-inference", references=(result.evidence,))
                reference = yield from record_to(evidence)
                result = replace(result, rows=(*result.rows[:-1], row, result.rows[-1]), evidence=reference,
                                 observation=evidence)
            return result

        monkeypatch.setattr(surface, "enrich_result", enrich)
        monkeypatch.setattr(surface, "_infer_stage", infer)
        monkeypatch.setattr(surface, "cloud_engine", lambda *_: Script())
        monkeypatch.setattr(surface, "identify_language_stage", identify)
        monkeypatch.setattr(surface, "align_stage", align)
        try:
            outcome = execution.run(surface._pipeline(request, policy, sink.job_id, directory / "recovery",
                TransportTools(duration=4 if cloud and state is Processing.FAILED else 1),
                lambda *_: pytest.fail("Unexpected worker launch"), execution.observations,
                directory, lambda _: pytest.fail("Unexpected provider dispatch"), None, None, lambda *_, **__: None))
        except (AttributeError, IndexError, KeyError, TypeError, ValueError) as error:
            pytest.fail(f"Qualified pipeline passes did not preserve alignment authority: {error}")
        assert outcome.status.processing is state, (label, outcome.problems)
        assert tuple(activities) == expected, label
        if shape == "enriched-empty":
            assert outcome.status.result_kind is ResultKind.NONEMPTY
        records = tuple(execution.observations.records.values())
        [passes] = [record for record in records if record.kind == "transcription-passes"]
        [reading] = [item for item in passes.data["passes"] if item["kind"] == "transcribe"]
        if state is Processing.FAILED:
            assert reading["status"]["result_kind"] == "partial"
        if "identify" in expected:
            [identified] = identifies
            for selection in (record for record in records if record.kind == "layer-selection"):
                for row in selection.data["units"]:
                    if row["language_basis"] == "identified":
                        assert row["language"] == identified.to_dict()
            last = [record for record in records if record.kind == "layer-selection"][-1]
            assert last.data["units"] and last.data["units"][0]["language"] == identified.to_dict()


def test_generation_failure_record_distinguishes_optional_refusal_from_cancellation():
    from ai_transcribe import surface
    from ai_transcribe.pipeline.retention import MemorySink

    sink = MemorySink()
    sink.start(resolve(call={"source.location": "synthetic.wav"}).stored())
    execution = Runner(sink)
    for error, state, cancelled in ((ValueError("unusable response"), Processing.UNAVAILABLE, False),
                                    (KeyboardInterrupt(), Processing.CANCELLED, True)):
        execution.run(surface._generation_error(error))
        record = list(execution.observations.records.values())[-1]
        assert record.kind == "cloud-generation-error" and record.status.processing is state
        assert record.data == {"failure_type": type(error).__name__, "user_cancel": cancelled}
