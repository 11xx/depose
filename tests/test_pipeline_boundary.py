"""Witness engine stages and dispatch ordering with only a recording sink."""

import pytest

from ai_transcribe.acquire import acquire_local_stage
from ai_transcribe.cloud import HTTPResponse
from ai_transcribe.domain import (
    Artifact, EngineLimits, ErrorCode, IdKind, OpaqueId, Problem, Processing,
    Producer, ProviderFailure, Reference, Sha256,
)
from ai_transcribe.engines import quiet
from ai_transcribe.local.assets import LocalPaths
from ai_transcribe.pipeline.effects import Bytes, File, Finish, Integrity, Projection, Record, SavedFile
from ai_transcribe.pipeline.runner import Runner
from ai_transcribe.prepare import prepare_audio_stage
from ai_transcribe.provider import ProviderPolicy
from ai_transcribe.segment import bound_plan_stage, plan_chunks_stage, segment_audio_stage
from ai_transcribe.setups import resolve
from ai_transcribe.surface import _pipeline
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
        from types import SimpleNamespace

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
    execution = Runner(RecordingSink(events, refuse="http-request-body" if refuse else None))

    def transport(request):
        events.append("provider")
        return HTTPResponse(200, b'{"text":"Stage value.","language":"en","usage":{"cost":0.0001}}')

    def worker(*args, **kwargs):
        pytest.fail("Unexpected local fallback")

    outcome = execution.run(_pipeline(request, policy, OpaqueId.mint(IdKind.JOB), work / "recovery",
                                      TransportTools(duration=1), worker, execution.observations, work, transport,
                                      None, None, quiet))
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
        start = events.index("http-request-body")
        assert events[start:start + 6] == ["http-request-body", "admit", "provider", "http-response-body",
                                          "attempt-outcome", "cloud-request"]
        summary = next(r for r in execution.observations.records.values() if r.kind == "transcription-summary")
        assert summary.data["inference"]["language"] == "en"
        assert summary.data["acquisition"]["media"]["sha256"] == str(Sha256.of(source.read_bytes()))
