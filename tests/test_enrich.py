from dataclasses import replace
from pathlib import Path
import json
import pytest
from ai_transcribe.evidence import read_bytes
from ai_transcribe.domain import ErrorCode, Processing, ProviderFailure
from ai_transcribe.evidence import verify_bundle
from ai_transcribe.provider import enrich, provide
from support.cohere_route import install, engine_worker
from support.media_stages import FakeTools
from support.provider_surface import records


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


