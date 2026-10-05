from dataclasses import replace
from pathlib import Path
import json

import pytest

from ai_transcribe.cloud import HTTPResponse
from ai_transcribe.domain import ErrorCode, Processing, ProviderFailure
from ai_transcribe.evidence import verify_bundle
from ai_transcribe.provider import provide, submit
from test_media_stages import FakeTools
from test_provider_list import install_assets
from test_provider_surface import context, fake_worker, records


def test_local_and_cloud_passes_share_acquisition_map_and_base_plan(context, tmp_path):
    request, policy, store = context
    install_assets(policy, tmp_path, profile="cpu")
    requests = []
    result = provide(replace(request, also=("openai:gpt-transcribe", "openai:gpt-transcribe"), languages=("en",)),
        store=store, policy=policy, runner=FakeTools(duration=121), worker=fake_worker,
        http_transport=lambda payload: requests.append(payload) or HTTPResponse(200, b'{"text":"Other example"}'))
    assert result.status.processing is Processing.SUCCEEDED
    directory = Path(request.bundle_dir)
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
    worker_request = next(a for a in json.loads((directory / "manifest.json").read_bytes())["files"] if a["role"] == "worker-request")
    assert json.loads((directory / worker_request["path"]).read_bytes())["language"] == "en"
    assert all(b'name="languages[]"\r\n\r\nen' in r.body for r in requests)


def test_cloud_context_values_reach_exact_request(context):
    request, policy, store = context
    requests = []
    result = provide(replace(request, engine="openai", model="gpt-transcribe", prompt="Example context",
                             keywords=("AC-42",), languages=("en", "pt")),
        store=store, policy=policy, runner=FakeTools(duration=1),
        http_transport=lambda payload: requests.append(payload) or HTTPResponse(200, b'{"text":"Example"}'))
    assert result.status.processing is Processing.SUCCEEDED
    for name, value in (("prompt", "Example context"), ("keywords[]", "AC-42"), ("languages[]", "pt")):
        assert f'name="{name}"\r\n\r\n{value}'.encode() in requests[0].body


@pytest.mark.parametrize("options,flag", [({"prompt":"Example"}, "--prompt"),
    ({"keywords":["TERM"]}, "--keyword"), ({"languages":["en", "pt"]}, "--language"),
    ({"timing":"word"}, "--timestamps"), ({"diarization":True}, "--diarize")])
def test_explicit_extra_unsupported_flags_refuse_before_job_or_dispatch(context, options, flag):
    request, _, store = context
    with pytest.raises(ProviderFailure) as error:
        submit({**request.to_dict(), "also":["openrouter:microsoft/mai-transcribe-2"], **options}, store=store)
    assert error.value.problem.code is ErrorCode.INVALID_REQUEST
    assert flag in error.value.problem.message
    assert "mai-transcribe-2" in error.value.problem.message


def test_also_shares_cumulative_job_cost_ceiling(context):
    request, policy, store = context
    calls = []
    result = provide(replace(request, engine="openai", model="gpt-transcribe", also=("openai:whisper-1",), max_cost_usd=.009),
        store=store, policy=policy, runner=FakeTools(duration=60),
        http_transport=lambda payload: calls.append(payload) or HTTPResponse(200, b'{"text":"Example"}'))
    assert len(calls) == 1
    assert result.status.processing is Processing.FAILED
    assert any(p.code is ErrorCode.COST_CEILING_EXCEEDED for p in result.problems)
    assert verify_bundle(Path(request.bundle_dir)) == ()


def test_native_word_timing_selects_local_or_whisper_without_alignment(context):
    request, policy, store = context
    calls = []
    result = provide(replace(request, timing="word"), store=store, policy=policy, runner=FakeTools(duration=1),
        http_transport=lambda payload: calls.append(payload) or HTTPResponse(200, b'{"text":"Example"}'))
    assert result.status.processing is Processing.SUCCEEDED
    assert len(calls) == 1 and b'\r\n\r\nwhisper-1\r\n' in calls[0].body
    assert b'name="timestamp_granularities[]"\r\n\r\nword' in calls[0].body


def test_empty_primary_with_nonempty_extra_is_a_nonempty_job_without_fallback(context, tmp_path):
    from ai_transcribe.domain import ResultKind
    request, policy, store = context
    install_assets(policy, tmp_path, profile="cpu")
    result = provide(replace(request, also=("openai:gpt-transcribe",)), store=store, policy=policy,
        runner=FakeTools(duration=1), worker=lambda *args, **kwargs: fake_worker(*args, text=None, **kwargs),
        http_transport=lambda payload: HTTPResponse(200, b'{"text":"Extra reading"}'))
    assert result.status.result_kind is ResultKind.NONEMPTY
    assert not result.data["fallbacks"]
    assert verify_bundle(Path(request.bundle_dir)) == ()


def test_cloud_passes_receive_identical_base_core_and_padding_bounds(context):
    request, policy, store = context
    result = provide(replace(request, engine="openai", model="gpt-transcribe",
                             also=("openrouter:microsoft/mai-transcribe-2",)),
        store=store, policy=policy, runner=FakeTools(duration=121),
        http_transport=lambda payload: HTTPResponse(200, b'{"text":"Example"}'))
    evidence = records(Path(request.bundle_dir))
    plans = [r.data["plan"] for r in evidence if r.kind == "transport-plan"]
    assert len(plans) == 2 and plans[0]["chunks"] == plans[1]["chunks"]
    assert plans[0]["segmentation_id"] == plans[1]["segmentation_id"]
    assert plans[0]["options"]["source_plan_id"] == plans[1]["options"]["source_plan_id"]
    assert result.status.processing is Processing.SUCCEEDED
