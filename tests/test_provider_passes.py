from dataclasses import replace
from pathlib import Path
import pytest
from ai_transcribe.cloud import HTTPResponse
from ai_transcribe.domain import ErrorCode, Processing, ProviderFailure
from ai_transcribe.evidence import verify_bundle
from ai_transcribe.provider import provide, submit
from support.media_stages import FakeTools
from support.provider_surface import records


@pytest.mark.parametrize("options,flag", [({"prompt":"Example"}, "--prompt"),
    ({"keywords":["TERM"]}, "--keyword"), ({"languages":["en", "pt"]}, "--language")])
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
    result = provide(replace(request, engine="openai", model="gpt-transcribe", also=("openai:example-timed",), max_cost_usd=.009),
        store=store, policy=policy, runner=FakeTools(duration=60),
        http_transport=lambda payload: calls.append(payload) or HTTPResponse(200, b'{"text":"Example"}'))
    assert len(calls) == 1
    assert result.status.processing is Processing.SUCCEEDED
    assert result.status.result_kind.value == "partial"
    assert any(p.code is ErrorCode.COST_CEILING_EXCEEDED for p in result.problems)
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
