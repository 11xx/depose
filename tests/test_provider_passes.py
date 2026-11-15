from dataclasses import replace
from pathlib import Path
import pytest
from ai_transcribe.cloud import HTTPResponse
from ai_transcribe.domain import ErrorCode, Processing, ProviderFailure
from ai_transcribe.evidence import verify_bundle
from ai_transcribe.provider import provide, submit
from support.media_stages import FakeTools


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
