from dataclasses import replace
from pathlib import Path
import pytest
from ai_transcribe.domain import (ErrorCode, Processing)
from ai_transcribe.surface import provide
from support.media_stages import FakeTools
from support.provider_surface import fake_worker, records
from support.provider_list import install_assets
from support.regions import low, region_map
from support.region_pass import FakeAdapter, register


@pytest.mark.parametrize("mutate", [False, True])
def test_invalid_partition_or_changed_pcm_refuses_inference(context, tmp_path, mutate):
    request, policy, store = context
    install_assets(policy, tmp_path, profile="cpu")
    register(policy, tmp_path)
    adapter = FakeAdapter([low(30)], mutate=mutate)
    if not mutate:
        def invalid_map(reference, executable, **options):
            speech_map = region_map(reference, [low(30)])
            return replace(speech_map, references=())
        adapter.classify = invalid_map

    def forbidden(*args, **kwargs):
        pytest.fail("ASR dispatch after region integrity failure")

    result = provide(replace(request, region_mode="gate"), store=store, policy=policy,
                     runner=FakeTools(duration=30), worker=forbidden, region_adapter=adapter)
    assert result.status.processing is Processing.FAILED
    assert any(p.code is ErrorCode.INVALID_REQUEST for p in result.problems)


def test_off_never_dispatches_or_requests_region_pass(context, tmp_path):
    request, policy, store = context
    install_assets(policy, tmp_path, profile="cpu")
    adapter = FakeAdapter([low(10)], failure=AssertionError("off dispatched detector"))
    result = provide(replace(request, region_mode="off"), store=store, policy=policy,
                     runner=FakeTools(duration=10), worker=fake_worker, region_adapter=adapter)
    assert result.status.processing is Processing.SUCCEEDED and adapter.calls == []
    assert not any(r.kind == "evidence-pass" and r.data["kind"] == "classify-regions"
                   for r in records(Path(request.bundle_dir)))


