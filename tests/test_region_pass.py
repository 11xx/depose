from dataclasses import replace
import pytest
from ai_transcribe.domain import (ErrorCode, Processing)
from ai_transcribe.surface import provide
from support.media_stages import FakeTools
from support.provider_list import install_assets
from support.regions import low, region_map
from support.region_pass import FakeAdapter, register
from pathlib import Path
from support.provider_surface import fake_worker
from ai_transcribe.settings import settings_path
from support.region_pass import projections
from ai_transcribe.surface import submit, run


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


def test_pending_job_uses_frozen_region_policy_without_reading_changed_settings(context, tmp_path):
    request, policy, store = context
    install_assets(policy, tmp_path, profile="cpu")
    register(policy, tmp_path)
    settings = settings_path()
    settings.parent.mkdir(parents=True, exist_ok=True)
    settings.write_text('[regions.faster-whisper]\nmode = "observe"')
    submitted = submit(replace(request, region_mode=None), store=store)
    settings.write_text('[regions]\nmode = "invalid"')
    result = run(submitted.job_id, store=store, policy=policy, runner=FakeTools(duration=100),
                 worker=fake_worker, region_adapter=FakeAdapter([low(100)]))
    assert result.status.processing is Processing.SUCCEEDED
    frozen = store.job_status(result.job_id).submission.request["region_policy_sources"]
    assert frozen["faster-whisper"]["mode"] == {"value": "observe", "source": "settings"}
    assert not any(r.get("state") == "not-selected" for _, rows in projections(Path(request.bundle_dir)) for r in rows)
