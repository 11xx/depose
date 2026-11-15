from dataclasses import replace
from pathlib import Path
import pytest
from ai_transcribe.cloud import HTTPResponse
from ai_transcribe.cloud_retry import DEFAULTS
from ai_transcribe.domain import Processing
from ai_transcribe.evidence import verify_bundle
from ai_transcribe.provider import provide
from support.cloud_retry import cloud
from support.media_stages import FakeTools
from support.provider_surface import records


pytestmark = pytest.mark.usefixtures("mocked_wait")


@pytest.mark.parametrize("server_interval", [2, 3, 4])
def test_sixty_chunks_complete_with_separate_scaling_pacing_allowance(context, monkeypatch, server_interval):
    import math
    request, policy, store = context
    clock, available, statuses, waits = [0.0], [0.0], [], []
    monkeypatch.setattr("ai_transcribe.cloud.time.monotonic", lambda: clock[0])
    def sleep(seconds):
        waits.append(seconds)
        clock[0] += seconds
    monkeypatch.setattr("ai_transcribe.cloud.time.sleep", sleep)
    def transport(payload):
        dispatched = clock[0]
        status = 200 if dispatched + 1e-8 >= available[0] else 429
        headers = {} if status == 200 else {"retry-after": str(math.ceil(available[0] - dispatched))}
        if status == 200:
            available[0] = dispatched + server_interval
        statuses.append(status)
        clock[0] += 1.5
        return HTTPResponse(status, b'{"text":"Example","cost":0.0001}' if status == 200 else b'{"error":{}}', headers=headers)
    request = cloud(replace(request, region_seconds=2))
    result = provide(request, store=store, policy=policy, runner=FakeTools(duration=120), http_transport=transport)
    assert result.status.processing is Processing.SUCCEEDED, result.to_dict()
    assert statuses.count(200) == 60 and statuses.count(429) == 1
    retained = records(Path(request.bundle_dir))
    outcome = next(r.data for r in retained if r.kind == "provider-outcome")
    assert outcome["pacing_chunks"] == 60 and outcome["pacing_allowance_seconds"] == 600
    assert 60 < outcome["pacing_wait_seconds"] <= 600
    assert outcome["retry_wait_seconds"] <= DEFAULTS["retry_job_max_wait_seconds"]
    assert sum(waits) == pytest.approx(outcome["pacing_wait_seconds"] + outcome["retry_wait_seconds"])
    assert not any(r.data.get("pacing_refusal") for r in retained if r.kind == "cloud-request")
    assert verify_bundle(Path(request.bundle_dir)) == ()
