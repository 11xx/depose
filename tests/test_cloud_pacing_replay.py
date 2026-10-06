import json
import math
from pathlib import Path

import pytest

from ai_transcribe.cloud_pacing import RoutePace
from ai_transcribe.cloud_retry import DEFAULTS


TRACE = Path(__file__).parent / "fixtures/cloud/mai-pacing-sequence.json"


def replay(trace, interval, *, paced):
    pace = RoutePace()
    available, finished, extra_wait = 0.0, 0.0, 0.0
    outcomes = {}
    max_job_wait = 0.0
    for job in trace["jobs"]:
        now = max(job["start_seconds"], finished)
        job_wait, refused = 0.0, False
        for index, request in enumerate(job["requests"]):
            key = (job["job"], index)
            delay = pace.delay(now, DEFAULTS["pacing_max_interval_seconds"]) if paced else 0.0
            if refused or delay > DEFAULTS["pacing_max_interval_seconds"] or job_wait + delay > DEFAULTS["retry_job_max_wait_seconds"]:
                refused = True
                outcomes[key] = None
                continue
            now += delay
            job_wait += delay
            extra_wait += delay
            pace.last_dispatch = now
            status = 200 if now + 1e-8 >= available else 429
            outcomes[key] = status
            headers = {} if status == 200 else {"retry-after": str(math.ceil(available - now))}
            if status == 200:
                available = now + interval
            now += request["duration_seconds"]
            if paced:
                pace.observe(status, headers, DEFAULTS, monotonic=now, wall=now)
            if job_wait + request["wait_seconds"] > DEFAULTS["retry_job_max_wait_seconds"]:
                refused = True
            else:
                now += request["wait_seconds"]
                job_wait += request["wait_seconds"]
            finished = now
        max_job_wait = max(max_job_wait, job_wait)
    return {"outcomes": outcomes, "pacing_seconds": extra_wait, "max_job_wait_seconds": max_job_wait}


def test_trace_preserves_retained_statuses_and_has_no_private_identifiers():
    trace = json.loads(TRACE.read_text())
    requests = [r for job in trace["jobs"] for r in job["requests"]]
    assert len(trace["jobs"]) == 34 and len(requests) == 227
    assert sum(r["status"] == 429 for r in requests) == 104
    assert sum(r["status"] == 200 for r in requests) == 123
    assert {r["retry_after"] for r in requests if r["status"] == 429} == {"1", "2", "3", "4", "5", "6"}
    assert all(set(r) == {"status", "duration_seconds", "retry_after", "wait_seconds"} for r in requests)


@pytest.mark.parametrize("interval,unpaced_429,refused,avoided,pacing_seconds", [
    (1, 32, 0, 31, 279.791), (2, 99, 0, 98, 543.531), (3, 120, 1, 119, 877.601),
    (4, 131, 4, 126, 1068.812), (6, 157, 17, 142, 1405.528)])
def test_minimum_interval_server_replay(interval, unpaced_429, refused, avoided, pacing_seconds):
    trace = json.loads(TRACE.read_text())
    baseline = replay(trace, interval, paced=False)
    scheduled = replay(trace, interval, paced=True)
    assert sum(s == 429 for s in baseline["outcomes"].values()) == unpaced_429
    assert sum(s == 429 for s in scheduled["outcomes"].values()) == 1
    assert sum(s is None for s in scheduled["outcomes"].values()) == refused
    admitted = sum(baseline["outcomes"][key] == 429 and status == 200 for key, status in scheduled["outcomes"].items())
    assert admitted == avoided
    assert scheduled["pacing_seconds"] == pytest.approx(pacing_seconds, abs=.001)
    assert scheduled["max_job_wait_seconds"] <= DEFAULTS["retry_job_max_wait_seconds"]
    assert scheduled["pacing_seconds"] > 0
