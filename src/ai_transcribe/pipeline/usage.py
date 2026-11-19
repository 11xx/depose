"""Append the bounded, content-free account of a receipt run."""
import fcntl
import os
import stat
from datetime import UTC, datetime
from pathlib import Path

from .. import _durability, catalog, setups
from ..domain import json_bytes
from ..result import STAGES


def _identity(result, values):
    route = result.route
    if route and route.startswith("local:"):
        inference = values.inference if values else None
        data = inference.data if inference else {}
        for candidate in catalog.LOCAL_CANDIDATES:
            for profile in ("cpu", "cuda"):
                if route != f"local:{candidate.engine}:{profile}:{candidate.model}":
                    continue
                # Local model names are claims from the resolved route and verified assets.
                if (data.get("engine") == candidate.engine and data.get("model") == candidate.model
                        and (data.get("model_verification") or {}).get("verified") is True):
                    loaded = data.get("device") == profile and result.reported_model == candidate.model
                    return route, candidate.model if loaded else None
        return None, None
    known = {f"{row.backend}:{row.model}": row for row in catalog.cloud_candidates()}
    row = known.get(route)
    if row is None:
        return None, None
    models = {row.model}
    if row.structured_timing:
        models.add(row.structured_timing.reported_model)
    return route, result.reported_model if result.reported_model in models else None


def append(result, values, setup):
    route, model = _identity(result, values)
    budget = values.budget if values else None
    measurements = {
        "setup": setup if setup in setups.BUILT_IN else None,
        "route": route, "reported_model": model,
        "audio_seconds": values.duration if values else None,
        "bytes_sent": budget.upload_bytes if budget and not budget.upload_size_unknown else None,
        "estimated_usd": result.cost.estimated_usd, "reported_usd": result.cost.reported_usd,
    }
    data = {"time": datetime.now(UTC).isoformat(), "surface": "run", "outcome": result.status,
            "timings": {stage: result.timings[stage] for stage in STAGES if stage in result.timings},
            **{key: value for key, value in measurements.items() if value is not None}}
    state = Path(os.environ.get("XDG_STATE_HOME") or Path.home() / ".local/state")
    directory = _durability.open_directory(state / "ai-transcribe", create=True)
    try:
        fd = os.open("usage.jsonl", os.O_WRONLY | os.O_APPEND | os.O_CREAT | os.O_NOFOLLOW |
                     os.O_NONBLOCK | os.O_CLOEXEC, 0o600, dir_fd=directory)
        try:
            info = os.fstat(fd)
            if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1
                    or info.st_uid != os.getuid() or info.st_mode & 0o077):
                raise OSError("Unsafe usage receipt file")
            fcntl.flock(fd, fcntl.LOCK_EX)
            size = os.fstat(fd).st_size
            body = json_bytes(data)
            try:
                if os.write(fd, body) != len(body):
                    raise OSError("Incomplete usage receipt")
                os.fsync(fd)
            except BaseException:
                os.ftruncate(fd, size)
                raise
            os.fsync(directory)
        finally:
            os.close(fd)
    finally:
        os.close(directory)
