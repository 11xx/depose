from __future__ import annotations
import json
import os
from pathlib import Path
import pytest
from ai_transcribe.local import worker
from ai_transcribe.local.assets import write_json
from ai_transcribe.local.launch import launch_worker


@pytest.mark.owned_runtime
@pytest.mark.skipif(os.environ.get("AI_TRANSCRIBE_LOCAL_SMOKE") != "1",
                    reason="set AI_TRANSCRIBE_LOCAL_SMOKE=1 to use owned runtime and real hardware")
def test_real_owned_worker_smoke(tmp_path):
    required = ["AI_TRANSCRIBE_SMOKE_MODEL", "AI_TRANSCRIBE_SMOKE_AUDIO", "AI_TRANSCRIBE_SMOKE_SECONDS"]
    missing = [name for name in required if not os.environ.get(name)]
    assert not missing, f"smoke test requires {', '.join(missing)}"
    seconds = float(os.environ["AI_TRANSCRIBE_SMOKE_SECONDS"])
    request = tmp_path / "request.json"
    write_json(request, {"audio_path": str(Path(os.environ["AI_TRANSCRIBE_SMOKE_AUDIO"]).resolve()),
                         "language": os.environ.get("AI_TRANSCRIBE_SMOKE_LANGUAGE", "auto"),
                         "decoding": worker.DECODING,
                         "chunks": [{"id": "smoke", "core_start": 0.0, "core_end": seconds,
                                     "input_start": 0.0, "input_end": seconds}]})
    output = tmp_path / "worker.jsonl"
    profile = os.environ.get("AI_TRANSCRIBE_SMOKE_PROFILE", "cpu")
    compute_type = os.environ.get("AI_TRANSCRIBE_SMOKE_COMPUTE_TYPE", "int8" if profile == "cpu" else "float16")
    assert launch_worker(request, output, profile=profile, model_digest=os.environ["AI_TRANSCRIBE_SMOKE_MODEL"],
                         compute_type=compute_type) == 0
    rows = [json.loads(line) for line in output.read_text().splitlines()]
    assert rows[-1]["status"] == "complete"
    assert rows[-1]["completed_chunks"] == 1
    loaded = next(row for row in rows if row["record"] == "loaded")
    assert loaded["versions"]["faster-whisper"] and loaded["versions"]["ctranslate2"]
