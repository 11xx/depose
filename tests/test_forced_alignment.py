from __future__ import annotations

import json

import pytest

from ai_transcribe.local import transformer_worker as worker
from ai_transcribe.local.assets import write_json
from ai_transcribe.local.runtime import load_lock
from test_transformer_worker import job, model, records


def alignment_job(job, tmp_path, text="Example missing"):
    root, digest = model(tmp_path, "qwen3-align")
    job.update(model_path=root, model_manifest_digest=digest, engine="qwen3-align")
    request = json.loads(job["request_path"].read_text())
    request.update(decoding=worker.ALIGN_DECODING, transcripts={"example-window": text})
    write_json(job["request_path"], request)
    return job


def test_align_exact_pcm_text_with_null_units_and_raw_predictions(job, tmp_path, monkeypatch):
    job = alignment_job(job, tmp_path)
    class Backend:
        def infer(self, audio, language, text):
            assert len(audio) == 24000 and language == "pt" and text == "Example missing"
            raw = [{"text": "Example", "start_time": .2, "end_time": .7},
                   {"text": "missing", "start_time": None, "end_time": None}]
            return {"text": text, "raw": raw, "word_lists": [["Example", "missing"]],
                    "class_ids": [[3, 9]], "units": worker.alignment_units(["Example", "missing"], raw, 1.5)}
    monkeypatch.setattr(worker, "load_backend", lambda *args: Backend())
    assert worker.run_worker(**job) == 0
    rows = records(job)
    alignment = next(row for row in rows if row["record"] == "alignment")
    assert alignment["native"]["raw"][1]["start_time"] is None
    units = alignment["native"]["units"]
    assert units[0]["matched"] and not units[1]["matched"]
    assert units[1]["start"] is None and units[1]["reason"]
    assert next(row for row in rows if row["record"] == "segment")["native"]["timing_origin"] == "aligned"


def test_alignment_failure_has_its_own_typed_outcome(job, tmp_path, monkeypatch):
    job = alignment_job(job, tmp_path)
    class Backend:
        def infer(self, *args):
            raise RuntimeError("example alignment failure")
    monkeypatch.setattr(worker, "load_backend", lambda *args: Backend())
    assert worker.run_worker(**job) == 3
    terminal = records(job)[-1]
    assert terminal["error"]["code"] == "alignment-failed"
    assert terminal["error"]["message"] == "example alignment failure"


@pytest.mark.parametrize("raw", [[], [{"text": "wrong", "start_time": .1, "end_time": .2}],
                                 [{"text": "example", "start_time": -.1, "end_time": .2}],
                                 [{"text": "example", "start_time": .2, "end_time": 5}],
                                 [{"text": "example", "start_time": .2, "end_time": .1}]])
def test_unmatched_invalid_units_remain_explicit(raw):
    assert worker.alignment_units(["example"], raw, 1)[0]["start"] is None


def test_native_aligner_locks_have_separate_transformers_identity():
    for profile in ("cuda", "cpu"):
        lock, digest, _ = load_lock(profile, engine="qwen3-align")
        assert lock["distributions"]["transformers"] == "5.18.0"
        assert digest != load_lock(profile, engine="cohere-transcribe")[1]
