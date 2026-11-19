from __future__ import annotations

import json

import pytest

from ai_transcribe.adapters.local import local_adapter
from ai_transcribe.local import transformer_worker as worker
from ai_transcribe.local.assets import write_json
from ai_transcribe.local.runtime import load_lock
from support.transformer_worker import model, records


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
    reading = local_adapter("qwen3-align").read("local:qwen3-align", job["output_path"])
    assert (reading.text, reading.language, reading.stream) == ("Example missing", "pt", tuple(rows))
    assert reading.segments[0]["words"] == units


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


@pytest.mark.parametrize("seconds", [62, 300, 300 + 1 / 16000])
def test_aligner_uses_its_own_sample_limit_before_model_loading(job, tmp_path, monkeypatch, seconds):
    import wave
    job = alignment_job(job, tmp_path)
    request = json.loads(job["request_path"].read_text())
    samples = round(seconds * 16000)
    with wave.open(request["audio_path"], "wb") as stream:
        stream.setparams((1, 2, 16000, samples, "NONE", "not compressed"))
        stream.writeframes(b"\0\0" * samples)
    request["chunks"] = [{"id": "example-window", "input_start": 0, "core_start": 0,
                          "core_end": seconds, "input_end": seconds}]
    write_json(job["request_path"], request)
    loaded = []

    class Backend:
        def infer(self, audio, language, text):
            assert len(audio) == samples and language == "pt" and text == "Example missing"
            return {"text": text, "units": [{"word": "Example", "start": .2, "end": .7, "matched": True},
                                            {"word": "missing", "start": .8, "end": 1.2, "matched": True}]}

    def load(*args):
        loaded.append(True)
        return Backend()

    monkeypatch.setattr(worker, "load_backend", load)
    assert worker.run_worker(**job) == (0 if seconds <= 300 else 3)
    assert bool(loaded) is (seconds <= 300)
    if seconds > 300:
        assert "300 second qwen3-align cap" in records(job)[-1]["error"]["message"]
