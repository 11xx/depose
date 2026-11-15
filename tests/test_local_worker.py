from __future__ import annotations
from pathlib import Path
import pytest
from ai_transcribe.local import worker
from ai_transcribe.local.assets import write_json
import dataclasses
import sys
from support import local_worker
from support.local_worker import Word, Segment, FakeEngine, write_wav, run, records


job = local_worker.job


def test_load_once_exact_decoding_native_segments_and_padded_slices(job, monkeypatch):
    engine = FakeEngine([[Segment()], [Segment()]])
    monkeypatch.setitem(sys.modules, "faster_whisper", engine)
    assert run(job) == 0
    assert len(engine.loads) == 1
    assert engine.loads[0] == (str(job.root), {
        "device": "cpu", "compute_type": "int8", "local_files_only": True, "download_root": str(job.hub),
    })
    assert [[round(sample * 32768) for sample in call[0].tolist()] for call in engine.calls] == [
        list(range(250)), list(range(150, 450))]
    assert all(call[1] == {"language": None, **worker.DECODING} for call in engine.calls)
    assert records(job, "audio")[0]["reader"] == "wav-pcm-s16le-mono"
    native = records(job, "segment")[0]["native"]
    assert native == {**dataclasses.asdict(Segment()), "tokens": [42, 43],
                      "words": [dataclasses.asdict(Word())]}
    assert records(job, "loaded")[0]["versions"]["faster-whisper"] == "example-engine-version"
    assert records(job, "loaded")[0]["device"] == "cpu"
    assert records(job, "loaded")[0]["compute_type"] == "int8"
    assert records(job, "start")[0]["representation"] == "native-object-serialization"
    assert records(job, "start")[0]["verbatim_response"] is False
    assert records(job, "start")[0]["temperature_fallback"] is False
    assert records(job, "terminal")[0]["completed_chunks"] == 2
    assert all(record["timing_origin"] == "padded-input-relative" for record in records(job, "chunk-start"))


@pytest.mark.parametrize("fmt", [{"rate": 200}, {"channels": 2}, {"width": 4}])
def test_reference_audio_format_is_enforced(job, monkeypatch, fmt):
    write_wav(Path(job.request["audio_path"]), range(600), **fmt)
    monkeypatch.setitem(sys.modules, "faster_whisper", FakeEngine([[Segment()], [Segment()]]))
    assert run(job) == 3
    terminal = records(job, "terminal")[0]
    assert terminal["stage"] == "decode-audio"
    assert "16-bit mono PCM WAV at 100 Hz" in terminal["error"]["message"]


def test_chunk_bounds_are_not_silently_clipped(job, monkeypatch):
    job.request["chunks"][1]["input_end"] = 7.0
    write_json(job.request_path, job.request)
    engine = FakeEngine([[], []])
    monkeypatch.setitem(sys.modules, "faster_whisper", engine)
    assert run(job) == 3
    assert len(engine.calls) == 1
    assert "exceed audio" in records(job, "terminal")[0]["error"]["message"]
