import json
import shlex
import subprocess
import sys
import wave

import pytest

from ai_transcribe.local.assets import MODEL_MANIFEST, LocalPaths, write_json
from ai_transcribe.local.models import build_manifest, import_model
from ai_transcribe.local.runtime import install_runtime

from local_corpus import SCHEMA
from local_resources import ResourceSampler


def manifest(tmp_path, clips=None):
    source = tmp_path / "synthetic.webm"
    source.write_bytes(b"synthetic audio")
    clip = {"id": "synthetic", "path": source.name, "language": "en", "duration": 61.25,
            "tags": ["technical"], "reference_segments": [{"start": 0, "end": 1, "text": "Example"}],
            "word_boundaries": [{"start": 0, "end": 1,
                                 "words": [{"start": .25, "end": .75, "text": "Example"}]}]}
    path = tmp_path / "corpus.json"
    path.write_text(json.dumps({"schema": SCHEMA, "recordings": clips or [clip]}))
    return path, clip


class FakeMedia:
    def __call__(self, argv):
        stderr, stdout = b"", b""
        if argv[1] == "-version":
            stdout = b"fixture media tool 1"
        elif argv[0] == "ffprobe":
            stdout = json.dumps({"format": {"format_name": "webm", "duration": "61.25"},
                                 "streams": [{"codec_type": "audio", "codec_name": "opus"}]}).encode()
        else:
            assert argv[0] == "ffmpeg"
            with wave.open(argv[-1], "wb") as out:
                out.setnchannels(1)
                out.setsampwidth(2)
                out.setframerate(16000)
                out.writeframes(b"\0\0" * 980000)
            stderr = b"[Parsed_ashowinfo_0 @ fixture] n:0 pts:0 pts_time:0 fmt:s16 rate:16000 nb_samples:980000\n"
        return subprocess.CompletedProcess(argv, 0, stdout, stderr)


FAKE_ENGINE = '''
from types import SimpleNamespace
class WhisperModel:
    def __init__(self, path, device, compute_type, local_files_only, download_root):
        assert local_files_only
        self.model = SimpleNamespace(device=device, compute_type=compute_type)
        self.feature_extractor = SimpleNamespace(sampling_rate=16000)
        self.calls = 0
    def transcribe(self, audio, **options):
        assert options == {"language": "en", "vad_filter": False, "temperature": 0.0,
                           "beam_size": 5, "condition_on_previous_text": False, "word_timestamps": True}
        start = .25 if self.calls == 0 else 1.25
        self.calls += 1
        def segments():
            if not SILENT:
                yield {"text": " Example", "start": start, "end": start + .5,
                       "words": [{"word": " Example", "start": start, "end": start + .5}],
                       "no_speech_prob": .1}
            if FAIL:
                raise RuntimeError("synthetic failure")
        return segments(), {"language": "en"}
'''


@pytest.fixture
def owned(tmp_path):
    paths = LocalPaths(data=tmp_path / "data", cache=tmp_path / "cache", config=tmp_path / "config")
    model = tmp_path / "model"
    model.mkdir()
    for name, body in {"model.bin": b"fake weights", "config.json": b"{}", "tokenizer.json": b'{"model":{}}',
                       "preprocessor_config.json": b"{}", "vocabulary.json": b"[]"}.items():
        (model / name).write_bytes(body)
    write_json(model / MODEL_MANIFEST, build_manifest(model, repo="example/model", revision="a" * 40))
    import_model(model, name="large-v3", paths=paths)
    import_model(model, name="turbo", paths=paths)
    def install(*, silent=False, fail=False):
        def installer(root, lock, requirements):
            site = root / "env/lib/python3.12/site-packages"
            site.mkdir(parents=True)
            (site / "faster_whisper.py").write_text(f"SILENT={silent!r}\nFAIL={fail!r}\n" + FAKE_ENGINE)
            binary = root / "env/bin/python"
            binary.parent.mkdir(parents=True)
            bootstrap = f"import sys,runpy;sys.path.insert(0,{str(site)!r});runpy.run_module('ai_transcribe.local.worker',run_name='__main__')"
            binary.write_text("#!/bin/sh\nshift 4\nexec " + shlex.quote(sys.executable) + " -I -B -c " +
                              shlex.quote(bootstrap) + ' "$@"\n')
            binary.chmod(0o700)
            return {"python_path": "env/bin/python", "site_packages": site.relative_to(root).as_posix(),
                    "python_version": lock["python"]["version"], "versions": lock["distributions"]}
        install_runtime("cuda", paths=paths, installer=installer)
    return paths, install


def no_gpu_sampler(interval):
    return ResourceSampler(interval, rss_reader=lambda: 1024 ** 2, gpu_reader=lambda: {})
