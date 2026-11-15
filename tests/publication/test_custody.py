import shutil
import subprocess
import pytest
from ai_transcribe.acquire import acquire_local
from ai_transcribe.custody import reference_audio
from ai_transcribe.domain import Sha256
from ai_transcribe.evidence import verify_bundle
from ai_transcribe.prepare import prepare_audio
from support.evidence import writer
from support.custody import records


@pytest.mark.parametrize("codec", ["opus", "aac", "opus-video"])
def test_real_reference_reproduction_without_retained_media(tmp_path, command_timeout, codec):
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("FFmpeg required")
    source = tmp_path / ("source.wav" if codec == "aac" else "source.mkv")
    argv = ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=frequency=440:duration=0.25"]
    if codec == "opus-video":
        argv += ["-f", "lavfi", "-i", "color=size=16x16:rate=10:duration=0.25", "-c:v", "ffv1"]
    argv += ["-c:a", "pcm_s16le" if codec == "aac" else "libopus", str(source)]
    subprocess.run(argv, capture_output=True, check=True, timeout=command_timeout)
    with writer(tmp_path / "bundle") as output:
        acquired = acquire_local(source, output)
        with prepare_audio(acquired, output, work_directory=tmp_path, retain_audio=False) as prepared:
            expected = prepared.content
        output.finish()
        assert not {"acquired-media", "retained-audio", "reference-pcm"} & {a.role for a in output.manifest.files}
        preparation = next(r for r in records(output) if r.kind == "preparation")
        work = tmp_path / "replay"
        work.mkdir()
        result = reference_audio(output.directory, output.manifest, records(output), preparation, work)
        assert str(Sha256.of(result.read_bytes())) == str(expected.sha256)
        assert verify_bundle(output.directory) == ()
