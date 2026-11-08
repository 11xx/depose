"""Browser MediaRecorder WebM: duration-less containers and jittered or gapped timestamps.

`fixtures/mediarecorder/tone-bursts.webm` is Chromium MediaRecorder output of
synthetic 1 kHz bursts; `tone-bursts-gap.webm` delays its packets from the
eighth on by GAP_SECONDS. The scripts beside them regenerate both.
"""
import shutil
import subprocess
from pathlib import Path

import pytest

from ai_transcribe.acquire import acquire_local
from ai_transcribe.domain import EvidenceRecord, IdKind, OpaqueId, Producer
from ai_transcribe.evidence import EvidenceWriter, read_bytes, verify_bundle
from ai_transcribe.stage_tools import subprocess_runner

FIXTURES = Path(__file__).parent / "fixtures" / "mediarecorder"
JITTERED = FIXTURES / "tone-bursts.webm"
PRODUCER = Producer("example-caller", "1")

pytestmark = pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"),
                                reason="MediaRecorder fixtures require ffmpeg and ffprobe")


@pytest.fixture
def writer(tmp_path):
    with EvidenceWriter(tmp_path / "bundle", job_id=OpaqueId.mint(IdKind.JOB), producer=PRODUCER) as value:
        yield value


def test_duration_less_webm_takes_its_duration_from_packets_without_decoding(writer):
    """Claim: a MediaRecorder WebM without a Duration element is acquired with the span of its
    audio packets, recorded as packet-derived. Rejects refusing the file, and rejects decoding
    it to measure the duration."""
    commands = []
    def runner(argv):
        commands.append(argv)
        return subprocess_runner(argv)
    acquired = acquire_local(JITTERED, writer, runner=runner)
    packets = subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "packet=pts,duration",
                                       "-of", "csv=p=0", str(JITTERED)], timeout=60).decode().split()
    first, last = packets[0].split(","), packets[-1].split(",")
    assert acquired.facts.duration == pytest.approx((int(last[0]) + int(last[1]) - int(first[0])) / 1000)
    assert acquired.facts.duration_source == "packets"
    observation = EvidenceRecord.from_bytes(read_bytes(writer.directory / acquired.record.path)).data["observation"]
    assert observation["duration_source"] == "packets"
    assert observation["duration_packets"]["argv"] in commands
    assert observation["duration_packets"]["packets"] == len(packets)
    assert {argv[0] for argv in commands} == {"ffprobe"}
    assert not any(flag in argv for argv in commands for flag in ("-show_frames", "-count_frames"))
    writer.finish()
    assert verify_bundle(writer.directory) == ()
