"""Browser MediaRecorder WebM: duration-less containers and jittered or gapped timestamps.

`fixtures/mediarecorder/tone-bursts.webm` is Chromium MediaRecorder output of
synthetic 1 kHz bursts; `tone-bursts-gap.webm` delays its packets from the
eighth on by GAP_SECONDS. The scripts beside them regenerate both.
"""
import array
import json
import shutil
import subprocess
import sys
import wave
from pathlib import Path

import pytest

from ai_transcribe.acquire import acquire_local
from ai_transcribe.domain import ErrorCode, EvidenceRecord, IdKind, OpaqueId, Producer, ProviderFailure
from ai_transcribe.evidence import EvidenceWriter, read_bytes, verify_bundle
from ai_transcribe.prepare import _decode_reports, prepare_audio
from ai_transcribe.stage_tools import subprocess_runner
import support

FIXTURES = support.FIXTURES / "mediarecorder"
JITTERED = FIXTURES / "tone-bursts.webm"
GAPPED = FIXTURES / "tone-bursts-gap.webm"
FIRST_DELAYED_PACKET = 7
GAP_SECONDS = 0.6
PLACEMENT_SAMPLES = 320  # 20 ms at 16 kHz: the farthest audio may sit from its source time
PRODUCER = Producer("example-caller", "1")

pytestmark = pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"),
                                reason="MediaRecorder fixtures require ffmpeg and ffprobe")


@pytest.fixture
def writer(tmp_path):
    with EvidenceWriter(tmp_path / "bundle", job_id=OpaqueId.mint(IdKind.JOB), producer=PRODUCER) as value:
        yield value


def clock_evidence(writer, role="ffmpeg-reference-log"):
    artifact = next(item for item in writer.manifest.files if item.role == role)
    return json.loads(read_bytes(writer.directory / artifact.path))


def burst_onsets(path):
    """Reference samples where a burst starts after at least 50 ms of near silence."""
    with wave.open(str(path), "rb") as reader:
        samples = array.array("h", reader.readframes(reader.getnframes()))
    onsets, quiet = [], 0
    for index, value in enumerate(samples):
        if abs(value) > 3000:
            if quiet >= 800:
                onsets.append(index)
            quiet = 0
        elif abs(value) < 300:
            quiet += 1
    return onsets


def reference(source, writer, tmp_path):
    acquired = acquire_local(source, writer)
    with prepare_audio(acquired, writer, work_directory=tmp_path) as prepared:
        return prepared, burst_onsets(prepared.path), clock_evidence(writer)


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


def test_jittered_browser_timestamps_keep_every_sample_in_place(writer, tmp_path):
    """Claim: Chromium's millisecond packet jitter is accepted without filling or trimming audio.
    Rejects the one-sample clock check, which refuses this recording, and rejects a tolerance at
    the 1 ms timestamp resolution, which would chop silence in and audio out around every packet."""
    prepared, onsets, evidence = reference(JITTERED, writer, tmp_path)
    assert evidence["corrections"] == []
    deviations = [correction for _, _, correction in evidence["frame_runs"]]
    assert 16 < max(abs(value) for value in deviations) <= evidence["tolerance_samples"]
    assert evidence["samples"] == evidence["source_samples"] == prepared.samples
    assert len(onsets) == 5


def frame_report(deviations, *, count=960, rate=16000, compensations=None):
    lines, position = [], 0
    for number, deviation in enumerate(deviations):
        lines.append(f"[Parsed_ashowinfo_2 @ fixture] n:{number} pts:{position + deviation} pts_time:0 "
                     f"fmt:s16 channels:1 rate:{rate} nb_samples:{count}")
        for added in (compensations or {}).get(number, ()):
            verb = f"adding {added} audio samples of silence" if added > 0 else f"discarding {-added} audio samples"
            lines.append(f"[Parsed_aresample_3 @ fixture] [SWR @ fixture] {verb}")
        position += count
    return "\n".join(lines).encode()


@pytest.mark.parametrize("beyond", [321, -321])
def test_deviation_beyond_the_tolerance_is_a_recorded_gap_or_overlap(beyond):
    """Claim: deviations up to the tolerance pass untouched; one sample more is a gap or overlap that
    must be corrected and recorded. Rejects the one-sample check and rejects unlimited tolerance."""
    clock, samples, _, evidence = _decode_reports(frame_report([0, 320, -320, 16, 0]), 320)
    assert evidence["corrections"] == [] and samples == 5 * 960
    with pytest.raises(ProviderFailure, match="corrections disagree"):
        _decode_reports(frame_report([0, 300, beyond]), 320)
    _, samples, _, evidence = _decode_reports(frame_report([0, 300, beyond], compensations={2: [beyond]}), 320)
    kind = "gap" if beyond > 0 else "overlap"
    assert evidence["corrections"] == [{"kind": kind, "frame": 2, "position": 1920, "samples": 321}]
    assert evidence["gaps_filled" if beyond > 0 else "overlaps_trimmed"] == {"count": 1, "samples": 321}
    assert samples == 3 * 960 + beyond


def test_audio_after_a_gap_stays_at_its_source_timestamp(tmp_path):
    """Claim: a forward gap in the packet timestamps is filled with silence, so bursts after it keep
    their source times, and the clock evidence records the gap. Rejects concatenating across the
    gap, which moves every later burst 0.6 s early."""
    with EvidenceWriter(tmp_path / "jittered", job_id=OpaqueId.mint(IdKind.JOB), producer=PRODUCER) as writer:
        _, before, _ = reference(JITTERED, writer, tmp_path)
    with EvidenceWriter(tmp_path / "gapped", job_id=OpaqueId.mint(IdKind.JOB), producer=PRODUCER) as writer:
        prepared, after, evidence = reference(GAPPED, writer, tmp_path)
    tolerance = min(evidence["tolerance_samples"], PLACEMENT_SAMPLES)
    gap = round(GAP_SECONDS * prepared.sample_rate)
    boundary = FIRST_DELAYED_PACKET * 960
    assert len(before) == len(after) and any(onset > boundary for onset in before)
    for original, shifted in zip(before, after):
        assert abs(shifted - original - (gap if original > boundary else 0)) <= tolerance
    corrections = evidence["corrections"]
    assert len(corrections) == 1 and corrections[0]["kind"] == "gap"
    assert abs(corrections[0]["position"] - boundary) <= tolerance
    assert abs(corrections[0]["samples"] - gap) <= tolerance
    assert evidence["gaps_filled"] == {"count": 1, "samples": corrections[0]["samples"]}
    assert evidence["samples"] == evidence["source_samples"] + corrections[0]["samples"] == prepared.samples


def test_rate_change_in_the_decoded_frames_is_refused():
    """Claim: a sample-rate change is refused as a broken clock. Rejects tolerating it as jitter."""
    report = frame_report([0, 0]) + b"\n" + frame_report([0], rate=8000).replace(b"n:0 pts:0", b"n:2 pts:1920")
    with pytest.raises(ProviderFailure, match="continuous sample clock") as exc:
        _decode_reports(report, 320)
    assert exc.value.problem.code is ErrorCode.INVALID_REQUEST


def test_gap_beyond_the_bound_exits_as_an_invalid_request(tmp_path, command_timeout):
    """Claim: a timestamp hole beyond the gap bound is refused, and the CLI exits 2 with the
    invalid-request code. Rejects exit 3, which reports an input refusal as a partial run."""
    from support.provider_surface import subprocess_assets
    env, _, _ = subprocess_assets(tmp_path, False)
    source = tmp_path / "hole.webm"
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-i", str(JITTERED), "-c", "copy",
                    "-bsf:a", f"setts=ts=if(gte(N\\,{FIRST_DELAYED_PACKET})\\,TS+15/TB\\,TS)", str(source)],
                   check=True, capture_output=True, timeout=command_timeout)
    result = subprocess.run([sys.executable, "-m", "ai_transcribe", str(source), "--backend", "local",
                             "--output-dir", str(tmp_path / "output")],
                            env=env, capture_output=True, timeout=command_timeout)
    stderr = result.stderr.decode()
    assert result.returncode == 2, stderr
    assert "ai-transcribe: invalid-request: Decoded audio timestamps jump" in stderr


def test_mediarecorder_webm_reaches_transcription(tmp_path, command_timeout):
    """Claim: the everyday command transcribes browser MediaRecorder WebM with the local backend.
    Rejects refusing it at acquisition or at the sample clock."""
    from support.provider_surface import subprocess_assets
    env, _, _ = subprocess_assets(tmp_path, False)
    result = subprocess.run([sys.executable, "-m", "ai_transcribe", str(JITTERED), "--backend", "local",
                             "--output-dir", str(tmp_path / "output"), "--offline"],
                            env=env, capture_output=True, timeout=command_timeout)
    assert result.returncode == 0, result.stderr.decode()
    transcript = Path(result.stdout.decode().strip())
    assert transcript.name == "transcript.md" and "Example" in read_bytes(transcript).decode("utf-8")
