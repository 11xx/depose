"""What the two programs that run the installed command rely on, at the process boundary.

Each test starts the command with exactly the arguments its consumer passes, against a local
runtime whose engine is a script, and reads back only what that consumer reads.
"""
import json
import subprocess
import sys
from pathlib import Path

from support.provider_surface import subprocess_assets


def run(arguments, env, timeout):
    return subprocess.run([sys.executable, "-m", "ai_transcribe", *arguments], env=env, capture_output=True,
                          text=True, timeout=timeout)


def test_tray_reads_the_transcript_path_and_utterance_segments(tmp_path, command_timeout):
    env, audio, _ = subprocess_assets(tmp_path, False)
    output = tmp_path / "notes"
    result = run([str(audio), "--output-dir", str(output)], env, command_timeout)
    assert result.returncode == 0, result.stderr
    transcript = Path(result.stdout.splitlines()[-1])
    assert transcript.name == "transcript.md" and transcript.is_file() and output in transcript.parents
    segments = [json.loads(line) for line in (transcript.parent / "segments.jsonl").read_text().splitlines()]
    utterances = [segment for segment in segments if segment["kind"] == "utterance"]
    assert utterances and "Example" in "".join(utterance["text"] for utterance in utterances)


def test_tray_sees_exit_two_for_a_permanent_refusal(tmp_path, command_timeout):
    env, _, _ = subprocess_assets(tmp_path, False)
    result = run([str(tmp_path / "missing.wav"), "--output-dir", str(tmp_path / "notes")], env, command_timeout)
    assert result.returncode == 2, result.stderr
    assert not result.stdout.strip() and not (tmp_path / "notes").exists()


def test_ytev_reads_one_provider_document_from_provide(tmp_path, command_timeout):
    env, media, info = subprocess_assets(tmp_path, False)
    bundle = tmp_path / "bundle"
    result = run(["provide", str(media), "--bundle-dir", str(bundle), "--info-json", str(info), "--json"],
                 env, command_timeout)
    assert result.returncode == 0, result.stderr
    document = json.loads(result.stdout)
    assert document["schema"] == "ai-transcribe-provider/1" and document["operation"] == "provide"
    assert {"job_id", "receipt", "handles", "counts", "problems", "status"} <= set(document)
    assert document["status"]["processing"] == "succeeded" and not document["problems"]
    assert (bundle / "manifest.json").is_file()
