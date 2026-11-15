"""What the two programs that run the installed command rely on, at the process boundary.

Each test starts the command with exactly the arguments its consumer passes, against a local
runtime whose engine is a script, and reads back only what that consumer reads.
"""
import json
import subprocess
import sys
from pathlib import Path

from ai_transcribe._archive import read_bytes
from support.provider_surface import subprocess_assets


def run(arguments, env, timeout):
    return subprocess.run([sys.executable, "-m", "ai_transcribe", *arguments], env=env, capture_output=True,
                          text=True, timeout=timeout)


def number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def test_tray_reads_the_transcript_path_and_utterance_segments(tmp_path, command_timeout):
    """tray takes the last non-blank stdout line as the transcript's path, reads segments.jsonl beside it,
    and from each `utterance` record uses a string `text` and numeric `start` and `end`."""
    env, audio, _ = subprocess_assets(tmp_path, False)
    output = tmp_path / "notes"
    result = run([str(audio), "--output-dir", str(output)], env, command_timeout)
    assert result.returncode == 0, result.stderr
    printed = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    transcript = Path(printed[-1])
    assert transcript.name == "transcript.md" and transcript.is_file() and output in transcript.parents
    records = [json.loads(line) for line in (transcript.parent / "segments.jsonl").read_text("utf-8").splitlines()
               if line.strip()]
    utterances = [record for record in records if isinstance(record, dict) and record.get("kind") == "utterance"]
    assert utterances
    previous_end = None
    for utterance in utterances:
        text, start, end = utterance.get("text"), utterance.get("start"), utterance.get("end")
        assert isinstance(text, str) and number(start) and number(end), utterance
        assert start <= end and (previous_end is None or start >= previous_end - 1e-6), utterance
        previous_end = end
    assert "Example" in " ".join(utterance["text"].strip() for utterance in utterances)


def test_tray_sees_exit_two_for_a_permanent_refusal(tmp_path, command_timeout):
    env, _, _ = subprocess_assets(tmp_path, False)
    result = run([str(tmp_path / "missing.wav"), "--output-dir", str(tmp_path / "notes")], env, command_timeout)
    assert result.returncode == 2, result.stderr
    assert not result.stdout.strip() and not (tmp_path / "notes").exists()


def provider_document(stdout):
    """One JSON document in the shape ytev's reader requires before it uses any of it."""
    document = json.loads(stdout)
    assert isinstance(document, dict)
    assert document["schema"] == "ai-transcribe-provider/1" and document["operation"] == "provide"
    assert {"job_id", "receipt", "handles", "counts", "problems", "status"} <= set(document)
    status = document["status"]
    assert isinstance(status, dict) and {"processing", "reference_integrity", "context_currency"} <= set(status)
    assert all(isinstance(status[axis], str) for axis in ("processing", "reference_integrity", "context_currency"))
    assert isinstance(document["counts"], dict) and isinstance(document["problems"], list)
    for problem in document["problems"]:
        assert isinstance(problem, dict) and isinstance(problem.get("code"), str) and isinstance(problem.get("message"), str)
    return document


def test_ytev_reads_one_provider_document_from_provide(tmp_path, command_timeout):
    """ytev also holds the document to the bundle: the same job id and the same status as its manifest."""
    env, media, info = subprocess_assets(tmp_path, False)
    bundle = tmp_path / "bundle"
    result = run(["provide", str(media), "--bundle-dir", str(bundle), "--info-json", str(info), "--json"],
                 env, command_timeout)
    assert result.returncode == 0, result.stderr
    document = provider_document(result.stdout)
    assert document["status"]["processing"] == "succeeded" and not document["problems"]
    assert isinstance(document["job_id"], str) and isinstance(document["handles"], (dict, list))
    manifest = json.loads(read_bytes(bundle / "manifest.json"))
    assert manifest["job_id"] == document["job_id"] and manifest["status"] == document["status"]


def test_ytev_reads_typed_problems_from_a_refused_provide(tmp_path, command_timeout):
    env, _, info = subprocess_assets(tmp_path, False)
    result = run(["provide", str(tmp_path / "missing.wav"), "--bundle-dir", str(tmp_path / "bundle"),
                  "--info-json", str(info), "--json"], env, command_timeout)
    assert result.returncode == 2, result.stderr
    document = provider_document(result.stdout)
    assert document["problems"] and document["status"]["processing"] != "succeeded"
