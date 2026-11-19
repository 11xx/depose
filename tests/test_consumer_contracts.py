"""What the two programs that run the installed command rely on, at the process boundary.

Each test starts the command with exactly the arguments its consumer passes, against a local
runtime whose engine is a script, and reads back only what that consumer reads.
"""
import json
import subprocess
import sys
from pathlib import Path

from support.provider_surface import subprocess_assets


def run(arguments, env, timeout, *, request=None):
    return subprocess.run([sys.executable, "-m", "ai_transcribe", *arguments], env=env, capture_output=True,
                          text=True, timeout=timeout, input=None if request is None else json.dumps(request))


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


def ytev_run(env, media, info, bundle, timeout):
    request = {"source": {"location": str(media), "info_json": str(info)},
               "output": {"bundle_dir": str(bundle), "retention": "evidence", "caller_tag": "ytev"},
               "custody": {"retain_source": True}, "routing": {"offline": True}}
    return run(["run", "--setup", "evidence", "--request", "-", "--json"], env, timeout, request=request)


def test_ytev_binds_result_to_verified_evidence_view(tmp_path, command_timeout):
    env, media, info = subprocess_assets(tmp_path, False)
    bundle = tmp_path / "bundle"
    result = ytev_run(env, media, info, bundle, command_timeout)
    assert result.returncode == 0, result.stderr
    assert not result.stderr
    document = json.loads(result.stdout)
    assert document["schema"] == "ai-transcribe-result/1" and document["operation"] == "run"
    assert document["status"] == "succeeded" and not document["problems"]
    handle = document["bundle"]
    assert handle["path"] == str(bundle)
    viewed = run(["evidence", "view", handle["path"], "--manifest-sha256", handle["manifest_sha256"]],
                 env, command_timeout)
    assert viewed.returncode == 0, viewed.stderr
    view = json.loads(viewed.stdout)
    assert view["schema"] == "ai-transcribe-view/1"
    assert {key: handle[key] for key in ("job_id", "bundle_id", "manifest_sha256")} == {
        key: view["bundle"][key] for key in ("job_id", "bundle_id", "manifest_sha256")}
    utterances = view["utterances"]
    assert utterances and all(isinstance(row["text"], str) for row in utterances)


def test_ytev_reads_typed_problems_from_a_refused_run(tmp_path, command_timeout):
    env, _, info = subprocess_assets(tmp_path, False)
    result = ytev_run(env, tmp_path / "missing.wav", info, tmp_path / "bundle", command_timeout)
    assert result.returncode == 2, result.stderr
    document = json.loads(result.stdout)
    assert document["schema"] == "ai-transcribe-result/1"
    assert document["status"] == "refused" and document["text"] is None
    assert document["cost"] == {"reported_usd": 0.0, "estimated_usd": 0.0}
    assert document["problems"][0]["code"] == "invalid-request"
