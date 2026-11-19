"""The public fixture route exercises real planning, preparation and publication."""
import hashlib
import json
import os
import subprocess
import sys
import wave
from pathlib import Path

import pytest

from ai_transcribe import catalog
from ai_transcribe.adapters.fixture import ROUTE, SCHEMA, SCRIPT_ENV
from ai_transcribe.provider import ProviderPolicy
from ai_transcribe.request import Request
from ai_transcribe.resolution import resolve_pass

SEGMENT = {"text": "Fixture words", "start": 0.1, "end": 0.8, "speaker": "speaker-a",
           "words": [{"word": "Fixture", "start": 0.1, "end": 0.3},
                     {"word": " words", "start": 0.4, "end": 0.8}]}


@pytest.fixture
def cli(tmp_path, monkeypatch, command_timeout):
    source = tmp_path / "tone.wav"
    with wave.open(str(source), "wb") as audio:
        audio.setparams((1, 2, 16000, 0, "NONE", ""))
        audio.writeframes(b"\0\0" * 16000)
    script = tmp_path / "script.json"
    script.write_text(json.dumps({"schema": SCHEMA, "windows": [{"language": "en", "segments": [SEGMENT]}]}))
    monkeypatch.setenv(SCRIPT_ENV, str(script))
    src = str(Path(__file__).resolve().parents[2] / "src")
    monkeypatch.setenv("PYTHONPATH", src)

    def call(*args, exit_code=0):
        result = subprocess.run([sys.executable, "-m", "ai_transcribe", *map(str, args)], capture_output=True,
                                timeout=command_timeout)
        assert result.returncode == exit_code, (result.stdout, result.stderr)
        return result.stdout

    return call, source, script


@pytest.mark.production_catalog
def test_explicit_fixture_uses_layer_planner_and_public_result_and_verified_members(cli):
    """Reject fixture text bypassing timing/attribution, receipt or bundle publication."""
    call, source, script = cli
    layers = ("--layer", "segments=require", "--layer", "words=require", "--layer", "speakers=require",
              "--layer", "language=require")
    plan = json.loads(call("plan", "--setup", "notes", "--backend", "fixture", "--json", source, *layers))
    assert plan["status"] == "planned" and plan["route"] == ROUTE
    assert plan["cost"]["estimated_usd"] == 0
    assert {entry["supplier"] for entry in plan["plan"]["layer_plan"]["layers"].values()} == {ROUTE}
    assert not plan["plan"]["layer_plan"]["auxiliary_passes"]

    simple = json.loads(call("run", "--setup", "notes", "--backend", "fixture", "--json", source, *layers))
    assert (simple["status"], simple["text"], simple["language"], simple["route"], simple["reported_model"]) == (
        "succeeded", "Fixture words", "en", ROUTE, None)
    assert simple["segments"] == [{"text": "Fixture words", "start": 0.1, "end": 0.8,
                                   "speaker": "speaker-a", "timing_origin": "engine"}]
    assert simple["cost"] == {"estimated_usd": 0, "reported_usd": 0}
    ledger = Path(os.environ["XDG_STATE_HOME"]) / "ai-transcribe" / "usage.jsonl"
    receipt = json.loads(ledger.read_bytes())
    assert (receipt["route"], receipt["bytes_sent"], receipt["cloud_posts"]) == (ROUTE, 0, 0)
    call("run", "--setup", "notes", "--backend", "fixture", "--retention", "none", "--json", source)
    assert ledger.read_text().count("\n") == 1

    bundle = source.parent / "evidence"
    result = json.loads(call("run", "--setup", "evidence", "--model", ROUTE, "--keep-source",
                             "--bundle-dir", bundle, "--json", source, *layers))
    pin = result["bundle"]["manifest_sha256"]
    verified = json.loads(call("evidence", "verify", bundle, "--manifest-sha256", pin, "--json"))
    view = json.loads(call("evidence", "view", bundle, "--manifest-sha256", pin))
    assert verified["job_id"] == view["bundle"]["job_id"] == result["bundle"]["job_id"]
    assert result["text"] == simple["text"]
    producer = view["producer"]
    assert (producer["backend"], producer["route"], producer["reported_model"], producer["reported_provider"]) == (
        "fixture", ROUTE, None, None)
    assert producer["fixture_sha256"] == hashlib.sha256(script.read_bytes()).hexdigest()
    assert call("evidence", "read", bundle, producer["fixture_script"]["path"],
                "--manifest-sha256", pin) == script.read_bytes()
    utterance, = view["utterances"]
    assert utterance["speaker"] == "speaker-a" and utterance["source_unit"]["speaker_scope"] == "chunk-local"
    assert [word["text"] for word in utterance["words"]] == ["Fixture", " words"]
    observation, = view["layer_observations"]
    record = json.loads(call("evidence", "read", bundle, observation["path"], "--manifest-sha256", pin))
    claims = record["data"]["joins"]["speakers"]["claims"]
    assert [(claim["label"], claim["route"]) for claim in claims] == [("speaker-a", ROUTE)]
    member = view["retained_audio"]["member"]
    assert hashlib.sha256(call("evidence", "read", bundle, member["path"],
                              "--manifest-sha256", pin)).hexdigest() == member["sha256"]


def test_fixture_selection_is_explicit_and_bad_script_is_refused(cli):
    """An inherited script alone never supplies a production plan."""
    call, source, script = cli
    planned, _ = resolve_pass(ProviderPolicy(Request.over({"routing.offline": True}),
                                             catalog_view=catalog.read_view()), 1.0, route=None)
    assert all(entry["route"]["id"] != ROUTE for entry in planned.data["routes"] + planned.data["skipped"])
    script.write_text("{}")
    refused = json.loads(call("plan", "--setup", "notes", "--backend", "fixture", "--json", source, exit_code=2))
    assert refused["problems"][0]["field"] == "fixture"


@pytest.mark.parametrize(("window", "code", "status", "text"), [
    ({"segments": []}, 0, "succeeded", ""),
    ({"segments": [SEGMENT], "failed": True}, 3, "partial", "Fixture words"),
    ({"segments": [], "failed": True}, 1, "failed", ""),
])
def test_fixture_outcomes_use_pipeline_status(cli, window, code, status, text):
    """Reject a failed or partial reading presented as successful silence."""
    call, source, script = cli
    script.write_text(json.dumps({"schema": SCHEMA, "windows": [window]}))
    result = json.loads(call("run", "--setup", "notes", "--backend", "fixture", "--json", source, exit_code=code))
    assert (result["status"], result["text"]) == (status, text)


def test_changing_script_invalidates_cached_reading_and_queued_input(cli):
    from ai_transcribe import surface
    from ai_transcribe.jobs import JobStore

    call, source, script = cli
    args = ("run", "--setup", "evidence", "--backend", "fixture", "--json", source)
    initial = json.loads(call(*args))
    same = json.loads(call(*args))
    assert initial["bundle"]["job_id"] == same["bundle"]["job_id"]
    request = Request.over({"source.location": str(source), "routing.backend": "fixture",
                            "output.bundle_dir": str(source.parent / "queued")})
    with JobStore() as store:
        submitted = surface.submit(request, store=store)
        script.write_text(json.dumps({"schema": SCHEMA, "windows": [{"segments": [{"text": "Changed"}]}]}))
        changed = json.loads(call(*args))
        assert changed["text"] == "Changed" and changed["bundle"]["job_id"] != initial["bundle"]["job_id"]
        outcome = surface.run(submitted.job_id, store=store)
        assert any("fixture" in problem.message.lower() for problem in outcome.problems)
        assert outcome.status.processing.value != "succeeded"


@pytest.mark.parametrize("feature", ["sound_events", "word_confidence"])
def test_fixture_refuses_an_unsupplied_required_feature(cli, feature):
    call, source, _ = cli
    result = json.loads(call("plan", "--setup", "notes", "--backend", "fixture", "--json", source,
                             "--set", f"features.{feature}=require", exit_code=2))
    assert any(feature in problem["message"] for problem in result["problems"])
