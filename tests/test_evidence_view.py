"""A caller consumes verified readings and contributions without opening bundle members."""
import hashlib
import io
import json
from dataclasses import replace
from pathlib import Path

from ai_transcribe import commands, engine
from ai_transcribe.cli import main
from ai_transcribe.cloud import HTTPResponse
from ai_transcribe.domain import EvidenceManifest, EvidenceRecord, IdKind, OpaqueId, Processing, Producer, Reference, ResultKind, Sha256, Status, json_bytes
from ai_transcribe.evidence import EvidenceWriter, read_bytes
from ai_transcribe.enrich import _copy_source
from support.cloud import TransportTools
from support.convert import TIMED, UNTIMED, snapshot
from support.media_stages import FakeTools
from support.provider_list import install_assets
from support.provider_surface import fake_worker


def _view(path, capture, *args):
    assert main(["evidence", "view", str(path), *args]) == 0
    return json.loads(capture.readouterr().out)


def test_stdin_evidence_result_binds_separate_readings_and_acquisition(context, monkeypatch, capsysbinary):
    """Reject a missing view, a substituted supplier, mixed-pass attribution, or an unbound acquisition."""
    request, policy, store = context
    path = Path(request["output.bundle_dir"])
    source = Path(request["source.location"])
    info = Path(request["source.info_json"])
    info.write_bytes(b'{"id":"example0001","extractor_key":"Youtube","format_id":"251"}')
    document = {"source": {"location": str(source), "info_json": str(info)},
                "output": {"retention": "evidence", "bundle_dir": str(path)},
                "routing": {"model": "openrouter:microsoft/mai-transcribe-2", "also": ["openai:gpt-transcribe"]},
                "regions": {"mode": "off"}, "custody": {"retain_source": True}}

    def transport(payload):
        answer = {"text": "First reading", "usage": {"cost": 0.00001}}
        if payload.backend == "openai":
            answer.update(text="Second reading", model="gpt-transcribe")
        return HTTPResponse(200, json_bytes(answer))

    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(document)))
    original = commands.run_command
    monkeypatch.setattr(commands, "run_command", lambda argv: original(
        argv, policy=policy, store=store, runner=TransportTools(duration=2), http_transport=transport))
    assert main(["run", "--setup", "evidence", "--request", "-", "--json"]) == 0
    result = json.loads(capsysbinary.readouterr().out)
    assert result["schema"] == "ai-transcribe-result/1"
    handle = result["bundle"]
    assert Path(handle["path"]) == path
    view = _view(path, capsysbinary, "--manifest-sha256", handle["manifest_sha256"])
    assert view["schema"] == "ai-transcribe-view/1"
    assert view["bundle"] == {k: v for k, v in handle.items() if k != "path"}
    first, second = view["readings"]
    assert view["primary_reading_id"] == first["id"]
    assert view["utterances"] == first["utterances"]
    for reading, route, model, words in ((first, "openrouter:microsoft/mai-transcribe-2", None, "First reading"),
                                        (second, "openai:gpt-transcribe", "gpt-transcribe", "Second reading")):
        assert reading["producer"]["route"] == route
        assert reading["producer"]["reported_model"] == model
        assert reading["producer"]["reported_provider"] is None
        utterance, = reading["utterances"]
        assert (utterance["text"], utterance["timing_origin"], utterance["start"], utterance["end"]) == (
            words, "chunk-only", 0, 2)
        assert utterance["reported_model"] == model and utterance["speaker"] is None
        assert reading["clock"]["reference_sample_clock"] == {"offset": 0, "rate": 1 / 16000}
        assert reading["coverage"]["covered"] == [[0, 2]]
    assert view["source"]["video_id"] == "example0001"
    assert view["acquisition"]["format_id"] == "251"
    assert view["acquisition"]["info_json"]["member"]["sha256"] == hashlib.sha256(info.read_bytes()).hexdigest()
    audio = view["retained_audio"]
    assert audio["member"]["sha256"] == view["acquisition"]["media"]["sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
    assert (audio["derivation"], audio["codec"]) == ("native", "opus")
    assert view["cost"]["actual_cost_usd"] == view["cost"]["estimated_cost_usd"] == 0.00002
    for reading, attempt in zip((first, second), view["cost"]["attempts"], strict=True):
        assert reading["cost"]["attempts"] == [attempt["evidence"]]
        assert reading["cost"]["actual_cost_usd"] == 0.00001
        assert reading["cost"]["estimated_cost_usd"] == attempt["estimated_cost_usd"]
    assert [a["cost_source"] for a in view["cost"]["attempts"]] == ["response-usage", "response-usage"]
    assert all(a["price_evidence"] for a in view["cost"]["attempts"])


def test_read_checks_entire_closure_before_publishing_member(bundle, capsysbinary):
    """Reject a path outside the inventory or disclosure of intact bytes from a broken closure."""
    path = f"projections/{TIMED}.jsonl"
    for operation in ("read", "cat"):
        assert main(["evidence", operation, str(bundle), path]) == 0
        assert capsysbinary.readouterr().out == read_bytes(bundle / path)
    assert main(["evidence", "read", str(bundle), path, "--manifest-sha256", "0" * 64]) == 1
    mismatch = capsysbinary.readouterr()
    assert mismatch.out == b"" and b"bundle-invalid" in mismatch.err
    assert main(["evidence", "read", str(bundle), "../secret"]) == 2
    invalid = capsysbinary.readouterr()
    assert invalid.out == b"" and b"invalid-request" in invalid.err
    (bundle / f"projections/{UNTIMED}.jsonl").write_bytes(b"broken")
    for args in (["read", str(bundle), path], ["view", str(bundle)], ["verify", str(bundle)]):
        assert main(["evidence", *args]) == 1
        failure = capsysbinary.readouterr()
        assert failure.out == b"" and b"bundle-invalid" in failure.err


def test_synthesis_is_bound_and_appends_to_immutable_readings(bundle, tmp_path, capsysbinary):
    """Reject unbound inputs and a synthesis disguised as a source reading or overwriting prior work."""
    base = _view(bundle, capsysbinary)
    before = snapshot(bundle)
    document = tmp_path / "synthesis.json"
    payload = {"schema": "ai-transcribe-synthesis/1", "producer": "example/model-v2",
               "text": "A supplied synthesis.",
               "readings": [{"id": r["id"], "sha256": r["member"]["sha256"]} for r in base["readings"]]}
    output = tmp_path / "contribution"
    argv = ["evidence", "synthesize", str(bundle), "--input", str(document), "--bundle-dir", str(output)]
    bogus = {**payload["readings"][0], "sha256": "0" * 64}
    for invalid in ({**payload, "producer": " "}, {**payload, "readings": [bogus]},
                    {**payload, "readings": [payload["readings"][0]] * 2}):
        document.write_bytes(json_bytes(invalid))
        assert main(argv) == 2
        assert capsysbinary.readouterr().out == b""
        assert not output.exists()

    document.write_bytes(json_bytes(payload))
    assert main(argv) == 0
    receipt = json.loads(capsysbinary.readouterr().out)
    view = _view(output, capsysbinary)
    assert view["bundle"]["manifest_sha256"] == receipt["bundle"]["manifest_sha256"]
    assert view["readings"] == base["readings"] and view["primary_reading_id"] == base["primary_reading_id"]
    synthesis, = view["syntheses"]
    assert {k: synthesis[k] for k in payload} == payload
    assert synthesis["source_manifest_sha256"] == base["bundle"]["manifest_sha256"]
    assert main(["evidence", "read", str(output), receipt["record"]["path"]]) == 0
    record = EvidenceRecord.from_bytes(capsysbinary.readouterr().out)
    assert record.data["synthesis"] == payload
    later = tmp_path / "later"
    document.write_bytes(json_bytes({**payload, "text": "Subsequent synthesis."}))
    assert main(["evidence", "synthesize", str(output), "--input", str(document), "--bundle-dir", str(later)]) == 0
    capsysbinary.readouterr()
    assert [r["text"] for r in _view(later, capsysbinary)["syntheses"]] == [
        "A supplied synthesis.", "Subsequent synthesis."]
    assert snapshot(bundle) == before

    # Rehash a forged synthesis so the byte inventory still verifies.
    path = output / receipt["record"]["path"]
    record.data["synthesis"]["readings"][0] = bogus
    body = record.to_bytes()
    path.write_bytes(body)
    manifest_path = output / "manifest.json"
    manifest = json.loads(read_bytes(manifest_path))
    artifact = next(a for a in manifest["records"] if a["path"] == receipt["record"]["path"])
    artifact.update(bytes=len(body), sha256=str(Sha256.of(body)))
    manifest_path.write_bytes(json_bytes(manifest))
    assert main(["evidence", "view", str(output)]) == 1
    failure = capsysbinary.readouterr()
    assert failure.out == b"" and b"reading ID or digest differs" in failure.err


def test_export_uses_the_selected_verified_projection(bundle, tmp_path, capsysbinary):
    output = tmp_path / "transcript.vtt"
    assert main(["evidence", "export", str(bundle), "--projection", TIMED,
                 "--format", "vtt", "--output", str(output), "--json"]) == 0
    descriptor = json.loads(capsysbinary.readouterr().out)
    assert descriptor["source"]["projection_id"] == TIMED
    assert output.read_bytes().startswith(b"WEBVTT")


def test_nested_mutations_preserve_legacy_refusals(bundle, tmp_path, capsys):
    """Refused delegated mutations return their usual envelope without touching the source."""
    before = snapshot(bundle)
    for arguments in (["correct", str(bundle), "--rules", str(tmp_path / "absent.json")],
                      ["enrich", str(bundle)],
                      ["reconcile", str(bundle)],
                      ["custody", "unregister", "invalid-job", str(bundle)]):
        code = main(arguments)
        legacy = json.loads(capsys.readouterr().out)
        assert code in (1, 2) and legacy["problems"]
        assert main(["evidence", *arguments]) == code
        assert json.loads(capsys.readouterr().out) == legacy
    assert snapshot(bundle) == before


def test_empty_bundle_has_no_invented_default_reading(tmp_path, capsysbinary):
    """An empty, verified closure with no projection still has its recorded status and identity."""
    path = tmp_path / "empty"
    status = Status(Processing.SUCCEEDED, ResultKind.SUCCESSFUL_EMPTY)
    with EvidenceWriter(path, job_id=OpaqueId.mint(IdKind.JOB), producer=Producer("fixture", "1"),
                        status=status) as writer:
        manifest = writer.finish()
    document = _view(path, capsysbinary)
    assert document["status"] == manifest.status.to_dict()
    assert document["readings"] == document["utterances"] == []
    assert document["primary_reading_id"] is document["coverage"] is document["producer"] is None
    assert document["cost"]["actual_cost_usd"] is None


def test_local_result_and_view_require_consistent_loaded_assets(context, tmp_path, capsysbinary):
    """A verified load names the model, while a failed or conflicting load supplies no name."""
    request, policy, store = context
    model = install_assets(policy, tmp_path, profile="cpu")
    request = request.with_values({"routing.model": "faster-whisper:large-v3", "routing.offline": True})
    path = Path(request["output.bundle_dir"])

    outcome = engine.execute(request, store=store, policy=policy, runner=FakeTools(duration=1), worker=fake_worker)
    result = engine.result("run", outcome)
    view = _view(path, capsysbinary)
    reading, = view["readings"]
    producer = reading["producer"]
    assert producer["reported_model"] == result.reported_model == "large-v3"
    assert producer["model_manifest_digest"] == model["manifest_digest"]
    assert reading["cost"]["actual_cost_usd"] == reading["cost"]["estimated_cost_usd"] == 0
    assert reading["cost"]["attempts"] == []
    assert reading["utterances"][0]["reported_model"] == "large-v3"

    manifest_path = path / "manifest.json"
    manifest = json.loads(read_bytes(manifest_path))
    inference_path = producer["inference"]["path"]
    record = EvidenceRecord.from_bytes(read_bytes(path / inference_path))
    member = next(item for item in manifest["records"] if item["path"] == inference_path)
    for conflict in ({"device": None, "load_error": {"code": "worker-load-failed"}},
                     {"loaded_model_manifest_digest": "0" * 64}):
        body = replace(record, data={**record.data, **conflict}).to_bytes()
        (path / inference_path).write_bytes(body)
        member.update(bytes=len(body), sha256=str(Sha256.of(body)))
        manifest_path.write_bytes(json_bytes(manifest))
        changed, = _view(path, capsysbinary)["readings"]
        assert changed["producer"]["reported_model"] is changed["utterances"][0]["reported_model"] is None


def test_historical_summary_binds_only_its_reading_and_corresponding_media(bundle, tmp_path, capsysbinary):
    """Expose group-bound archive bytes and attributed metadata without inventing observed identity."""
    source = EvidenceManifest.from_bytes(read_bytes(bundle / "manifest.json"))
    selected = next(member for member in source.projections if Path(member.path).stem == TIMED)
    for mode in ("native", "transcode", "mismatch"):
        directory = tmp_path / mode
        with EvidenceWriter(directory, job_id=source.job_id, producer=source.producer, status=source.status) as writer:
            _copy_source(bundle, source, writer)
            def media(payload, extension):
                ref = writer.add_bytes(payload, extension=extension, role="fixture-media")
                return {"file": ref.path, "sha256": str(Sha256.of(payload)), "bytes": len(payload)}
            info = media(b"{}", "json")
            original = media(b"original audio", "webm")
            retained = original if mode == "native" else media(b"transcoded audio", "opus")
            data = {
                "schema": "ai-transcribe-transcription-summary/1",
                "acquisition": {"info_json": info, "media": original,
                                "references": [{"path": info["file"]}, {"path": original["file"]}]},
                "retained_audio": {**retained, "codec": "opus", "derivation": mode,
                                   "references": [{"path": retained["file"]}]},
                "projection": {"id": TIMED, "file": selected.path, "sha256": str(selected.sha256),
                               "references": [{"path": selected.path}]},
                "inference": {"engine": "archive-engine", "model": "archive-model"},
            }
            if mode == "mismatch":
                data["acquisition"]["references"].pop(0)
                data["acquisition"]["media"]["sha256"] = "0" * 64
                data["retained_audio"].update(bytes=1, derivation="transcode")
                data["projection"]["sha256"] = "0" * 64
            summary = writer.add_record(EvidenceRecord(
                OpaqueId.mint(IdKind.RECORD), "transcription-summary", source.producer, {}, source.status,
                (Reference(selected.path),), data))
            writer.finish()
        view = _view(directory, capsysbinary)
        groups = (view["acquisition"]["info_json"], view["acquisition"]["media"], view["retained_audio"])
        assert view["primary_reading_id"] == TIMED
        primary = next(reading for reading in view["readings"] if reading["id"] == TIMED)
        assert all(reading["producer"].get("recorded_inference") is None
                   for reading in view["readings"] if reading["id"] != TIMED)
        assert primary["producer"]["reported_model"] is None
        assert primary["cost"]["actual_cost_usd"] is primary["cost"]["estimated_cost_usd"] is None
        if mode == "mismatch":
            assert all(group["member"] is None for group in groups)
            assert primary["producer"].get("recorded_inference") is None
        else:
            assert all(group["member"] for group in groups)
            assert [group["member"]["path"] for group in groups] == [info["file"], original["file"], retained["file"]]
            identity = primary["producer"]["recorded_inference"]
            assert (identity["engine"], identity["model"], identity["evidence"]) == (
                "archive-engine", "archive-model", summary.to_dict())
            assert primary["producer"]["engine"] == identity["engine"]
