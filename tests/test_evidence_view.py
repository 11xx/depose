"""A caller consumes verified readings and contributions without opening bundle members."""
import hashlib
import io
import json
from dataclasses import replace
from pathlib import Path

from depose import commands, engine
from depose.cli import main
from depose.cloud import HTTPResponse
from depose.domain import EvidenceManifest, EvidenceRecord, IdKind, OpaqueId, Processing, Producer, Reference, ResultKind, Sha256, Status, json_bytes
from depose.evidence import EvidenceWriter, read_bytes
from depose.enrich import _copy_source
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
    assert main(["evidence", "read", str(bundle), path]) == 0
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


def test_grouped_mutations_refuse_without_touching_the_source(bundle, tmp_path, capsys):
    before = snapshot(bundle)
    for arguments in (["correct", str(bundle), "--rules", str(tmp_path / "absent.json")],
                      ["enrich", str(bundle)],
                      ["reconcile", str(bundle)],
                      ["custody", "unregister", "invalid-job", str(bundle)]):
        code = main(["evidence", *arguments, "--json"])
        result = json.loads(capsys.readouterr().out)
        assert code in (1, 2) and result["problems"]
        assert main(["evidence", *arguments]) == code
        shown = capsys.readouterr()
        assert not shown.out
        assert result["problems"][0]["code"] in shown.err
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


def test_synthesis_v2_model_effort_cross_bundle_export_and_deposit(context, tmp_path, capsysbinary):
    """Cross-bundle v2 synthesis requires harness:model#effort, matching audio SHA-256, and supports export/deposit."""
    import shutil
    from depose.custody import deposit_transcripts

    request, policy, store = context
    install_assets(policy, tmp_path, profile="cpu")
    audio_a = tmp_path / "sample-a.wav"
    audio_b = tmp_path / "sample-b.wav"
    audio_a.write_bytes(b"RIFF" + b"\x00" * 64 + b"same-audio-bytes")
    audio_b.write_bytes(b"RIFF" + b"\x00" * 64 + b"different-audio-bytes")

    def run_bundle(name, source_file):
        bdir = tmp_path / name
        req = request.with_values({
            "source.location": str(source_file),
            "output.bundle_dir": str(bdir),
            "routing.model": "faster-whisper:large-v3",
            "routing.offline": True,
            "output.operation_key": f"op-{name}",
        })
        outcome = engine.execute(req, store=store, policy=policy, runner=FakeTools(duration=2), worker=fake_worker)
        assert engine.result("run", outcome).status == "succeeded"
        return bdir, _view(bdir, capsysbinary)

    b1, v1 = run_bundle("bundle-1", audio_a)
    b2, v2 = run_bundle("bundle-2", audio_a)
    b3, v3 = run_bundle("bundle-other-audio", audio_b)
    r1, r2, r3 = v1["readings"][0], v2["readings"][0], v3["readings"][0]

    doc = tmp_path / "synth-v2.json"
    out = tmp_path / "synth-bundle"
    base_payload = {
        "schema": "ai-transcribe-synthesis/2",
        "producer": "example-harness:example-model#xhigh",
        "authoritative": True,
        "readings": [
            {"id": r1["id"], "sha256": r1["member"]["sha256"],
             "bundle_id": v1["bundle"]["bundle_id"], "manifest_sha256": v1["bundle"]["manifest_sha256"]},
            {"id": r2["id"], "sha256": r2["member"]["sha256"],
             "bundle_id": v2["bundle"]["bundle_id"], "manifest_sha256": v2["bundle"]["manifest_sha256"]},
        ],
        "text": "Authoritative reconciled line one. Line two.",
        "segments": [
            {"start": 0.0, "end": 1.0, "text": "Authoritative reconciled line one."},
            {"start": 1.0, "end": 2.0, "text": "Line two."},
        ],
        "notes": "Reconciled reading 1 and reading 2.",
    }

    # Reject invalid harness:model#effort coordinates and mismatched fields.
    for bad in (
        {**base_payload, "producer": "example-model-no-effort"},
        {**base_payload, "producer": "example-model#xhigh"},
        {**base_payload, "producer": "example-harness:unknown#xhigh"},
        {**base_payload, "producer": "example-harness:example-model#high", "effort": "xhigh"},
        {**base_payload, "segments": [{"start": 2.0, "end": 3.0, "text": "a"}, {"start": 1.0, "end": 2.0, "text": "b"}]},
    ):
        doc.write_bytes(json_bytes(bad))
        assert main(["evidence", "synthesize", str(b1), "--source", str(b2), "--input", str(doc), "--bundle-dir", str(out)]) == 2
        assert capsysbinary.readouterr().out == b""
        assert not out.exists()

    # Reject cross-bundle synthesis over different input audio digests.
    diff_payload = {
        **base_payload,
        "readings": [
            base_payload["readings"][0],
            {"id": r3["id"], "sha256": r3["member"]["sha256"],
             "bundle_id": v3["bundle"]["bundle_id"], "manifest_sha256": v3["bundle"]["manifest_sha256"]},
        ],
    }
    doc.write_bytes(json_bytes(diff_payload))
    assert main(["evidence", "synthesize", str(b1), "--source", str(b3), "--input", str(doc), "--bundle-dir", str(out)]) == 2
    assert b"same verified input audio SHA-256" in capsysbinary.readouterr().err
    assert not out.exists()

    # Publish valid cross-bundle v2 authoritative synthesis.
    doc.write_bytes(json_bytes(base_payload))
    assert main(["evidence", "synthesize", str(b1), "--source", str(b2), "--input", str(doc), "--bundle-dir", str(out)]) == 0
    receipt = json.loads(capsysbinary.readouterr().out)

    # Verification remains self-contained even after removing the extra source bundle directory.
    shutil.rmtree(b2)
    view = _view(out, capsysbinary)
    assert view["bundle"]["manifest_sha256"] == receipt["bundle"]["manifest_sha256"]
    auth = view["authoritative_synthesis"]
    assert auth is not None
    assert auth["producer"] == "example-harness:example-model#xhigh"
    assert (auth["harness"], auth["model"], auth["effort"]) == ("example-harness", "example-model", "xhigh")
    assert auth["authoritative"] is True
    assert len(auth["readings"]) == 2
    assert len(auth["extra_sources"]) == 1
    assert auth["extra_sources"][0]["bundle_id"] == v2["bundle"]["bundle_id"]

    # Export authoritative synthesis to md and vtt.
    md_out = tmp_path / "exported.md"
    vtt_out = tmp_path / "exported.vtt"
    assert main(["evidence", "export", str(out), "--synthesis", "--format", "md", "--output", str(md_out), "--json"]) == 0
    md_desc = json.loads(capsysbinary.readouterr().out)
    assert md_desc["source"]["producer"] == "example-harness:example-model#xhigh"
    assert "example-harness:example-model#xhigh" in md_out.read_text()
    assert main(["evidence", "export", str(out), "--synthesis", "--format", "vtt", "--output", str(vtt_out), "--json"]) == 0
    capsysbinary.readouterr()
    assert vtt_out.read_text().startswith("WEBVTT")
    assert "00:00:00.000 --> 00:00:01.000" in vtt_out.read_text()

    # Deposit authoritative synthesis into a verified mediahold archive and check idempotency.
    from support.hold_deposit import ARCHIVE_ID, HoldCLI

    case_hold = HoldCLI(tmp_path / "hold")
    env = deposit_transcripts(out, hold_root=case_hold.root, archive_id=ARCHIVE_ID,
                              synthesis="authoritative", custodian_runner=case_hold)
    assert env.status.processing is Processing.SUCCEEDED
    assert env.data["producer"] == "example-harness:example-model#xhigh"
    assert env.data["authoritative"] is True
    assert env.data["formats"] == ["vtt", "srt", "md", "jsonl"]
    assert env.data["write_identity"]["operation_key"].startswith("deposit-synthesis:1:")
    assert "example-harness:example-model#xhigh" in env.data["request"]["deposit"][0]["artifacts"][0]["provenance"]["attribution"]
    repeated = deposit_transcripts(out, hold_root=case_hold.root, archive_id=ARCHIVE_ID,
                                   synthesis="authoritative", custodian_runner=case_hold)
    assert repeated.data["receipt"] == env.data["receipt"]

    # Verified no-speech v2 synthesis requires empty text/segments + nonempty notes, and exports/deposits cleanly.
    ns_bad = {**base_payload, "no_speech": True, "text": "", "segments": []}
    ns_bad.pop("notes", None)
    doc.write_bytes(json_bytes(ns_bad))
    ns_out = tmp_path / "synth-no-speech"
    assert main(["evidence", "synthesize", str(b1), "--input", str(doc), "--bundle-dir", str(ns_out)]) == 2
    capsysbinary.readouterr()
    ns_ok = {
        "schema": "ai-transcribe-synthesis/2",
        "producer": "example-harness:example-model#xhigh",
        "authoritative": True,
        "no_speech": True,
        "readings": [base_payload["readings"][0]],
        "text": "",
        "notes": "Ambient audio only; discarded hallucinated output.",
    }
    doc.write_bytes(json_bytes(ns_ok))
    assert main(["evidence", "synthesize", str(b1), "--input", str(doc), "--bundle-dir", str(ns_out)]) == 0
    capsysbinary.readouterr()
    ns_view = _view(ns_out, capsysbinary)
    assert ns_view["authoritative_synthesis"]["no_speech"] is True
    assert ns_view["authoritative_synthesis"]["text"] == ""
    ns_vtt = tmp_path / "ns.vtt"
    assert main(["evidence", "export", str(ns_out), "--synthesis", "--format", "vtt", "--output", str(ns_vtt), "--json"]) == 0
    capsysbinary.readouterr()
    assert "no_speech=true" in ns_vtt.read_text()
    ns_env = deposit_transcripts(ns_out, hold_root=case_hold.root, archive_id=ARCHIVE_ID,
                                 synthesis="authoritative", custodian_runner=case_hold)
    assert ns_env.status.processing is Processing.SUCCEEDED
    assert ns_env.data["synthesis_descriptor"]["synthesis"]["no_speech"] is True

    # Tampering with an extra source's retained reading digest is rejected on view.
    synth_rec_path = out / receipt["record"]["path"]
    synth_rec = EvidenceRecord.from_bytes(read_bytes(synth_rec_path))
    synth_rec.data["extra_sources"][0]["readings"][0]["sha256"] = "0" * 64
    tampered = synth_rec.to_bytes()
    synth_rec_path.write_bytes(tampered)
    mpath = out / "manifest.json"
    mdata = json.loads(read_bytes(mpath))
    rec_entry = next(item for item in mdata["records"] if item["path"] == receipt["record"]["path"])
    rec_entry.update(bytes=len(tampered), sha256=str(Sha256.of(tampered)))
    mpath.write_bytes(json_bytes(mdata))
    assert main(["evidence", "view", str(out)]) == 1
    assert b"bundle-invalid" in capsysbinary.readouterr().err
