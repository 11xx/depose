"""Canonical depose/* source-custody cutover and opt-in transcript export deposits."""
from __future__ import annotations

import copy
import json
import shutil
import subprocess
from pathlib import Path

import pytest

from depose import cli
from depose.cloud import HTTPResponse
from depose.convert import ConversionDescriptor, convert
from depose.custody import (
    DepositFailure,
    deposit_bundle,
    deposit_transcripts,
    transcript_staging_directory,
)
from depose.domain import ErrorCode, Processing, ProviderFailure, Sha256, json_bytes
from depose.everyday import _records
from depose.evidence import verify_bundle
from depose.jobs import JobStore
from depose.mediahold import (
    CANONICAL_CALLER_ID,
    DEFAULT_SOURCE_NAMESPACE,
    DEFAULT_WRITE_CALLER_ID,
    Client,
    source_subject,
)
from depose.provider import provide
from depose.stage_tools import ByteObservation, observe
from support.hold_deposit import ARCHIVE_ID, HoldCLI, transcribe
from support.media_stages import FakeTools
from test_dual_identity_custody import MixedArchiveHold, _make_bundle


def _snapshot(directory: Path) -> dict[str, bytes]:
    return {
        str(path.relative_to(directory)): path.read_bytes()
        for path in sorted(directory.rglob("*"))
        if path.is_file()
    }


def _run_mediahold(root: Path, verb: str, request: dict | None = None, *, statuses=(0,)) -> dict:
    argv = ["mediahold", verb, "--root", str(root)]
    if request is not None:
        argv.extend(["--request", "-"])
    argv.append("--json")
    proc = subprocess.run(
        argv,
        input=json_bytes(request) if request is not None else None,
        capture_output=True,
        check=False,
        timeout=30,
    )
    assert proc.returncode in statuses, f"mediahold {verb} failed ({proc.returncode}): {proc.stdout.decode()} {proc.stderr.decode()}"
    envelope = json.loads(proc.stdout)
    assert envelope["schema"] == "mediahold.result/1" and envelope["ok"] is True, envelope
    return envelope["result"]


def _make_muxed_opus_mkv(path: Path) -> Path:
    subprocess.run(
        [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
            "-f", "lavfi", "-i", "color=c=black:s=16x16:r=5:d=0.25",
            "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=0.25",
            "-map", "0:v:0", "-map", "1:a:0",
            "-c:v", "mpeg4", "-c:a", "libopus", str(path),
        ],
        check=True,
    )
    return path


def test_canonical_fresh_source_writes_and_legacy_citation_without_redeposit(context, tmp_path):
    assert DEFAULT_WRITE_CALLER_ID == CANONICAL_CALLER_ID == "depose"
    assert DEFAULT_SOURCE_NAMESPACE == ("depose", "sources")

    hold = MixedArchiveHold(tmp_path / "hold")
    client = Client(hold.config, invoke=hold)
    assert client.caller_id == "depose"

    # 1. Fresh source-custody write via provide(--keep-source) uses caller_id="depose" and depose/sources/<sha>.
    fresh_bundle = tmp_path / "bundle-fresh"
    hold.calls.clear()
    fresh_res = transcribe(
        context, cli=hold, custody=hold.config, retain_source=True,
        values={"output.bundle_dir": str(fresh_bundle)},
    )
    assert fresh_res.status.processing is Processing.SUCCEEDED
    dep_reqs = [req for verb, req in hold.calls if verb == "deposit"]
    assert len(dep_reqs) == 1
    assert dep_reqs[0]["caller_id"] == "depose"
    assert dep_reqs[0]["subjects"][0]["platform"] == "depose"
    assert dep_reqs[0]["subjects"][0]["kind"] == "sources"
    fresh_sha = dep_reqs[0]["subjects"][0]["native_id"]
    assert fresh_res.data["source_custody"]["holding"]["locator"].startswith(f"depose/sources/{fresh_sha}/")
    assert verify_bundle(fresh_bundle) == ()

    # 2. Fresh deposit_bundle also defaults to caller_id="depose" and depose/sources/<sha>.
    with JobStore(tmp_path / "dep-store") as store:
        payload = b"fresh-deposit-bundle-bytes"
        _, bdir, _, _ = _make_bundle(tmp_path, "fresh-dep", payload, store=store)
        hold.calls.clear()
        deposited = deposit_bundle(bdir, custody=hold.config, custodian_runner=hold, store=store, only_hold=True)
        assert deposited.status.processing is Processing.SUCCEEDED
        assert deposited.data["source_custody"]["request"]["caller_id"] == "depose"
        assert deposited.data["source_custody"]["subject"] == {
            "platform": "depose", "kind": "sources", "native_id": str(Sha256.of(payload)),
        }

    # 3. Source already held under legacy ai-transcribe/sources/<sha> is cited directly and NEVER re-deposited!
    legacy_bytes = b"already-held-legacy-audio-bytes"
    legacy_obs = ByteObservation(Sha256.of(legacy_bytes), len(legacy_bytes))
    legacy_subj = source_subject(legacy_obs.sha256, namespace=("ai-transcribe", "sources"))
    legacy_art = hold.add_holding(legacy_subj, legacy_bytes, acquisition_id="acq-legacy-existing")

    legacy_file = tmp_path / "legacy-existing.webm"
    legacy_file.write_bytes(legacy_bytes)
    legacy_bundle = tmp_path / "bundle-legacy-cited"
    hold.calls.clear()
    request, policy, store = context
    req = request.with_values({
        "source.location": str(legacy_file),
        "source.info_json": None,
        "output.bundle_dir": str(legacy_bundle),
        "routing.model": "openai:gpt-transcribe",
        "custody.retain_source": True,
        "custody.hold_only": True,
        **{f"custody.{k}": v for k, v in hold.config.items()},
    })
    cited_res = provide(
        req, store=store, policy=policy, runner=FakeTools(duration=1), custodian_runner=hold,
        http_transport=lambda _: HTTPResponse(200, b'{"text":"Legacy cited source."}'),
    )
    assert cited_res.status.processing is Processing.SUCCEEDED
    assert all(verb != "deposit" for verb, _ in hold.calls)
    assert cited_res.data["source_custody"]["disposition"] == "held"
    assert cited_res.data["source_custody"]["subject"] == legacy_subj
    assert cited_res.data["source_custody"]["holding"]["locator"] == legacy_art["holding"]["locator"]
    assert f"depose/sources/{legacy_obs.sha256}" not in hold.subjects


def test_deposit_transcripts_exports_descriptor_idempotency_and_custody_isolation(
    context, tmp_path, monkeypatch, capsys
):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))

    # Configure a completely broken global [custody] pointing elsewhere to prove deposit-transcripts ignores it.
    cfg_dir = tmp_path / "config" / "depose"
    cfg_dir.mkdir(parents=True)
    (cfg_dir / "config.toml").write_text(
        '[custody]\n'
        'retain_source = true\n'
        'custodian = "mediahold"\n'
        f'root = "{tmp_path / "nonexistent-global-hold"}"\n'
        'archive_id = "00000000-0000-0000-0000-0000000000ff"\n'
    )

    bundle_dir = tmp_path / "bundle-timed"
    res = transcribe(context, values={"output.bundle_dir": str(bundle_dir)})
    assert res.status.processing is Processing.SUCCEEDED
    before_bundle = _snapshot(bundle_dir)

    manifest, records = _records(bundle_dir)
    [acq] = [r for r in records if r.kind == "acquisition"]
    consumed_sha = acq.data["observation"]["content"]["sha256"]

    case_hold = HoldCLI(tmp_path / "case-hold")
    observed_pre_dispatch = []
    fail_once = True

    def intercept(argv, **options):
        if argv[1] == "deposit":
            req = json.loads(options["input"])
            intent_dir = tmp_path / "state" / "depose" / "custody-intents" / ARCHIVE_ID
            intent_files = sorted(intent_dir.glob("transcript-*.json")) if intent_dir.exists() else []
            observed_pre_dispatch.append((req, [json.loads(p.read_text()) for p in intent_files]))
            nonlocal fail_once
            if fail_once:
                fail_once = False
                return subprocess.CompletedProcess(argv, 5, b"{}", b"simulated indeterminate failure")
        return case_hold(argv, **options)

    # First attempt fails indeterminately AFTER write intent persistence.
    with pytest.raises(DepositFailure) as indet:
        deposit_transcripts(bundle_dir, hold_root=case_hold.root, custodian_runner=intercept)
    assert indet.value.indeterminate is True
    assert len(observed_pre_dispatch) == 1
    first_req, pre_intents = observed_pre_dispatch[0]
    assert len(pre_intents) == 1
    assert pre_intents[0]["schema"] == "depose-mediahold-write-intent/1"
    assert pre_intents[0]["caller_id"] == "depose"
    assert pre_intents[0]["operation_key"] == first_req["operation_key"]
    assert pre_intents[0]["subject"] == {
        "platform": "depose", "kind": "transcripts", "native_id": consumed_sha,
    }

    # Replay succeeds verbatim with the exact same operation_key and request_digest.
    deposited = deposit_transcripts(bundle_dir, hold_root=case_hold.root, custodian_runner=case_hold)
    assert deposited.status.processing is Processing.SUCCEEDED
    assert deposited.operation == "custody deposit-transcripts"
    assert _snapshot(bundle_dir) == before_bundle  # Input bundle is never mutated!

    replay_req = deposited.data["request"]
    assert replay_req["caller_id"] == "depose"
    assert replay_req["operation_key"] == first_req["operation_key"]
    assert replay_req["subjects"] == [{"platform": "depose", "kind": "transcripts", "native_id": consumed_sha}]
    assert replay_req["requirements"] == ["subtitles"]
    assert replay_req["profile"] is None

    [capture] = replay_req["deposit"]
    assert capture["origin"] == "local"
    assert capture["canonical_url"] is None
    assert capture["time_authority"] == "import"
    artifacts_by_id = {a["artifact_id"]: a for a in capture["artifacts"]}
    assert set(artifacts_by_id) == {
        "transcript-vtt", "transcript-srt", "transcript-md", "segments-jsonl", "conversion-descriptor",
    }
    assert artifacts_by_id["transcript-vtt"]["role"] == "subtitle"
    assert artifacts_by_id["transcript-vtt"]["container"] == "vtt"
    assert artifacts_by_id["transcript-srt"]["role"] == "subtitle"
    assert artifacts_by_id["transcript-srt"]["container"] == "srt"
    assert artifacts_by_id["transcript-md"]["role"] == "sidecar"
    assert artifacts_by_id["transcript-md"]["container"] == "md"
    assert artifacts_by_id["segments-jsonl"]["role"] == "sidecar"
    assert artifacts_by_id["segments-jsonl"]["container"] == "jsonl"
    assert artifacts_by_id["conversion-descriptor"]["role"] == "sidecar"
    assert artifacts_by_id["conversion-descriptor"]["container"] == "json"

    for art in capture["artifacts"]:
        assert art["role"] not in ("media", "derivative")
        assert art["streams"] == []
        assert art["derived_from"] == [consumed_sha]
        assert set(art["provenance"]) <= {"attribution", "language"}
        assert art["provenance"]["attribution"].startswith("depose:")
        assert f"reading={deposited.data['reading_id']}" in art["provenance"]["attribution"]
        assert f"manifest={deposited.data['bundle']['manifest_sha256']}" in art["provenance"]["attribution"]

    # Every deposited artifact exists under depose/transcripts/<consumed-sha>/captures/.../sidecars/ and matches convert.py!
    receipt_by_id = {a["artifact_id"]: a for a in deposited.data["artifacts"]}
    for art_id, art in receipt_by_id.items():
        locator = art["holding"]["locator"]
        assert locator.startswith(f"depose/transcripts/{consumed_sha}/captures/")
        assert "/sidecars/" in locator
        held_bytes = (case_hold.root / locator).read_bytes()
        assert str(Sha256.of(held_bytes)) == art["sha256"]
        assert len(held_bytes) == art["size"]

    # Exported bytes match depose.convert.convert byte-for-byte.
    check_dir = tmp_path / "convert-compare"
    for fmt, art_id, filename in (
        ("vtt", "transcript-vtt", "transcript.vtt"),
        ("srt", "transcript-srt", "transcript.srt"),
        ("md", "transcript-md", "transcript.md"),
        ("segments-jsonl", "segments-jsonl", "segments.jsonl"),
    ):
        convert(bundle_dir, format=fmt, output=check_dir / filename)
        expected_bytes = (check_dir / filename).read_bytes()
        actual_bytes = (case_hold.root / receipt_by_id[art_id]["holding"]["locator"]).read_bytes()
        assert actual_bytes == expected_bytes

    # Conversion descriptor parses cleanly as ConversionDescriptor (ai-transcribe-conversion/1) and documents everything.
    desc_bytes = (case_hold.root / receipt_by_id["conversion-descriptor"]["holding"]["locator"]).read_bytes()
    parsed_desc = ConversionDescriptor.from_bytes(desc_bytes)
    assert parsed_desc.schema == "ai-transcribe-conversion/1"
    opts = parsed_desc.converter.options
    assert opts["subject"] == {"platform": "depose", "kind": "transcripts", "native_id": consumed_sha}
    assert opts["derived_from"] == [consumed_sha]
    assert opts["bundle"]["bundle_id"] == str(manifest.id)
    assert opts["bundle"]["job_id"] == str(manifest.job_id)
    assert opts["reading"]["id"] == deposited.data["reading_id"]
    assert opts["consumed_input"]["sha256"] == consumed_sha
    assert opts["clock"]["domain"] == "source-time"
    assert len(opts["artifacts"]) == 4

    # Staging files were cleaned up after deposit.
    scope_digest = first_req["operation_key"].removeprefix("deposit-transcripts:1:")
    assert list(transcript_staging_directory(scope_digest).iterdir()) == []

    # Repeated invocation replays idempotently without creating a second receipt.
    repeated = deposit_transcripts(bundle_dir, hold_root=case_hold.root, custodian_runner=case_hold)
    assert repeated.data["receipt"] == deposited.data["receipt"]
    assert len(case_hold.receipts) == 1

    # Sidecar-only format subset (`md,jsonl` == `jsonl,md`) sets requirements=[] and deterministic operation_key.
    sidecar_a = deposit_transcripts(bundle_dir, hold_root=case_hold.root, formats="md,jsonl", custodian_runner=case_hold)
    sidecar_b = deposit_transcripts(bundle_dir, hold_root=case_hold.root, formats=["jsonl", "md"], custodian_runner=case_hold)
    assert sidecar_a.data["request"]["requirements"] == []
    assert sidecar_a.data["request"]["operation_key"] == sidecar_b.data["request"]["operation_key"]
    assert {a["artifact_id"] for a in sidecar_a.data["artifacts"]} == {
        "transcript-md", "segments-jsonl", "conversion-descriptor",
    }

    # CLI surface works cleanly with global broken [custody] ignored.
    with monkeypatch.context() as mp:
        mp.setattr(
            "depose.mediahold._run_bounded_command",
            lambda argv, input_bytes, timeout=30.0, **k: case_hold(argv, input=input_bytes, timeout=timeout),
        )
        assert cli.main([
            "evidence", "custody", "deposit-transcripts", str(bundle_dir),
            "--hold", str(case_hold.root), "--archive-id", ARCHIVE_ID, "--formats", "vtt,md", "--json",
        ]) == 0
    cli_out = json.loads(capsys.readouterr().out)
    assert cli_out["operation"] == "custody deposit-transcripts"
    assert cli_out["status"]["processing"] == "succeeded"
    assert cli_out["data"]["formats"] == ["vtt", "md"]
    assert "language" not in cli_out["data"]["artifacts"][0]["provenance"]

    # Wrong-prefix receipt and wrong-role receipt are rejected cleanly.
    for bad_prefix in (
        "youtube/videos/example0001/captures/20260101T000000Z-capture-example/sidecars/transcript-vtt.vtt",
        f"depose/sources/{consumed_sha}/captures/20260101T000000Z-capture-example/sidecars/transcript-vtt.vtt",
        f"transcripts/{consumed_sha}/captures/20260101T000000Z-capture-example/sidecars/transcript-vtt.vtt",
    ):
        bad_hold = HoldCLI(tmp_path / f"bad-hold-{abs(hash(bad_prefix)) % 100000}")
        bad_hold.change_receipt = lambda r, loc=bad_prefix: _mutate_first_locator(r, loc)
        with pytest.raises(DepositFailure, match="outside its subject namespace"):
            deposit_transcripts(bundle_dir, hold_root=bad_hold.root, formats="vtt", custodian_runner=bad_hold)

    # Corrupt deposited bytes fail verification closed.
    corrupt_hold = HoldCLI(tmp_path / "corrupt-hold")
    corrupt_hold.corrupt_bytes = True
    with pytest.raises(DepositFailure, match="differ from receipt"):
        deposit_transcripts(bundle_dir, hold_root=corrupt_hold.root, formats="vtt", custodian_runner=corrupt_hold)

    # Wrong --archive-id refuses cleanly before deposit.
    with pytest.raises(ValueError, match="UUID mismatch"):
        deposit_transcripts(
            bundle_dir, hold_root=case_hold.root,
            archive_id="00000000-0000-0000-0000-0000000000ee",
            custodian_runner=case_hold,
        )

    # Unsupported format refuses with INVALID_REQUEST.
    with pytest.raises(ProviderFailure) as bad_fmt:
        deposit_transcripts(bundle_dir, hold_root=case_hold.root, formats="pdf", custodian_runner=case_hold)
    assert bad_fmt.value.problem.code is ErrorCode.INVALID_REQUEST

    # Corrupt bundle refuses with BUNDLE_INVALID before touching the hold.
    corrupt_bundle = tmp_path / "corrupt-bundle"
    shutil.copytree(bundle_dir, corrupt_bundle)
    (corrupt_bundle / manifest.projections[0].path).write_bytes(b"corrupted projection\n")
    with pytest.raises(ProviderFailure) as bad_bundle:
        deposit_transcripts(
            corrupt_bundle, hold_root=case_hold.root,
            custodian_runner=lambda *a, **k: pytest.fail("corrupt bundle must not invoke mediahold"),
        )
    assert bad_bundle.value.problem.code is ErrorCode.BUNDLE_INVALID

    # Bundle with no primary reading (e.g. acquisition-only bundle) refuses with INVALID_REQUEST.
    _, empty_bundle, _, _ = _make_bundle(tmp_path, "no-reading", b"audio-without-reading")
    with pytest.raises(ProviderFailure) as no_reading:
        deposit_transcripts(
            empty_bundle, hold_root=case_hold.root,
            custodian_runner=lambda *a, **k: pytest.fail("bundle without reading must not invoke mediahold"),
        )
    assert no_reading.value.problem.code is ErrorCode.INVALID_REQUEST


def _mutate_first_locator(receipt: dict, new_locator: str) -> dict:
    mutated = copy.deepcopy(receipt)
    mutated["artifacts"][0]["holding"]["locator"] = new_locator
    return mutated


def test_real_mediahold_end_to_end_transcript_deposit_video_parent_merge_and_independent_remove(
    context, tmp_path, monkeypatch, capsys
):
    if shutil.which("mediahold") is None or shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
        pytest.skip("real mediahold, ffmpeg, and ffprobe binaries required")

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))

    hold_a = tmp_path / "hold-a"
    hold_b = tmp_path / "hold-b"
    archive_a = _run_mediahold(hold_a, "init")
    archive_b = _run_mediahold(hold_b, "init")
    archive_a_id = archive_a["archive_id"]
    archive_b_id = archive_b["archive_id"]

    # 1. Deposit a real muxed video (.mkv with video + Opus audio) and a native YouTube VTT caption onto youtube/videos/example0001.
    video_path = _make_muxed_opus_mkv(tmp_path / "example0001.mkv")
    video_obs = observe(video_path)
    native_vtt_path = tmp_path / "native-en.vtt"
    native_vtt_path.write_text("WEBVTT\n\n00:00.000 --> 00:00.250\nNative creator caption.\n")
    native_vtt_obs = observe(native_vtt_path)

    yt_subject = {"platform": "youtube", "kind": "videos", "native_id": "example0001"}
    yt_deposit_req = {
        "schema": "mediahold.request/1",
        "expected_archive_id": archive_a_id,
        "caller_id": "example-archiver",
        "operation_key": "seed-youtube-example0001",
        "subjects": [yt_subject],
        "profile": None,
        "requirements": ["media", "subtitles"],
        "bounds": {},
        "deposit": [{
            "subject": yt_subject,
            "origin": "web",
            "canonical_url": "https://www.example.invalid/watch?v=example0001",
            "captured_at": "2026-01-01T00:00:00Z",
            "time_authority": "fetched",
            "producer": {"name": "example-archiver", "version": "1"},
            "presentation": {"domain": "youtube.example", "uploader": "Example Creator", "date": "2026-01-01", "title": "Example Clip"},
            "artifacts": [
                {
                    "artifact_id": "video-main",
                    "source_path": str(video_path),
                    "child_id": None,
                    "role": "media",
                    "format_id": "248+251",
                    "container": "mkv",
                    "streams": [
                        {"index": 0, "kind": "video", "codec": "mpeg4", "language": None, "width": 16, "height": 16, "duration": 0.25},
                        {"index": 1, "kind": "audio", "codec": "opus", "language": "en", "width": None, "height": None, "duration": 0.25},
                    ],
                    "size": video_obs.bytes,
                    "sha256": str(video_obs.sha256),
                },
                {
                    "artifact_id": "sub-en-manual",
                    "source_path": str(native_vtt_path),
                    "child_id": None,
                    "role": "subtitle",
                    "format_id": None,
                    "container": "vtt",
                    "streams": [],
                    "size": native_vtt_obs.bytes,
                    "sha256": str(native_vtt_obs.sha256),
                    "provenance": {"language": "en"},
                },
            ],
        }],
    }
    yt_receipt = _run_mediahold(hold_a, "deposit", yt_deposit_req)
    yt_acq_id = yt_receipt["acquisitions"][0]

    # Build a mediahold view for youtube/videos/example0001 to verify transcript deposits never disturb views.
    _run_mediahold(hold_a, "views", {
        "schema": "mediahold.request/1",
        "expected_archive_id": archive_a_id,
        "caller_id": "example-archiver",
        "operation_key": "view-case-1",
        "subjects": [],
        "profile": None,
        "requirements": [],
        "bounds": {},
        "views": {
            "view_id": "case",
            "entries": [{
                "subject": yt_subject,
                "acquisition_id": yt_acq_id,
                "artifact_id": "video-main",
                "domain": "youtube.example",
                "uploader": "Example Creator",
                "date": "2026-01-01",
                "title": "Example Clip",
            }],
        },
    })

    # 2. Transcribe youtube/videos/example0001 offline directly from real hold_a (extracting audio from muxed video).
    request, policy, store = context
    bundle_dir = tmp_path / "bundle-from-video"
    video_req = request.with_values({
        "source.location": None,
        "source.info_json": None,
        "source.hold": (str(hold_a), "youtube/videos/example0001", archive_a_id),
        "output.bundle_dir": str(bundle_dir),
        "routing.model": "openai:gpt-transcribe",
        "custody.retain_source": False,
        "evidence.retained_audio": True,
    })
    transcribed = provide(
        video_req, store=store, policy=policy,
        http_transport=lambda _: HTTPResponse(
            200,
            json_bytes({
                "text": "Spoken line from held video.",
                "language": "en",
                "segments": [{"start": 0.0, "end": 0.2, "text": "Spoken line from held video."}],
            }),
        ),
    )
    assert transcribed.status.processing is Processing.SUCCEEDED
    assert verify_bundle(bundle_dir) == ()

    # 3. Run real CLI `depose evidence custody deposit-transcripts` against REAL mediahold binary!
    rc = cli.main([
        "evidence", "custody", "deposit-transcripts", str(bundle_dir),
        "--hold", str(hold_a), "--archive-id", archive_a_id, "--json",
    ])
    assert rc == 0
    cli_result = json.loads(capsys.readouterr().out)
    assert cli_result["status"]["processing"] == "succeeded"
    data = cli_result["data"]
    tr_subject = {"platform": "depose", "kind": "transcripts", "native_id": str(video_obs.sha256)}
    assert data["subject"] == tr_subject
    assert data["derived_from"] == [str(video_obs.sha256)]
    assert len(data["artifacts"]) == 5

    # Inspect the deposited conversion.json directly inside hold_a and verify parent held-video facts!
    desc_art = next(a for a in data["artifacts"] if a["artifact_id"] == "conversion-descriptor")
    desc_doc = ConversionDescriptor.from_bytes((hold_a / desc_art["holding"]["locator"]).read_bytes())
    assert desc_doc.schema == "ai-transcribe-conversion/1"
    parent_hold = desc_doc.converter.options["parent_hold"]
    assert parent_hold["archive_id"] == archive_a_id
    assert parent_hold["subject"] == yt_subject
    assert parent_hold["acquisition_id"] == yt_acq_id
    assert parent_hold["artifact_id"] == "video-main"
    assert parent_hold["sha256"] == str(video_obs.sha256)
    assert parent_hold["audio_extraction"]["policy"] == "opus-remux"
    assert parent_hold["audio_extraction"]["derived"] is True
    assert any(s["kind"] == "video" for s in parent_hold["streams"])
    assert any(s["kind"] == "audio" for s in parent_hold["streams"])

    # Verify provenance on deposited subtitle artifact includes attribution, language, and held parent reference.
    vtt_art = next(a for a in data["artifacts"] if a["artifact_id"] == "transcript-vtt")
    assert vtt_art["role"] == "subtitle"
    assert vtt_art["derived_from"] == [str(video_obs.sha256)]
    assert vtt_art["provenance"]["language"] == "en"
    assert f"parent=youtube/videos/example0001@{yt_acq_id}/video-main" in vtt_art["provenance"]["attribution"]

    # 4. Repeat deposit-transcripts against REAL mediahold -> idempotent replay returns the exact same receipt!
    rc2 = cli.main([
        "evidence", "custody", "deposit-transcripts", str(bundle_dir),
        "--hold", str(hold_a), "--json",
    ])
    assert rc2 == 0
    cli_result2 = json.loads(capsys.readouterr().out)
    assert cli_result2["data"]["receipt"]["operation_id"] == data["receipt"]["operation_id"]
    assert cli_result2["data"]["receipt"]["acquisitions"] == data["receipt"]["acquisitions"]

    # 5. youtube/videos/example0001 native caption coverage in hold_a is 100% UNTOUCHED!
    yt_resolved = _run_mediahold(hold_a, "resolve", {
        "schema": "mediahold.request/1",
        "expected_archive_id": archive_a_id,
        "caller_id": "depose",
        "operation_key": "check-yt-untouched",
        "subjects": [yt_subject],
        "profile": None,
        "requirements": [],
        "bounds": {},
    })
    assert len(yt_resolved["items"][0]["captures"]) == 1
    assert {a["artifact_id"] for a in yt_resolved["items"][0]["captures"][0]["artifacts"]} == {
        "video-main", "sub-en-manual",
    }

    # 6. Merge ONLY depose/transcripts/<sha> from hold_a into hold_b, then remove it from hold_a!
    #    Proves depose/transcripts/<sha> releases independently of youtube/videos/example0001 and derived_from never blocks!
    _run_mediahold(hold_b, "merge", {
        "schema": "mediahold.request/1",
        "expected_archive_id": archive_b_id,
        "caller_id": "depose",
        "operation_key": "merge-transcripts-1",
        "subjects": [tr_subject],
        "profile": None,
        "requirements": [],
        "bounds": {},
        "merge": {"source_root": str(hold_a), "source_archive_id": archive_a_id},
    })
    verify_b = _run_mediahold(hold_b, "verify", {
        "schema": "mediahold.request/1",
        "expected_archive_id": archive_b_id,
        "caller_id": "depose",
        "operation_key": "verify-hold-b",
        "subjects": [tr_subject],
        "profile": None,
        "requirements": [],
        "bounds": {},
    })
    assert verify_b["ok"] is True
    assert len(verify_b["holdings"]) == 5

    _run_mediahold(hold_a, "remove", {
        "schema": "mediahold.request/1",
        "expected_archive_id": archive_a_id,
        "caller_id": "depose",
        "operation_key": "remove-transcripts-1",
        "subjects": [tr_subject],
        "profile": None,
        "requirements": [],
        "bounds": {},
        "remove": {"retained_in": {"root": str(hold_b), "archive_id": archive_b_id}},
    })
    # After removal from hold_a: transcript subject is gone from hold_a, youtube/videos/example0001 remains verified!
    after_a = _run_mediahold(hold_a, "resolve", {
        "schema": "mediahold.request/1",
        "expected_archive_id": archive_a_id,
        "caller_id": "depose",
        "operation_key": "resolve-after-remove",
        "subjects": [tr_subject, yt_subject],
        "profile": None,
        "requirements": [],
        "bounds": {},
    }, statuses=(0, 4))
    by_plat = {(i["subject"]["platform"], i["subject"]["kind"]): i for i in after_a["items"]}
    assert by_plat[("depose", "transcripts")]["found"] is False
    assert by_plat[("youtube", "videos")]["found"] is True
    verify_a = _run_mediahold(hold_a, "verify", {
        "schema": "mediahold.request/1",
        "expected_archive_id": archive_a_id,
        "caller_id": "depose",
        "operation_key": "verify-hold-a-after",
        "subjects": [yt_subject],
        "profile": None,
        "requirements": [],
        "bounds": {},
    })
    assert verify_a["ok"] is True

    # 7. Real mediahold canonical source deposit (depose/sources/<sha>) and legacy citation (ai-transcribe/sources/<sha>).
    legacy_audio = tmp_path / "legacy-real.webm"
    legacy_audio.write_bytes(b"real-mediahold-legacy-opus-source-bytes")
    legacy_obs = observe(legacy_audio)
    legacy_subj = source_subject(legacy_obs.sha256, namespace=("ai-transcribe", "sources"))
    _run_mediahold(hold_a, "deposit", {
        "schema": "mediahold.request/1",
        "expected_archive_id": archive_a_id,
        "caller_id": "ai-transcribe",
        "operation_key": "seed-legacy-source",
        "subjects": [legacy_subj],
        "profile": None,
        "requirements": ["media"],
        "bounds": {},
        "deposit": [{
            "subject": legacy_subj,
            "origin": "local",
            "canonical_url": None,
            "captured_at": "2026-01-01T00:00:00Z",
            "time_authority": "import",
            "producer": {"name": "ai-transcribe", "version": "1"},
            "artifacts": [{
                "artifact_id": "source",
                "source_path": str(legacy_audio),
                "child_id": None,
                "role": "media",
                "format_id": "opus",
                "container": "webm",
                "streams": [],
                "size": legacy_obs.bytes,
                "sha256": str(legacy_obs.sha256),
            }],
        }],
    })
    real_cfg = {"custodian": "mediahold", "root": str(hold_a), "archive_id": archive_a_id}
    cited_bundle = tmp_path / "bundle-real-legacy-cited"
    cited_out = provide(
        request.with_values({
            "source.location": str(legacy_audio),
            "source.info_json": None,
            "output.bundle_dir": str(cited_bundle),
            "routing.model": "openai:gpt-transcribe",
            "custody.retain_source": True,
            "custody.hold_only": True,
            **{f"custody.{k}": v for k, v in real_cfg.items()},
        }),
        store=store, policy=policy, runner=FakeTools(duration=1),
        http_transport=lambda _: HTTPResponse(200, b'{"text":"Cited real legacy holding."}'),
    )
    assert cited_out.status.processing is Processing.SUCCEEDED
    assert cited_out.data["source_custody"]["subject"] == legacy_subj
    # Confirm depose/sources/<legacy-sha> was NOT created in real hold_a!
    check_no_redeposit = _run_mediahold(hold_a, "resolve", {
        "schema": "mediahold.request/1",
        "expected_archive_id": archive_a_id,
        "caller_id": "depose",
        "operation_key": "verify-no-redeposit",
        "subjects": [source_subject(legacy_obs.sha256, namespace=("depose", "sources"))],
        "profile": None,
        "requirements": [],
        "bounds": {},
    }, statuses=(0, 4))
    assert check_no_redeposit["items"][0]["found"] is False

    # And a brand-new audio file deposits freshly under depose/sources/<sha> in real hold_a!
    fresh_audio = tmp_path / "fresh-real.webm"
    fresh_audio.write_bytes(b"real-mediahold-fresh-opus-source-bytes")
    fresh_obs = observe(fresh_audio)
    fresh_real_bundle = tmp_path / "bundle-real-fresh"
    fresh_out = provide(
        request.with_values({
            "source.location": str(fresh_audio),
            "source.info_json": None,
            "output.bundle_dir": str(fresh_real_bundle),
            "routing.model": "openai:gpt-transcribe",
            "custody.retain_source": True,
            "custody.hold_only": True,
            **{f"custody.{k}": v for k, v in real_cfg.items()},
        }),
        store=store, policy=policy, runner=FakeTools(duration=1),
        http_transport=lambda _: HTTPResponse(200, b'{"text":"Deposited fresh canonical source."}'),
    )
    assert fresh_out.status.processing is Processing.SUCCEEDED
    assert fresh_out.data["source_custody"]["subject"] == {
        "platform": "depose", "kind": "sources", "native_id": str(fresh_obs.sha256),
    }
    assert fresh_out.data["source_custody"]["request"]["caller_id"] == "depose"
    assert verify_bundle(fresh_real_bundle) == ()

    # Read-only resolve_source works against real mediahold (including exit-4 partial dual-namespace lookup).
    from depose.custody import resolve_source

    for bdir, src_file, expected_prefix in (
        (cited_bundle, legacy_audio, f"ai-transcribe/sources/{legacy_obs.sha256}/"),
        (fresh_real_bundle, fresh_audio, f"depose/sources/{fresh_obs.sha256}/"),
    ):
        src_file.unlink()
        b_manifest, b_recs = _records(bdir)
        [b_acq] = [r for r in b_recs if r.kind == "acquisition"]
        work = tmp_path / f"resolve-real-{bdir.name}"
        work.mkdir()
        resolved_path = resolve_source(bdir, b_manifest, b_acq, work, custody=real_cfg)
        assert resolved_path.relative_to(hold_a).as_posix().startswith(expected_prefix)
