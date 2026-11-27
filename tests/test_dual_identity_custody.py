"""Dual-identity mediahold source discovery, strict prefix validation, and pre-dispatch write identity."""
from __future__ import annotations

import copy
import json
import subprocess
from dataclasses import replace
from pathlib import Path

import pytest

from depose import mediahold
from depose.acquire import acquire_local
from depose.cloud import HTTPResponse
from depose.custody import (
    DepositFailure,
    deposit_bundle,
    deposit_source,
    fresh_source_write_identity,
    persist_write_intent,
    resolve_source,
    resolve_source_write_identity,
)
from depose.domain import (
    EvidenceRecord,
    IdKind,
    OpaqueId,
    Processing,
    Producer,
    ProviderFailure,
    Reference,
    Sha256,
    Status,
    json_bytes,
)
from depose.evidence import EvidenceWriter, read_bytes, verify_bundle
from depose.evidence_view import view as view_bundle
from depose.everyday import _records
from depose.jobs import CustodyLocation, JobStore
from depose.mediahold import (
    CONSUMER_NAMESPACES,
    SOURCE_NAMESPACES,
    TRANSCRIPT_NAMESPACE,
    Client,
    CustodyError,
    WriteIdentity,
    request_digest,
    resolve_hold_subject,
    source_subject,
    validate_locator_for_subject,
)
from depose.provider import provide
from depose.stage_tools import ByteObservation, observe
from support.hold_deposit import ARCHIVE_ID, HoldCLI, transcribe
from support.media_stages import FakeTools

OTHER_ARCHIVE_ID = "00000000-0000-0000-0000-0000000000b2"


class MixedArchiveHold(HoldCLI):
    """Offline mediahold CLI shim supporting mixed source/transcript subjects and exact replay checks."""

    def add_holding(
        self,
        subject_obj: dict[str, str],
        data: bytes,
        *,
        acquisition_id: str = "acq-example-1",
        artifact_id: str = "source",
        role: str = "media",
        format_id: str | None = "opus",
        container: str = "webm",
        extension: str = ".webm",
        captured_at: str = "2026-01-01T00:00:00Z",
        locator: str | None = None,
        derived_from: list[str] | None = None,
    ) -> dict:
        digest = str(Sha256.of(data))
        prefix = f"{subject_obj['platform']}/{subject_obj['kind']}/{subject_obj['native_id']}"
        if locator is None:
            if role in ("media", "derivative"):
                locator = f"{prefix}/renditions/self/{format_id or role}/{digest}{extension}"
            else:
                stamp = captured_at.replace("-", "").replace(":", "")
                area = "responses" if role == "response" else "sidecars"
                locator = f"{prefix}/captures/{stamp}-{acquisition_id}/{area}/{artifact_id}{extension}"
        target = self.root / locator
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        artifact = {
            "artifact_id": artifact_id,
            "child_id": None,
            "role": role,
            "format_id": format_id,
            "container": container,
            "streams": (
                [{"index": 0, "kind": "audio", "codec": "opus", "language": "en",
                  "width": None, "height": None, "duration": 1.0}]
                if role in ("media", "derivative") else []
            ),
            "size": len(data),
            "sha256": digest,
            "holding": {
                "kind": "managed",
                "locator": locator,
                "name": None,
                "verified_at": "2026-01-01T00:00:00Z",
            },
            "derived_from": [] if derived_from is None else list(derived_from),
        }
        capture = {
            "schema": "mediahold.capture/1",
            "acquisition_id": acquisition_id,
            "operation_id": f"op-{acquisition_id}",
            "object": dict(subject_obj),
            "captured_at": captured_at,
            "time_authority": "import",
            "producer": {"name": "depose", "version": "1"},
            "profile_digest": None,
            "bounds": {},
            "outcome": {
                "subject": dict(subject_obj),
                "status": "satisfied",
                "coverage": {
                    "fulfilled": ["media"] if role in ("media", "derivative") else ["subtitles"],
                    "missing": [],
                    "unknown": [],
                },
                "failures": [],
            },
            "artifacts": [artifact],
            "transformations": [],
            "origin": "local",
            "canonical_url": None,
        }
        key = f"{subject_obj['platform']}/{subject_obj['kind']}/{subject_obj['native_id']}"
        self.subjects.setdefault(key, []).append(capture)
        return artifact


def _make_bundle(tmp_path: Path, name: str, body: bytes, *, store: JobStore | None = None,
                 extra_records: tuple[EvidenceRecord, ...] = ()):
    source = tmp_path / f"{name}.webm"
    source.write_bytes(body)
    bundle_dir = tmp_path / f"bundle-{name}"
    job_id = store.submit({"source": name}).job_id if store is not None else OpaqueId.mint(IdKind.JOB)
    producer = Producer("synthetic", "1")
    with EvidenceWriter(bundle_dir, job_id=job_id, producer=producer) as writer:
        acquired = acquire_local(source, writer, runner=FakeTools(duration=1))
        for rec in extra_records:
            writer.add_record(rec)
        manifest = writer.finish()
    return source, bundle_dir, manifest, acquired.observation


def test_mixed_archive_dual_identity_read_resolution_and_pre_deposit_citation(context, tmp_path):
    hold = MixedArchiveHold(tmp_path / "hold")
    legacy_bytes = b"legacy-held-source-bytes"
    canonical_bytes = b"canonical-held-source-bytes"
    both_bytes = b"held-in-both-namespaces-bytes"
    transcript_only_bytes = b"only-transcripts-held-bytes"

    legacy_obs = ByteObservation(Sha256.of(legacy_bytes), len(legacy_bytes))
    canonical_obs = ByteObservation(Sha256.of(canonical_bytes), len(canonical_bytes))
    both_obs = ByteObservation(Sha256.of(both_bytes), len(both_bytes))
    transcript_only_obs = ByteObservation(Sha256.of(transcript_only_bytes), len(transcript_only_bytes))

    legacy_subj = source_subject(legacy_obs.sha256, namespace=("ai-transcribe", "sources"))
    canonical_subj = source_subject(canonical_obs.sha256, namespace=("depose", "sources"))
    both_depose_subj = source_subject(both_obs.sha256, namespace=("depose", "sources"))
    both_legacy_subj = source_subject(both_obs.sha256, namespace=("ai-transcribe", "sources"))
    transcript_subj = {"platform": "depose", "kind": "transcripts", "native_id": str(transcript_only_obs.sha256)}
    legacy_transcript_subj = {"platform": "depose", "kind": "transcripts", "native_id": str(legacy_obs.sha256)}

    legacy_art = hold.add_holding(legacy_subj, legacy_bytes, acquisition_id="acq-legacy")
    canonical_art = hold.add_holding(canonical_subj, canonical_bytes, acquisition_id="acq-canonical")
    both_depose_art = hold.add_holding(both_depose_subj, both_bytes, acquisition_id="acq-both-depose")
    hold.add_holding(both_legacy_subj, both_bytes, acquisition_id="acq-both-legacy")
    hold.add_holding(
        transcript_subj, b"WEBVTT\n\n00:00.000 --> 00:01.000\nTranscript only.\n",
        acquisition_id="acq-tr-only", artifact_id="transcript-vtt", role="subtitle",
        format_id=None, container="vtt", extension=".vtt", derived_from=[str(transcript_only_obs.sha256)],
    )
    hold.add_holding(
        legacy_transcript_subj, b"WEBVTT\n\n00:00.000 --> 00:01.000\nPaired transcript.\n",
        acquisition_id="acq-tr-legacy", artifact_id="transcript-vtt", role="subtitle",
        format_id=None, container="vtt", extension=".vtt", derived_from=[str(legacy_obs.sha256)],
    )

    # 1. Read-only resolve_source finds legacy, canonical, and deterministically prefers depose/sources when both exist.
    for label, payload, expected_art in (
        ("legacy", legacy_bytes, legacy_art),
        ("canonical", canonical_bytes, canonical_art),
        ("both", both_bytes, both_depose_art),
    ):
        src, bdir, manifest, acq = _make_bundle(tmp_path, label, payload)
        src.unlink()
        work = tmp_path / f"work-{label}"
        work.mkdir()
        found = resolve_source(bdir, manifest, acq, work, custody=hold.config, custodian_runner=hold)
        assert found == (hold.root / expected_art["holding"]["locator"]).resolve()

    # 2. A depose/transcripts/<sha> subject alone never satisfies source lookup.
    client = Client(hold.config, invoke=hold)
    assert client.find_source_holding(transcript_only_obs) is None

    # 3. Empty/non-media depose/sources/<sha> falls back cleanly to verified ai-transcribe/sources/<sha>.
    empty_depose_key = f"depose/sources/{legacy_obs.sha256}"
    hold.subjects[empty_depose_key] = [{
        "schema": "mediahold.capture/1",
        "acquisition_id": "acq-empty",
        "object": {"platform": "depose", "kind": "sources", "native_id": str(legacy_obs.sha256)},
        "captured_at": "2026-01-02T00:00:00Z",
        "artifacts": [],
    }]
    cited_legacy = client.find_source_holding(legacy_obs)
    assert cited_legacy is not None
    assert cited_legacy["subject"] == legacy_subj
    assert cited_legacy["holding"]["locator"] == legacy_art["holding"]["locator"]
    del hold.subjects[empty_depose_key]

    # 4. keep_acquired_stage via provide(--keep-source / --keep-source-in-hold) cites existing holdings without deposit!
    for label, payload, expected_subj, expected_art in (
        ("keep-legacy", legacy_bytes, legacy_subj, legacy_art),
        ("keep-canonical", canonical_bytes, canonical_subj, canonical_art),
        ("keep-both", both_bytes, both_depose_subj, both_depose_art),
    ):
        source_file = tmp_path / f"{label}-input.webm"
        source_file.write_bytes(payload)
        bundle_out = tmp_path / f"provide-{label}"
        hold.calls.clear()
        request, policy, store = context
        req = request.with_values({
            "source.location": str(source_file),
            "source.info_json": None,
            "output.bundle_dir": str(bundle_out),
            "routing.model": "openai:gpt-transcribe",
            "custody.retain_source": True,
            "custody.hold_only": label == "keep-canonical",
            **{f"custody.{k}": v for k, v in hold.config.items()},
        })
        res = provide(
            req, store=store, policy=policy, runner=FakeTools(duration=1), custodian_runner=hold,
            http_transport=lambda _: HTTPResponse(200, b'{"text":"Cited existing source."}'),
        )
        assert res.status.processing is Processing.SUCCEEDED
        assert [verb for verb, _ in hold.calls] == ["resolve", "resolve"]  # availability + dual-identity lookup; ZERO deposit!
        assert res.data["source_custody"]["disposition"] == "held"
        assert res.data["source_custody"]["subject"] == expected_subj
        assert res.data["source_custody"]["holding"]["locator"] == expected_art["holding"]["locator"]
        assert "receipt" not in res.data["source_custody"]
        assert verify_bundle(bundle_out) == ()
        _, recs = _records(bundle_out)
        assert not any(r.kind == "custody-write-intent" for r in recs)
        viewed = view_bundle(bundle_out)
        assert viewed["schema"] == "ai-transcribe-view/1"

    # 5. deposit_bundle on a cited bundle cites existing depose/sources or ai-transcribe/sources without deposit and reuses!
    with JobStore(tmp_path / "deposit-jobs") as store:
        for label, payload, expected_subj, expected_art in (
            ("dep-legacy", legacy_bytes, legacy_subj, legacy_art),
            ("dep-canonical", canonical_bytes, canonical_subj, canonical_art),
        ):
            src, bdir, _, _ = _make_bundle(tmp_path, label, payload, store=store)
            src.unlink()
            hold.calls.clear()
            first = deposit_bundle(bdir, custody=hold.config, custodian_runner=hold, store=store, only_hold=True)
            assert first.status.processing is Processing.SUCCEEDED
            assert [verb for verb, _ in hold.calls] == ["resolve", "resolve"]  # ZERO deposit!
            assert first.data["source_custody"]["disposition"] == "held"
            assert first.data["source_custody"]["subject"] == expected_subj
            assert first.data["source_custody"]["holding"]["locator"] == expected_art["holding"]["locator"]
            assert verify_bundle(Path(first.data["bundle_dir"])) == ()

            hold.calls.clear()
            second = deposit_bundle(bdir, custody=hold.config, custodian_runner=hold, store=store, only_hold=True)
            assert second.status.processing is Processing.SUCCEEDED
            assert second.data["reused"] is True
            assert [verb for verb, _ in hold.calls] == ["resolve"]  # availability only; local fd verification reused!


def test_dual_identity_lookup_fails_closed_on_tampered_uuid_mismatch_and_symlink_escape(tmp_path):
    payload = b"integrity-checked-bytes"
    obs = ByteObservation(Sha256.of(payload), len(payload))
    depose_subj = source_subject(obs.sha256, namespace=("depose", "sources"))
    legacy_subj = source_subject(obs.sha256, namespace=("ai-transcribe", "sources"))

    # Case 1: Both exist; chosen depose/sources is tampered (same length, bad SHA-256) -> MUST fail closed, never fall back!
    hold_both = MixedArchiveHold(tmp_path / "hold-both-tampered")
    depose_art = hold_both.add_holding(depose_subj, payload, acquisition_id="acq-dep")
    hold_both.add_holding(legacy_subj, payload, acquisition_id="acq-leg")
    (hold_both.root / depose_art["holding"]["locator"]).write_bytes(b"INTEGRITY-checked-bytes")

    client_both = Client(hold_both.config, invoke=hold_both)
    with pytest.raises(CustodyError, match="SHA-256 mismatch"):
        client_both.find_source_holding(obs)

    src, bdir, manifest, acq = _make_bundle(tmp_path, "both-tampered", payload)
    src.unlink()
    work = tmp_path / "work-both-tampered"
    work.mkdir()
    with pytest.raises(ProviderFailure) as refused:
        resolve_source(bdir, manifest, acq, work, custody=hold_both.config, custodian_runner=hold_both)
    assert "SHA-256 mismatch" in refused.value.problem.message

    # Case 2: Only legacy ai-transcribe/sources exists and has tampered size -> deposit_bundle fails closed (no redeposit!).
    hold_leg = MixedArchiveHold(tmp_path / "hold-leg-tampered")
    leg_art = hold_leg.add_holding(legacy_subj, payload, acquisition_id="acq-leg-only")
    (hold_leg.root / leg_art["holding"]["locator"]).write_bytes(payload + b"extra")
    with JobStore(tmp_path / "tampered-jobs") as store:
        src2, bdir2, _, _ = _make_bundle(tmp_path, "leg-tampered", payload, store=store)
        hold_leg.calls.clear()
        failed = deposit_bundle(bdir2, custody=hold_leg.config, custodian_runner=hold_leg, store=store, only_hold=True)
        assert failed.status.processing is Processing.FAILED
        assert failed.data["source_custody"]["disposition"] == "not-kept"
        assert "size mismatch" in failed.data["source_custody"]["reason"]
        assert all(verb != "deposit" for verb, _ in hold_leg.calls)

    # Case 3: Archive UUID mismatch on archive.json fails closed even when held bytes are intact.
    hold_uuid = MixedArchiveHold(tmp_path / "hold-uuid")
    hold_uuid.add_holding(depose_subj, payload, acquisition_id="acq-uuid")
    client_uuid = Client(hold_uuid.config, invoke=hold_uuid)
    (hold_uuid.root / "archive.json").write_text(json.dumps({
        "schema": "mediahold.archive/2", "archive_id": OTHER_ARCHIVE_ID, "case_sensitive": True,
    }))
    with pytest.raises(CustodyError, match="UUID mismatch"):
        client_uuid.find_source_holding(obs)

    # Case 4: Symlink escape under depose/sources/<sha> fails closed via O_NOFOLLOW.
    hold_sym = MixedArchiveHold(tmp_path / "hold-sym")
    sym_art = hold_sym.add_holding(depose_subj, payload, acquisition_id="acq-sym")
    outside = tmp_path / "outside.webm"
    outside.write_bytes(payload)
    held_path = hold_sym.root / sym_art["holding"]["locator"]
    held_path.unlink()
    held_path.symlink_to(outside)
    client_sym = Client(hold_sym.config, invoke=hold_sym)
    with pytest.raises(CustodyError, match="escapes"):
        client_sym.find_source_holding(obs)

    # Case 5: Wrong-prefix locator returned under depose/sources/<sha> fails closed.
    hold_prefix = MixedArchiveHold(tmp_path / "hold-prefix")
    hold_prefix.add_holding(
        depose_subj, payload, acquisition_id="acq-bad-prefix",
        locator=f"ai-transcribe/sources/{obs.sha256}/renditions/self/opus/{obs.sha256}.webm",
    )
    client_prefix = Client(hold_prefix.config, invoke=hold_prefix)
    with pytest.raises(CustodyError, match="outside its subject namespace"):
        client_prefix.find_source_holding(obs)


def test_write_identity_persisted_before_dispatch_and_replayed_verbatim_under_new_defaults(
    context, tmp_path, monkeypatch
):
    request, policy, store = context
    source_path = Path(request["source.location"])
    body = source_path.read_bytes()
    obs = observe(source_path)

    # 1. Simulate a pre-cutover `ai-transcribe` write whose intent is persisted in JobStore AND bundle BEFORE
    #    mediahold deposit executes, and survives an indeterminate failure to replay verbatim under canonical `depose`.
    monkeypatch.setattr(mediahold, "DEFAULT_WRITE_CALLER_ID", "ai-transcribe")
    monkeypatch.setattr(mediahold, "DEFAULT_SOURCE_NAMESPACE", ("ai-transcribe", "sources"))
    hold = MixedArchiveHold(tmp_path / "hold-indet")
    observed_pre_dispatch = []
    fail_once = True

    def intercept(argv, **options):
        if argv[1] == "deposit":
            req = json.loads(options["input"])
            acq_id = OpaqueId.parse(req["operation_key"].removeprefix("deposit:2:"))
            persisted = store.custody_write_intent(ARCHIVE_ID, acq_id)
            observed_pre_dispatch.append((req, persisted))
            nonlocal fail_once
            if fail_once:
                fail_once = False
                return subprocess.CompletedProcess(argv, 5, b"{}", b"indeterminate timeout")
        return hold(argv, **options)

    bundle_dir = tmp_path / "bundle-indet"
    res = transcribe(
        context, cli=intercept, custody=hold.config, retain_source=True,
        values={"output.bundle_dir": str(bundle_dir)},
    )
    assert res.status.processing is Processing.SUCCEEDED
    assert res.data["source_custody"]["disposition"] == "retained-locally"
    assert res.data["source_custody"]["hold_state"] == "indeterminate"
    assert len(observed_pre_dispatch) == 1
    first_req, pre_dispatch_intent = observed_pre_dispatch[0]
    assert pre_dispatch_intent is not None
    assert pre_dispatch_intent["schema"] == "depose-mediahold-write-intent/1"
    assert pre_dispatch_intent["caller_id"] == "ai-transcribe"
    assert pre_dispatch_intent["operation_key"] == first_req["operation_key"]
    assert pre_dispatch_intent["subject"] == first_req["subjects"][0]
    assert res.data["source_custody"]["write_identity"] == {
        "archive_id": ARCHIVE_ID,
        "caller_id": "ai-transcribe",
        "operation_key": first_req["operation_key"],
        "subject": first_req["subjects"][0],
    }
    assert verify_bundle(bundle_dir) == ()

    # Switch fresh defaults to canonical caller_id="depose" and ("depose", "sources").
    monkeypatch.setattr(mediahold, "DEFAULT_WRITE_CALLER_ID", "depose")
    monkeypatch.setattr(mediahold, "DEFAULT_SOURCE_NAMESPACE", ("depose", "sources"))

    # Replay via deposit_bundle using the SAME JobStore: MUST replay ai-transcribe verbatim!
    replayed = deposit_bundle(bundle_dir, custody=hold.config, custodian_runner=hold, store=store, only_hold=True)
    assert replayed.status.processing is Processing.SUCCEEDED
    replay_reqs = [req for verb, req in hold.calls if verb == "deposit"]
    assert len(replay_reqs) == 1
    assert replay_reqs[0]["caller_id"] == "ai-transcribe"
    assert replay_reqs[0]["operation_key"] == first_req["operation_key"]
    assert replay_reqs[0]["subjects"] == first_req["subjects"]
    assert len(hold.receipts) == 1

    # Replay into a BRAND-NEW JobStore (no SQLite intent): bundle `custody-write-intent` + `source-custody`
    # still pin the exact `ai-transcribe` write identity verbatim!
    with JobStore(tmp_path / "fresh-store") as fresh_store:
        replayed_fresh = deposit_bundle(
            bundle_dir, custody=hold.config, custodian_runner=hold, store=fresh_store, only_hold=True,
        )
        assert replayed_fresh.status.processing is Processing.SUCCEEDED
        assert replayed_fresh.data["source_custody"]["request"]["caller_id"] == "ai-transcribe"
        assert replayed_fresh.data["source_custody"]["request"]["operation_key"] == first_req["operation_key"]
        assert replayed_fresh.data["source_custody"]["subject"] == first_req["subjects"][0]
        assert len(hold.receipts) == 1

    # A brand-new acquisition under canonical defaults uses caller_id="depose" + depose/sources/<sha>.
    fresh_bytes = b"brand-new-canonical-source"
    fresh_src, fresh_bdir, _, fresh_acq = _make_bundle(tmp_path, "fresh-canonical", fresh_bytes, store=store)
    fresh_dep = deposit_bundle(fresh_bdir, custody=hold.config, custodian_runner=hold, store=store, only_hold=True)
    assert fresh_dep.status.processing is Processing.SUCCEEDED
    fresh_req = fresh_dep.data["source_custody"]["request"]
    assert fresh_req["caller_id"] == "depose"
    assert fresh_req["subjects"] == [{"platform": "depose", "kind": "sources", "native_id": str(Sha256.of(fresh_bytes))}]
    assert fresh_dep.data["source_custody"]["holding"]["locator"].startswith(f"depose/sources/{Sha256.of(fresh_bytes)}/")

    # 2. Simulate a hard crash mid-dispatch in store-less direct `deposit_source` (file-backed state intent).
    monkeypatch.setattr(mediahold, "DEFAULT_WRITE_CALLER_ID", "ai-transcribe")
    monkeypatch.setattr(mediahold, "DEFAULT_SOURCE_NAMESPACE", ("ai-transcribe", "sources"))
    crash_hold = MixedArchiveHold(tmp_path / "hold-crash")
    crash_src = tmp_path / "crash.webm"
    crash_src.write_bytes(b"crash-mid-deposit-bytes")
    with EvidenceWriter(tmp_path / "crash-bundle", job_id=OpaqueId.mint(IdKind.JOB), producer=Producer("s", "1")) as w:
        crash_acq = acquire_local(crash_src, w, runner=FakeTools(duration=1)).observation
        w.finish()

    crashed = False

    def crashing_cli(argv, **options):
        nonlocal crashed
        if argv[1] == "deposit" and not crashed:
            crashed = True
            raise RuntimeError("simulated process crash mid-deposit")
        return crash_hold(argv, **options)

    crash_client = Client(crash_hold.config, invoke=crashing_cli)
    with pytest.raises(DepositFailure) as crash_err:
        deposit_source(crash_client, crash_acq, crash_src)
    assert crash_err.value.indeterminate is True

    # Switch defaults to canonical `depose` and retry direct `deposit_source`: MUST replay persisted `ai-transcribe` verbatim!
    monkeypatch.setattr(mediahold, "DEFAULT_WRITE_CALLER_ID", "depose")
    monkeypatch.setattr(mediahold, "DEFAULT_SOURCE_NAMESPACE", ("depose", "sources"))
    retry_client = Client(crash_hold.config, invoke=crash_hold, caller_id="depose")
    recovered = deposit_source(retry_client, crash_acq, crash_src)
    assert recovered["disposition"] == "held"
    assert recovered["request"]["caller_id"] == "ai-transcribe"
    assert recovered["request"]["operation_key"] == f"deposit:2:{crash_acq.id}"
    assert recovered["subject"]["platform"] == "ai-transcribe"

    # 3. Legacy bundle with `hold_state: "indeterminate"` and NO `write_identity` / `caller_id` / `JobStore` intent.
    legacy_hold = MixedArchiveHold(tmp_path / "hold-legacy-indet")
    legacy_payload = b"legacy-indeterminate-bytes"
    legacy_src = tmp_path / "legacy-indet.webm"
    legacy_src.write_bytes(legacy_payload)
    with JobStore(tmp_path / "legacy-indet-jobs") as legacy_store:
        job_id = legacy_store.submit({"source": "legacy-indet"}).job_id
        legacy_dir = tmp_path / "bundle-legacy-indet"
        with EvidenceWriter(legacy_dir, job_id=job_id, producer=Producer("s", "1")) as writer:
            acq_obj = acquire_local(legacy_src, writer, runner=FakeTools(duration=1))
            writer.add_record(EvidenceRecord(
                OpaqueId.mint(IdKind.RECORD), "source-custody", Producer("ai-transcribe.custody", "1"),
                {"keep_source": True, "keep_source_in_hold": True}, Status(Processing.FAILED),
                (acq_obj.record,), {
                    "disposition": "not-kept",
                    "identity": acq_obj.facts.content.to_dict(),
                    "reason": "legacy indeterminate failure",
                    "hold_state": "indeterminate",
                    "recovery_source": str(legacy_src),
                },
            ))
            writer.finish()
        assert verify_bundle(legacy_dir) == ()
        # Even under canonical defaults (`depose` / `depose/sources`), replay pins legacy `ai-transcribe`!
        legacy_replay = deposit_bundle(
            legacy_dir, custody=legacy_hold.config, custodian_runner=legacy_hold,
            store=legacy_store, only_hold=True,
        )
        assert legacy_replay.status.processing is Processing.SUCCEEDED
        lreq = legacy_replay.data["source_custody"]["request"]
        assert lreq["caller_id"] == "ai-transcribe"
        assert lreq["operation_key"] == f"deposit:2:{acq_obj.id}"
        assert lreq["subjects"] == [{
            "platform": "ai-transcribe", "kind": "sources",
            "native_id": str(Sha256.of(legacy_payload)),
        }]

    # 4. Legacy failed thin attachment (no write_identity in bundle or JobStore) also replays verbatim.
    att_hold = MixedArchiveHold(tmp_path / "hold-legacy-att")
    att_payload = b"legacy-attachment-indeterminate"
    with JobStore(tmp_path / "att-jobs") as att_store:
        att_src, att_bdir, att_manifest, att_acq = _make_bundle(tmp_path, "legacy-att", att_payload, store=att_store)
        orig_manifest_bytes = read_bytes(att_bdir / "manifest.json")
        thin_dir = tmp_path / "thin-failed-legacy"
        with EvidenceWriter(thin_dir, job_id=att_manifest.job_id, producer=Producer("ai-transcribe.custody", "1")) as tw:
            mref = tw.add_bytes(orig_manifest_bytes, extension="json", role="source-manifest")
            tw.add_record(EvidenceRecord(
                OpaqueId.mint(IdKind.RECORD), "source-custody", Producer("ai-transcribe.custody", "1"),
                {"keep_source": True, "keep_source_in_hold": True, "retain_pcm": False},
                Status(Processing.FAILED), (mref,), {
                    "disposition": "not-kept",
                    "identity": att_acq.data["observation"]["content"],
                    "reason": "legacy thin indeterminate",
                    "hold_state": "indeterminate",
                    "recovery_source": str(att_src),
                    "acquisition_id": str(att_acq.id),
                    "source_bundle": {
                        "id": str(att_manifest.id),
                        "manifest": mref.to_dict(),
                        "manifest_sha256": str(Sha256.of(orig_manifest_bytes)),
                    },
                },
            ))
            tw.manifest = replace(tw.manifest, status=Status(Processing.FAILED))
            thin_manifest = tw.finish()
        att_store.register_custody(att_manifest.job_id, CustodyLocation(
            str(thin_dir), Sha256.of(thin_manifest.to_bytes()),
            Sha256.of(orig_manifest_bytes), att_manifest.id, att_acq.id,
        ))
        att_replay = deposit_bundle(
            att_bdir, custody=att_hold.config, custodian_runner=att_hold, store=att_store, only_hold=True,
        )
        assert att_replay.status.processing is Processing.SUCCEEDED
        assert att_replay.data["source_custody"]["request"]["caller_id"] == "ai-transcribe"
        assert att_replay.data["source_custody"]["subject"]["platform"] == "ai-transcribe"

    # 5. Conflicting persisted intents between JobStore and bundle fail closed.
    with JobStore(tmp_path / "conflict-jobs") as conflict_store:
        _, _, _, conflict_acq = _make_bundle(tmp_path, "conflict", body, store=conflict_store)
        id_a = fresh_source_write_identity(
            conflict_acq, obs, archive_id=ARCHIVE_ID, caller_id="ai-transcribe", namespace=("ai-transcribe", "sources"),
        )
        id_b = fresh_source_write_identity(
            conflict_acq, obs, archive_id=ARCHIVE_ID, caller_id="depose", namespace=("depose", "sources"),
        )
        persist_write_intent(conflict_acq, id_a, store=conflict_store)
        conflicting_rec = EvidenceRecord(
            OpaqueId.mint(IdKind.RECORD), "custody-write-intent", Producer("ai-transcribe.custody", "1"),
            {}, Status(Processing.SUCCEEDED), (Reference(f"records/{conflict_acq.id}.json"),),
            id_b.intent_document(str(conflict_acq.id)),
        )
        with pytest.raises(ProviderFailure, match="Conflicting persisted mediahold write identities"):
            resolve_source_write_identity(
                conflict_acq, obs, archive_id=ARCHIVE_ID, store=conflict_store, bundle_records=(conflicting_rec,),
            )


def test_strict_receipt_and_locator_validation_across_all_declared_namespaces(tmp_path):
    hold = MixedArchiveHold(tmp_path / "hold")
    media_body = b"verified-source-bytes"
    media_path = tmp_path / "clip.webm"
    media_path.write_bytes(media_body)
    media_sha = str(Sha256.of(media_body))

    vtt_body = b"WEBVTT\n\n00:00.000 --> 00:01.000\nHello world.\n"
    vtt_path = tmp_path / "transcript.vtt"
    vtt_path.write_bytes(vtt_body)
    vtt_sha = str(Sha256.of(vtt_body))

    md_body = b"# Transcript\n\nHello world.\n"
    md_path = tmp_path / "transcript.md"
    md_path.write_bytes(md_body)
    md_sha = str(Sha256.of(md_body))

    client = Client(hold.config, invoke=hold, caller_id="depose")

    def make_source_request_and_receipt(platform: str, caller_id: str):
        subj = {"platform": platform, "kind": "sources", "native_id": media_sha}
        req = client.request(f"deposit:{platform}", [subj], caller_id=caller_id)
        req["deposit"] = [{
            "subject": subj, "canonical_url": None, "origin": "local",
            "captured_at": "2026-01-01T00:00:00Z", "time_authority": "import",
            "producer": {"name": "depose", "version": "1"},
            "artifacts": [{
                "artifact_id": "source", "source_path": str(media_path), "child_id": None,
                "role": "media", "format_id": "opus", "container": "webm", "streams": [],
                "size": len(media_body), "sha256": media_sha,
            }],
        }]
        receipt = client.execute("deposit", req)
        return req, receipt

    # Valid ai-transcribe/sources and depose/sources receipts pass SOURCE_NAMESPACES and fail TRANSCRIPT_NAMESPACE.
    for platform, caller in (("ai-transcribe", "ai-transcribe"), ("depose", "depose")):
        req, receipt = make_source_request_and_receipt(platform, caller)
        art = client.validate_receipt(receipt, req, allowed_namespaces=SOURCE_NAMESPACES)
        assert art["holding"]["locator"].startswith(f"{platform}/sources/{media_sha}/renditions/")
        assert client.verify(req, art, allowed_namespaces=SOURCE_NAMESPACES)["ok"] is True
        with pytest.raises(ValueError, match="outside declared namespaces"):
            client.validate_receipt(receipt, req, allowed_namespaces={TRANSCRIPT_NAMESPACE})

    # Wrong-prefix locators on source receipts are rejected cleanly.
    req_dep, rec_dep = make_source_request_and_receipt("depose", "depose")
    for bad_locator in (
        f"ai-transcribe/sources/{media_sha}/renditions/self/opus/{media_sha}.webm",
        f"depose/transcripts/{media_sha}/renditions/self/opus/{media_sha}.webm",
        f"youtube/videos/example0001/renditions/self/opus/{media_sha}.webm",
        f"transcripts/{media_sha}/renditions/self/opus/{media_sha}.webm",
    ):
        tampered = copy.deepcopy(rec_dep)
        tampered["artifacts"][0]["holding"]["locator"] = bad_locator
        with pytest.raises(ValueError, match="outside its subject namespace"):
            client.validate_receipt(tampered, req_dep, allowed_namespaces=SOURCE_NAMESPACES)

    # Wrong-subject receipt claiming depose/transcripts or youtube/videos when expecting sources -> rejected!
    for bad_subject in (
        {"platform": "depose", "kind": "transcripts", "native_id": media_sha},
        {"platform": "youtube", "kind": "videos", "native_id": "example0001"},
        {"platform": "ai-transcribe", "kind": "sources", "native_id": media_sha},
    ):
        tampered_outcome = copy.deepcopy(rec_dep)
        tampered_outcome["outcomes"][0]["subject"] = bad_subject
        with pytest.raises(ValueError, match="did not satisfy"):
            client.validate_receipt(tampered_outcome, req_dep, allowed_namespaces=SOURCE_NAMESPACES)

    # Valid multi-artifact depose/transcripts/<sha> receipt passes TRANSCRIPT_NAMESPACE and rejects wrong prefixes/roles.
    tr_subj = {"platform": "depose", "kind": "transcripts", "native_id": media_sha}
    captured_at = "2026-01-01T00:00:00Z"
    acq_id = "acq-transcript-1"
    tr_req = client.request("deposit:transcript:1", [tr_subj], requirements=["subtitles"], caller_id="depose")
    tr_req["deposit"] = [{
        "subject": tr_subj, "canonical_url": None, "origin": "local",
        "captured_at": captured_at, "time_authority": "import",
        "producer": {"name": "depose", "version": "1"},
        "artifacts": [
            {
                "artifact_id": "transcript-vtt", "source_path": str(vtt_path), "child_id": None,
                "role": "subtitle", "format_id": None, "container": "vtt", "streams": [],
                "size": len(vtt_body), "sha256": vtt_sha, "derived_from": [media_sha],
            },
            {
                "artifact_id": "transcript-md", "source_path": str(md_path), "child_id": None,
                "role": "sidecar", "format_id": None, "container": "md", "streams": [],
                "size": len(md_body), "sha256": md_sha, "derived_from": [media_sha],
            },
        ],
    }]
    vtt_loc = f"depose/transcripts/{media_sha}/captures/20260101T000000Z-{acq_id}/sidecars/transcript-vtt.vtt"
    md_loc = f"depose/transcripts/{media_sha}/captures/20260101T000000Z-{acq_id}/sidecars/transcript-md.md"
    for loc, content in ((vtt_loc, vtt_body), (md_loc, md_body)):
        dest = hold.root / loc
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(content)
    tr_receipt = {
        "schema": "mediahold.receipt/1",
        "archive_id": ARCHIVE_ID,
        "operation_id": "op-transcript-1",
        "caller_id": "depose",
        "operation_key": tr_req["operation_key"],
        "request_digest": request_digest(tr_req),
        "committed_at": "2026-01-01T00:00:01Z",
        "acquisitions": [acq_id],
        "profile_digest": None,
        "outcomes": [{
            "subject": tr_subj, "status": "satisfied", "failures": [],
            "coverage": {"fulfilled": ["subtitles"], "missing": [], "unknown": []},
        }],
        "artifacts": [
            {
                "artifact_id": "transcript-vtt", "child_id": None, "role": "subtitle", "format_id": None,
                "container": "vtt", "streams": [], "size": len(vtt_body), "sha256": vtt_sha,
                "derived_from": [media_sha],
                "holding": {"kind": "managed", "locator": vtt_loc, "name": None, "verified_at": "2026-01-01T00:00:01Z"},
            },
            {
                "artifact_id": "transcript-md", "child_id": None, "role": "sidecar", "format_id": None,
                "container": "md", "streams": [], "size": len(md_body), "sha256": md_sha,
                "derived_from": [media_sha],
                "holding": {"kind": "managed", "locator": md_loc, "name": None, "verified_at": "2026-01-01T00:00:01Z"},
            },
        ],
    }
    tr_arts = client.validate_receipt_artifacts(tr_receipt, tr_req, allowed_namespaces={TRANSCRIPT_NAMESPACE})
    assert len(tr_arts) == 2
    assert client.validate_receipt_artifacts(tr_receipt, tr_req, allowed_namespaces=CONSUMER_NAMESPACES) == tr_arts
    with pytest.raises(ValueError, match="outside declared namespaces"):
        client.validate_receipt_artifacts(tr_receipt, tr_req, allowed_namespaces=SOURCE_NAMESPACES)

    # Wrong-prefix locator in transcript receipt (claiming depose/sources or youtube/videos) is rejected.
    for bad_tr_loc in (
        f"depose/sources/{media_sha}/captures/20260101T000000Z-{acq_id}/sidecars/transcript-vtt.vtt",
        f"youtube/videos/example0001/captures/20260101T000000Z-{acq_id}/sidecars/transcript-vtt.vtt",
        f"depose/transcripts/{media_sha}/renditions/self/media/{vtt_sha}.vtt",
    ):
        bad_tr = copy.deepcopy(tr_receipt)
        bad_tr["artifacts"][0]["holding"]["locator"] = bad_tr_loc
        with pytest.raises(ValueError, match="outside its subject namespace"):
            client.validate_receipt_artifacts(bad_tr, tr_req, allowed_namespaces={TRANSCRIPT_NAMESPACE})

    # Foreign subject in deposit request (youtube/videos or bare/undeclared namespace) is rejected.
    for foreign_subj in (
        {"platform": "youtube", "kind": "videos", "native_id": "example0001"},
        {"platform": "transcripts", "kind": "vtt", "native_id": media_sha},
    ):
        bad_req = copy.deepcopy(req_dep)
        bad_req["subjects"] = [foreign_subj]
        bad_req["deposit"][0]["subject"] = foreign_subj
        bad_rec = copy.deepcopy(rec_dep)
        bad_rec["request_digest"] = request_digest(bad_req)
        bad_rec["outcomes"][0]["subject"] = foreign_subj
        with pytest.raises(ValueError, match="outside declared namespaces"):
            client.validate_receipt(bad_rec, bad_req, allowed_namespaces=CONSUMER_NAMESPACES)

    # Direct locator validator rejects mismatched namespace / prefix / role.
    with pytest.raises(ValueError, match="outside its subject namespace"):
        validate_locator_for_subject(
            f"depose/transcripts/{media_sha}/captures/c1/sidecars/a.vtt",
            {"platform": "depose", "kind": "sources", "native_id": media_sha},
            role="media", allowed_namespaces=SOURCE_NAMESPACES,
        )

    # Standalone `resolve_hold_subject` rejects wrong-prefix media locators too.
    bad_hold = MixedArchiveHold(tmp_path / "hold-bad-resolve-prefix")
    yt_subj = {"platform": "youtube", "kind": "videos", "native_id": "example0099"}
    bad_hold.add_holding(
        yt_subj, media_body, acquisition_id="acq-yt-bad",
        locator=f"depose/sources/{media_sha}/renditions/self/opus/{media_sha}.webm",
    )
    with pytest.raises(ProviderFailure) as caught:
        resolve_hold_subject(bad_hold.root, "youtube/videos/example0099", invoke=bad_hold)
    assert caught.value.problem.field == "source.hold"
    assert "outside its subject namespace" in caught.value.problem.message


def test_bundle_verification_and_evidence_view_compatibility_with_write_intent(context, tmp_path):
    hold = MixedArchiveHold(tmp_path / "hold-verify")
    bundle_dir = tmp_path / "bundle-verify"
    result = transcribe(
        context, cli=hold, custody=hold.config, retain_source=True,
        values={"output.bundle_dir": str(bundle_dir)},
    )
    assert result.status.processing is Processing.SUCCEEDED
    assert verify_bundle(bundle_dir) == ()

    manifest, records = _records(bundle_dir)
    [intent_rec] = [r for r in records if r.kind == "custody-write-intent"]
    [custody_rec] = [r for r in records if r.kind == "source-custody"]
    [acq_rec] = [r for r in records if r.kind == "acquisition"]
    assert intent_rec.data["schema"] == "depose-mediahold-write-intent/1"
    assert intent_rec.data["archive_id"] == ARCHIVE_ID
    assert intent_rec.data["acquisition_id"] == str(acq_rec.id)
    assert intent_rec.data["caller_id"] == "depose"
    assert intent_rec.data["operation_key"] == f"deposit:2:{acq_rec.id}"
    assert intent_rec.data["subject"] == acq_rec.data["custody_subject"]
    assert Reference(f"records/{acq_rec.id}.json") in intent_rec.references
    assert Reference(f"records/{intent_rec.id}.json") in custody_rec.references
    assert custody_rec.data["write_identity"] == WriteIdentity.from_intent_document(intent_rec.data).to_dict()

    viewed = view_bundle(bundle_dir)
    assert viewed["schema"] == "ai-transcribe-view/1"
    assert viewed["acquisition"]["id"] == str(acq_rec.id)
    assert viewed["utterances"]

    # Corrupting custody-write-intent or source-custody.write_identity fails verify_bundle cleanly.
    intent_member = next(a for a in manifest.records if a.path == f"records/{intent_rec.id}.json")
    intent_raw = json.loads(read_bytes(bundle_dir / intent_member.path))

    def rewrite_member(member, payload_dict):
        encoded = json_bytes(payload_dict)
        (bundle_dir / member.path).write_bytes(encoded)
        updated = replace(manifest, records=tuple(
            replace(a, bytes=len(encoded), sha256=Sha256.of(encoded)) if a == member else a
            for a in manifest.records
        ))
        (bundle_dir / "manifest.json").write_bytes(updated.to_bytes())
        return verify_bundle(bundle_dir)

    for bad_data in (
        {**intent_raw["data"], "schema": "wrong/1"},
        {**intent_raw["data"], "caller_id": "foreign-caller"},
        {**intent_raw["data"], "subject": {"platform": "youtube", "kind": "videos", "native_id": "abc"}},
        {**intent_raw["data"], "subject": {"platform": "depose", "kind": "sources", "native_id": "0" * 64}},
    ):
        problems = rewrite_member(intent_member, {**intent_raw, "data": bad_data})
        assert any(p.field.endswith(".custody_write_intent") for p in problems), bad_data

    # Restore intent record and corrupt source-custody.write_identity.
    assert rewrite_member(intent_member, intent_raw) == ()
    custody_member = next(a for a in manifest.records if a.path == f"records/{custody_rec.id}.json")
    custody_raw = json.loads(read_bytes(bundle_dir / custody_member.path))
    bad_custody = {
        **custody_raw,
        "data": {**custody_raw["data"], "write_identity": {**custody_raw["data"]["write_identity"], "caller_id": "bogus"}},
    }
    problems = rewrite_member(custody_member, bad_custody)
    assert any(p.field.endswith(".write_identity") for p in problems)
