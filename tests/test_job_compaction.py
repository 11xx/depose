import base64
import json
import sqlite3
from dataclasses import replace

import pytest

from ai_transcribe.domain import IdKind, OpaqueId, Processing, Sha256, Status, json_bytes
from ai_transcribe.jobs import AttemptOutcome, AttemptRecord, JobStore, AttemptState
from ai_transcribe.request_payload import assemble, reconstruct_snapshot


def legacy_request(audio):
    body = json_bytes({"model": "example", "input_audio": {
        "data": base64.b64encode(audio).decode(), "format": "ogg"}, "temperature": 0})
    return {"backend": "openrouter", "method": "POST", "url": "https://www.example.com/transcribe",
            "headers": {"Content-Type": "application/json", "Accept-Encoding": "identity"},
            "payload_base64": base64.b64encode(body).decode(), "payload_sha256": str(Sha256.of(body)),
            "plan_id": str(OpaqueId.mint(IdKind.PLAN)), "chunk": {"id": "chunk-1"}, "attempt_number": 1}, body


@pytest.mark.parametrize("state", ["completed", "denied", "indeterminate"])
def test_explicit_compaction_preserves_attempt_identity_status_and_receipts(tmp_path, state):
    audio = b"Example audio" * 10000
    request, body = legacy_request(audio)
    with JobStore(tmp_path / "store") as store:
        receipt = store.submit({"bundle_dir": str(tmp_path / "bundle")}, operation_key="example-key")
        attempt = store.register_attempt(receipt.job_id, route="openrouter:example", request=request)
        if state != "indeterminate":
            store.record_outcome(attempt.id, AttemptOutcome(Status(Processing.SUCCEEDED)), denied=state == "denied")
        before = store.job_status(receipt.job_id)
        report = store.compact_payloads()
        after = store.job_status(receipt.job_id)
        compacted = after.attempts[0]
        assert report["attempts_compacted"] == 1 and report["record_bytes_reclaimed"] > len(audio)
        assert report["database_bytes_reclaimed"] == 0 and report["vacuum_needed"]
        assert after.submission == before.submission and after.status == before.status
        assert after.problems == before.problems and after.fallbacks == before.fallbacks
        assert replace(compacted, request=before.attempts[0].request, request_storage_sha256=None) == before.attempts[0]
        assert compacted.request_sha256 == before.attempts[0].request_sha256
        assert compacted.request_storage_sha256 == Sha256.of(json_bytes(compacted.request))
        assert "payload_base64" not in compacted.request
        assert assemble(compacted.request["payload_recipe"], audio) == body
        assert store.submit({"bundle_dir": str(tmp_path / "bundle")}, operation_key="example-key") == receipt
        assert store.compact_payloads()["attempts_compacted"] == 0
        vacuum = store.compact_payloads(vacuum=True)
        assert vacuum["database_bytes_reclaimed"] > 0 and not vacuum["vacuum_needed"]
        assert store.job_status(receipt.job_id) == after
        with pytest.raises(ValueError):
            replace(compacted, request={**compacted.request, "attempt_number": 2})
        if state == "indeterminate":
            observed = store.record_outcome(compacted.id, AttemptOutcome(Status(Processing.SUCCEEDED)))
            assert observed.state is AttemptState.COMPLETED and observed.request_sha256 == compacted.request_sha256


def test_compaction_rolls_back_all_rows_if_a_payload_digest_differs(tmp_path):
    request, _ = legacy_request(b"Example audio" * 10000)
    with JobStore(tmp_path / "store") as store:
        for digest in (request["payload_sha256"], "0" * 64):
            receipt = store.submit({"bundle_dir": str(tmp_path / "bundle")})
            attempt = store.register_attempt(receipt.job_id, route="openrouter:example",
                                             request={**request, "payload_sha256": digest})
            store.record_outcome(attempt.id, AttemptOutcome(Status(Processing.SUCCEEDED)))
        with sqlite3.connect(store.database) as db:
            before = db.execute("SELECT * FROM attempts ORDER BY ordinal").fetchall()
        with pytest.raises(ValueError, match="payload digest") as failure:
            store.compact_payloads()
        assert str(attempt.id) in str(failure.value)
        with sqlite3.connect(store.database) as db:
            assert db.execute("SELECT * FROM attempts ORDER BY ordinal").fetchall() == before


def test_compaction_cli_is_explicit_and_reports_physical_reclamation(tmp_path, capsys, monkeypatch):
    from ai_transcribe.cli import main

    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    directory = tmp_path / "state" / "ai-transcribe" / "jobs"
    request, _ = legacy_request(b"Example audio" * 10000)
    with JobStore(directory) as store:
        receipt = store.submit({"bundle_dir": str(tmp_path / "bundle")})
        store.dispatch(receipt.job_id, route="openrouter:example", request=request,
                       executor=lambda attempt: AttemptOutcome(Status(Processing.SUCCEEDED)))
    with JobStore(directory) as store:
        assert "payload_base64" in store.job_status(receipt.job_id).attempts[0].request
    assert main(["evidence", "custody", "compact", "--store-dir", str(directory), "--vacuum", "--json"]) == 0
    envelope = json.loads(capsys.readouterr().out)
    assert envelope["data"]["attempts_compacted"] == 1
    assert envelope["data"]["database_bytes_reclaimed"] > 0
    assert main(["evidence", "view", str(receipt.job_id), "--status"]) == 0
    assert json.loads(capsys.readouterr().out)["status"]["processing"] == "succeeded"


@pytest.mark.parametrize("interrupted", [False, True])
def test_compacted_cloud_jobs_resume_observe_and_replay_without_dispatch(context, monkeypatch, interrupted):
    import httpx
    from ai_transcribe.cloud import HTTPRequest, HTTPResponse
    from ai_transcribe.provider import provide, job_status, run
    from support.media_stages import FakeTools

    request, policy, store = context
    request = request.with_values({"routing.model": "openrouter:microsoft/mai-transcribe-2"})
    def snapshot(self, artifact):
        return {"backend": self.backend, "method": "POST", "url": self.url,
                "headers": {"Content-Type": self.content_type, "Accept-Encoding": "identity"},
                "payload_base64": base64.b64encode(self.body).decode(),
                "payload_sha256": str(Sha256.of(self.body))}
    monkeypatch.setattr(HTTPRequest, "snapshot", snapshot)
    calls = []
    def transport(payload):
        calls.append(payload)
        if interrupted:
            raise httpx.ReadError("Example indeterminate dispatch")
        return HTTPResponse(200, b'{"text":"Example","usage":{"cost":0.001}}')
    result = provide(request, store=store, policy=policy, runner=FakeTools(duration=2),
                     operation_key="example-replay", http_transport=transport)
    before = job_status(result.job_id, store=store)
    original = store.job_status(result.job_id)
    assert store.compact_payloads()["attempts_compacted"] == 1
    assert job_status(result.job_id, store=store) == before
    def refuse(payload):
        pytest.fail("Compacted attempts must not be redispatched")
    resumed = run(result.job_id, store=store, policy=policy, runner=FakeTools(duration=2), http_transport=refuse)
    assert resumed.status == result.status and len(calls) == 1
    assert store.submit(original.submission.request, operation_key="example-replay").job_id == result.job_id
    assert store.job_status(result.job_id).attempts[1].request_sha256 == original.attempts[1].request_sha256


def test_compacted_legacy_snapshot_can_read_verified_historical_body(tmp_path):
    from support.evidence import writer
    request, body = legacy_request(b"Example audio")
    with writer(tmp_path / "bundle") as output:
        output.add_bytes(body, extension="bin", role="http-request-body")
        output.finish()
    with JobStore(tmp_path / "store") as store:
        receipt = store.submit({"bundle_dir": str(output.directory)})
        store.dispatch(receipt.job_id, route="openrouter:example", request=request,
                       executor=lambda attempt: AttemptOutcome(Status(Processing.SUCCEEDED)))
        store.compact_payloads()
        compacted = store.job_status(receipt.job_id).attempts[0]
    assert reconstruct_snapshot(output.directory, compacted.request,
                                runner=lambda argv: pytest.fail("Historical body needs no encoder")) == body


@pytest.mark.parametrize("value", [None, {}, {"schema": "ai-transcribe-http-request/1"}])
def test_compacted_recipe_shape_is_validated(value):
    request, _ = legacy_request(b"Example")
    compacted = {k: v for k, v in request.items() if k != "payload_base64"}
    compacted.update(payload_recipe=value, payload_bytes=1)
    with pytest.raises(ValueError):
        AttemptRecord(OpaqueId.mint(IdKind.ATTEMPT), OpaqueId.mint(IdKind.JOB), "openrouter:example",
                      compacted, Sha256.of(json_bytes(request)),
                      request_storage_sha256=Sha256.of(json_bytes(compacted)))


@pytest.mark.parametrize("missing", ["directory", "database", "uninitialized"])
def test_compaction_cli_refuses_nonexistent_or_uninitialized_store(tmp_path, capsys, missing):
    from ai_transcribe.cli import main

    directory = tmp_path / "store"
    if missing != "directory":
        directory.mkdir()
    if missing == "uninitialized":
        with sqlite3.connect(directory / "jobs.sqlite3"):
            pass
    before = {p.relative_to(tmp_path): p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    directories = {p.relative_to(tmp_path) for p in tmp_path.rglob("*") if p.is_dir()}
    assert main(["evidence", "custody", "compact", "--store-dir", str(directory), "--vacuum", "--json"]) == 1
    result = json.loads(capsys.readouterr().out)
    assert result["status"]["processing"] == "failed" and result["problems"]
    assert {p.relative_to(tmp_path): p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()} == before
    assert {p.relative_to(tmp_path) for p in tmp_path.rglob("*") if p.is_dir()} == directories


def test_compaction_names_attempt_with_malformed_persisted_record(tmp_path):
    request, _ = legacy_request(b"Example audio" * 100)
    with JobStore(tmp_path / "store") as store:
        receipt = store.submit({"bundle_dir": str(tmp_path / "bundle")})
        attempt = store.register_attempt(receipt.job_id, route="openrouter:example", request=request)
        with sqlite3.connect(store.database) as connection:
            connection.execute("UPDATE attempts SET record=? WHERE id=?", (b"invalid", str(attempt.id)))
        with pytest.raises(ValueError) as failure:
            store.compact_payloads()
        assert str(attempt.id) in str(failure.value)


def test_existing_store_opens_without_initialization_or_version_change(tmp_path):
    directory = tmp_path / "store"
    with JobStore(directory) as store:
        receipt = store.submit({"bundle_dir": str(tmp_path / "bundle")})
    before = (directory / "jobs.sqlite3").read_bytes()
    with JobStore(directory, create=False) as store:
        assert store.job_status(receipt.job_id).submission.job_id == receipt.job_id
    assert (directory / "jobs.sqlite3").read_bytes() == before


def test_attempt_record_binds_parent_grant_terminal_outcome_and_retained_request():
    from ai_transcribe.jobs import AttemptOutcome, AttemptRecord, AttemptState, DispatchGrant
    from ai_transcribe.request_payload import recipe

    audio = b"Example"
    request, body = legacy_request(audio)
    job = OpaqueId.mint(IdKind.JOB)
    identifier = OpaqueId.mint(IdKind.ATTEMPT)
    grandparent = OpaqueId.mint(IdKind.ATTEMPT)
    state = AttemptState.COMPLETED
    outcome = AttemptOutcome(Status(Processing.SUCCEEDED))
    parent = DispatchGrant(identifier, "fixture", "token")
    identity = Sha256.of(json_bytes(request))
    base = AttemptRecord(identifier, job, "openrouter:example", request, identity, state, parent, outcome,
                         parent_id=grandparent)
    assert AttemptRecord.from_bytes(base.to_bytes()) == base

    for edits, reason in (
        ({"parent_id": job}, "attempt"),
        ({"grant": DispatchGrant(grandparent, "fixture", "token")}, "grant names a different attempt"),
        ({"state": AttemptState.INDETERMINATE}, "attempt state and outcome disagree"),
        ({"outcome": None}, "attempt state and outcome disagree"),
        ({"route": ""}, "attempt route or request digest is invalid"),
        ({"request": {**request, "attempt_number": 2}}, "attempt route or request digest is invalid"),
    ):
        with pytest.raises(ValueError, match=reason):
            replace(base, **edits)

    compacted = {key: val for key, val in request.items() if key != "payload_base64"}
    compacted["payload_recipe"] = recipe(body, "application/json", plan=f"records/{request['plan_id']}.json",
                                         chunk_id="chunk-1", audio=audio)
    compacted["payload_bytes"] = len(body)

    def materialized(snapshot):
        return replace(base, request=snapshot, request_storage_sha256=Sha256.of(json_bytes(snapshot)))

    reconstructed = materialized(compacted)
    assert reconstructed.request_sha256 == identity
    assert assemble(reconstructed.request["payload_recipe"], audio) == body
    bad = (
        ({"payload_base64": request["payload_base64"]}, "cannot contain upload media"),
        ({"payload_sha256": "0" * 64}, "payload metadata differs"),
        ({"payload_bytes": len(body) + 1}, "payload metadata differs"),
    )
    for changes, reason in bad:
        with pytest.raises(ValueError, match=reason):
            materialized({**compacted, **changes})
    truncated = {key: value for key, value in compacted["payload_recipe"].items() if key != "payload_sha256"}
    with pytest.raises((ValueError, KeyError, UnboundLocalError)) as refusal:
        materialized({**compacted, "payload_recipe": truncated})
    assert type(refusal.value) is ValueError and "Invalid compacted snapshot recipe" in str(refusal.value)


def test_compaction_reports_single_free_page_and_rolls_back_exact_failure(tmp_path):
    from ai_transcribe.domain import ErrorCode, ProviderFailure

    request, _ = legacy_request(b"Example media")
    with JobStore(tmp_path / "private") as store:
        with store._transaction() as connection:
            connection.execute("CREATE TABLE disposable (test TEXT)")
            connection.execute("DROP TABLE disposable")
            connection.execute("PRAGMA user_version=1")
            assert connection.execute("PRAGMA freelist_count").fetchone()[0] == 1
        idle = store.compact_payloads()
        assert idle["attempts_compacted"] == 0 and idle["vacuum_needed"] and idle["free_page_bytes"] > 0
        with store._connection() as connection:
            assert connection.execute("PRAGMA user_version").fetchone()[0] == 1

        job = store.submit({"synthetic": "refusal"}).job_id
        attempt = store.register_attempt(job, route="openrouter:example", request=request)
        with store._transaction() as connection:
            connection.execute("""CREATE TRIGGER deny_attempt_rewrite BEFORE UPDATE ON attempts
                                 BEGIN SELECT RAISE(ABORT, 'synthetic write refusal'); END""")
        with pytest.raises(ProviderFailure) as refusal:
            store.compact_payloads()
        assert refusal.value.problem.code is ErrorCode.STORAGE_FAILURE
        assert refusal.value.problem.recovery[0].arguments["attempt_id"] == str(attempt.id)
        assert store.job_status(job).attempts == (attempt,)
        with store._transaction() as connection:
            connection.execute("DROP TRIGGER deny_attempt_rewrite")
        assert store.compact_payloads()["attempts_compacted"] == 1
        with store._connection() as connection:
            assert connection.execute("PRAGMA user_version").fetchone()[0] == 2

        job = store.submit({"synthetic": "lacks plan"}).job_id
        incomplete = store.register_attempt(job, route="openrouter:example",
            request={key: value for key, value in request.items() if key != "plan_id"})
        with pytest.raises((ValueError, UnboundLocalError)) as refusal:
            store.compact_payloads()
        assert type(refusal.value) is ValueError and str(incomplete.id) in str(refusal.value)
        assert "lacks valid regeneration metadata" in str(refusal.value)
        assert store.job_status(job).attempts == (incomplete,)
