import json
import sqlite3
import subprocess
import sys

import pytest

from ai_transcribe.domain import (
    ContextCurrency, CostEstimate, ErrorCode, Fallback, IdKind, OpaqueId, Problem,
    Processing, ProviderFailure, Reference, ReferenceIntegrity, ResultKind, Status,
)
from ai_transcribe.jobs import (
    AttemptOutcome, AttemptRecord, AttemptState, DispatchGrant, JobSnapshot,
    JobStore, default_job_directory,
)

REQUEST = {"source": "example.wav", "options": {"language": "en", "allow_cloud": True}}
SUCCESS = AttemptOutcome(Status(Processing.SUCCEEDED, ResultKind.SUCCESSFUL_EMPTY,
                                ReferenceIntegrity.INTACT, ContextCurrency.CURRENT))


def test_submission_is_durable_and_does_not_execute(tmp_path):
    with JobStore(tmp_path / "state") as store:
        receipt = store.submit(REQUEST)
        assert len(receipt.operation_key) == 32
        assert store.job_status(receipt.job_id).attempts == ()
    with JobStore(tmp_path / "state") as store:
        replay = store.submit(REQUEST, operation_key=receipt.operation_key)
        assert replay == receipt
        snapshot = store.job_status(receipt.job_id)
        assert snapshot.status.processing is Processing.NOT_RUN
        assert snapshot.submission.request == REQUEST
        assert JobSnapshot.from_bytes(snapshot.to_bytes()) == snapshot


def test_job_existence_checks_persisted_identity(tmp_path):
    with JobStore(tmp_path / "state") as store:
        assert not store.has_job(OpaqueId.mint(IdKind.JOB))
        receipt = store.submit(REQUEST)
        assert store.has_job(receipt.job_id)
        with pytest.raises(ValueError):
            store.has_job(OpaqueId.mint(IdKind.ATTEMPT))
    with JobStore(tmp_path / "state") as store:
        assert store.has_job(receipt.job_id)


def test_operation_key_conflict_and_canonical_key_order(tmp_path):
    with JobStore(tmp_path) as store:
        receipt = store.submit(REQUEST, operation_key="example-key")
        assert store.submit(dict(reversed(list(REQUEST.items()))), operation_key="example-key") == receipt
        with pytest.raises(ProviderFailure) as exc:
            store.submit({"source": "different.wav"}, operation_key="example-key")
        assert exc.value.problem.code is ErrorCode.OPERATION_KEY_CONFLICT
        assert exc.value.problem.recovery[0].arguments["existing_job_id"] == str(receipt.job_id)
        assert store.submit(REQUEST).job_id != receipt.job_id
    assert b"example-key" not in (tmp_path / "jobs.sqlite3").read_bytes()


@pytest.mark.parametrize("payload,key", [([], "example"), ({1: "Example"}, "example"),
                                          ({"value": float("nan")}, "example"),
                                          ({"value": (1, 2)}, "example"),
                                          (REQUEST, ""), (REQUEST, "x" * 129),
                                          (REQUEST, "content with spaces")])
def test_invalid_submission_has_typed_recovery(tmp_path, payload, key):
    with JobStore(tmp_path) as store:
        with pytest.raises(ProviderFailure) as exc:
            store.submit(payload, operation_key=key)
        assert exc.value.problem.code is ErrorCode.INVALID_REQUEST
        assert exc.value.problem.recovery


def test_attempt_and_grant_are_committed_before_callbacks(tmp_path):
    with JobStore(tmp_path) as store:
        receipt = store.submit(REQUEST)
        observed = []
        class Authority:
            def authorize(self, attempt):
                with JobStore(tmp_path) as observer:
                    saved = observer.job_status(receipt.job_id).attempts[0]
                    assert saved == attempt
                    assert saved.grant is None
                    assert saved.state is AttemptState.INDETERMINATE
                observed.append("authority")
                return DispatchGrant(attempt.id, "example-authority", "example-token")
        def execute(attempt):
            with JobStore(tmp_path) as observer:
                saved = observer.job_status(receipt.job_id).attempts[0]
                assert saved == attempt
                assert saved.grant.authority == "example-authority"
            observed.append("executor")
            return SUCCESS
        result = store.dispatch(receipt.job_id, route="example-local", request=REQUEST,
                                authority=Authority(), executor=execute)
        assert observed == ["authority", "executor"]
        assert result.state is AttemptState.COMPLETED
        assert AttemptRecord.from_bytes(result.to_bytes()) == result
        assert store.job_status(receipt.job_id).status == SUCCESS.status
        assert store.record_outcome(result.id, SUCCESS) == result
        with pytest.raises(ProviderFailure):
            store.record_outcome(result.id, AttemptOutcome(Status(Processing.FAILED)))


def test_local_authority_and_successful_empty_preserve_axes(tmp_path):
    with JobStore(tmp_path) as store:
        receipt = store.submit(REQUEST)
        attempt = store.dispatch(receipt.job_id, route="example-local", request=REQUEST,
                                 executor=lambda attempt: SUCCESS)
        assert attempt.grant.authority == "standalone-local"
        assert store.job_status(receipt.job_id).status.result_kind is ResultKind.SUCCESSFUL_EMPTY


def test_registration_survives_restart_and_blocks_repeat_dispatch(tmp_path):
    with JobStore(tmp_path) as store:
        receipt = store.submit(REQUEST)
        attempt = store.register_attempt(receipt.job_id, route="example-local", request=REQUEST)
    with JobStore(tmp_path) as store:
        snapshot = store.job_status(receipt.job_id)
        assert snapshot.attempts == (attempt,)
        assert snapshot.status.processing is Processing.INDETERMINATE
        assert snapshot.problems[0].code is ErrorCode.DISPATCH_INDETERMINATE
        assert snapshot.problems[0].recovery[0].operation == "job status"
        calls = []
        with pytest.raises(ProviderFailure) as exc:
            store.dispatch(receipt.job_id, route="example-local", request=REQUEST,
                           executor=lambda attempt: calls.append(attempt))
        assert exc.value.problem.code is ErrorCode.DISPATCH_INDETERMINATE
        assert not calls
        assert store.submit(REQUEST, operation_key=receipt.operation_key) == receipt


def test_executor_exception_remains_indeterminate(tmp_path):
    with JobStore(tmp_path) as store:
        receipt = store.submit(REQUEST)
        def execute(attempt):
            raise OSError("Example transport failure after dispatch")
        with pytest.raises(ProviderFailure) as exc:
            store.dispatch(receipt.job_id, route="example-cloud", request=REQUEST, executor=execute)
        assert exc.value.problem.code is ErrorCode.DISPATCH_INDETERMINATE
        snapshot = store.job_status(receipt.job_id)
        assert snapshot.attempts[0].outcome is None
        assert snapshot.attempts[0].grant is not None
        store.record_outcome(snapshot.attempts[0].id, AttemptOutcome(Status(Processing.FAILED)))
        assert not any(p.code is ErrorCode.DISPATCH_INDETERMINATE for p in store.job_status(receipt.job_id).problems)


def test_authority_refusal_prevents_dispatch_and_records_outcome(tmp_path):
    refusal = Problem.make(ErrorCode.AUTHORITY_MISSING, "Example authority unavailable",
                           arguments={"path": "example-authority"})
    class Deny:
        def authorize(self, attempt):
            raise ProviderFailure(refusal)
    with JobStore(tmp_path) as store:
        receipt = store.submit(REQUEST)
        calls = []
        attempt = store.dispatch(receipt.job_id, route="example-local", request=REQUEST,
                                 authority=Deny(), executor=lambda attempt: calls.append(attempt))
        assert attempt.state is AttemptState.DENIED
        assert attempt.outcome.problems == (refusal,)
        assert not calls
        assert store.job_status(receipt.job_id).status.processing is Processing.UNAVAILABLE


def test_mismatched_grant_is_refused(tmp_path):
    class WrongAuthority:
        def authorize(self, attempt):
            return DispatchGrant(OpaqueId.mint(IdKind.ATTEMPT), "example", "example-token")
    with JobStore(tmp_path) as store:
        receipt = store.submit(REQUEST)
        attempt = store.dispatch(receipt.job_id, route="example-local", request=REQUEST,
                                 authority=WrongAuthority(), executor=lambda attempt: pytest.fail("must not dispatch"))
        assert attempt.state is AttemptState.DENIED
        assert attempt.outcome.problems[0].code is ErrorCode.AUTHORITY_MISSING


def test_authority_exception_is_denied_and_allows_another_dispatch(tmp_path):
    class BrokenAuthority:
        def authorize(self, attempt):
            raise RuntimeError("Example authority failure")
    with JobStore(tmp_path) as store:
        receipt = store.submit(REQUEST)
        attempt = store.dispatch(receipt.job_id, route="example-local", request=REQUEST,
                                 authority=BrokenAuthority(), executor=lambda a: pytest.fail("unauthorized dispatch"))
        assert attempt.state is AttemptState.DENIED and attempt.grant is None
        assert attempt.outcome.problems[0].code is ErrorCode.AUTHORITY_MISSING
        assert store.dispatch(receipt.job_id, route="example-local", request=REQUEST,
                              executor=lambda a: SUCCESS).state is AttemptState.COMPLETED


def test_only_ungranted_attempt_can_be_resolved_as_denied(tmp_path):
    with JobStore(tmp_path) as store:
        receipt = store.submit(REQUEST)
        ungranted = store.register_attempt(receipt.job_id, route="example-local", request=REQUEST)
        store.record_outcome(ungranted.id, AttemptOutcome(Status(Processing.UNAVAILABLE)), denied=True)
        def crash(attempt):
            raise OSError("Example interrupted dispatch")
        with pytest.raises(ProviderFailure):
            store.dispatch(receipt.job_id, route="example-local", request=REQUEST, executor=crash)
        granted = store.job_status(receipt.job_id).attempts[-1]
        with pytest.raises(ProviderFailure, match="Granted attempt"):
            store.record_outcome(granted.id, AttemptOutcome(Status(Processing.UNAVAILABLE)), denied=True)


def test_fallback_metadata_is_durable_before_dispatch(tmp_path):
    reason = Problem.make(ErrorCode.ENGINE_NOT_INSTALLED, "Example engine absent", arguments={"engine": "example-engine"})
    fallback = Fallback("example-local", "example-cloud", reason,
                        CostEstimate(60, 0.01, 0.01, price_evidence=Reference("files/example-price.json")))
    with JobStore(tmp_path) as store:
        receipt = store.submit(REQUEST)
        attempt = store.register_attempt(receipt.job_id, route="example-cloud", request=REQUEST, fallbacks=(fallback,))
        assert store.job_status(receipt.job_id).fallbacks == (fallback,)
    with JobStore(tmp_path) as store:
        assert store.job_status(receipt.job_id).attempts == (attempt,)


def test_request_snapshots_do_not_change_with_caller_mutation(tmp_path):
    request = {"source": "example.wav", "nested": {"value": 1}}
    with JobStore(tmp_path) as store:
        receipt = store.submit(request)
        request["nested"]["value"] = 2
        assert store.job_status(receipt.job_id).submission.request["nested"]["value"] == 1
        attempt = store.register_attempt(receipt.job_id, route="example-local", request=request)
        request["nested"]["value"] = 3
        attempt.request["nested"]["value"] = 4
        assert store.job_status(receipt.job_id).attempts[0].request["nested"]["value"] == 2


SUBMIT_SCRIPT = r'''
import sys
from pathlib import Path
from ai_transcribe.domain import ProviderFailure
from ai_transcribe.jobs import JobStore
with JobStore(Path(sys.argv[1])) as store:
    sys.stdin.read(1)
    try:
        receipt = store.submit({"source": sys.argv[2]}, operation_key="example-concurrent-key")
        print(receipt.to_bytes().decode(), flush=True)
    except ProviderFailure as exc:
        print(exc.problem.to_bytes().decode(), flush=True)
'''


def gated_results(processes, timeout):
    """Open each child's start gate and return its JSON result; a failed wait or check kills the children still running."""
    try:
        for process in processes:
            process.stdin.write("x")
            process.stdin.flush()
        results = []
        for process in processes:
            stdout, stderr = process.communicate(timeout=timeout)
            assert process.returncode == 0, stderr
            results.append(json.loads(stdout))
        return results
    finally:
        for process in processes:
            if process.poll() is None:
                process.kill()
                process.wait()


@pytest.mark.parametrize("same_request", [True, False])
def test_two_process_submissions_are_serialized(tmp_path, command_timeout, same_request):
    processes = [subprocess.Popen([sys.executable, "-c", SUBMIT_SCRIPT, str(tmp_path), source],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                 for source in ("example.wav", "example.wav" if same_request else "different.wav")]
    results = gated_results(processes, command_timeout)
    if same_request:
        assert results[0] == results[1]
    else:
        assert sum(result.get("code") == "operation-key-conflict" for result in results) == 1
    with sqlite3.connect(tmp_path / "jobs.sqlite3") as connection:
        assert connection.execute("SELECT count(*) FROM jobs").fetchone()[0] == 1


CRASH_SCRIPT = r'''
import os, sys
from pathlib import Path
from ai_transcribe.jobs import JobStore, LocalDispatchAuthority
with JobStore(Path(sys.argv[1])) as store:
    receipt = store.submit({"source": "example.wav"}, operation_key="example-crash-key")
    if sys.argv[2] == "submission":
        os._exit(77)
    class CrashAuthority:
        def authorize(self, attempt):
            os._exit(77)
    def execute(attempt):
        Path(sys.argv[1], "dispatched").write_text("Example dispatched")
        os._exit(77)
    store.dispatch(receipt.job_id, route="example-local", request={"source": "example.wav"},
                   authority=CrashAuthority() if sys.argv[2] == "registration" else LocalDispatchAuthority(),
                   executor=execute)
'''


@pytest.mark.parametrize("boundary", ["submission", "registration", "dispatch"])
def test_process_crash_retains_submission_and_never_resends(tmp_path, command_timeout, boundary):
    result = subprocess.run([sys.executable, "-c", CRASH_SCRIPT, str(tmp_path), boundary], capture_output=True,
                            timeout=command_timeout)
    assert result.returncode == 77, result.stderr
    with JobStore(tmp_path) as store:
        receipt = store.submit({"source": "example.wav"}, operation_key="example-crash-key")
        snapshot = store.job_status(receipt.job_id)
        if boundary == "submission":
            assert snapshot.attempts == ()
            assert snapshot.status.processing is Processing.NOT_RUN
        else:
            assert len(snapshot.attempts) == 1
            assert snapshot.attempts[0].state is AttemptState.INDETERMINATE
            assert snapshot.problems[0].code is ErrorCode.DISPATCH_INDETERMINATE
            with pytest.raises(ProviderFailure):
                store.dispatch(receipt.job_id, route="example-local", request=REQUEST,
                               executor=lambda attempt: pytest.fail("must not resend"))
    assert (tmp_path / "dispatched").exists() is (boundary == "dispatch")


def test_default_state_directory_is_xdg_and_caller_can_override(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "xdg-state"))
    assert default_job_directory() == tmp_path / "xdg-state" / "ai-transcribe" / "jobs"
    with JobStore() as store:
        assert store.directory == default_job_directory()
    with JobStore(tmp_path / "explicit") as store:
        assert store.directory == tmp_path / "explicit"


def test_unknown_jobs_and_attempts_have_typed_recovery(tmp_path):
    with JobStore(tmp_path) as store:
        with pytest.raises(ProviderFailure) as exc:
            store.job_status(OpaqueId.mint(IdKind.JOB))
        assert exc.value.problem.code is ErrorCode.INVALID_REQUEST
        with pytest.raises(ProviderFailure):
            store.record_outcome(OpaqueId.mint(IdKind.ATTEMPT), SUCCESS)


def test_registration_durability_failure_cannot_reach_executor(tmp_path, monkeypatch):
    import os
    with JobStore(tmp_path) as store:
        receipt = store.submit(REQUEST)
        original = os.fsync
        def fail_once(descriptor):
            monkeypatch.setattr(os, "fsync", original)
            raise OSError("Example directory sync failure")
        monkeypatch.setattr(os, "fsync", fail_once)
        with pytest.raises(ProviderFailure) as exc:
            store.dispatch(receipt.job_id, route="example-local", request=REQUEST,
                           executor=lambda attempt: pytest.fail("must not dispatch"))
        assert exc.value.problem.code is ErrorCode.STORAGE_FAILURE
        assert store.job_status(receipt.job_id).attempts[0].state is AttemptState.INDETERMINATE


REGISTER_SCRIPT = r'''
import sys
from pathlib import Path
from ai_transcribe.domain import OpaqueId, ProviderFailure
from ai_transcribe.jobs import JobStore
with JobStore(Path(sys.argv[1])) as store:
    sys.stdin.read(1)
    try:
        attempt = store.register_attempt(OpaqueId.parse(sys.argv[2]), route="example-local", request={"source":"example.wav"})
        print(attempt.to_bytes().decode(), flush=True)
    except ProviderFailure as exc:
        print(exc.problem.to_bytes().decode(), flush=True)
'''


def test_two_process_attempt_registration_blocks_duplicate_dispatch(tmp_path, command_timeout):
    with JobStore(tmp_path) as store:
        receipt = store.submit(REQUEST)
    processes = [subprocess.Popen([sys.executable, "-c", REGISTER_SCRIPT, str(tmp_path), str(receipt.job_id)],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                 for _ in range(2)]
    results = gated_results(processes, command_timeout)
    assert sum(result.get("code") == "dispatch-indeterminate" for result in results) == 1
    with JobStore(tmp_path) as store:
        assert len(store.job_status(receipt.job_id).attempts) == 1


def test_corrupt_or_symlinked_store_has_typed_recovery(tmp_path):
    directory = tmp_path / "corrupt"
    directory.mkdir()
    (directory / "jobs.sqlite3").write_bytes(b"Example invalid database")
    with pytest.raises(ProviderFailure) as exc:
        JobStore(directory)
    assert exc.value.problem.code is ErrorCode.STORAGE_FAILURE
    directory = tmp_path / "alias"
    directory.mkdir()
    (directory / "jobs.sqlite3").symlink_to(tmp_path / "corrupt" / "jobs.sqlite3")
    with pytest.raises(ProviderFailure) as exc:
        JobStore(directory)
    assert exc.value.problem.code is ErrorCode.STORAGE_FAILURE


def test_child_attempts_require_active_same_job_authority(tmp_path):
    with JobStore(tmp_path) as store:
        receipt = store.submit(REQUEST)
        parent = store.register_attempt(receipt.job_id, route="pipeline", request=REQUEST)
        with pytest.raises(ProviderFailure) as error:
            store.register_attempt(receipt.job_id, route="cloud", request={}, parent_id=parent.id)
        assert error.value.problem.code is ErrorCode.AUTHORITY_MISSING
        store.record_outcome(parent.id, SUCCESS)
        with pytest.raises(ProviderFailure):
            store.register_attempt(receipt.job_id, route="cloud", request={}, parent_id=parent.id)


def test_child_dispatch_preserves_pipeline_status_and_blocks_indeterminate_siblings(tmp_path):
    with JobStore(tmp_path) as store:
        receipt = store.submit(REQUEST)
        def pipeline(parent):
            other = store.submit({"source": "other.wav"})
            with pytest.raises(ProviderFailure):
                store.register_attempt(other.job_id, route="cloud", request={}, parent_id=parent.id)
            child = store.dispatch(receipt.job_id, route="cloud", request={"model": "example"},
                                   parent_id=parent.id, executor=lambda a: SUCCESS)
            assert child.parent_id == parent.id
            assert store.job_status(receipt.job_id).status.processing is Processing.INDETERMINATE
            active = store.register_attempt(receipt.job_id, route="cloud", request={}, parent_id=parent.id)
            with pytest.raises(ProviderFailure) as error:
                store.dispatch(receipt.job_id, route="other-cloud", request={}, parent_id=parent.id,
                               executor=lambda a: pytest.fail("must not resend"))
            assert error.value.problem.code is ErrorCode.DISPATCH_INDETERMINATE
            assert str(active.id) in error.value.problem.recovery[0].arguments.values()
            return SUCCESS
        store.dispatch(receipt.job_id, route="pipeline", request=REQUEST, executor=pipeline)
    with JobStore(tmp_path) as observer:
        snapshot = observer.job_status(receipt.job_id)
        assert snapshot.status == Status(Processing.INDETERMINATE, SUCCESS.status.result_kind,
                                         SUCCESS.status.reference_integrity, SUCCESS.status.context_currency)
        assert len(snapshot.attempts) == 3
        assert snapshot.attempts[1].parent_id == snapshot.attempts[0].id
        assert snapshot.problems[0].code is ErrorCode.DISPATCH_INDETERMINATE
        with pytest.raises(ProviderFailure):
            observer.register_attempt(receipt.job_id, route="cloud", request={})


def test_job_store_opens_exact_legacy_shapes_without_repairing_incomplete_storage(tmp_path):
    import sqlite3
    from contextlib import closing

    from ai_transcribe.jobs import JobStore

    absent = tmp_path / "unopened"
    with pytest.raises(ProviderFailure) as missing:
        JobStore(absent, create=False)
    assert missing.value.problem.code is ErrorCode.STORAGE_FAILURE and not absent.exists()

    schemas = {
        "metadata": "name TEXT PRIMARY KEY, value BLOB NOT NULL",
        "jobs": "id TEXT PRIMARY KEY, receipt_id TEXT UNIQUE, key_hash BLOB UNIQUE, request_sha256 TEXT, request BLOB, status BLOB",
        "attempts": "ordinal INTEGER PRIMARY KEY, id TEXT UNIQUE, job_id TEXT, record BLOB",
    }

    def prepare(label, *, version=1, missing=None, secret=True):
        directory = tmp_path / label
        directory.mkdir()
        database = directory / "jobs.sqlite3"
        with closing(sqlite3.connect(database)) as connection:
            for table, fields in schemas.items():
                if table != missing:
                    connection.execute(f"CREATE TABLE {table} ({fields})")
            if secret:
                connection.execute("INSERT INTO metadata VALUES (?, ?)", ("operation-key-secret", bytes(32)))
            connection.execute(f"PRAGMA user_version={version}")
            connection.commit()
        return directory

    for version in (1, 2):
        arbitrary = prepare(f"supported-{version}", version=version)
        try:
            with JobStore(arbitrary, create=False) as opened:
                assert opened.directory == arbitrary
        except ProviderFailure as error:
            pytest.fail(f"Supported legacy storage could not be opened without reinitialization: {error}")

    for store in (prepare("unversioned", version=0), prepare("future", version=99)):
        for create in ((False,) if store.name == "unversioned" else (False, True)):
            with pytest.raises(ProviderFailure) as refused:
                JobStore(store, create=create)
            assert refused.value.problem.code is ErrorCode.STORAGE_FAILURE
            assert refused.value.problem.message == "Unsupported job store version"

    use_view = prepare("missing-metadata", missing="metadata", secret=False)
    with closing(sqlite3.connect(use_view / "jobs.sqlite3")) as connection:
        connection.execute("CREATE VIEW metadata AS SELECT 'operation-key-secret' AS name, X'01' AS value")
        connection.commit()
    for incomplete in (use_view, prepare("missing-jobs", missing="jobs"),
                       prepare("missing-attempts", missing="attempts"), prepare("missing-secret", secret=False)):
        before = (incomplete / "jobs.sqlite3").read_bytes()
        with pytest.raises(ProviderFailure) as refused:
            JobStore(incomplete, create=False)
        assert refused.value.problem.code is ErrorCode.STORAGE_FAILURE
        assert (incomplete / "jobs.sqlite3").read_bytes() == before


def test_attempt_registration_requires_a_new_root_and_a_direct_active_parent(tmp_path):
    from ai_transcribe.jobs import AttemptOutcome, JobStore

    success = AttemptOutcome(Status(Processing.SUCCEEDED, ResultKind.SUCCESSFUL_EMPTY))
    with JobStore(tmp_path / "state") as store:
        receipt = store.submit(REQUEST)
        identifier = receipt.job_id

        def refuse(*, route="example-child", parent=None, unattempted=False, code=ErrorCode.INVALID_REQUEST):
            with pytest.raises((ProviderFailure, AttributeError, TypeError, ValueError)) as rejected:
                store.register_attempt(identifier, route=route, request=REQUEST, parent_id=parent,
                                       require_unattempted=unattempted)
            error = rejected.value
            if type(error) is not ProviderFailure or error.problem.code is not code:
                pytest.fail(f"Attempt registration returned the wrong typed refusal: {error}")
            return error.problem

        for invalid_route in ("", None, True, 41):
            problem = refuse(route=invalid_route)
            assert problem.message == "Attempt requires a route"
        assert not store.job_status(identifier).attempts

        def complete_root(root):
            def complete_child(child):
                problem = refuse(parent=child.id, code=ErrorCode.AUTHORITY_MISSING)
                assert problem.message == "Child dispatch requires an active authorized parent in the same job"
                return success

            child = store.dispatch(identifier, route="example-child", request=REQUEST,
                                   parent_id=root.id, executor=complete_child)
            assert child.parent_id == root.id
            return success

        root = store.dispatch(identifier, route="example-root", request=REQUEST, executor=complete_root)
        assert root.grant is not None
        assert refuse(parent=root.id, code=ErrorCode.AUTHORITY_MISSING).message.startswith("Child dispatch requires")
        assert refuse(unattempted=True).message == "Job has an established attempt"
        assert [a.route for a in store.job_status(identifier).attempts] == ["example-root", "example-child"]


def test_dispatch_refuses_incompatible_grant_transitions_and_persists_an_uncertain_outcome(tmp_path):
    from dataclasses import replace

    from ai_transcribe.jobs import AttemptOutcome, AttemptState, DispatchGrant, JobStore

    success = AttemptOutcome(Status(Processing.SUCCEEDED, ResultKind.SUCCESSFUL_EMPTY))
    for transition in ("completed", "already-granted"):
        with JobStore(tmp_path / transition) as store:
            job_id = store.submit(REQUEST).job_id
            executed = []
            side_grant = []

            class Authority:
                def authorize(self, attempt):
                    if transition == "completed":
                        store.record_outcome(attempt.id, success)
                    else:
                        grant = DispatchGrant(attempt.id, "prior authority", "fixture")
                        side_grant.append(grant)
                        with store._transaction() as connection:
                            connection.execute("UPDATE attempts SET record=? WHERE id=?",
                                               (replace(attempt, grant=grant).to_bytes(), str(attempt.id)))
                    return DispatchGrant(attempt.id, "later authority", "fixture")

            def execute(attempt):
                executed.append(attempt)
                return success

            with pytest.raises(ProviderFailure) as refused:
                store.dispatch(job_id, route="example-route", request=REQUEST, authority=Authority(), executor=execute)
            assert refused.value.problem.code is ErrorCode.DISPATCH_INDETERMINATE
            assert executed == []
            [snapshot] = store.job_status(job_id).attempts
            if transition == "completed":
                assert snapshot.state is AttemptState.COMPLETED and snapshot.grant is None
            else:
                assert snapshot.state is AttemptState.INDETERMINATE and snapshot.grant == side_grant[0]

    for state in ("malformed-outcome", "operation-error"):
        with JobStore(tmp_path / state) as store:
            job_id = store.submit(REQUEST).job_id

            def execute(_):
                if state == "operation-error":
                    raise OSError("synthetic lost outcome")
                return "invalid executor output"

            with pytest.raises((ProviderFailure, AttributeError, TypeError, UnboundLocalError)) as refused:
                store.dispatch(job_id, route="example-route", request=REQUEST, executor=execute)
            assert type(refused.value) is ProviderFailure and refused.value.problem.code is ErrorCode.DISPATCH_INDETERMINATE
            [snapshot] = store.job_status(job_id).attempts
            assert snapshot.state is AttemptState.INDETERMINATE and snapshot.grant is not None
            with pytest.raises(ProviderFailure) as replay:
                store.dispatch(job_id, route="example-route", request=REQUEST, executor=execute)
            assert replay.value.problem.code is ErrorCode.DISPATCH_INDETERMINATE
            assert store.job_status(job_id).attempts == (snapshot,)


def test_job_keys_require_exact_retained_request_and_dispatch_grants_require_both_coordinates(tmp_path):
    from ai_transcribe.domain import SchemaError, json_bytes
    from ai_transcribe.jobs import DispatchGrant, _request, _request_body

    identifier = OpaqueId.mint(IdKind.ATTEMPT)
    assert DispatchGrant(identifier, "synthetic", "token").attempt_id == identifier
    for authority, token in (("", "token"), ("synthetic", "")):
        with pytest.raises(ValueError, match="requires authority and token"):
            DispatchGrant(identifier, authority, token)

    assert _request(b'{"fixture":true}') == {"fixture": True}
    for encoded in (b"[]", b"true", b"null", b"broken", b'{"x":1e400}'):
        with pytest.raises(SchemaError, match="invalid persisted request") as refusal:
            _request(encoded)
        assert refusal.value.field == "request"

    body = {"fixture": True}
    assert _request_body(body) == json_bytes(body)
    for value in ([], {"x": float("inf")}):
        with pytest.raises(ProviderFailure) as refusal:
            _request_body(value)
        assert refusal.value.problem.code is ErrorCode.INVALID_REQUEST
        assert "valid JSON values" in refusal.value.problem.message
    with JobStore(tmp_path / "jobs") as jobs:
        for key in (False, 8, b"valid-text"):
            with pytest.raises((AttributeError, ProviderFailure)) as refusal:
                jobs.submit(body, operation_key=key)
            assert isinstance(refusal.value, ProviderFailure)
            assert refusal.value.problem.code is ErrorCode.INVALID_REQUEST
            assert "operation key must be" in refusal.value.problem.message
        original = jobs.submit(body, operation_key="bound")
        assert jobs.submit(body, operation_key="bound") == original
        for column, altered, restored in (
            ("request_sha256", "0" * 64, str(original.request_sha256)),
            ("request", b'{"fixture":false}', json_bytes(body)),
        ):
            with jobs._transaction() as connection:
                connection.execute(f"UPDATE jobs SET {column}=? WHERE id=?", (altered, str(original.job_id)))
            with pytest.raises(ProviderFailure) as refusal:
                jobs.submit(body, operation_key="bound")
            assert refusal.value.problem.code is ErrorCode.OPERATION_KEY_CONFLICT
            assert refusal.value.problem.recovery[0].arguments["existing_job_id"] == str(original.job_id)
            with jobs._transaction() as connection:
                connection.execute(f"UPDATE jobs SET {column}=? WHERE id=?", (restored, str(original.job_id)))
            assert jobs.submit(body, operation_key="bound") == original


def test_durable_job_records_protect_terminal_state_and_fallback_history(tmp_path):
    import os
    from dataclasses import replace
    from types import SimpleNamespace

    from ai_transcribe import jobs
    from ai_transcribe.domain import SchemaError, Sha256

    with jobs.JobStore(tmp_path / "private") as store:
        directory_fd = store._directory
        receipt = store.submit(REQUEST)
        attempt = store.register_attempt(receipt.job_id, route="provider-pipeline", request=REQUEST)
        assert "request_storage_sha256" not in attempt.to_dict()
        snapshot = store.job_status(receipt.job_id)
        with pytest.raises(SchemaError, match="submission digest differs"):
            replace(snapshot.submission, request_sha256=Sha256.of(b"not this request"))
        for processing in (Processing.NOT_RUN, Processing.RUNNING, Processing.INDETERMINATE):
            with pytest.raises(ValueError, match="requires terminal processing state"):
                jobs.AttemptOutcome(Status(processing))
        with pytest.raises((AttributeError, ProviderFailure)) as wrong_grant:
            jobs.authorize_attempt(attempt, SimpleNamespace(authorize=lambda _: SimpleNamespace(attempt_id=attempt.id)))
        assert isinstance(wrong_grant.value, ProviderFailure)
        assert wrong_grant.value.problem.code is ErrorCode.AUTHORITY_MISSING

        unavailable = Problem.make(ErrorCode.ENGINE_NOT_INSTALLED, "Synthetic local failure")
        fallback = Fallback("local:previous", "openai:current", unavailable, CostEstimate(1, .2, .001))
        stored = store.record_fallbacks(attempt.id, (fallback,))
        assert stored.fallbacks == (fallback,)
        with pytest.raises(ProviderFailure, match="Fallback history cannot be replaced"):
            store.record_fallbacks(attempt.id, ())
        success = jobs.AttemptOutcome(Status(Processing.SUCCEEDED, ResultKind.SUCCESSFUL_EMPTY, ReferenceIntegrity.INTACT, ContextCurrency.CURRENT))
        terminal = store.record_outcome(attempt.id, success)
        assert store.record_outcome(attempt.id, success) == terminal
        with pytest.raises(ProviderFailure, match="already has a different outcome"):
            store.record_outcome(attempt.id, success, denied=True)
        with pytest.raises(ProviderFailure, match="Attempt is already terminal"):
            store.record_fallbacks(attempt.id, (fallback,))
        assert store.job_status(receipt.job_id).attempts == (terminal,)
    store.close()
    with pytest.raises(OSError):
        os.fstat(directory_fd)
    with pytest.raises((ValueError, ProviderFailure)) as refusal:
        store.has_job(receipt.job_id)
    assert type(refusal.value) is ValueError and str(refusal.value) == "job store is closed"


def test_custody_job_registration_is_idempotent_and_never_borrows_another_job(tmp_path):
    from dataclasses import replace

    from ai_transcribe import jobs
    from ai_transcribe.domain import Sha256

    left, right = tmp_path / "left", tmp_path / "right"
    left.symlink_to(left)
    right.symlink_to(right)
    assert jobs._same_custody_path(str(left), str(left))
    assert not jobs._same_custody_path(str(left), str(right))
    assert not jobs._same_custody_path(str(tmp_path / "not-left"), str(tmp_path / "not-right"))

    digest = Sha256.of(b"fixture")
    location = jobs.CustodyLocation(str(tmp_path / "hold"), digest, digest, OpaqueId.mint(IdKind.BUNDLE),
                                    OpaqueId.mint(IdKind.ACQUISITION))
    with pytest.raises(ValueError, match="requires an absolute bundle directory"):
        replace(location, bundle_dir="relative")
    with jobs.JobStore(tmp_path / "private") as store:
        job = store.submit(REQUEST).job_id
        store.register_custody(job, location)
        store.register_custody(job, location)
        assert store.custody_locations(job) == (location,)
        other_binding = jobs.CustodyLocations(OpaqueId.mint(IdKind.JOB), (location,)).to_bytes()
        with store._transaction() as connection:
            connection.execute("UPDATE metadata SET value=? WHERE name=?", (other_binding, f"custody:{job}"))
        with pytest.raises(ProviderFailure) as refusal:
            store.custody_locations(job)
        assert refusal.value.problem.code is ErrorCode.STORAGE_FAILURE


def test_private_default_directories_require_absolute_configured_roots(tmp_path, monkeypatch):
    from pathlib import Path
    from types import SimpleNamespace

    from ai_transcribe import custody, jobs

    home = tmp_path / "home"
    monkeypatch.setattr(Path, "home", lambda: home)
    claim = SimpleNamespace(id=OpaqueId.mint(IdKind.ACQUISITION))
    for variable, fallback, suffix, resolve_path in (
        ("XDG_STATE_HOME", home / ".local" / "state", Path("ai-transcribe/jobs"), jobs.default_job_directory),
        ("XDG_CACHE_HOME", home / ".cache", Path("ai-transcribe/custody") / str(claim.id),
         lambda: custody.staging_directory(claim)),
    ):
        with monkeypatch.context() as patch:
            for value in (None, "", "relative", str(tmp_path / "configured")):
                if value is None:
                    patch.delenv(variable, raising=False)
                else:
                    patch.setenv(variable, value)
                expected = tmp_path / "configured" if value == str(tmp_path / "configured") else fallback
                try:
                    path = resolve_path()
                except TypeError as error:
                    pytest.fail(f"An unset private root lost its default location: {error}")
                assert path == expected / suffix
