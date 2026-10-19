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
    JobStore, LocalDispatchAuthority, default_job_directory,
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
