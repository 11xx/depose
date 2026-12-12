"""Private literal corrections on the serial native worker connection."""
import socket
from threading import Thread
from types import SimpleNamespace

import pytest

from depose import corrections, dictation, engine, intake_engine, intake_worker
from depose.corrections import CorrectionRule, CorrectionRules, LITERAL_TOKENIZER, LITERAL_UNICODE_POLICY
from depose.domain import IdKind, OpaqueId, Processing, ResultKind, Sha256, Status, TimingOrigin, Utterance
from depose.jobs import AttemptOutcome
from depose.pipeline import usage
from depose.surface import RunValues


def reading(*texts, verbatim=(), kind=ResultKind.NONEMPTY):
    rows = tuple(Utterance(OpaqueId.mint(IdKind.RECORD), text, None, None, TimingOrigin.UNTIMED, (), ())
                 for text in texts)
    units = {str(rows[index].id): {"verbatim_fragments": True, "window": "one"} for index in verbatim}
    header = SimpleNamespace(options={"verbatim_fragments": bool(units), "source_units": units})
    projection = SimpleNamespace(header=header, utterances=rows)
    return RunValues(AttemptOutcome(Status(Processing.SUCCEEDED, kind)), projection=projection,
                     projection_sha256=Sha256.of(b"projection"))


@pytest.fixture
def take(tmp_path, monkeypatch):
    path = tmp_path / "take"
    path.touch()
    request, policy, _ = dictation.resolve({}, None, source=str(path))
    rules = CorrectionRules((
        CorrectionRule("one", (), "strasse", "unicode-insensitive", "Way", "spelling", "apply"),
        CorrectionRule("two", (), "ave", "unicode-insensitive", "Avenue", "spelling", "apply"),
        CorrectionRule("three", (), "park", "unicode-insensitive", "Park", "spelling", "candidate"),
    ), tokenizer=LITERAL_TOKENIZER, unicode_policy=LITERAL_UNICODE_POLICY)
    request = request.with_dictionary((), rules)
    monkeypatch.setattr(intake_engine, "resolve", lambda *args, **kwargs: (request, policy, 0))
    return path, request


def test_private_worker_delivers_exact_edits_and_clears_stale_context(take, monkeypatch, capsys, caplog):
    path, _ = take
    replies = iter([reading("   🌿 Straße, ave  ", "  ", "Way", " STRASSE park `ave` "),
                    reading("Straße", kind=ResultKind.PARTIAL), reading("park"), reading("ave", "Straße")])
    monkeypatch.setattr(engine, "execute_private", lambda *args, **kwargs: next(replies))
    parent, child = socket.socketpair()

    def serve():
        with child, child.makefile("rwb") as stream:
            intake_worker.run(stream)

    def spawn(credentials):
        with parent:
            parent.settimeout(5)
            stream = parent.makefile("rwb")
        intake_worker._send(stream, credentials)
        return SimpleNamespace(stream=stream, process=SimpleNamespace(poll=lambda: None, wait=thread.join))

    thread = Thread(target=serve)
    thread.start()
    worker = intake_worker.RecordingEngine({}, spawn=spawn)
    try:
        assert worker.transcribe(path, lambda: None) == "🌿 Way, Avenue Way Way park `ave`"
        assert worker.last_edits == [
            {"before": "Straße", "after": "Way", "span": [2, 8], "output_span": [2, 5]},
            {"before": "ave", "after": "Avenue", "span": [10, 13], "output_span": [7, 13]},
            {"before": "STRASSE", "after": "Way", "span": [18, 25], "output_span": [18, 21]},
        ]
        timing = repr(worker.timing)
        with pytest.raises(intake_worker.WorkerError, match="partial"):
            worker.transcribe(path, lambda: None)
        assert worker.last_edits == []
        assert worker.transcribe(path, lambda: None) == "park"
        assert worker.last_edits == []
        assert worker.transcribe(path, lambda: None) == "Avenue Way"
        delivered = worker.last_edits
        worker.release()
        assert not worker.last_edits
        assert delivered == [
            {"before": "ave", "after": "Avenue", "span": [0, 3], "output_span": [0, 6]},
            {"before": "Straße", "after": "Way", "span": [4, 10], "output_span": [7, 10]},
        ]
    finally:
        worker.close()
    assert not thread.is_alive()
    with usage.read_ledger() as lines:
        receipts = list(lines)
    assert len(receipts) == 4
    observed = repr(receipts) + timing + repr(capsys.readouterr()) + caplog.text
    assert all(word not in observed for word in ("Straße", "STRASSE", "Way", "Avenue", "output_span"))


@pytest.mark.parametrize("surface", ["dictation", "serve", "replay", "run"])
def test_only_native_receives_verbatim_fragment_edits_outside_result(take, monkeypatch, surface):
    _, request = take
    values = reading("  🌿", "Straße", "  ave ", "  STRASSE ", verbatim=(0, 1, 2))
    monkeypatch.setattr(engine, "execute_private", lambda *args, **kwargs: values)
    trace = []
    result = engine.result(surface, engine.execute(request, surface=surface, _native_edits=trace))
    assert result.text == "  🌿Way  Avenue Way"
    assert "Straße" not in repr(result.to_dict()) and "output_span" not in repr(result.to_dict())
    assert trace == ([
        {"before": "Straße", "after": "Way", "span": [3, 9], "output_span": [3, 6]},
        {"before": "ave", "after": "Avenue", "span": [11, 14], "output_span": [8, 14]},
        {"before": "STRASSE", "after": "Way", "span": [15, 22], "output_span": [15, 18]},
    ] if surface == "dictation" else [])


def test_unusable_trace_does_not_cost_the_transcript(take, monkeypatch):
    path, _ = take
    monkeypatch.setattr(engine, "execute_private", lambda *args, **kwargs: reading("Straße"))
    correct = corrections.correct_text

    def malformed(*args, **kwargs):
        value = correct(*args, **kwargs)
        del value["edits"][0]["output_span"]
        return value

    monkeypatch.setattr(corrections, "correct_text", malformed)
    native = intake_engine.NativeEngine()
    try:
        assert native.transcribe(path, lambda: None) == "Way"
        assert native.last_edits == []
    finally:
        native.close()


@pytest.mark.parametrize("bad", [{"output_span": [1, 4]}, {"span": [0, 1]}, {"after": "Bad"},
                                 {"before": None}, {"rule_snapshot": {}}])
def test_unusable_optional_worker_data_is_ignored(monkeypatch, bad):
    edit = {"before": "Straße", "after": "Way", "span": [0, 6], "output_span": [0, 3]}
    worker = intake_worker.RecordingEngine({})
    monkeypatch.setattr(worker, "warm", lambda: SimpleNamespace(stream=None))
    monkeypatch.setattr(intake_worker, "_send", lambda *_: None)
    monkeypatch.setattr(intake_worker, "_receive", lambda _: {"text": "Way", "edits": [edit | bad]})
    assert worker.transcribe("take", lambda: None) == "Way"
    assert worker.last_edits == []


def test_legacy_corrections_return_text_without_a_teaching_trace(take, monkeypatch):
    _, request = take
    rule = CorrectionRule("one", (), "ave", "ascii-insensitive", "Avenue", "spelling", "apply")
    request = request.with_dictionary((), CorrectionRules((rule,)))
    monkeypatch.setattr(engine, "execute_private", lambda *args, **kwargs: reading("ave"))
    trace = []
    outcome = engine.execute(request, surface="dictation", _native_edits=trace)
    assert outcome.reading.text == "Avenue" and trace == []
