"""Personal terms and corrections at the command, upload and verified-read boundaries."""
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import pytest

from depose import catalog, cli, commands, dictionary, engine, voice_dictionary
from depose.cloud import HTTPResponse
from depose.evidence import read_bytes
from depose.setups import resolve
from depose.settings import settings_path
from depose.surface import run, submit
from support.catalog import OPENAI_GPT_TRANSCRIBE, OPENROUTER_MAI_2
from support.cloud import TransportTools
from support.media_stages import FakeTools

DIRECT = "openai:gpt-transcribe"
RELAY = "openrouter:microsoft/mai-transcribe-2"
TERM = "Flarbium"
ORIGINAL = "Florbium and Flerbium next to `Florbium`."
CORRECTED = "Flarbium and Flerbium next to `Florbium`."


def setup(name, *recipients):
    path = settings_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as stream:
        stream.write(f"[setups.{name}.dictionary]\nrecipients = {json.dumps(recipients)}\n")


def entry_point(monkeypatch, context, transport, *, duration=2, runner=TransportTools, **options):
    request, policy, store = context
    original = commands.run_command
    monkeypatch.setattr(commands, "run_command", lambda argv: original(
        argv, store=store, policy=policy, runner=runner(duration=duration), http_transport=transport, **options))
    return request["source.location"]


def dictionary_entry(*options):
    assert cli.main(["dictionary", "add", TERM, *options]) == 0


def test_help_list_and_atomic_mutations(capsys, monkeypatch):
    """Bare help discloses no entries; concurrent additions and a refused update preserve the whole file."""
    assert cli.main(["dictionary"]) == 0
    assert "{list,check,add,remove,amend,share}" in capsys.readouterr().out
    dictionary_entry("--unambiguous", "Florbium")
    path = dictionary.dictionary_path()
    assert path.stat().st_mode & 0o777 == 0o600
    assert cli.main(["dictionary"]) == 0
    assert TERM not in capsys.readouterr().out
    before = path.read_bytes()

    def interrupted(*args, **kwargs):
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr("depose._durability.os.replace", interrupted)
        assert cli.main(["dictionary", "add", "Interruptedword"]) == 130
    assert path.read_bytes() == before
    assert not list(path.parent.glob("*.partial"))
    assert cli.main(["dictionary", "add", "Florbium", "--unambiguous", "Otherword"]) == 2
    assert path.read_bytes() == before
    with ThreadPoolExecutor(2) as pool:
        assert list(pool.map(lambda term: cli.main(["dictionary", "add", term]), ("Exampleone", "Exampletwo"))) == [0, 0]
    assert cli.main(["dictionary", "remove", "Exampleone"]) == 0
    capsys.readouterr()
    assert cli.main(["dictionary", "list"]) == 0
    assert [entry["term"] for entry in json.loads(capsys.readouterr().out)["entries"]] == ["Exampletwo", TERM]
    assert cli.main(["dictionary", "check"]) == 0
    assert "2 entries" in capsys.readouterr().out
    path.chmod(0o644)
    assert cli.main(["dictionary", "check"]) == 2
    assert TERM not in capsys.readouterr().err


@pytest.mark.parametrize(
    "setup_name,hint,observed,retention,expected_hint,expected_edit", [
        ("fixture", "en", "en", "none", True, True),
        ("fixture", "pt", "pt", "receipt", False, False),
        ("fixture", "en", "pt", "none", True, False),
        ("fixture", "en", None, "none", True, False),
        ("fixture", None, "en", "none", False, True),
        ("cli", "en", "en", "none", False, False),
    ])
@pytest.mark.landing_cases("fixture-en-en-none-True-True", "fixture-pt-pt-receipt-False-False")
def test_simple_text_and_wire_scopes(context, monkeypatch, capsys, isolated_process,
                                     setup_name, hint, observed, retention, expected_hint, expected_edit):
    """The actual keyword parts are additive and scoped; returned segments match corrected text."""
    setup("fixture", DIRECT)
    dictionary_entry("--setup", "fixture", "--language", "en", "--unambiguous", "Florbium", "--mishearing", "Flerbium")
    bodies = []

    def transport(payload):
        bodies.append(payload.body)
        return HTTPResponse(200, json.dumps({"text": ORIGINAL, "language": observed}).encode())

    source = entry_point(monkeypatch, context, transport)
    args = ["run", source, "--setup", setup_name, "--model", DIRECT, "--retention", retention, "--keyword", "Oneoffium", "--json"]
    if hint:
        args.extend(("--language", hint))
    assert cli.main(args) == 0
    result = json.loads(capsys.readouterr().out)
    body, = bodies
    assert b'name="keywords[]"\r\n\r\nOneoffium\r\n' in body
    assert (b'name="keywords[]"\r\n\r\nFlarbium\r\n' in body) is expected_hint
    assert b"Florbium" not in body and b"Flerbium" not in body
    assert result["text"] == result["segments"][0]["text"] == (CORRECTED if expected_edit else ORIGINAL)
    files = list((isolated_process.root / "state").rglob("*.*"))
    if retention == "receipt":
        ledger, = files
        assert all(value not in ledger.read_text() for value in (TERM, "Oneoffium", "Florbium"))
    else:
        assert files == []
    assert not list((isolated_process.root / "tmp").iterdir())


def test_evidence_readings_correction_and_cache(context, monkeypatch, capsys, tmp_path):
    """A second route receives no personal bytes; original and corrected projections verify independently."""
    setup("evidence", DIRECT)
    dictionary_entry("--language", "en", "--unambiguous", "Florbium", "--mishearing", "Flerbium")
    voice_dictionary.apply(voice_dictionary.snapshot()[0], [
        dict(term="Privatevoice", a=["Personalphrase"], r=["Privatecandidate"], notes=True)])
    bodies = []

    def transport(payload):
        bodies.append((payload.backend, payload.body))
        text = ORIGINAL if payload.backend == "openai" else "Second reading"
        return HTTPResponse(200, json.dumps({"text": text, "language": "en"}).encode())

    source = entry_point(monkeypatch, context, transport)
    args = ["run", source, "--setup", "evidence", "--model", DIRECT, "--readings", RELAY,
            "--language", "en", "--output-dir", str(tmp_path / "exports"), "--json"]
    assert cli.main(args) == 0
    result = json.loads(capsys.readouterr().out)
    assert [(route, TERM.encode() in body) for route, body in bodies] == [("openai", True), ("openrouter", False)]
    assert result["text"] == result["segments"][0]["text"] == ORIGINAL
    correction = result["dictionary_correction"]
    assert correction["state"] == "succeeded"

    def read_evidence(verb, handle, *words):
        assert cli.main(["evidence", verb, handle["path"], *words, "--manifest-sha256", handle["manifest_sha256"]]) == 0
        return capsys.readouterr().out

    original = json.loads(read_evidence("view", result["bundle"]))
    first, second = original["readings"]
    assert first["utterances"][0]["text"] == ORIGINAL
    assert second["utterances"][0]["text"] == "Second reading"
    witness = read_evidence("read", result["bundle"], first["member"]["path"])
    comparison = json.loads(read_evidence("view", correction["bundle"]))
    edited = next(r for r in comparison["readings"] if r["id"] == correction["projection_id"])
    assert edited["utterances"][0]["text"] == CORRECTED
    assert comparison["primary_reading_id"] == original["primary_reading_id"]
    assert edited["contribution"]["source"]["manifest_sha256"] == result["bundle"]["manifest_sha256"]
    transformation = edited["contribution"]["correction"]["transformation"]["path"]
    data = json.loads(read_evidence("read", correction["bundle"], transformation))["data"]
    for private in ("Privatevoice", "Personalphrase", "Privatecandidate"):
        assert private not in json.dumps(data)
        assert all(private.encode() not in body for _, body in bodies)
    assert data["projection"]["sha256"] == first["member"]["sha256"]
    assert [edit["after"] for edit in data["edits"]] == [TERM]
    assert [item["before"] for item in data["candidates"]] == ["Flerbium"]
    assert data["rules"]["rules_sha256"]
    assert read_evidence("read", result["bundle"], first["member"]["path"]) == witness

    assert cli.main(["dictionary", "remove", TERM]) == 0
    dictionary_entry("--language", "en", "--unambiguous", "Flerbium")
    assert cli.main(args) == 0
    reused = json.loads(capsys.readouterr().out)
    assert reused["reused"] and reused["bundle"] == result["bundle"] and len(bodies) == 2
    assert reused["dictionary_correction"]["bundle"] != correction["bundle"]

    assert cli.main(["evidence", "correct", result["bundle"]["path"], "--dictionary",
                     "--bundle-dir", str(tmp_path / "manual-correction"), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["data"]["corrected_projection_id"]
    assert len(bodies) == 2

    assert cli.main(["dictionary", "add", "Freshword"]) == 0
    assert cli.main(args) == 0
    fresh = json.loads(capsys.readouterr().out)
    assert not fresh["reused"] and fresh["bundle"] != result["bundle"]
    assert [(route, b"Freshword" in body) for route, body in bodies[2:]] == [("openai", True), ("openrouter", False)]


def test_retry_and_continuation_reselect_recipients(context, monkeypatch, capsys, mocked_wait):
    """A retry on the relay cannot carry terms authorized for the direct continuation."""
    rows = (OPENROUTER_MAI_2, OPENAI_GPT_TRANSCRIBE)
    monkeypatch.setattr(catalog, "PRESETS", {**catalog.PRESETS,
        "balanced": replace(catalog.PRESETS["balanced"], candidates=rows)})
    setup("cli", RELAY, DIRECT)
    dictionary_entry()
    sent = []

    def transport(payload):
        sent.append((payload.backend, TERM.encode() in payload.body))
        if len(sent) > 1 and payload.backend == "openrouter":
            return HTTPResponse(429, b'{"error":{}}', headers={"retry-after": "1"})
        return HTTPResponse(200, b'{"text":"Example"}')

    source = entry_point(monkeypatch, context, transport, duration=120, runner=FakeTools)
    assert cli.main(["run", source, "--retention", "none", "--prefer", "cloud", "--no-fallback",
                     "--set", "cloud.retry_rate_limit_max_attempts=2", "--set", "cloud.pacing_max_interval_seconds=0",
                     "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "succeeded"
    assert sent == [("openrouter", False)] * 4 + [("openai", True)]


def test_notes_and_old_pending_job(context, monkeypatch, capsys, isolated_process):
    """Tray's notes setup corrects locally on the relay; an old job never reads today's personal hints."""
    request, policy, store = context
    archived = request.with_values({"routing.model": DIRECT})
    submission = submit(archived, store=store)
    assert "dictionary_terms" not in store.job_status(submission.job_id).submission.request["request"]["hints"]
    setup("notes", RELAY)
    setup("cli", DIRECT)
    dictionary_entry("--unambiguous", "Florbium")
    sent = []

    def transport(payload):
        sent.append((payload.backend, TERM.encode() in payload.body))
        return HTTPResponse(200, json.dumps({"text": ORIGINAL, "language": "en"}).encode())

    with settings_path().open("a") as stream:
        stream.write('[setups.notes.regions]\nmode = "off"\n')
    source = entry_point(monkeypatch, context, transport)
    assert cli.main(["run", source, "--setup", "notes", "--model", RELAY, "--json"]) == 0
    notes = json.loads(capsys.readouterr().out)
    assert notes["bundle"] is None and notes["text"] == CORRECTED
    ledger = isolated_process.root / "state/depose/usage.jsonl"
    assert TERM not in ledger.read_text()
    result = run(submission.job_id, store=store, policy=policy, runner=TransportTools(duration=2), http_transport=transport)
    assert result.data["manifest_sha256"]
    assert engine.recorded_request(Path(result.data["bundle_dir"])) == archived
    assert sent == [("openrouter", False), ("openai", False)]
    assert TERM in dictionary.dictionary_path().read_text()


def test_prompt_contract_and_exact_permission(context, monkeypatch, capsys):
    """A priced direct prompt can carry hints, while another direct model stays outside the policy."""
    setup("cli", "openai:example-mini", DIRECT)
    dictionary_entry("--recipient", "openai:example-mini")
    sent = []

    def transport(payload):
        sent.append(payload.body)
        return HTTPResponse(200, b'{"text":"Example"}')

    source = entry_point(monkeypatch, context, transport)
    args = ["run", source, "--retention", "none", "--prompt", "Caller wording", "--model"]
    assert cli.main([*args, "openai:example-mini"]) == 0
    assert cli.main([*args, DIRECT, "--readings", "openai:example-mini"]) == 0
    assert cli.main([*args, "openai:example-mini", "--max-cost", "0"]) == 4
    capsys.readouterr()
    assert len(sent) == 3
    assert b'Caller wording\n\nExpected vocabulary: ["Flarbium"]' in sent[0]
    assert b'name="prompt"\r\n\r\nCaller wording\r\n' in sent[1] and TERM.encode() not in sent[1]
    assert b"Flarbium" in sent[2]
    scoped = resolve(setup="cli", call={"source.location": source, "routing.model": DIRECT})
    assert scoped["hints.dictionary_terms"] == ()


def test_original_bundle_bytes_stay_bound(context, monkeypatch, capsys):
    """A notes setup receiving no qualifying hint still makes an independently readable correction."""
    request, _, _ = context
    setup("evidence", RELAY)
    dictionary_entry("--unambiguous", "Florbium")
    source = entry_point(monkeypatch, context, lambda _: HTTPResponse(200, json.dumps({"text": ORIGINAL}).encode()))
    path = Path(request["output.bundle_dir"])
    assert cli.main(["run", source, "--setup", "evidence", "--model", RELAY, "--bundle-dir", str(path), "--json"]) == 0
    original = json.loads(capsys.readouterr().out)
    expected = original["bundle"]["manifest_sha256"]
    correction = original["dictionary_correction"]
    assert read_bytes(path / "manifest.json") != read_bytes(Path(correction["bundle"]["path"]) / "manifest.json")
    assert cli.main(["evidence", "verify", str(path), "--manifest-sha256", expected]) == 0


def test_literal_corrections_use_observed_language_at_cli(context, monkeypatch, capsys):
    """A CLI reading applies bounded phrases and accents in its observed language, with numeric candidates only."""
    for term, flag, alias, language in (
        ("Sevenfold", "--mishearing", "7", "pt"),
        ("Foldmark", "--unambiguous", "fold mark", "pt"),
        ("Café", "--unambiguous", "cafê", "pt"),
        ("Feldan", "--unambiguous", "felden", "en"),
        ("Faldan", "--unambiguous", "felden", "pt"),
    ):
        assert cli.main(["dictionary", "add", term, "--setup", "notes", "--language", language, flag, alias]) == 0
    assert cli.main(["dictionary", "add", "Otherfold", "--unambiguous", "FOLD MARK"]) == 2
    assert cli.main(["dictionary", "add", "cafê", "--language", "pt", "--unambiguous", "Café"]) == 2
    assert cli.main(["dictionary", "check"]) == 0
    with settings_path().open("a") as stream:
        stream.write('[setups.notes.regions]\nmode = "off"\n')
    original = "7, fold mark! “CAFÊ”, felden; unfold mark, cafê\u0301, https://site.invalid/cafê, `fold mark`."
    replies = iter(("pt", "en", None))
    source = entry_point(monkeypatch, context,
        lambda _: HTTPResponse(200, json.dumps({"text": original, "language": next(replies)}).encode()))
    for expected in (
        original.replace("fold mark!", "Foldmark!").replace("CAFÊ", "Café").replace("felden", "Faldan"),
        original.replace("felden", "Feldan"),
        original,
    ):
        capsys.readouterr()
        assert cli.main(["run", source, "--setup", "notes", "--model", RELAY,
                         "--retention", "none", "--language", "pt", "--json"]) == 0
        result = json.loads(capsys.readouterr().out)
        assert result["text"] == result["segments"][0]["text"] == expected


def test_helper_edits_are_local_even_with_eligible_recipient(context, monkeypatch, capsys):
    setup("dictation", DIRECT)
    rows = tuple(replace(row, zdr=True) if row == OPENAI_GPT_TRANSCRIBE else row
                 for row in catalog.cloud_candidates())
    monkeypatch.setattr(catalog, "cloud_candidates", lambda: rows)
    dictionary_entry("--setup", "dictation")
    voice_dictionary.apply(voice_dictionary.snapshot()[0], [
        dict(term="Privateword", a=["Alwaysphrase"], r=["Reviewphrase"], notes=False),
        dict(term="Reviewword", a=[], r=["Candidatephrase"], notes=True)])
    bodies = []

    def transport(payload):
        bodies.append(payload.body)
        return HTTPResponse(200, b'{"text":"Alwaysphrase Reviewphrase Candidatephrase"}')

    source = entry_point(monkeypatch, context, transport)
    assert cli.main(["run", source, "--setup", "dictation", "--model", DIRECT, "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["text"] == "Privateword Reviewphrase Candidatephrase"
    body, = bodies
    assert TERM.encode() in body
    assert all(word not in body for word in (
        b"Privateword", b"Alwaysphrase", b"Reviewphrase", b"Reviewword", b"Candidatephrase"))
