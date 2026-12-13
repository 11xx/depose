"""Voice editing is local, scope-bound and atomic across all dictionary writers."""
from concurrent.futures import ThreadPoolExecutor
import json
from threading import Barrier

import pytest

from depose import cli, dictionary as d, settings, setups, voice_dictionary as voice
from depose.domain import ProviderFailure


def edit(term="Foldmark", a=("Folder 10",), r=(), notes=False, **options):
    return dict(term=term, a=list(a), r=list(r), notes=notes, **options)


def command(*args):
    return cli.main(["dictionary", *args])


def test_legacy_narrow_append_and_stale_recreation(capsys):
    args = ("add", "Foldmark", "--mishearing", "Folde 10", "--unambiguous", "Folder 10")
    assert command(*args) == 0
    original = d.dictionary_path().read_bytes()
    assert d.read().schema == d.SCHEMA and b'"hints"' not in original
    assert command("check") == 0
    output = capsys.readouterr().out
    assert "including cli and evidence" in output and "Foldmark" not in output
    before, rows = voice.snapshot()
    assert rows == [edit(notes=True, r=["Folde 10"], **{"global": True})]
    with pytest.raises(ValueError, match="narrow"):
        voice.apply(before, [edit(a=["folmark"])])
    assert d.dictionary_path().read_bytes() == original
    assert command("remove", "Foldmark") == command(*args) == 0
    assert d.dictionary_path().read_bytes() == original
    change = edit(a=["folmark"], narrow=True)
    with pytest.raises(ValueError, match="changed"):
        voice.apply(before, [change])
    after = voice.apply(voice.snapshot()[0], [change])
    assert voice.snapshot() == (after, [edit(a=["Folder 10", "folmark"], r=["Folde 10"], **{"global": False})])
    assert not d.read().for_setup("evidence") and not d.read().for_setup("notes")
    assert [e.hints for e in d.read().for_setup("dictation")] == [True, False]
    assert command("add", "Other") == 0
    with pytest.raises(ValueError, match="changed"):
        voice.apply(after, [edit(a=[], replace=True)])
    assert command("remove", "Foldmark") == 0
    assert [e.term for e in d.read().entries] == ["Other"]


def test_shared_spelling_independent_grants_and_policy():
    assert command("add", "Foldmark", "--setup", "evidence", "--unambiguous", "Old word") == 0
    legacy = d.read()
    assert d.Dictionary.from_bytes(legacy.to_bytes()) == legacy
    def evidence():
        request = setups.resolve(setup="evidence", call={"source.location": "test.ogg"})
        return request.dictionary_rules.to_bytes(), setups.policy_digest(request), request.digest()

    baseline = evidence()
    revision, rows = voice.snapshot()
    assert rows == []
    revision = voice.apply(revision, [edit()])
    assert d.read().schema == d.GRANTS_SCHEMA and evidence() == baseline
    revision = voice.apply(revision, [edit(a=["Second"], notes=True)])
    assert [r.match for r in d.correction_rules("notes").rules] == ["Second"]
    assert [r.match for r in d.correction_rules("dictation").rules] == ["Folder 10", "Second"]
    with pytest.raises(ValueError, match="scopes"):
        voice.apply(revision, [edit(a=[], replace=True)])
    assert evidence() == baseline
    assert command("amend", "Foldmark", "--for-setup", "notes", "--mishearing", "Other") == 0
    assert evidence() == baseline
    assert command("amend", "Foldmark", "--mishearing", "Third") == 2


def test_replace_demote_does_not_expand_prior_hint_grant():
    assert command("add", "Foldmark", "--setup", "dictation", "--recipient", "openai:gpt-transcribe",
                   "--unambiguous", "Folder 10") == 0
    change = edit(a=[], r=["Folder 10"], replace=True, notes=True)
    assert voice.preview("FOLDER 10", change) == "FOLDER 10"
    after = voice.apply(voice.snapshot()[0], [change])
    assert [e.hints for e in d.read().for_setup("notes")] == [False]
    assert d.read().entries[0].recipients == ("openai:gpt-transcribe",)
    assert [r.action for r in d.correction_rules("dictation").rules] == ["candidate"]
    assert voice.apply(after, [edit(a=[], replace=True)]) != after
    assert not d.correction_rules("dictation").rules
    assert not d.correction_rules("notes").rules
    assert d.read().entries[0].recipients == ("openai:gpt-transcribe",)


def test_preview_matches_real_rules_and_never_writes():
    proposed = edit(a=["Straße"], r=["Other"])
    assert voice.preview("STRASSE Straße! xstraße Other `Straße` a/Straße", proposed) == (
        "Foldmark Foldmark! xstraße Other `Straße` a/Straße")
    assert not d.dictionary_path().exists()
    assert command("add", "Road", "--setup", "dictation", "--unambiguous", "this street") == 0
    assert voice.preview("this street", edit(a=["street"])) == "this street"
    with pytest.raises(ValueError, match="overlapping"):
        voice.preview("this street", edit(a=["THIS STREET"]))
    assert command("add", "Folder", "--language", "pt", "--setup", "dictation",
                   "--unambiguous", "fold") == 0
    assert voice.preview("fold", proposed) == "fold"


def test_atomic_batch_failure_conflicts_and_concurrent_writers(monkeypatch):
    revision = voice.apply(voice.snapshot()[0], [edit()])
    before = d.dictionary_path().read_bytes()
    for bad in (edit("Third", ["FOLDER 10"]),
                edit("Third", ["FOURTH"], ["fourth"]), edit("Third", [""]), edit("Folder 10", ["Third"]),
                edit("Third", notes=1), edit("Third", ["Other"], narrow="yes"), {}, None):
        with pytest.raises(ValueError):
            voice.apply(revision, [edit("Second", ["Another"]), bad])
        assert d.dictionary_path().read_bytes() == before
    # Append-first deduplicates case-insensitive duplicates on the same term cleanly.
    deduped = voice.apply(revision, [edit("Foldmark", ["FOLDER 10", "folder 10", "Folmark", "FOLMARK"])])
    assert voice.snapshot()[1][0]["a"] == ["Folder 10", "Folmark"]
    # Re-appending already-covered phrases is an idempotent no-op.
    assert voice.apply(deduped, [edit("Foldmark", ["folder 10"])]) == deduped
    revision = deduped
    before = d.dictionary_path().read_bytes()
    with monkeypatch.context() as patch:
        def fail(*args, **kwargs):
            raise OSError("Not public")

        patch.setattr(d.disk.os, "replace", fail)
        with pytest.raises(ValueError, match="private dictionary"):
            voice.apply(revision, [edit("Another", ["Different"])])
        assert d.dictionary_path().read_bytes() == before
        assert not list(d.dictionary_path().parent.glob("*.partial"))
    barrier = Barrier(2)

    def writer(term):
        barrier.wait(timeout=2)
        try:
            return voice.apply(revision, [edit(term, ["a phrase"])])
        except ValueError as error:
            assert "changed" in str(error)
            return None

    with ThreadPoolExecutor(2) as pool:
        results = list(pool.map(writer, ("Second", "Third")))
    assert results.count(None) == 1 and voice.snapshot()[0] in results
    assert len(d.read().entries) == 2


def test_cli_amend_drop_scope_conflict_and_share(capsys):
    assert command("add", "Foldmark", "--unambiguous", "Folder 10") == 0
    assert command("amend", "Foldmark", "--setup", "dictation", "--setup", "notes",
                   "--unambiguous", "folmark", "--drop", "folder 10", "--mishearing", "Folder 10") == 0
    assert d.read().schema == d.SCHEMA
    assert not d.read().for_setup("evidence")
    assert d.read().entries[0].unambiguous == ("folmark",)
    assert d.read().entries[0].mishearings == ("Folder 10",)
    before = d.dictionary_path().read_bytes()
    # Case-insensitive duplicates on the same term deduplicate cleanly in both add and amend.
    assert command("amend", "Foldmark", "--unambiguous", "Folmark") == 0
    assert d.dictionary_path().read_bytes() == before
    assert command("add", "Foldmark", "--setup", "dictation", "--setup", "notes",
                   "--unambiguous", "foldy", "--unambiguous", "FOLDY", "--unambiguous", "Folmark") == 0
    assert d.read().entries[0].unambiguous == ("folmark", "foldy")
    before = d.dictionary_path().read_bytes()
    assert command("amend", "Foldmark", "--mishearing", "Folmark") == 2
    assert "conflicting actions" in capsys.readouterr().err
    assert command("amend", "Foldmark", "--drop", "absent") == 2
    assert d.dictionary_path().read_bytes() == before
    assert command("share", "Foldmark", "--setup", "evidence") == 0
    assert command("share", "Foldmark", "--setup", "cli", "--recipient", "openai:gpt-transcribe") == 0
    assert not d.correction_rules("cli").rules and not d.correction_rules("evidence").rules
    assert d.read().for_setup("cli")[0].hints and not d.read().for_setup("evidence")[0].hints
    assert command("list") == 0
    assert len(json.loads(capsys.readouterr().out)["entries"]) == 3


def test_voice_enrollment_is_explicit_and_revision_bound():
    config = settings.settings_path()
    config.parent.mkdir(parents=True, exist_ok=True)
    existing = voice.apply(voice.snapshot()[0], [edit()])
    for bad in ('["missing"]', '["notes"]', '["evidence"]', '["custom", "custom"]', '"custom"', '["remote"]'):
        config.write_text(f'[dictation]\nvoice_setups = {bad}\n[setups.custom.routing]\nbackend = "local"\n'
                          '[setups.remote.routing]\nbackend = "openai"\n')
        with pytest.raises(ProviderFailure):
            settings.read()
    config.write_text('[dictation]\nvoice_setups = ["custom"]\n[setups.custom.routing]\nbackend = "local"\n')
    assert voice.voice_setups() == ("dictation", "custom")
    with pytest.raises(ValueError, match="setups changed"):
        voice.apply(existing, [edit("Fresh", ["old"])])
    voice.apply(voice.snapshot()[0], [edit("Fresh", ["old"], notes=True)])
    assert [e.term for e in d.read().for_setup("custom")] == ["Fresh"]
    assert [e.term for e in d.read().for_setup("notes")] == ["Fresh"]
    assert not d.read().for_setup(None)


def test_version_two_requires_explicit_hint_permissions_and_keeps_failed_reads_private():
    revision = voice.apply(voice.snapshot()[0], [edit()])
    path = d.dictionary_path()
    saved = json.loads(path.read_text())
    assert saved["schema"] == d.GRANTS_SCHEMA
    assert saved["entries"][0]["hints"] is False
    assert path.stat().st_mode & 0o777 == 0o600
    for change in ({"hints": None}, {"hints": 0}, {"recipients": ["openai:gpt-transcribe"]}):
        damaged = dict(saved, entries=[saved["entries"][0] | change])
        path.write_text(json.dumps(damaged))
        with pytest.raises(ValueError, match="private dictionary"):
            voice.apply(revision, [edit(a=["new"])])
        assert json.loads(path.read_text()) == damaged
    del saved["entries"][0]["hints"]
    path.write_text(json.dumps(saved))
    with pytest.raises(ValueError, match="private dictionary"):
        voice.snapshot()


def test_cli_selects_one_grant_of_a_shared_term_and_preserves_hint_limits():
    assert command("add", "Foldmark", "--setup", "dictation", "--recipient", "openai:gpt-transcribe") == 0
    voice.apply(voice.snapshot()[0], [edit()])
    assert command("amend", "Foldmark", "--for-rule", "folder 10", "--mishearing", "Other") == 0
    assert command("amend", "Foldmark", "--spelling-only", "--setup", "notes") == 2
    assert command("amend", "Foldmark", "--spelling-only", "--recipient", "openai:example-mini") == 0
    spelling, local = d.read().entries
    assert spelling.recipients == ("openai:example-mini",) and not spelling.mishearings
    assert local.hints is False and local.mishearings == ("Other",)
