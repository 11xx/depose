import json
from dataclasses import replace
from pathlib import Path

import pytest

from ai_transcribe.convert import convert, read_projection, verify_conversion
from ai_transcribe.correct import correct
from ai_transcribe.corrections import SCHEMA, TOKENIZER, UNICODE_POLICY
from ai_transcribe.domain import ErrorCode, EvidenceManifest, EvidenceRecord, Processing, ProviderFailure, ResultKind, Utterance
from ai_transcribe.evidence import read_bytes, verify_bundle
from ai_transcribe.everyday import render
from ai_transcribe.provider import job_result, provide
from test_cohere_route import engine_worker, install
from test_media_stages import FakeTools
from test_provider_list import install_assets
from test_provider_surface import context, fake_worker
from test_region_pass import FakeAdapter, register
from test_regions import low, vocal

RULE = {"id": "whisper-spelling", "languages": [], "match": "whispr", "case_policy": "ascii-insensitive",
        "replacement": "Whisper", "reason": "literal spelling", "action": "apply"}


def rules(*items):
    return json.dumps({"schema": SCHEMA, "tokenizer": TOKENIZER, "unicode_policy": UNICODE_POLICY,
                       "rules": list(items)}).encode()


def tree(directory):
    return {str(p.relative_to(directory)): p.read_bytes() for p in sorted(directory.rglob("*")) if p.is_file()}


def worker_with(text=" whispr then", **options):
    return lambda *args, **kwargs: fake_worker(*args, text=text, **options, **kwargs)


def transcribe(context, tmp_path, *, worker=None, duration=121, adapter=None, install=True, **changes):
    request, policy, store = context
    if install:
        install_assets(policy, tmp_path, profile="cpu")
    request = replace(request, **changes)
    provide(request, store=store, policy=policy, runner=FakeTools(duration=duration),
            worker=worker or worker_with(), region_adapter=adapter)
    return Path(request.bundle_dir)


def offline(monkeypatch):
    """Fail on any socket, HTTP client, credential lookup or child process."""
    calls = []

    def refuse(*args, **kwargs):
        calls.append(args)
        raise AssertionError("corrections must not reach networks, credentials or processes")
    for target in ("socket.socket.connect", "socket.create_connection", "socket.getaddrinfo", "httpx.Client.send",
                   "subprocess.Popen", "ai_transcribe.auth.resolve_api_key", "ai_transcribe.auth.try_resolve_api_key",
                   "ai_transcribe.auth._read_authinfo", "ai_transcribe.auth._run_key_command",
                   "ai_transcribe.auth._lookup_secret_tool", "ai_transcribe.cloud.resolve_api_key",
                   "ai_transcribe.everyday.try_resolve_api_key", "ai_transcribe.provider._read_authinfo"):
        monkeypatch.setattr(target, refuse)
    return calls


def contribution(directory):
    """The bundle's own contribution: the latest in manifest order, as consumers select it."""
    manifest = EvidenceManifest.from_bytes(read_bytes(directory / "manifest.json"))
    return [r for r in (EvidenceRecord.from_bytes(read_bytes(directory / a.path)) for a in manifest.records)
            if r.kind == "contribution"][-1]


def transformation(directory):
    """The transformation record named by the bundle's own contribution, never an inherited one."""
    return EvidenceRecord.from_bytes(read_bytes(directory / contribution(directory).data["correction"]["transformation"]["path"]))


def utterances(directory, projection):
    return [row for row in read_projection(directory, projection)[1] if isinstance(row, Utterance)]


def test_correction_publishes_separate_projection_offline_and_leaves_source_bytes(context, tmp_path, monkeypatch):
    """A correction adds a contribution beside unchanged evidence; it never mutates the source or reaches out."""
    source = transcribe(context, tmp_path)
    before = tree(source)
    calls = offline(monkeypatch)
    result = correct(source, rules(RULE), store=context[2])
    assert result.status.processing is Processing.SUCCEEDED and not result.problems and not calls
    assert tree(source) == before
    destination = Path(result.data["bundle_dir"])
    assert verify_bundle(destination) == ()
    selected = contribution(destination)
    original, corrected = selected.data["projection"]["id"], selected.data["correction"]["projection"]["id"]
    assert result.data["projection_id"] == original and result.data["corrected_projection_id"] == corrected
    assert {u.text for u in utterances(destination, original)} == {" whispr then"}
    assert {u.text for u in utterances(destination, corrected)} == {" Whisper then"}
    assert str(read_projection(destination)[0].id) == original
    record = transformation(destination)
    document = read_bytes(destination / record.data["rules"]["document"]["path"])
    assert document == rules(RULE) and record.data["rules"]["snapshot"]["rules"][0]["id"] == RULE["id"]
    assert record.data["counts"]["edits"] == 2 and not record.data["no_op"]
    assert all(e["projection_sha256"] == selected.data["consumed"][0]["sha256"] for e in record.data["edits"])
    assert job_result(result.job_id, store=context[2]).data["corrected_projection_id"] == corrected


def test_timed_words_keep_ownership_order_speakers_timings_and_drop_text_confidence(context, tmp_path):
    """Only token text changes; corrected text names the transformation, not the recognizer, as its supplier."""
    source = transcribe(context, tmp_path)
    destination = Path(correct(source, rules(RULE), store=context[2]).data["bundle_dir"])
    selected = contribution(destination)
    before = utterances(destination, selected.data["projection"]["id"])
    after = utterances(destination, selected.data["correction"]["projection"]["id"])
    assert [u.id for u in after] == [u.id for u in before]
    for old, new in zip(before, after):
        assert (new.start, new.end, new.timing_origin, new.speaker, new.region_ids, new.labels) == (
            old.start, old.end, old.timing_origin, old.speaker, old.region_ids, old.labels)
        assert [(w.start, w.end, w.timing_origin) for w in new.words] == [(w.start, w.end, w.timing_origin) for w in old.words]
        assert [w.text for w in new.words] == [" Whisper then"]
    header = read_projection(destination, selected.data["correction"]["projection"]["id"])[0]
    units = EvidenceRecord.from_bytes(read_bytes(destination / header.options["layer_selection"]["path"])).data["units"]
    supplier = selected.data["correction"]["transformation"]
    assert all(u["text"] == supplier and [w["text"] for w in u["words"]] == [supplier] for u in units)
    assert all(u["timing"] != supplier and u["timing"]["path"] != header.options["correction"]["path"] for u in units)
    source_header = read_projection(destination, selected.data["projection"]["id"])[0]
    prior = EvidenceRecord.from_bytes(read_bytes(destination / source_header.options["layer_selection"]["path"])).data["units"]
    assert [u["timing"] for u in units] == [u["timing"] for u in prior]
    assert all(u["text"] != supplier for u in prior)


def test_protected_spans_are_left_alone(context, tmp_path):
    """URLs, paths and identifiers containing a rule's token keep their bytes in the corrected projection."""
    text = " see https://example.org/whispr and whispr_name then whispr"
    source = transcribe(context, tmp_path, worker=worker_with(text))
    destination = Path(correct(source, rules(RULE), store=context[2]).data["bundle_dir"])
    corrected = contribution(destination).data["correction"]["projection"]["id"]
    assert {u.text for u in utterances(destination, corrected)} == {
        " see https://example.org/whispr and whispr_name then Whisper"}


def test_second_application_changes_nothing(context, tmp_path):
    """Replaying the request reuses the job; the explicitly selected corrected projection is the one corrected, with no edit."""
    source = transcribe(context, tmp_path)
    store = context[2]
    first = correct(source, rules(RULE), store=store)
    destination = Path(first.data["bundle_dir"])
    published = tree(destination)
    again = correct(source, rules(RULE), store=store)
    assert again.job_id == first.job_id and tree(destination) == published
    corrected = contribution(destination).data["correction"]["projection"]["id"]
    second = correct(destination, rules(RULE), projection=corrected, store=store)
    replayed = Path(second.data["bundle_dir"])
    assert second.data["projection_id"] == contribution(replayed).data["projection"]["id"] == corrected
    assert transformation(replayed).data["projection"]["id"] == corrected
    assert transformation(replayed).data["edits"] == [] and transformation(replayed).data["no_op"]
    assert ([u.text for u in utterances(replayed, second.data["corrected_projection_id"])]
            == [u.text for u in utterances(destination, corrected)])
    cascade = rules(RULE, {**RULE, "id": "cascade", "match": "Whisper", "case_policy": "exact", "replacement": "Whisperer"})
    with pytest.raises(ProviderFailure) as refused:
        correct(source, cascade, store=store)
    assert (refused.value.problem.code, refused.value.problem.field) == (ErrorCode.INVALID_REQUEST, "rules")
    assert "idempotent" in refused.value.problem.message


@pytest.mark.parametrize("rule_set", [(), ({**RULE, "action": "candidate"},), ({**RULE, "languages": ["pt"]},)])
def test_empty_or_candidate_only_rules_publish_a_recorded_no_op(context, tmp_path, rule_set):
    """Rules that apply nothing still publish an attributed no-op whose corrected text equals its source."""
    source = transcribe(context, tmp_path)
    destination = Path(correct(source, rules(*rule_set), store=context[2]).data["bundle_dir"])
    record = transformation(destination)
    assert record.data["no_op"] and record.data["edits"] == []
    assert len(record.data["candidates"]) == (2 if rule_set else 0)
    selected = contribution(destination)
    assert ([u.text for u in utterances(destination, selected.data["correction"]["projection"]["id"])]
            == [u.text for u in utterances(destination, selected.data["projection"]["id"])])


def test_native_language_attributes_scoped_rules_but_hints_only_propose(context, tmp_path):
    """A recognizer's observed window language applies scoped rules; a supplied hint leaves them as candidates."""
    scoped = {**RULE, "languages": ["en"]}
    observed = transcribe(context, tmp_path)
    applied = transformation(Path(correct(observed, rules(scoped), store=context[2]).data["bundle_dir"]))
    assert applied.data["counts"]["edits"] == 2 and {u["language"] for u in applied.data["utterances"]} == {"en"}
    hinted = transcribe(context, tmp_path, install=False, languages=("en",), bundle_dir=str(tmp_path / "hinted"))
    proposed = transformation(Path(correct(hinted, rules(scoped), store=context[2]).data["bundle_dir"]))
    assert proposed.data["no_op"] and {c["candidate_reason"] for c in proposed.data["candidates"]} == {
        "matching-language-unattributed"}


def rewrite_rows(output_path, change):
    rows = [json.loads(line) for line in output_path.read_bytes().splitlines()]
    windows = [r["chunk"]["id"] for r in rows if r["record"] == "chunk-start"]
    output_path.write_bytes(b"".join(json.dumps(row).encode() + b"\n" for r in rows for row in change(r, windows)))


def silent_tail_worker(request_path, output_path, **kwargs):
    fake_worker(request_path, output_path, text=" whispr", **kwargs)
    rewrite_rows(output_path, lambda row, windows: () if row["record"] == "segment" and row["chunk"]["id"] != windows[0]
                 else (row,))
    return 0


def test_silent_and_gated_windows_are_complete(context, tmp_path):
    """Skipped non-vocal regions and completed windows without text do not block a correction."""
    request, policy, store = context
    register(policy, tmp_path)
    source = transcribe(context, tmp_path, worker=silent_tail_worker, duration=100,
                        adapter=FakeAdapter([vocal(5), low(100)]), region_mode="gate")
    result = correct(source, rules(RULE), store=store)
    assert result.status.processing is Processing.SUCCEEDED, result.problems
    record = transformation(Path(result.data["bundle_dir"]))
    accounting = record.data["completeness"]
    assert accounting["windows"] == 2 and accounting["skipped_non_vocal_regions"] == 1
    assert accounting["coverage"]["not-selected"] == 1 and accounting["coverage"]["transcribed-empty"] >= 1
    assert accounting["coverage"]["failed"] == accounting["coverage"]["not-attempted"] == 0
    assert record.data["counts"]["edits"] == 1


def truncated_source(context, tmp_path, monkeypatch):
    request, policy, store = context
    install(policy, tmp_path)
    request = replace(request, engine="cohere-transcribe", model="cohere-transcribe", profile="cpu", languages=("pt",))
    result = provide(request, store=store, policy=policy, runner=FakeTools(duration=61.25),
                     worker=engine_worker(policy, tmp_path, monkeypatch, [], failure="mixed-truncation"))
    assert (result.status.processing, result.status.result_kind) == (Processing.SUCCEEDED, ResultKind.PARTIAL)
    return Path(request.bundle_dir)


@pytest.mark.parametrize("window", ["failed", "truncated"])
def test_incomplete_selected_window_refuses_and_source_stays_readable(context, tmp_path, monkeypatch, window):
    """A failed, unattempted or truncated window refuses, even under succeeded processing, and creates nothing."""
    source = (truncated_source(context, tmp_path, monkeypatch) if window == "truncated"
              else transcribe(context, tmp_path, worker=worker_with(status="partial")))
    before = tree(source)
    store = context[2]
    with pytest.raises(ProviderFailure) as refused:
        correct(source, rules(RULE), store=store)
    problem = refused.value.problem
    assert problem.code is ErrorCode.INVALID_REQUEST and problem.field == "projection"
    assert {item["state"] for item in problem.recovery[0].arguments["incomplete"]} & {"failed", "not-attempted"}
    assert not (source.parent / "corrections").exists() and tree(source) == before
    assert verify_bundle(source) == ()
    output = tmp_path / "exports" / "transcript.md"
    convert(source, format="md", output=output)
    assert verify_conversion(source, output) == ()


def test_normalized_exports_replay_and_transcript_keeps_the_untransformed_selection(context, tmp_path):
    """Renders add normalized exports through ordinary converters; transcript.md stays untransformed."""
    source = transcribe(context, tmp_path)
    destination = Path(correct(source, rules(RULE), store=context[2]).data["bundle_dir"])
    selected = contribution(destination)
    output = tmp_path / "out"
    render(destination, output)
    assert "whispr then" in (output / "transcript.md").read_text()
    assert "Whisper then" in (output / "transcript.normalized.md").read_text()
    assert "Whisper then" in (output / "segments.normalized.jsonl").read_text()
    for name in ("transcript.md", "transcript.normalized.md", "segments.normalized.jsonl"):
        assert verify_conversion(destination, output / name) == ()
    descriptor = json.loads((output / "transcript.normalized.md.conversion.json").read_text())
    assert descriptor["source"]["projection_id"] == selected.data["correction"]["projection"]["id"]
    rendered = tree(output)
    replay = tmp_path / "replay"
    render(destination, replay)
    assert {name: body for name, body in tree(replay).items() if "normalized" in name} == {
        name: body for name, body in rendered.items() if "normalized" in name}
    explicit = tmp_path / "explicit" / "transcript.md"
    convert(destination, projection=selected.data["correction"]["projection"]["id"], format="md", output=explicit)
    assert explicit.read_bytes() == (output / "transcript.normalized.md").read_bytes()


def test_sibling_corrections_keep_their_own_exports_in_one_render_directory(context, tmp_path):
    """Sibling corrections rendered into the shared `corrections/rendered/` each keep distinct per-route and
    normalized exports and their index ownership; a suffix shared by siblings lets the last overwrite the rest."""
    from ai_transcribe.everyday import render_only
    source = transcribe(context, tmp_path)
    words = ("Whisper", "Whispers", "Whisperer")
    bundles = [Path(correct(source, rules({**RULE, "replacement": word}), store=context[2]).data["bundle_dir"])
               for word in words]
    for bundle in bundles:
        assert render_only(str(bundle), output_dir=None) == 0
    directory = bundles[0].parent / "rendered"
    sources = json.loads((directory / "exports.json").read_text())["sources"]
    owned = [{name for name, handle in sources.items() if handle == str(bundle)} for bundle in bundles]
    assert {"transcript.md", "transcript.normalized.md"} <= owned[0]
    for word, bundle, names in zip(words, bundles, owned):
        normalized = [name for name in names if name.startswith("transcript") and name.endswith(".normalized.md")]
        per_route = [name for name in names if name.startswith("transcript-") and name.endswith(".md")
                     and not name.endswith(".normalized.md")]
        assert len(normalized) == len(per_route) == 1
        assert f"{word} then" in (directory / normalized[0]).read_text()
        for name in (*normalized, *per_route):
            assert verify_conversion(bundle, directory / name) == ()
    assert len({name for names in owned for name in names}) == sum(map(len, owned))


def test_cli_correct_prints_handles_offline_and_refuses_invalid_rules(context, tmp_path, monkeypatch, capsys):
    """The command publishes through the provider envelope; render-only adds normalized exports."""
    from ai_transcribe.cli import main
    source = transcribe(context, tmp_path)
    document = tmp_path / "rules.json"
    document.write_bytes(rules(RULE))
    invalid = tmp_path / "invalid.json"
    invalid.write_bytes(rules({**RULE, "match": "two words"}))
    calls = offline(monkeypatch)
    assert main(["correct", str(source), "--rules", str(document), "--json"]) == 0
    envelope = json.loads(capsys.readouterr().out)
    assert envelope["operation"] == "correct" and envelope["data"]["corrected_projection_id"] and not calls
    destination = Path(envelope["data"]["bundle_dir"])
    assert main(["--render-only", str(destination)]) == 0
    rendered = Path(capsys.readouterr().out.strip()).parent
    assert "Whisper then" in (rendered / "transcript.normalized.md").read_text()
    assert "whispr then" in (rendered / "transcript.md").read_text()
    for path in (invalid, tmp_path / "absent.json"):
        assert main(["correct", str(source), "--rules", str(path)]) == 2
        problem = json.loads(capsys.readouterr().out)["problems"][0]
        assert (problem["code"], problem["field"]) == ("invalid-request", "rules")
