import pytest
from depose.domain import Processing
from support.hold_deposit import HoldCLI
from support.hold_deposit import transcribe
import copy
import json
from dataclasses import replace
from pathlib import Path
from depose.custody import deposit_bundle, resolve_source
from depose.domain import ProviderFailure, Sha256
from depose.everyday import _records
from depose.evidence import read_bytes, verify_bundle
from depose.provider import provide
from depose.settings import settings_path
from support.media_stages import FakeTools
from support.hold_deposit import ARCHIVE_ID
from support.hold_deposit import custody_record


@pytest.mark.landing_cases("schema", "ok", "locator", "corrupt", "duplicate-json")
@pytest.mark.parametrize("kind", ["schema", "ok", "issues", "holdings", "locator", "corrupt", "duplicate-json", "conflict"])
def test_fresh_verification_and_receipt_json_are_required(context, tmp_path, kind):
    cli = HoldCLI(tmp_path / "hold")
    def changed(value):
        if kind in ("schema", "ok", "issues", "holdings"):
            value[kind] = {"schema": "other", "ok": False, "issues": [{"code": "missing"}], "holdings": []}[kind]
        if kind in ("ok", "issues"):
            value["holdings"][0]["availability"] = "corrupt"
        elif kind == "locator":
            value["holdings"][0]["locator"] = "example/different.webm"
        return value
    cli.change_verification = changed
    cli.corrupt_bytes = kind == "corrupt"
    cli.duplicate_json = kind == "duplicate-json"
    cli.exit = ("deposit", 5) if kind == "conflict" else None
    result = transcribe(context, cli=cli, custody=cli.config, retain_source=True)
    assert result.status.processing is Processing.SUCCEEDED
    assert result.data["source_custody"]["disposition"] == "retained-locally"
    assert result.data["source_custody"]["hold_state"] == "indeterminate"


def corrupt_receipt(receipt, kind):
    if kind in ("archive_id", "caller_id", "operation_key", "request_digest", "schema", "committed_at"):
        receipt[kind] = "incorrect"
    elif kind == "profile_digest":
        receipt[kind] = "a" * 64
    elif kind == "acquisitions":
        receipt[kind] = []
    elif kind == "subject":
        receipt["outcomes"][0]["subject"]["kind"] = "other"
    elif kind == "coverage":
        receipt["outcomes"][0]["coverage"]["missing"] = ["media"]
    elif kind == "unknown":
        receipt["unexpected"] = True
    elif kind in ("size", "sha256", "streams"):
        receipt["artifacts"][0][kind] = True if kind == "size" else "incorrect"
    elif kind == "extra-artifact":
        receipt["artifacts"].append(copy.deepcopy(receipt["artifacts"][0]))
    else:
        holding = receipt["artifacts"][0]["holding"]
        if kind == "absolute":
            holding["locator"] = "/srv/media/escape.webm"
        elif kind == "namespace":
            holding["locator"] = holding["locator"].replace("depose/sources", "other/sources").replace(
                "ai-transcribe/sources", "other/sources",
            )
        elif kind == "traversal":
            holding["locator"] = "../escape.webm"
        elif kind == "rendition":
            holding["locator"] = holding["locator"].replace("/self/media/", "/other/media/")
        elif kind == "shared":
            holding["shared_with"] = "../escape.webm"
    return receipt


@pytest.mark.landing_cases("True")
@pytest.mark.parametrize("configured", [False, True])
def test_cite_only_never_consults_or_deposits_in_hold(context, tmp_path, configured):
    cli = HoldCLI(tmp_path / "hold")
    result = transcribe(context, custody=cli.config if configured else {},
                        cli=lambda *a, **k: pytest.fail("cite-only invoked mediahold"))
    assert result.status.processing is Processing.SUCCEEDED
    assert result.data["source_custody"]["disposition"] == "cited"
    assert custody_record(Path(context[0]["output.bundle_dir"])).data["disposition"] == "cited"


@pytest.mark.landing_cases("url-False")
@pytest.mark.parametrize("source_type,only_hold", [("local", False), ("local", True), ("url", False), ("url", True)])
def test_explicit_deposit_binds_source_and_verifies_before_reporting_held(context, tmp_path, source_type, only_hold):
    cli = HoldCLI(tmp_path / "hold")
    cli.shared = True
    original = Path(context[0]["source.location"]).read_bytes()
    values = {"source.location": "https://www.example.com/watch/example", "source.info_json": None} if source_type == "url" else {}
    result = transcribe(context, cli=cli, custody=cli.config, retain_source=not only_hold,
                        hold_only=only_hold, values=values)
    assert result.status.processing is Processing.SUCCEEDED
    assert [c[0] for c in cli.calls] == ["resolve", "resolve", "deposit", "verify"]
    _, request = cli.calls[2]
    [capture] = request["deposit"]
    assert request["caller_id"] == "depose"
    assert capture["subject"]["platform"] == "depose"
    assert capture["subject"]["kind"] == "sources"
    assert capture["captured_at"].endswith("Z")
    assert capture["origin"] == ("web" if source_type == "url" else "local")
    assert capture["time_authority"] == ("fetched" if source_type == "url" else "import")
    assert capture["canonical_url"] == values.get("source.location")
    directory = Path(context[0]["output.bundle_dir"])
    manifest, records = _records(directory)
    acquisition = next(r for r in records if r.kind == "acquisition")
    assert capture["subject"] == acquisition.data["custody_subject"]
    source_digest = acquisition.data["observation"]["content"]["sha256"]
    assert capture["subject"]["native_id"] == source_digest
    assert capture["artifacts"][0]["sha256"] == source_digest
    assert capture["artifacts"][0]["streams"][0]["kind"] == "audio"
    assert "acquired-media" not in {a.role for a in manifest.files}
    assert result.data["source_custody"]["disposition"] == "held"
    assert result.data["source_custody"]["shared_bytes"] == capture["artifacts"][0]["size"]
    assert any(h.path == f"records/{custody_record(directory).id}.json" for h in result.handles)
    assert not list(directory.parent.glob(".custody-source/*/source.*"))
    assert Path(context[0]["source.location"]).read_bytes() == original
    assert verify_bundle(directory) == ()


@pytest.mark.landing_cases("wrong-archive")
@pytest.mark.parametrize("availability", ["unconfigured", "missing-root", "missing-cli", "wrong-archive"])
def test_hold_only_refuses_before_any_acquisition(context, tmp_path, availability):
    cli = HoldCLI(tmp_path / "hold")
    config = cli.config
    if availability == "unconfigured":
        config = {}
    elif availability == "missing-root":
        config = {**config, "root": str(tmp_path / "absent")}
    elif availability == "missing-cli":
        def missing(*a, **k):
            raise FileNotFoundError("mediahold")
        cli = missing
    else:
        config = {**config, "archive_id": "00000000-0000-0000-0000-000000000002"}
    tools = FakeTools(duration=1)
    result = transcribe(context, cli=cli, custody=config, hold_only=True, tools=tools)
    assert result.status.processing is Processing.FAILED
    assert "before acquisition" in result.problems[0].message
    assert tools.argv == []
    assert not any(r.kind == "acquisition" for r in _records(Path(context[0]["output.bundle_dir"]))[1])


def test_existing_bundle_deposit_reuses_verified_attachment_and_preserves_original(context, tmp_path):
    result = transcribe(context)
    assert result.status.processing is Processing.SUCCEEDED
    directory = Path(context[0]["output.bundle_dir"])
    before = {p.relative_to(directory): p.read_bytes() for p in directory.rglob("*") if p.is_file()}
    cli = HoldCLI(tmp_path / "hold")
    first = deposit_bundle(directory, custody=cli.config, custodian_runner=cli)
    second = deposit_bundle(directory, custody=cli.config, custodian_runner=cli)
    requests = [r for verb, r in cli.calls if verb == "deposit"]
    assert len(requests) == 1
    assert second.data["reused"] is True
    assert second.data["bundle_dir"] == first.data["bundle_dir"]
    assert len(cli.receipts) == 1
    assert before == {p.relative_to(directory): p.read_bytes() for p in directory.rglob("*") if p.is_file()}
    for result in (first, second):
        destination = Path(result.data["bundle_dir"])
        manifest, evidence = _records(destination)
        assert len(evidence) == 1 and evidence[0].kind == "source-custody"
        assert len(manifest.files) == 1 and manifest.files[0].role == "source-manifest"
        assert not manifest.projections
        assert evidence[0].data["source_bundle"]["manifest_sha256"] == str(Sha256.of(read_bytes(directory / "manifest.json")))
        assert verify_bundle(destination) == ()
    Path(context[0]["source.location"]).unlink()
    manifest, evidence = _records(directory)
    acquisition = next(r for r in evidence if r.kind == "acquisition")
    work = tmp_path / "resolution"
    work.mkdir()
    resolved = resolve_source(directory, manifest, acquisition, work, custody={},
                              custodian_runner=lambda *a, **k: pytest.fail("recorded locator requires no CLI"))
    assert str(Sha256.of(resolved.read_bytes())) == acquisition.data["observation"]["content"]["sha256"]


@pytest.mark.landing_cases("acquisitions", "archive_id", "caller_id", "namespace", "operation_key", "profile_digest", "rendition", "schema", "sha256", "shared", "subject", "unknown")
@pytest.mark.parametrize("kind", ["archive_id", "caller_id", "operation_key", "request_digest", "schema", "committed_at",
    "profile_digest", "acquisitions", "subject", "coverage", "unknown", "size", "sha256", "streams", "extra-artifact",
    "absolute", "namespace", "traversal", "rendition", "shared"])
def test_invalid_receipts_fall_back_without_trusting_custody(context, tmp_path, kind):
    cli = HoldCLI(tmp_path / "hold")
    cli.change_receipt = lambda r: corrupt_receipt(r, kind)
    result = transcribe(context, cli=cli, custody=cli.config, retain_source=True)
    assert result.status.processing is Processing.SUCCEEDED
    assert result.data["source_custody"]["disposition"] == "retained-locally"
    assert result.data["source_custody"]["hold_state"] == "indeterminate"
    assert [verb for verb, _ in cli.calls] == ["resolve", "resolve", "deposit"]


def test_custody_cli_deposit_reports_contribution_and_shared_bytes(context, tmp_path, monkeypatch, capsys):
    from depose.cli import main
    from depose.custody import report_custody
    assert transcribe(context).status.processing is Processing.SUCCEEDED
    cli = HoldCLI(tmp_path / "hold")
    cli.shared = True
    settings = settings_path()
    settings.parent.mkdir(parents=True)
    settings.write_text(f'[custody]\ncustodian = "mediahold"\nroot = "{cli.root}"\narchive_id = "{ARCHIVE_ID}"\n')
    monkeypatch.setattr("depose.mediahold.subprocess.run", cli)
    destination = tmp_path / "custody-evidence"
    assert main(["evidence", "custody", "deposit", context[0]["output.bundle_dir"], "--bundle-dir", str(destination), "--json"]) == 0
    envelope = json.loads(capsys.readouterr().out)
    assert envelope["data"]["bundle_dir"] == str(destination)
    assert envelope["data"]["source_custody"]["disposition"] == "held"
    assert envelope["data"]["source_custody"]["shared_bytes"] > 0
    report_custody(_records(destination)[1])
    output = capsys.readouterr().err
    assert "Source: held" in output and "Shared source bytes:" in output


@pytest.mark.landing_cases("-1", "inf")
@pytest.mark.parametrize("duration", ["NaN", "inf", "-1"])
def test_invalid_stream_duration_is_refused(duration):
    from depose.custody import _stream
    with pytest.raises(ValueError, match="finite and non-negative"):
        _stream({"index": 0, "codec_type": "audio", "duration": duration})


@pytest.mark.landing_cases("True-receipt")
@pytest.mark.parametrize("failure", [1, 2, 5, "receipt", "verification", "staging", "oserror"])
@pytest.mark.parametrize("only_hold", [False, True])
def test_url_deposit_failures_keep_bytes_and_record_uncertain_custody(context, tmp_path, monkeypatch, failure, only_hold):
    cli = HoldCLI(tmp_path / "hold")
    tools = FakeTools(duration=1)
    if type(failure) is int:
        cli.exit = ("deposit", failure)
    elif failure == "receipt":
        cli.change_receipt = lambda r: {**r, "request_digest": "0" * 64}
    elif failure == "verification":
        cli.change_verification = lambda v: {**v, "holdings": []}
    elif failure == "staging":
        def unavailable(*a, **k):
            raise OSError("consumer staging is unavailable")
        monkeypatch.setattr("depose.custody._deposit_source", unavailable)
    else:
        invoke = cli
        def unavailable(argv, **options):
            if argv[1] == "deposit":
                raise OSError("deposit transport failed")
            return invoke(argv, **options)
        cli = unavailable
    if only_hold:
        original = context[2].record_outcome
        def record_failure(identifier, outcome, **options):
            if outcome.status.processing is Processing.FAILED:
                path = Path(custody_record(Path(context[0]["output.bundle_dir"])).data["recovery_source"])
                assert path.read_bytes() == tools.download_bytes
            return original(identifier, outcome, **options)
        monkeypatch.setattr(context[2], "record_outcome", record_failure)
    config = cli.config if isinstance(cli, HoldCLI) else invoke.config
    result = transcribe(context, cli=cli, custody=config, tools=tools,
        values={"source.location": "https://www.example.com/watch/example", "source.info_json": None},
        retain_source=not only_hold, hold_only=only_hold)
    data = result.data["source_custody"]
    assert data["hold_state"] == ("not-deposited" if failure == "staging" else "indeterminate")
    assert data["reason"]
    directory = Path(context[0]["output.bundle_dir"])
    manifest, _ = _records(directory)
    if only_hold:
        assert result.status.processing is Processing.FAILED
        assert data["disposition"] == "not-kept"
        assert Path(data["recovery_source"]).read_bytes() == tools.download_bytes
        assert result.data["source_recovery_directory"]
        assert not {"acquired-media", "retained-audio"} & {a.role for a in manifest.files}
    else:
        assert result.status.processing is Processing.SUCCEEDED
        assert data["disposition"] == "retained-locally"
        assert read_bytes(directory / data["source"]["path"]) == tools.download_bytes
        assert not list(directory.parent.glob("source-recovery/*/acquire-*/source.*"))
    assert verify_bundle(directory) == ()


def test_job_enrichment_uses_registered_thin_custody_after_local_source_is_removed(context, tmp_path, monkeypatch):
    from depose.provider import enrich, job_result
    from support.cohere_route import install, engine_worker
    request, policy, store = context
    install(policy, tmp_path)
    calls = []
    worker = engine_worker(policy, tmp_path, monkeypatch, calls)
    tools = FakeTools(duration=61.25)
    original = provide(request.with_values({"routing.model": "cohere-transcribe:cohere-transcribe", "routing.profile": "cpu", "hints.languages": ("pt",)}),
        store=store, policy=policy, runner=tools, worker=worker)
    cli = HoldCLI(tmp_path / "hold")
    deposited = deposit_bundle(request["output.bundle_dir"], custody=cli.config, custodian_runner=cli, store=store)
    Path(request["source.location"]).unlink()
    result = enrich(original.job_id, align=True, language="pt", profile="cpu", store=store, policy=policy,
                    custody={}, runner=tools, worker=worker)
    assert result.status.processing is Processing.SUCCEEDED, result.to_dict()
    assert calls == ["cohere-transcribe", "qwen3-align"]
    saved = store.job_status(result.job_id).submission.request
    assert saved["custody_evidence"][0]["bundle_dir"] == deposited.data["bundle_dir"]
    assert job_result(original.job_id, store=store).data["source_custody"]["disposition"] == "held"
    assert verify_bundle(Path(result.data["bundle_dir"])) == ()


def test_staging_cleanup_failure_releases_the_replay_lock(context, tmp_path, monkeypatch):
    import os
    assert transcribe(context).status.processing is Processing.SUCCEEDED
    cli = HoldCLI(tmp_path / "hold")
    unlink = os.unlink
    failed = False
    def interrupted(name, **options):
        nonlocal failed
        if name == "source.webm" and not failed:
            failed = True
            raise OSError("cleanup failed")
        return unlink(name, **options)
    monkeypatch.setattr(os, "unlink", interrupted)
    first = deposit_bundle(context[0]["output.bundle_dir"], custody=cli.config, custodian_runner=cli, store=context[2])
    assert first.status.processing is Processing.FAILED
    assert first.data["source_custody"]["hold_state"] == "indeterminate"
    second = deposit_bundle(context[0]["output.bundle_dir"], custody=cli.config, custodian_runner=cli, store=context[2])
    assert second.status.processing is Processing.SUCCEEDED
    assert second.data["source_custody"]["disposition"] == "held"
    assert len(cli.receipts) == 1


@pytest.mark.landing_cases("False")
@pytest.mark.parametrize("held", [False, True])
def test_pcm_encoder_refusal_preserves_completed_source_custody(context, tmp_path, held, capsys):
    from depose.custody import report_custody
    assert transcribe(context, tools=FakeTools(codec="aac", duration=1)).status.processing is Processing.SUCCEEDED
    cli = HoldCLI(tmp_path / "hold")
    tools = FakeTools(codec="aac", duration=1)
    def drift(argv):
        result = tools(argv)
        if argv[0] == "ffmpeg" and "libopus" in argv:
            Path(argv[-1]).write_bytes(b"different encoder bytes")
        return result
    result = deposit_bundle(context[0]["output.bundle_dir"], custody=cli.config if held else {},
        custodian_runner=cli, store=context[2], only_hold=False, keep_pcm=True, runner=drift)
    assert result.status.processing is Processing.SUCCEEDED and not result.problems
    data = result.data["source_custody"]
    assert data["disposition"] == ("held" if held else "retained-locally")
    assert data["hold_state"] == ("verified" if held else "not-deposited")
    assert data["pcm_retention"]["status"] == "failed"
    assert "Prepared media differs" in data["pcm_retention"]["reason"]
    directory = Path(result.data["bundle_dir"])
    _, records = _records(directory)
    record = records[0]
    assert record.status.processing is Processing.SUCCEEDED
    if held:
        assert data["receipt"]["schema"] == "mediahold.receipt/1"
        assert data["verification"]["schema"] == "mediahold.verify/1"
        assert (cli.root / data["holding"]["locator"]).read_bytes() == Path(context[0]["source.location"]).read_bytes()
    else:
        assert data["source"]["path"] in {r.path for r in record.references}
        assert read_bytes(directory / data["source"]["path"]) == Path(context[0]["source.location"]).read_bytes()
    assert verify_bundle(directory) == ()
    report_custody(records)
    assert "Reference PCM: failed:" in capsys.readouterr().err


def test_pcm_only_encoder_refusal_fails_custody_without_changing_original_job(context):
    from depose.result import envelope_exit_code as exit_code
    original = transcribe(context, tools=FakeTools(codec="aac", duration=1))
    assert original.status.processing is Processing.SUCCEEDED
    snapshot = context[2].job_status(original.job_id)
    directory = Path(context[0]["output.bundle_dir"])
    before = {p.relative_to(directory): p.read_bytes() for p in directory.rglob("*") if p.is_file()}
    tools = FakeTools(codec="aac", duration=1)
    def drift(argv):
        result = tools(argv)
        if argv[0] == "ffmpeg" and "libopus" in argv:
            Path(argv[-1]).write_bytes(b"different encoder bytes")
        return result
    result = deposit_bundle(directory, custody={}, store=context[2], only_hold=False,
                            keep_source=False, keep_pcm=True, runner=drift)
    assert result.status.processing is Processing.FAILED and exit_code(result) != 0
    assert result.problems and "PCM retention failed" in result.problems[0].message
    data = result.data["source_custody"]
    assert data["disposition"] == "cited" and data["pcm_retention"]["status"] == "failed"
    thin, evidence = _records(Path(result.data["bundle_dir"]))
    assert thin.status.processing is evidence[0].status.processing is Processing.FAILED
    assert verify_bundle(Path(result.data["bundle_dir"])) == ()
    assert context[2].job_status(original.job_id) == snapshot
    assert before == {p.relative_to(directory): p.read_bytes() for p in directory.rglob("*") if p.is_file()}


@pytest.mark.landing_cases("False")
@pytest.mark.parametrize("held", [False, True])
def test_repeated_keep_skips_deposit_and_local_copy_after_fresh_verification(context, tmp_path, held):
    original = transcribe(context)
    cli = HoldCLI(tmp_path / "hold")
    config = cli.config if held else {}
    first = deposit_bundle(context[0]["output.bundle_dir"], custody=config, custodian_runner=cli, store=context[2], only_hold=held)
    before = {p.relative_to(tmp_path): p.read_bytes() for p in (Path(context[0]["output.bundle_dir"]).parent / "custody").rglob("*") if p.is_file()}
    registered = context[2].custody_locations(original.job_id)
    Path(context[0]["source.location"]).unlink()
    second = deposit_bundle(context[0]["output.bundle_dir"], custody=config, custodian_runner=cli, store=context[2], only_hold=held,
                            runner=lambda *a: pytest.fail("reused keeper acquired or encoded media"))
    assert second.data["reused"] is True and second.data["bundle_dir"] == first.data["bundle_dir"]
    assert context[2].custody_locations(original.job_id) == registered
    assert before == {p.relative_to(tmp_path): p.read_bytes() for p in (Path(context[0]["output.bundle_dir"]).parent / "custody").rglob("*") if p.is_file()}
    if held:
        verbs = [verb for verb, _ in cli.calls]
        assert verbs.count("deposit") == 1 and verbs.count("verify") == 2
        assert verbs[-2:] == ["resolve", "verify"]
    else:
        assert cli.calls == []


@pytest.mark.landing_cases("held")
@pytest.mark.parametrize("outcome", ["held", "deposit-refused", "verification-refused"])
def test_local_fallback_moves_to_available_hold_and_preserves_evidence(context, tmp_path, outcome):
    assert transcribe(context).status.processing is Processing.SUCCEEDED
    cli = HoldCLI(tmp_path / "hold")
    cli.exit = ("resolve", 6)
    first = deposit_bundle(context[0]["output.bundle_dir"], custody=cli.config, custodian_runner=cli, store=context[2], only_hold=False)
    assert first.data["source_custody"]["disposition"] == "retained-locally"
    local = Path(first.data["bundle_dir"])
    before = {p.relative_to(local): p.read_bytes() for p in local.rglob("*") if p.is_file()}
    registrations = context[2].custody_locations(first.job_id)
    source_bytes = Path(context[0]["source.location"]).read_bytes()
    Path(context[0]["source.location"]).unlink()
    cli.exit = ("deposit", 6) if outcome == "deposit-refused" else None
    def verify(value):
        assert before == {p.relative_to(local): p.read_bytes() for p in local.rglob("*") if p.is_file()}
        assert context[2].custody_locations(first.job_id) == registrations
        if outcome == "verification-refused":
            value["holdings"][0]["availability"] = "missing"
        return value
    cli.change_verification = verify
    second = deposit_bundle(context[0]["output.bundle_dir"], custody=cli.config, custodian_runner=cli, store=context[2], only_hold=False,
                            runner=lambda *a: pytest.fail("retained source must satisfy discovery"))
    assert second.status.processing is Processing.SUCCEEDED
    assert not second.data.get("reused")
    data = second.data["source_custody"]
    assert data["disposition"] == ("held" if outcome == "held" else "retained-locally")
    assert before == {p.relative_to(local): p.read_bytes() for p in local.rglob("*") if p.is_file()}
    assert context[2].custody_locations(first.job_id)[:-1] == registrations
    if outcome == "held":
        assert data["hold_state"] == "verified"
        assert (cli.root / data["holding"]["locator"]).read_bytes() == source_bytes
    else:
        assert read_bytes(Path(second.data["bundle_dir"]) / data["source"]["path"]) == source_bytes


@pytest.mark.landing_cases("symlink-True")
@pytest.mark.parametrize("held", [False, True])
@pytest.mark.parametrize("alias", ["symlink", "parent"])
def test_unregister_cli_requires_confirmation_and_preserves_evidence(context, tmp_path, capsys, held, alias):
    from depose.cli import main
    from depose.jobs import JobStore
    assert transcribe(context).status.processing is Processing.SUCCEEDED
    cli = HoldCLI(tmp_path / "hold")
    deposited = deposit_bundle(context[0]["output.bundle_dir"], custody=cli.config if held else {}, custodian_runner=cli, only_hold=held)
    directory = Path(deposited.data["bundle_dir"])
    before = {p.relative_to(directory): p.read_bytes() for p in directory.rglob("*") if p.is_file()}
    held_path = cli.root / deposited.data["source_custody"]["holding"]["locator"] if held else None
    if alias == "symlink":
        requested = tmp_path / "attachment-alias"
        requested.symlink_to(directory, target_is_directory=True)
    else:
        (directory.parent / "unused").mkdir()
        requested = directory.parent / "unused" / ".." / directory.name
    args = ["evidence", "custody", "unregister", str(deposited.job_id), str(requested), "--json"]
    assert main(args) != 0
    refusal = json.loads(capsys.readouterr().out)
    assert refusal["operation"] == "custody unregister"
    assert "--confirm" in refusal["problems"][0]["message"]
    with JobStore(create=False) as store:
        assert len(store.custody_locations(deposited.job_id)) == 1
    assert main([*args, "--confirm"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["data"] == {"unregistered": 1, "bundle_dir": str(directory.resolve())}
    assert main(["evidence", "custody", "unregister", str(deposited.job_id), str(directory), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["data"]["unregistered"] == 0
    with JobStore(create=False) as store:
        assert store.custody_locations(deposited.job_id) == ()
    assert before == {p.relative_to(directory): p.read_bytes() for p in directory.rglob("*") if p.is_file()}
    if held_path:
        assert held_path.read_bytes() == Path(context[0]["source.location"]).read_bytes()


def test_unregister_isolates_an_alias_that_stops_resolving(context, tmp_path):
    """A registration whose alias turns cyclic must not block unregistering others, and is removable by spelling."""
    from depose.custody import unregister_attachment
    from depose.jobs import CustodyLocation
    assert transcribe(context).status.processing is Processing.SUCCEEDED
    deposited = deposit_bundle(context[0]["output.bundle_dir"], custody={}, custodian_runner=HoldCLI(tmp_path / "hold"),
                               store=context[2], only_hold=False)
    directory = Path(deposited.data["bundle_dir"])
    looped = tmp_path / "looped-alias"
    looped.symlink_to(directory, target_is_directory=True)
    cyclic = replace(CustodyLocation.from_dict(deposited.data["custody_evidence"]), bundle_dir=str(looped))
    context[2].register_custody(deposited.job_id, cyclic)
    looped.unlink()
    looped.symlink_to(looped)
    with pytest.raises(ProviderFailure, match="requires --confirm"):
        context[2].unregister_custody(deposited.job_id, str(directory))
    assert context[2].unregister_custody(deposited.job_id, str(directory), confirm=True) == 1
    assert context[2].custody_locations(deposited.job_id) == (cyclic,)
    removed = unregister_attachment(deposited.job_id, str(looped), store=context[2])
    assert removed.data == {"unregistered": 1, "bundle_dir": str(looped)}
    assert context[2].custody_locations(deposited.job_id) == ()
    assert verify_bundle(directory) == ()


def test_enrichment_frozen_attachment_still_refuses_changes(context, tmp_path):
    from depose.provider import enrich, run
    assert transcribe(context).status.processing is Processing.SUCCEEDED
    cli = HoldCLI(tmp_path / "hold")
    deposited = deposit_bundle(context[0]["output.bundle_dir"], custody=cli.config, custodian_runner=cli, store=context[2])
    submitted = enrich(deposited.job_id, identify_language=True, wait=False, store=context[2], policy=context[1])
    assert context[2].job_status(submitted.job_id).submission.request["custody_evidence"]
    (Path(deposited.data["bundle_dir"]) / "manifest.json").unlink()
    result = run(submitted.job_id, store=context[2], policy=context[1], runner=FakeTools(duration=1),
                 worker=lambda *a, **k: pytest.fail("changed frozen attachment reached inference"))
    assert result.status.processing is Processing.FAILED


@pytest.mark.parametrize("only_hold", [False, True])
def test_held_nonopus_preserves_prepared_audio_only_for_keep_fallback_policy(context, tmp_path, only_hold):
    cli = HoldCLI(tmp_path / "hold")
    result = transcribe(context, cli=cli, custody=cli.config, retain_source=True,
                        hold_only=only_hold, tools=FakeTools(codec="aac", duration=1))
    assert result.status.processing is Processing.SUCCEEDED
    manifest, records = _records(Path(context[0]["output.bundle_dir"]))
    assert "acquired-media" not in {a.role for a in manifest.files}
    assert ("retained-audio" in {a.role for a in manifest.files}) is not only_hold
    assert next(r for r in records if r.kind == "preparation").options["retain_source"] is not only_hold


def test_source_deposit_refusal_retains_whether_the_request_started(monkeypatch, tmp_path):
    from types import SimpleNamespace
    from depose import custody

    client = SimpleNamespace(deposit_started=True)
    source = tmp_path / "source"

    for started in (False, True):
        def fail(target, acquisition, path, *, captured_at):
            assert target.deposit_started is False
            assert path == source
            if started:
                target.deposit_started = True
            raise ValueError("fixture refusal")

        monkeypatch.setattr(custody, "_deposit_source", fail)
        with pytest.raises(custody.DepositFailure, match="fixture refusal") as refusal:
            custody.deposit_source(client, object(), source)
        assert refusal.value.indeterminate is started


def _synthetic_hold_exchange(tmp_path, *, format_id="opus", case_sensitive=True, body=b"a"):
    from depose.custody import subject
    from depose.mediahold import Client
    from depose.stage_tools import observe

    cli = HoldCLI(tmp_path / "hold")
    (cli.root / "archive.json").write_text(json.dumps({
        "schema": "mediahold.archive/2", "archive_id": ARCHIVE_ID, "case_sensitive": case_sensitive,
    }))
    client = Client(cli.config, invoke=cli)
    path = tmp_path / "example.webm"
    path.write_bytes(body)
    digest = str(Sha256.of(body))
    request = client.request("fixture-deposit", [subject(observe(path))])
    request["deposit"] = [{"artifacts": [{
        "artifact_id": "source", "child_id": None, "role": "media", "format_id": format_id,
        "container": "webm", "streams": [], "size": len(body), "sha256": digest, "source_path": str(path),
    }]}]
    receipt = client.execute("deposit", request)
    return client, cli, request, receipt


def test_custodian_receipt_binds_exact_fields_identity_and_rendition(tmp_path):
    import base64

    client, _, request, receipt = _synthetic_hold_exchange(tmp_path)
    assert client.validate_receipt(receipt, request) == receipt["artifacts"][0]
    for field, value, reason in (
        ("schema", "wrong", "conflicting"),
        ("archive_id", "different", "conflicting"),
        ("caller_id", "different", "conflicting"),
        ("operation_key", "different", "conflicting"),
        ("request_digest", "0" * 64, "conflicting"),
        ("profile_digest", "0" * 64, "conflicting"),
        ("operation_id", 7, "conflicting"),
        ("operation_id", "invalid token", "conflicting"),
        ("acquisitions", "a", "conflicting"),
        ("acquisitions", [7], "conflicting"),
        ("acquisitions", ["bad token"], "conflicting"),
        ("committed_at", "2026-01-01", "invalid receipt timestamp"),
        ("committed_at", 1, "invalid receipt timestamp"),
    ):
        with pytest.raises((ValueError, TypeError)) as refusal:
            client.validate_receipt({**receipt, field: value}, request)
        assert type(refusal.value) is ValueError and reason in str(refusal.value)

    artifact = receipt["artifacts"][0]
    for changes, reason in (({"size": True}, "invalid receipt size"),
                            ({"derived_from": ["other"]}, "differs from declared source")):
        changed = {**receipt, "artifacts": [{**artifact, **changes}]}
        with pytest.raises(ValueError, match=reason):
            client.validate_receipt(changed, request)

    for i, (name, sensitive, encode) in enumerate((
        ("A", True, False), ("A", False, True), ("lower", False, False), ("!format", True, True),
    )):
        home = tmp_path / str(i)
        home.mkdir()
        client, _, request, receipt = _synthetic_hold_exchange(home, format_id=name, case_sensitive=sensitive)
        if encode:
            encoded = "~" + base64.b32encode(name.encode()).decode().rstrip("=").lower()
            holding = receipt["artifacts"][0]["holding"]
            holding["locator"] = holding["locator"].replace(f"/self/{name}/", f"/self/{encoded}/")
        assert client.validate_receipt(receipt, request) == receipt["artifacts"][0]


def test_managed_locators_preserve_relative_paths_and_refuse_unbound_holdings(tmp_path):
    client, _, _, receipt = _synthetic_hold_exchange(tmp_path)
    held = receipt["artifacts"][0]["holding"]
    assert client.locate(held) == client.root / held["locator"]
    assert client.locate({**held, "shared_with": "peer/record.webm"}) == client.root / held["locator"]
    separate = tmp_path / "separate"
    separate.mkdir()
    (client.root / "link").symlink_to(separate, target_is_directory=True)
    for field, value, reason in (
        ("locator", 42, "invalid managed locator"),
        ("locator", "", "invalid managed locator"),
        ("locator", "a//b", "invalid managed locator"),
        ("locator", "a/./b", "invalid managed locator"),
        ("locator", "a/../b", "invalid managed locator"),
        ("locator", "link/record.webm", "holding escapes managed custody"),
        ("kind", "external", "holding escapes managed custody"),
        ("name", "named", "holding escapes managed custody"),
        ("shared_with", 42, "invalid shared holding"),
        ("shared_with", "", "invalid shared holding"),
        ("shared_with", "peer//record.webm", "invalid shared holding"),
        ("shared_with", "peer/./record.webm", "invalid shared holding"),
    ):
        with pytest.raises((ValueError, TypeError, AttributeError)) as refusal:
            client.locate({**held, field: value})
        assert type(refusal.value) is ValueError and reason in str(refusal.value)


def test_custodian_verification_checks_only_bound_bytes_and_preserves_typed_refusals(tmp_path, monkeypatch):
    from depose.mediahold import CustodyError
    from depose.stage_tools import observe

    client, cli, request, receipt = _synthetic_hold_exchange(tmp_path)
    artifact = client.validate_receipt(receipt, request)
    verified = client.verify(request, artifact)
    assert len(verified["holdings"]) == 1 and verified["holdings"][0]["size"] == 1

    for field, value in (("schema", "other"), ("ok", 1), ("issues", {}),
                         ("holdings", {"present": True}), ("holdings", [])):
        cli.change_verification = lambda doc: {**doc, field: value}
        with pytest.raises(CustodyError, match="custody verification failed"):
            client.verify(request, artifact)
    for field, value in (("availability", "missing"), ("artifact_id", "other"), ("kind", "external"),
                         ("name", "named"), ("sha256", "0" * 64), ("size", True), ("size", 2)):
        cli.change_verification = lambda doc: {**doc, "holdings": [{**doc["holdings"][0], field: value}]}
        with pytest.raises(CustodyError, match="verification omitted or rejected deposited bytes"):
            client.verify(request, artifact)

    def with_unrelated_problem(doc):
        other = {**doc["holdings"][0], "locator": "other/record.webm", "availability": "missing"}
        return {**doc, "ok": False, "issues": [{"code": "missing"}], "holdings": [other, *doc["holdings"]]}

    cli.change_verification = with_unrelated_problem
    assert client.verify(request, artifact)["ok"] is False
    path = client.locate(artifact["holding"])
    original = observe(path)
    path.write_bytes(b"z")
    with pytest.raises(CustodyError, match="custody bytes differ from receipt"):
        client.verify(request, artifact)
    path.write_bytes(b"a")
    monkeypatch.setattr("depose.stage_tools.observe", lambda path: replace(original, bytes=2))
    with pytest.raises(CustodyError, match="custody bytes differ from receipt"):
        client.verify(request, artifact)


def test_custodian_command_distinguishes_exit_status_and_closed_success_envelopes(tmp_path):
    from subprocess import CompletedProcess
    from depose.mediahold import Client, CustodyError, HoldUnavailable

    client = Client.__new__(Client)
    client.root = tmp_path
    good = {"schema": "mediahold.result/1", "ok": True, "result": {"expected": True}}

    def invoke(status, body):
        client.invoke = lambda argv, **options: CompletedProcess(argv, status, json.dumps(body).encode())

    invoke(0, good)
    assert client.execute("verify", {}) == good["result"]
    invoke(5, good)
    assert client.execute("verify", {}, statuses=(0, 5)) == good["result"]
    with pytest.raises((HoldUnavailable, CustodyError)) as refusal:
        client.execute("verify", {})
    assert type(refusal.value) is CustodyError and "refused" in str(refusal.value)
    for status in (4, 6):
        invoke(status, good)
        with pytest.raises((HoldUnavailable, CustodyError)) as refusal:
            client.execute("verify", {})
        assert type(refusal.value) is HoldUnavailable and "unavailable" in str(refusal.value)
    for changes in ({"schema": "wrong"}, {"ok": False}, {"extra": True}):
        invoke(0, {**good, **changes})
        with pytest.raises(CustodyError, match="invalid result"):
            client.execute("verify", {})

    def unavailable(*args, **kwargs):
        raise OSError("Fixture unavailable")

    client.invoke = unavailable
    with pytest.raises((HoldUnavailable, UnboundLocalError)) as refusal:
        client.execute("verify", {})
    assert type(refusal.value) is HoldUnavailable and str(refusal.value) == "Fixture unavailable"


def test_hold_resolution_filters_identity_and_accepts_only_declared_holding_kinds(tmp_path):
    from subprocess import CompletedProcess
    from types import SimpleNamespace
    from depose.custody import _holdings, subject
    from depose.mediahold import source_lookup_subjects
    from depose.stage_tools import ByteObservation

    root = tmp_path / "archive"
    root.mkdir()
    outside = tmp_path / "other"
    outside.mkdir()
    (root / "link").symlink_to(outside, target_is_directory=True)
    expected = ByteObservation(Sha256.of(b"source"), 6)
    config = {"archive_id": ARCHIVE_ID, "root": str(root)}
    derived_subject = subject(expected)
    lookup_subjects = source_lookup_subjects(expected.sha256)
    supplied = {**derived_subject, "native_id": "explicit-bound-subject"}

    def managed_for(subj):
        return {
            "sha256": str(expected.sha256), "size": expected.bytes,
            "holding": {
                "kind": "managed",
                "locator": f"{subj['platform']}/{subj['kind']}/{subj['native_id']}/renditions/self/media/source.webm",
            },
        }

    managed = managed_for(lookup_subjects[0])
    external = {**managed, "holding": {"kind": "external", "locator": str(outside / "source.webm")}}

    def resolve(*, artifacts=(managed,), requested=None, document_subject=None,
                schema="mediahold.resolve/1", result_schema="mediahold.result/1", ok=True, exit_code=0):
        acquisition = SimpleNamespace(data={"custody_subject": requested} if requested else {})
        expected_req_subjects = [requested] if requested else lookup_subjects
        def invoke(argv, *, input, **options):
            assert argv == ["mediahold", "resolve", "--root", str(root), "--request", "-", "--json"]
            request = json.loads(input)
            assert request == {
                "schema": "mediahold.request/1", "expected_archive_id": ARCHIVE_ID,
                "caller_id": "depose", "operation_key": f"resolve:{expected.sha256}",
                "subjects": expected_req_subjects, "profile": None, "requirements": ["media"], "bounds": {},
            }
            item = {"subject": document_subject or request["subjects"][0], "captures": [{"artifacts": artifacts}]}
            body = {"schema": result_schema, "ok": ok, "result": {"schema": schema, "items": [item]}}
            return CompletedProcess(argv, exit_code, json.dumps(body).encode())
        return _holdings(config, acquisition, expected, invoke)

    assert resolve() == [root / managed["holding"]["locator"]]
    supplied_managed = managed_for(supplied)
    assert resolve(artifacts=(supplied_managed,), requested=supplied) == [root / supplied_managed["holding"]["locator"]]
    wrong_digest = {**managed, "sha256": "0" * 64}
    later_digest = {**managed, "sha256": "f" * 64}
    wrong_size = {**external, "size": 1}
    larger_size = {**external, "size": 7}
    assert resolve(artifacts=(wrong_digest, later_digest, wrong_size, larger_size, managed, external)) == [
        root / managed["holding"]["locator"], outside / "source.webm",
    ]
    for options, cause in (
        ({"result_schema": "wrong"}, "resolve failed"),
        ({"ok": False}, "resolve failed"),
        ({"exit_code": 5}, "resolve failed"),
        ({"schema": "wrong"}, "unsupported mediahold resolve schema"),
        ({"document_subject": supplied}, "different subject"),
    ):
        with pytest.raises(ValueError, match=cause):
            resolve(**options)
    for kind, locator, reason in (
        ("managed", str(root / "contained.webm"), "escapes its root"),
        ("managed", "stored/../contained.webm", "escapes its root"),
        ("managed", "link/contained.webm", "escapes its root"),
        ("managed", "stored/source.webm", "outside its subject namespace"),
        ("external", "stored/source.webm", "invalid mediahold holding"),
        ("other", str(outside / "source.webm"), "invalid mediahold holding"),
    ):
        changed = {**managed, "holding": {"kind": kind, "locator": locator}}
        with pytest.raises(ValueError, match=reason):
            resolve(artifacts=(changed,))


def test_custody_settings_and_retained_source_identity_are_closed(tmp_path):
    from types import SimpleNamespace
    from depose.custody import _retained_identity, validate_settings
    from depose.domain import Artifact

    config = {"custodian": "mediahold", "root": str(tmp_path),
              "archive_id": "abcdefab-cdef-abcd-efab-cdefabcdef00", "retain_source": True}
    assert validate_settings(config) == config
    assert validate_settings({}) == {}
    for changed, field in (
        (["custodian", "root", "archive_id"], "custody:"),
        ({**config, "unknown": True}, "custody: expected retain_source"),
        ({**config, "retain_source": 1}, "custody.retain_source:"),
        ({**config, "custodian": "other"}, "custody:"),
        ({"root": str(tmp_path)}, "custody:"),
        ({**config, "root": "relative"}, "custody.root:"),
        ({**config, "root": tmp_path}, "custody.root:"),
        ({**config, "archive_id": config["archive_id"].upper()}, "custody.archive_id:"),
        ({**config, "archive_id": 42}, "custody.archive_id:"),
    ):
        with pytest.raises((ValueError, KeyError, TypeError)) as refusal:
            validate_settings(changed)
        assert type(refusal.value) is ValueError and field in str(refusal.value)

    sha = Sha256.of(b"source")
    path = f"files/sha256-{sha}.webm"
    source = Artifact(path, sha, 6, "acquired-media")
    expected = {"sha256": str(sha), "bytes": 6}
    manifest = SimpleNamespace(files=(source,))
    bound = {"path": path}
    assert _retained_identity(manifest, bound, expected, "acquired-media") is True
    for token, identity, role in (
        (None, expected, "acquired-media"), ("not-a-dict", expected, "acquired-media"),
        ({}, expected, "acquired-media"),
        (bound, {**expected, "sha256": "0" * 64}, "acquired-media"),
        (bound, {**expected, "sha256": "f" * 64}, "acquired-media"),
        (bound, {**expected, "bytes": 5}, "acquired-media"),
        (bound, {**expected, "bytes": 7}, "acquired-media"),
        (bound, expected, "reference-pcm"),
    ):
        assert _retained_identity(manifest, token, identity, role) is False


def test_custody_attachment_binds_a_single_thin_bundle_to_its_original_job(tmp_path):
    from types import SimpleNamespace
    from depose.custody import _custody_attachment
    from depose.domain import ErrorCode, EvidenceRecord, Gap, IdKind, OpaqueId, Problem, Producer, Status, TranscriptHeader
    from depose.evidence import EvidenceWriter

    producer = Producer("fixture", "1")
    job = OpaqueId.mint(IdKind.JOB)
    acquisition = OpaqueId.mint(IdKind.ACQUISITION)
    with EvidenceWriter(tmp_path / "source", job_id=job, producer=producer) as output:
        source = output.finish()
    original = read_bytes(tmp_path / "source" / "manifest.json")
    digest = Sha256.of(original)

    def check(*, path_name, edits=None, different_job=False, extra_record=False, record_kind="source-custody",
              other_manifest=False, extra_role=None, wrong_registration=False, projection=False):
        directory = tmp_path / path_name
        attachment_job = OpaqueId.mint(IdKind.JOB) if different_job else job
        with EvidenceWriter(directory, job_id=attachment_job, producer=producer) as output:
            ref = output.add_bytes(b'{"different":"manifest"}' if other_manifest else original,
                                   extension="json", role="source-manifest")
            for role in ("acquired-media", "retained-audio", "reference-pcm"):
                output.add_bytes(role.encode(), extension="bin", role=role)
            if extra_role:
                output.add_bytes(extra_role.encode(), extension="bin", role=extra_role)
            data = {"source_bundle": {"id": str(source.id), "manifest_sha256": str(digest), "manifest": ref.to_dict()},
                    "acquisition_id": str(acquisition)}
            if edits:
                edits(data)
            record = EvidenceRecord(OpaqueId.mint(IdKind.RECORD), record_kind, producer, {}, Status(), (ref,), data)
            output.add_record(record)
            if extra_record:
                output.add_record(EvidenceRecord(OpaqueId.mint(IdKind.RECORD), "other", producer, {}, Status()))
            if projection:
                segmentation = OpaqueId.mint(IdKind.SEGMENTATION)
                plan = OpaqueId.mint(IdKind.PLAN)
                gaps = tuple(
                    Gap(path, Problem.make(ErrorCode.STORAGE_FAILURE, "Missing projection dependency", field=path))
                    for path in (f"records/{segmentation}.json", f"records/{plan}.json")
                )
                output.manifest = replace(output.manifest, gaps=gaps)
                header = TranscriptHeader(OpaqueId.mint(IdKind.PROJECTION), attachment_job, producer, (),
                                          segmentation, plan, {})
                output.add_projection(header, ())
            thin = output.finish()
        registered = Sha256.of(b"wrong" if wrong_registration else read_bytes(directory / "manifest.json"))
        location = SimpleNamespace(bundle_dir=str(directory), manifest_sha256=registered, acquisition_id=acquisition)
        return _custody_attachment(source, location, digest), (thin, record)

    observed, expected = check(path_name="accepted")
    assert observed == expected
    for name, changes, reason in (
        ("registration", {"wrong_registration": True}, "differs from its job registration"),
        ("job", {"different_job": True}, "thin evidence bundle for this job"),
        ("cardinality", {"extra_record": True}, "thin evidence bundle for this job"),
        ("projection", {"projection": True}, "thin evidence bundle for this job"),
        ("kind", {"record_kind": "other"}, "thin evidence bundle for this job"),
        ("bundle", {"edits": lambda data: data["source_bundle"].update(id=str(OpaqueId.mint(IdKind.BUNDLE)))},
         "differs from its source binding"),
        ("digest", {"edits": lambda data: data["source_bundle"].update(manifest_sha256="0" * 64)},
         "differs from its source binding"),
        ("acquisition", {"edits": lambda data: data.update(acquisition_id=str(OpaqueId.mint(IdKind.ACQUISITION)))},
         "differs from its source binding"),
        ("manifest", {"other_manifest": True}, "differs from its source binding"),
        ("role", {"extra_role": "other"}, "differs from its source binding"),
    ):
        with pytest.raises(ProviderFailure) as refusal:
            check(path_name=name, **changes)
        assert refusal.value.problem.field == "custody" and reason in refusal.value.problem.message


def _custody_replay_input(directory, source, *, retain=False):
    from depose.domain import EvidenceRecord, IdKind, OpaqueId, Producer, Status
    from depose.evidence import EvidenceWriter
    from depose.stage_tools import observe

    producer = Producer("synthetic capture", "1")
    job = OpaqueId.mint(IdKind.JOB)
    acquisition = EvidenceRecord(OpaqueId.mint(IdKind.ACQUISITION), "acquisition", producer,
        {"local_path": str(source)}, Status(), (), {
            "observation": {"content": observe(source).to_dict(), "container": "webm"},
            "format_id": "251",
        })
    with EvidenceWriter(directory, job_id=job, producer=producer) as writer:
        if retain:
            source_bytes = source.read_bytes()
            candidates = [bytes([n]) * len(source_bytes) for n in range(16)]
            ordered = sorted(candidates, key=lambda value: str(Sha256.of(value)))
            assert str(Sha256.of(ordered[0])) < str(Sha256.of(source_bytes)) < str(Sha256.of(ordered[-1]))
            for distractor in (ordered[0], ordered[-1]):
                writer.add_bytes(distractor, extension="bin", role="unrelated")
            writer.add_bytes(source_bytes, extension="webm", role="acquired-media")
        writer.add_record(acquisition)
        manifest = writer.finish()
    return manifest, acquisition


def _custody_replay_attachment(source, manifest, acquisition, target, *, source_bytes=None, pcm_bytes=None, data=None):
    from depose.domain import EvidenceRecord, IdKind, OpaqueId, Status
    from depose.evidence import EvidenceWriter
    from depose.jobs import CustodyLocation

    original = read_bytes(source / "manifest.json")
    digest = Sha256.of(original)
    changes = data or {}
    identifier = OpaqueId.parse(changes.get("acquisition_id", str(acquisition.id)))
    with EvidenceWriter(target, job_id=manifest.job_id, producer=manifest.producer) as writer:
        binding = writer.add_bytes(original, extension="json", role="source-manifest")
        values = {"disposition": "retained-locally", "identity": acquisition.data["observation"]["content"],
                  "source_bundle": {"id": str(manifest.id), "manifest_sha256": str(digest), "manifest": binding.to_dict()},
                  "acquisition_id": str(identifier)}
        references = [binding]
        if source_bytes is not None:
            local = writer.add_bytes(source_bytes, extension="webm", role="acquired-media")
            values["source"] = local.to_dict()
            references.append(local)
        if pcm_bytes is not None:
            pcm = writer.add_bytes(pcm_bytes, extension="wav", role="reference-pcm")
            values["pcm"] = pcm.to_dict()
            references.append(pcm)
        record = EvidenceRecord(OpaqueId.mint(IdKind.RECORD), "source-custody", manifest.producer, {}, Status(),
                                tuple(references), {**values, **changes})
        writer.add_record(record)
        thin = writer.finish()
    return CustodyLocation(str(target), Sha256.of(thin.to_bytes()), digest, manifest.id, identifier)


def test_source_resolution_selects_only_matching_acquisition_bytes_from_each_location(tmp_path):
    import subprocess
    from depose.domain import IdKind, OpaqueId

    original = tmp_path / "recorded.webm"
    body = b"source-capture"
    original.write_bytes(body)
    directory = tmp_path / "unretained"
    manifest, acquisition = _custody_replay_input(directory, original)
    kept = tmp_path / "kept"
    copied, _ = _custody_replay_input(kept, original, retain=True)
    local_arguments = {"custody": {}, "custody_evidence": []}

    def lookup(label, *, acquired=acquisition, source=directory, inventory=manifest, **options):
        work = tmp_path / label
        work.mkdir()
        return resolve_source(source, inventory, acquired, work, **{**local_arguments, **options})

    def refusal(label, **options):
        with pytest.raises((ProviderFailure, KeyError)) as raised:
            lookup(label, **options)
        error = raised.value
        assert type(error) is ProviderFailure and error.problem.field == "source"
        message = error.problem.message.removeprefix("Source resolution refused: ")
        assert message != error.problem.message
        document = json.loads(message)
        assert set(document) == {"identity", "container", "tried"}
        assert document["container"] == "webm"
        return document["tried"]

    assert lookup("inventory", source=kept, inventory=copied, source_path=original).parent == tmp_path / "inventory"
    assert lookup("recorded-path") == original
    for length in (len(body) - 1, len(body) + 1):
        identity = acquisition.data["observation"]["content"]
        wrong_size = replace(acquisition, options={}, data={**acquisition.data,
            "observation": {"container": "webm", "content": {**identity, "bytes": length}}})
        assert refusal(f"wrong-size-{length}", source=kept, inventory=copied, acquired=wrong_size) == []
    explicit = tmp_path / "caller.webm"
    explicit.write_bytes(body)
    assert lookup("explicit", source_path=explicit) == explicit

    valid = _custody_replay_attachment(directory, manifest, acquisition, tmp_path / "valid",
                                       source_bytes=body)
    wrong_identity = _custody_replay_attachment(directory, manifest, acquisition, tmp_path / "wrong-identity",
        source_bytes=body, data={"identity": {"sha256": "0" * 64, "bytes": len(body)}})
    wrong_acquisition = _custody_replay_attachment(directory, manifest, acquisition, tmp_path / "wrong-acquisition",
        source_bytes=body, data={"acquisition_id": str(OpaqueId.mint(IdKind.ACQUISITION))})
    assert lookup("attachment", custody_evidence=[valid]).name == "custody-source.webm"
    assert lookup("wrong-attachments", custody_evidence=[wrong_acquisition, wrong_identity]) == original

    cli = HoldCLI(tmp_path / "new-archive")
    old = tmp_path / "old-archive"
    old.mkdir()
    held_bytes = cli.root / "retained.webm"
    held_bytes.write_bytes(body)
    unbound = tmp_path / "external"
    unbound.mkdir()
    external = unbound / "source.webm"
    external.write_bytes(body)
    (cli.root / "link").symlink_to(unbound, target_is_directory=True)

    def held(label, *, locator="retained.webm", kind="managed", **fields):
        return _custody_replay_attachment(directory, manifest, acquisition, tmp_path / label, data={
            "disposition": "held", "archive_id": ARCHIVE_ID, "root": str(old),
            "holding": {"locator": locator, "kind": kind}, **fields,
        })

    current = held("held")
    from depose.domain import EvidenceRecord, Reference, Status
    from depose.evidence import EvidenceWriter
    legacy = tmp_path / "legacy-holding"
    with EvidenceWriter(legacy, job_id=manifest.job_id, producer=manifest.producer) as writer:
        writer.add_record(acquisition)
        writer.add_record(EvidenceRecord(OpaqueId.mint(IdKind.RECORD), "source-custody", manifest.producer, {},
            Status(), (Reference(f"records/{acquisition.id}.json"),), {
                "disposition": "held", "identity": acquisition.data["observation"]["content"],
                "archive_id": ARCHIVE_ID, "root": str(cli.root),
                "holding": {"kind": "managed", "locator": "retained.webm"},
            }))
        retained_legacy = writer.finish()
    assert lookup("legacy-reference", source=legacy, inventory=retained_legacy) == held_bytes
    assert lookup("configured-archive", custody=cli.config, custodian_runner=cli, custody_evidence=[current]) == held_bytes
    assert lookup("unverified-deposit", custody=cli.config, custodian_runner=cli,
                  custody_evidence=[held("other-id", acquisition_id=str(OpaqueId.mint(IdKind.ACQUISITION)))]) == original
    assert lookup("wrong-digest", custody=cli.config, custodian_runner=cli, custody_evidence=[held(
        "another-digest", identity={"sha256": "0" * 64, "bytes": len(body)},
    )]) == original

    absent = replace(acquisition, options={})
    for tag, location, reason in (
        ("absolute", held("absolute-hold", locator=str(held_bytes)), "invalid managed locator"),
        ("relative", held("parent-hold", locator="../new-archive/retained.webm"), "invalid managed locator"),
        ("holding-kind", held("not-managed", kind="external"), "invalid managed locator"),
        ("symlink", held("symlink-hold", locator="link/source.webm"), "managed locator escapes its root"),
    ):
        tried = refusal(tag, acquired=absent, custody=cli.config, custody_evidence=[location], custodian_runner=cli)
        assert tried == [{"origin": "custody-evidence", "error": reason},
                         {"origin": "mediahold", "error": "no matching holding"}]

    remote = replace(acquisition, options={"url": "https://example.invalid/item"})

    def tool(output):
        def run(argv):
            assert argv[0] == "yt-dlp" and argv[-1] == remote.options["url"]
            assert argv[argv.index("-f") + 1] == "251"
            scoped = Path(argv[argv.index("-o") + 1]).parent
            path = output(scoped)
            return subprocess.CompletedProcess(argv, 0, path.encode(), b"")
        return run

    def downloaded(scoped, *, name="source.webm", suffix=""):
        path = scoped / name
        path.write_bytes(body)
        return str(path) + "\n" + suffix

    assert lookup("remote", acquired=remote, runner=tool(downloaded)).read_bytes() == body
    for label, output, reason in (
        ("several", lambda scoped: downloaded(scoped, suffix="another-path\n"), "return one media path"),
        ("outside", lambda scoped: str(external), "uncontained media path"),
        ("wrong-name", lambda scoped: downloaded(scoped, name="other.webm"), "uncontained media path"),
    ):
        tried = refusal(label, acquired=remote, runner=tool(output))
        assert len(tried) == 1 and tried[0]["origin"] == "recorded-url" and reason in tried[0]["error"]


def test_prior_custody_can_be_reused_only_for_verified_source_and_pcm(tmp_path):
    from io import BytesIO
    from types import SimpleNamespace
    import wave
    from depose.custody import satisfied_attachment
    from depose.domain import IdKind, OpaqueId

    body = b"captured"
    source = tmp_path / "source.webm"
    source.write_bytes(body)
    directory = tmp_path / "source-bundle"
    manifest, acquisition = _custody_replay_input(directory, source)
    stream = BytesIO()
    with wave.open(stream, "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(16000)
        output.writeframes(b"\x01\x00" * 8)
    pcm = stream.getvalue()
    preparation = SimpleNamespace(data={"output": {"sha256": str(Sha256.of(pcm)), "bytes": len(pcm)}})

    def attach(name, *, path_bytes=body, pcm_bytes=pcm, **fields):
        return _custody_replay_attachment(directory, manifest, acquisition, tmp_path / name,
                                          source_bytes=path_bytes, pcm_bytes=pcm_bytes, data=fields)

    def select(locations, *, client=None, keep_source=True, keep_pcm=False, prep=preparation):
        try:
            return satisfied_attachment(directory, manifest, acquisition, locations, client=client,
                                        only_hold=client is not None, keep_source=keep_source,
                                        keep_pcm=keep_pcm, preparation=prep)
        except (AttributeError, KeyError, TypeError) as error:
            pytest.fail(f"An independently qualified custody obligation did not resolve: {error}")

    local = attach("local")
    assert select([local])[0] == local
    valid_pcm = select([local], keep_source=False, keep_pcm=True)
    assert valid_pcm is not None and valid_pcm[0] == local
    assert select([local], keep_source=False, keep_pcm=True, prep=None) is None
    no_pcm = attach("no-pcm", pcm_bytes=None)
    wrong_pcm = attach("wrong-pcm", pcm_bytes=pcm + b"changed")
    assert select([local, no_pcm])[0] == no_pcm
    assert select([local, wrong_pcm, no_pcm], keep_pcm=True)[0] == local
    assert select([wrong_pcm, no_pcm], keep_pcm=True) is None
    wrong_source = attach("wrong-source", path_bytes=b"changed")
    wrong_id = attach("wrong-id", acquisition_id=str(OpaqueId.mint(IdKind.ACQUISITION)))
    wrong_observed = attach("wrong-observed", identity={"sha256": "0" * 64, "bytes": len(body)})
    cited = attach("cited", disposition="cited")
    assert select([wrong_source, wrong_id, wrong_observed, cited]) is None
    assert select([wrong_observed], keep_source=False, keep_pcm=True) is None
    assert select([local, wrong_source, wrong_id, wrong_observed, cited])[0] == local

    location = tmp_path / "exchange"
    location.mkdir()
    client, cli, request, receipt = _synthetic_hold_exchange(location, body=body)
    held_fields = {"disposition": "held", "archive_id": ARCHIVE_ID, "request": request, "receipt": receipt}
    valid = attach("held", path_bytes=None, **held_fields)
    foreign = attach("different-archive", path_bytes=None, **{**held_fields, "archive_id": "00000000-0000-0000-0000-000000000002"})
    wrong_kind = attach("different-disposition", **{**held_fields, "disposition": "retained-locally"})
    assert select([foreign, wrong_kind], client=client) is None
    assert select([valid]) is None
    chosen, _, verified = select([valid], client=client)
    assert chosen == valid and verified["holdings"][0]["availability"] == "present"
    cli.change_verification = lambda result: {**result, "holdings": []}
    assert select([valid], client=client) is None


def _acquisition_for_deposit(path):
    from depose.domain import EvidenceRecord, IdKind, OpaqueId, Producer, Status
    from depose.stage_tools import observe

    return EvidenceRecord(OpaqueId.mint(IdKind.ACQUISITION), "acquisition", Producer("capture", "1"),
        {"source_type": "local"}, Status(), (), {
            "observation": {"content": observe(path).to_dict(), "container": "matroska",
                "probe_argv": ["ffprobe", str(path)],
                "streams": [{"index": 0, "codec_type": "audio", "codec_name": "opus",
                             "tags": {"language": "en"}, "duration": "0"}]},
        })


def test_deposit_request_preserves_subject_source_format_and_capture_authority(tmp_path):
    from depose.custody import _deposit_request, _stream, subject
    from depose.mediahold import Client
    from depose.stage_tools import observe

    path = tmp_path / "source.webm"
    path.write_bytes(b"synthetic media")
    cli = HoldCLI(tmp_path / "hold")
    client = Client(cli.config, invoke=cli)
    acquired = _acquisition_for_deposit(path)
    identity = subject(observe(path))
    captured = "2026-01-01T00:00:00Z"
    expected = {"subject": identity, "canonical_url": None, "origin": "local", "captured_at": captured,
                "time_authority": "import", "producer": {"name": "capture", "version": "1"},
                "artifacts": [{"artifact_id": "source", "source_path": str(path), "child_id": None,
                    "role": "media", "format_id": None, "container": "matroska",
                    "streams": [{"index": 0, "kind": "audio", "codec": "opus", "language": "en",
                                 "width": None, "height": None, "duration": 0.0}],
                    "size": len(path.read_bytes()), "sha256": str(Sha256.of(path.read_bytes()))}]}
    try:
        local = _deposit_request(client, acquired, path, captured)
    except (ValueError, AttributeError, ProviderFailure) as error:
        pytest.fail(f"A qualified capture could not produce a deposit request: {error}")
    assert local == {
        "schema": "mediahold.request/1", "expected_archive_id": ARCHIVE_ID, "caller_id": "depose",
        "operation_key": f"deposit:2:{acquired.id}", "subjects": [identity],
        "profile": None, "requirements": ["media"], "bounds": {}, "deposit": [expected],
    }
    web = replace(acquired, options={"source_type": "url", "url": "https://example.invalid/original"},
                  data={**acquired.data, "canonical_url": "https://example.invalid/canonical",
                        "yt_dlp": {"package": "yt-dlp", "version": "fixture"},
                        "format_id": "251", "provenance": {"format_id": "140"}, "custody_subject": identity})
    [entry] = _deposit_request(client, web, path, captured)["deposit"]
    assert entry["origin"] == "web" and entry["time_authority"] == "fetched"
    assert entry["canonical_url"] == "https://example.invalid/canonical"
    assert entry["artifacts"][0]["format_id"] == "251"
    assert entry["producer"] == {"name": "capture", "version": "1", "downloader": {"name": "yt-dlp", "version": "fixture"}}
    with_fallback = replace(web, data={**web.data, "canonical_url": None, "format_id": None})
    [entry] = _deposit_request(client, with_fallback, path, captured)["deposit"]
    assert entry["canonical_url"] == "https://example.invalid/original" and entry["artifacts"][0]["format_id"] == "140"
    wrong = replace(web, data={**web.data, "custody_subject": {**identity, "native_id": "changed"}})
    with pytest.raises(ProviderFailure) as refusal:
        _deposit_request(client, wrong, path, captured)
    assert refusal.value.problem.field == "custody_subject"

    stream = acquired.data["observation"]["streams"][0]
    assert _stream({**stream, "duration": "N/A"})["duration"] is None
    assert _stream({**stream, "duration": ".25"})["duration"] == .25
    for value in ("-0.1", "NaN", "inf"):
        with pytest.raises(ValueError, match="finite and non-negative"):
            _stream({**stream, "duration": value})


def test_deposit_staging_checks_original_and_staged_bytes_before_custodian(tmp_path, monkeypatch):
    import fcntl
    import os
    from depose import _durability as disk
    from depose.custody import DepositFailure, _deposit_source, deposit_source
    from depose.mediahold import Client

    path = tmp_path / "source.webm"
    body = b"actual captured media"
    path.write_bytes(body)
    acquired = _acquisition_for_deposit(path)
    cli = HoldCLI(tmp_path / "hold")
    client = Client(cli.config, invoke=cli)
    stage = tmp_path / "stage"
    monkeypatch.setattr("depose.custody.staging_directory", lambda _: stage)
    timestamp = "2026-01-01T00:00:00Z"

    def refused(acquisition, field, substring, **options):
        before = list(cli.calls)
        with pytest.raises((ProviderFailure, AttributeError, TypeError, ValueError, OSError)) as refusal:
            _deposit_source(client, acquisition, path, **options)
        error = refusal.value
        assert type(error) is ProviderFailure and error.problem.field == field
        assert substring in error.problem.message and cli.calls == before

    refused(acquired, "captured_at", "recorded acquisition time")
    observation = acquired.data["observation"]
    missing_name = replace(acquired, data={**acquired.data, "observation": {**observation, "probe_argv": []}})
    with pytest.raises(DepositFailure) as invalid_stage:
        deposit_source(client, missing_name, path, captured_at=timestamp)
    assert not invalid_stage.value.indeterminate and isinstance(invalid_stage.value.__cause__, IndexError)
    assert not list(stage.iterdir())
    path.write_bytes(b"changed before staging")
    refused(acquired, "source", "differs from acquisition identity", captured_at=timestamp)
    path.write_bytes(body)

    emit = disk.publish_chunks
    for different in (path, stage / "source.webm"):
        with monkeypatch.context() as patch:
            def changed(*args, **kwargs):
                result = emit(*args, **kwargs)
                different.write_bytes(b"changed while staging")
                return result
            patch.setattr(disk, "publish_chunks", changed)
            refused(acquired, "source", "changed during deposit staging", captured_at=timestamp)
        path.write_bytes(body)
        assert not list(stage.iterdir())

    descriptor = os.open(stage, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        refused(acquired, "custody", "already in progress", captured_at=timestamp)
    finally:
        os.close(descriptor)

    cli.shared = True
    opened = []
    open_directory = disk.open_directory

    def observe_open(directory, *args, **kwargs):
        handle = open_directory(directory, *args, **kwargs)
        if Path(directory) == path.parent:
            opened.append(handle)
        return handle

    monkeypatch.setattr(disk, "open_directory", observe_open)
    try:
        result = _deposit_source(client, acquired, path, captured_at=timestamp)
    except ProviderFailure as error:
        pytest.fail(f"The independently valid staged deposit could not be verified: {error}")
    assert result.keys() == {
        "disposition", "hold_state", "custodian", "archive_id", "root", "subject", "identity",
        "request", "receipt", "verification", "holding", "shared_bytes",
    }
    assert result["disposition"] == "held" and result["hold_state"] == "verified"
    assert result["custodian"] == "mediahold" and result["archive_id"] == ARCHIVE_ID and result["root"] == str(cli.root)
    assert result["identity"] == acquired.data["observation"]["content"]
    assert result["request"]["deposit"][0]["captured_at"] == timestamp
    assert result["request"]["subjects"] == [result["subject"]]
    assert result["receipt"]["artifacts"][0]["holding"] == result["holding"]
    assert result["verification"]["holdings"][0]["sha256"] == result["identity"]["sha256"]
    assert result["shared_bytes"] == len(body)
    assert opened
    for handle in opened:
        with pytest.raises(OSError):
            os.fstat(handle)
    assert not list(stage.iterdir())


def test_bundle_custody_publishes_a_thin_attachment_and_replays_only_its_requested_destination(tmp_path, monkeypatch):
    from depose.acquire import acquire_local
    from depose.custody import DepositFailure, deposit_bundle, deposit_source, reference_audio, resolve_source
    from depose.domain import ErrorCode, EvidenceRecord, IdKind, OpaqueId, Producer, Status
    from depose.evidence import EvidenceWriter
    from depose.jobs import JobStore
    from depose.prepare import prepare_audio

    source = tmp_path / "source.m4a"
    source.write_bytes(b"original bytes")
    directory = tmp_path / "source-bundle"
    producer = Producer("synthetic", "1")
    cli = HoldCLI(tmp_path / "archive")
    tools = FakeTools(codec="aac", duration=.025)

    with JobStore(tmp_path / "jobs") as jobs:
        job = jobs.submit({"source": "synthetic"}).job_id
        with EvidenceWriter(directory, job_id=job, producer=producer) as writer:
            acquired = acquire_local(source, writer, runner=tools)
            writer.add_record(EvidenceRecord(OpaqueId.mint(IdKind.RECORD), "other", producer,
                                             {}, Status(), (acquired.record,), {"acquired_at": 569.0}))
            writer.add_record(EvidenceRecord(OpaqueId.mint(IdKind.RECORD), "provider-acquisition", producer,
                                             {}, Status(), (), {"acquired_at": 654.0}))
            writer.add_record(EvidenceRecord(OpaqueId.mint(IdKind.RECORD), "provider-acquisition", producer,
                                             {}, Status(), (acquired.record,), {"acquired_at": 86400.0}))
            with prepare_audio(acquired, writer, work_directory=tmp_path, runner=tools):
                original = writer.finish()
        body = read_bytes(directory / "manifest.json")

        def deposit(label, **options):
            dest = tmp_path / label
            try:
                return deposit_bundle(directory, bundle_dir=dest, store=jobs, runner=tools,
                                      **{"custody": {}, "only_hold": False, **options})
            except (ProviderFailure, KeyError) as error:
                pytest.fail(f"A registered custody replay could not complete: {error}")

        def clean_recovery():
            return not list((tmp_path / "source-recovery" / str(job)).glob("deposit-*"))

        def contact(*args, **kwargs):
            pytest.fail("Citation-only custody consulted the custodian")

        cited = deposit("cite", keep_source=False, custody=cli.config, custodian_runner=contact)
        assert cited.status.processing is Processing.SUCCEEDED and clean_recovery()
        cited_data = cited.data["source_custody"]
        assert cited_data.keys() >= {"disposition", "identity"}
        assert cited_data["disposition"] == "cited" and cited_data["identity"] == acquired.facts.content.to_dict()
        assert "source" not in cited_data and "prepared_audio" not in cited_data

        def from_expected_source(*args, source_path, **kwargs):
            assert source_path == source
            return reference_audio(*args, source_path=source_path, **kwargs)

        def qualified_resolver(*args, **kwargs):
            if "custodian_runner" in kwargs:
                assert callable(kwargs["custodian_runner"])
            return resolve_source(*args, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr("depose.custody.reference_audio", from_expected_source)
            patch.setattr("depose.custody.resolve_source", qualified_resolver)
            local = deposit("local", keep_source=True, keep_pcm=True)
        assert local.status.processing is Processing.SUCCEEDED and clean_recovery()
        data = local.data["source_custody"]
        assert data.keys() >= {"disposition", "hold_state", "identity", "reason", "source",
                                "prepared_audio", "pcm", "source_bundle", "acquisition_id"}
        assert data["disposition"] == "retained-locally" and data["hold_state"] == "not-deposited"
        assert data["identity"] == acquired.facts.content.to_dict() and isinstance(data["reason"], str)
        attachment, _ = _records(Path(local.data["bundle_dir"]))
        roles = {a.role for a in attachment.files}
        assert roles == {"source-manifest", "acquired-media", "retained-audio", "reference-pcm"}
        assert data["source_bundle"].keys() == {"id", "manifest", "manifest_sha256"}
        assert data["source_bundle"]["id"] == str(original.id)
        assert data["acquisition_id"] == str(acquired.id)
        assert deposit("local", keep_source=True, keep_pcm=True).data["reused"] is True
        saved = deposit("separate", keep_source=True, keep_pcm=True)
        assert saved.data["bundle_dir"] == str(tmp_path / "separate") and not saved.data.get("reused")

        with monkeypatch.context() as patch:
            patch.setattr("depose.custody.reference_audio", from_expected_source)
            pcm_only = deposit("only-pcm", keep_source=False, keep_pcm=True, source_path=source)
        assert pcm_only.status.processing is Processing.SUCCEEDED
        assert pcm_only.data["source_custody"]["pcm_retention"] == {"status": "retained"}

        def recorded_time(client, acquisition, path, *, captured_at):
            assert captured_at == "1970-01-02T00:00:00Z"
            return deposit_source(client, acquisition, path, captured_at=captured_at)

        def configured_resolver(*args, custodian_runner, **kwargs):
            assert custodian_runner is cli
            return resolve_source(*args, custodian_runner=custodian_runner, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr("depose.custody.deposit_source", recorded_time)
            patch.setattr("depose.custody.resolve_source", configured_resolver)
            held = deposit("held", keep_source=True, only_hold=True, custody=cli.config, custodian_runner=cli)
        assert held.status.processing is Processing.SUCCEEDED and clean_recovery()
        data = held.data["source_custody"]
        assert data["disposition"] == "held"
        assert not ({"prepared_audio", "prepared_audio_reason"} & data.keys())
        assert data["request"]["deposit"][0]["captured_at"] == acquired.observation.data["captured_at"]
        assert deposit("held", keep_source=True, only_hold=True, custody=cli.config, custodian_runner=cli).data["reused"]

        def failed(*args, **kwargs):
            raise DepositFailure("synthetic custody refused after start", indeterminate=True)

        with monkeypatch.context() as patch:
            patch.setattr("depose.custody.deposit_source", failed)
            failure = deposit("failure", keep_source=True, keep_pcm=True, only_hold=True,
                              custody=cli.config, custodian_runner=cli)
        assert failure.status.processing is Processing.FAILED
        assert failure.problems[0].code is ErrorCode.INVALID_REQUEST
        data = failure.data["source_custody"]
        assert data.keys() >= {"disposition", "identity", "reason", "hold_state", "recovery_source",
                                "recovery_directory", "pcm_retention"}
        assert data["disposition"] == "not-kept" and data["identity"] == acquired.facts.content.to_dict()
        assert "synthetic custody refused after start" in data["reason"]
        assert data["hold_state"] == "indeterminate"
        assert Path(data["recovery_source"]).read_bytes() == source.read_bytes()
        assert Path(data["recovery_directory"]).is_dir()
        assert data["pcm_retention"] == {"status": "not-attempted", "reason": "Source custody failed"}
        assert read_bytes(directory / "manifest.json") == body and verify_bundle(directory) == ()

        for destination in (directory, directory / "nested"):
            with pytest.raises(ProviderFailure) as refusal:
                deposit_bundle(directory, bundle_dir=destination, store=jobs, custody={}, keep_source=False)
            assert refusal.value.problem.field == "bundle_dir"

        def changing_manifest(path):
            raw = read_bytes(path)
            if path == directory / "manifest.json":
                observed.append(path)
                if len(observed) == 2:
                    return raw + b" "
            return raw

        observed = []
        with monkeypatch.context() as patch:
            patch.setattr("depose.evidence.read_bytes", changing_manifest)
            with pytest.raises(ProviderFailure) as refusal:
                deposit_bundle(directory, bundle_dir=tmp_path / "changed", store=jobs, custody={}, keep_source=False)
        assert refusal.value.problem.field == "source"
        assert "changed during custody evidence publication" in refusal.value.problem.message
        assert all(location.bundle_dir != str(tmp_path / "changed") for location in jobs.custody_locations(job))

        raw = tmp_path / "without-preparation"
        _custody_replay_input(raw, source)
        unprepared = deposit_bundle(raw, bundle_dir=tmp_path / "raw", store=jobs, custody={}, only_hold=False)
        assert unprepared.status.processing is Processing.SUCCEEDED
        assert unprepared.data["source_custody"]["disposition"] == "retained-locally"
        assert "prepared_audio" not in unprepared.data["source_custody"]
        missing_pcm = deposit_bundle(raw, bundle_dir=tmp_path / "missing-pcm", store=jobs, custody={},
                                     keep_source=False, keep_pcm=True)
        assert missing_pcm.status.processing is Processing.FAILED
        assert missing_pcm.problems[0].field == "reference_pcm"
        assert "requires recorded preparation" in missing_pcm.data["source_custody"]["pcm_retention"]["reason"]

        native_tools = FakeTools(codec="opus", duration=.025)
        native_bundle = tmp_path / "native-source"
        with EvidenceWriter(native_bundle, job_id=job, producer=producer) as writer:
            native = acquire_local(source, writer, runner=native_tools)
            with prepare_audio(native, writer, work_directory=tmp_path, runner=native_tools):
                writer.finish()
        native_custody = deposit_bundle(native_bundle, bundle_dir=tmp_path / "native-custody",
                                       store=jobs, custody={}, only_hold=False, runner=native_tools)
        assert native_custody.status.processing is Processing.SUCCEEDED
        assert "prepared_audio" not in native_custody.data["source_custody"]

        empty = tmp_path / "without-acquisition"
        with EvidenceWriter(empty, job_id=job, producer=producer) as writer:
            writer.finish()
        with pytest.raises((ProviderFailure, IndexError)) as refusal:
            deposit_bundle(empty, bundle_dir=tmp_path / "invalid-citation", store=jobs, custody={}, keep_source=False)
        assert type(refusal.value) is ProviderFailure
        assert refusal.value.problem.field == "source" and "exactly one acquisition" in refusal.value.problem.message


def test_custody_registration_requires_matching_source_job_and_successful_retention(tmp_path):
    from dataclasses import replace

    from depose.custody import valid_attachment
    from depose.domain import EvidenceRecord, IdKind, OpaqueId, Processing, Sha256, Status
    from depose.evidence import EvidenceWriter
    from depose.jobs import CustodyLocation

    original = tmp_path / "recorded.webm"
    original.write_bytes(b"example retained capture")
    source = tmp_path / "source"
    manifest, acquisition = _custody_replay_input(source, original)
    body = read_bytes(source / "manifest.json")
    digest = Sha256.of(body)
    job = manifest.job_id

    def attach(name, *, kind="source-custody", status=Processing.SUCCEEDED, disposition="held", cardinality=1):
        target = tmp_path / name
        with EvidenceWriter(target, job_id=job, producer=manifest.producer) as output:
            reference = output.add_bytes(body, extension="json", role="source-manifest")
            details = {"source_bundle": {"id": str(manifest.id), "manifest_sha256": str(digest),
                                         "manifest": reference.to_dict()},
                       "acquisition_id": str(acquisition.id), "disposition": disposition}
            for _ in range(cardinality):
                output.add_record(EvidenceRecord(OpaqueId.mint(IdKind.RECORD), kind, manifest.producer, {}, Status(status),
                                                (reference,), details))
            thin = output.finish()
        return CustodyLocation(str(target), Sha256.of(thin.to_bytes()), digest, manifest.id, acquisition.id)

    def qualified(identifier, location):
        try:
            return valid_attachment(identifier, location)
        except (AttributeError, IndexError, KeyError, TypeError) as error:
            pytest.fail(f"The custody registration did not return a typed attachment decision: {error}")

    positive = attach("held")
    assert qualified(job, positive)
    assert qualified(job, attach("local", disposition="retained-locally"))
    assert not qualified(OpaqueId.mint(IdKind.JOB), positive)
    assert not qualified(job, replace(positive, source_bundle_id=OpaqueId.mint(IdKind.BUNDLE)))
    assert not qualified(job, replace(positive, manifest_sha256=Sha256.of(b"wrong manifest")))
    for name, options in (
        ("failed", {"status": Processing.FAILED}), ("cited", {"disposition": "cited"}),
        ("empty", {"cardinality": 0}), ("multiple", {"cardinality": 2}),
        ("unrelated", {"kind": "unrelated"}),
    ):
        assert not qualified(job, attach(name, **options))
    assert not qualified(job, replace(positive, bundle_dir=str(tmp_path / "absent")))


def test_mediahold_availability_checks_closed_schema_and_bound_archive_identity(tmp_path):
    from subprocess import CompletedProcess

    from depose import mediahold
    from depose.domain import json_bytes

    mediahold._closed({"required": True, "allowed": 1}, {"required"}, {"allowed"})
    for data in ([], {"allowed": 1}, {"required": True, "foreign": 1}):
        with pytest.raises((ValueError, TypeError, AttributeError)) as error:
            mediahold._closed(data, {"required"}, {"allowed"})
        assert type(error.value) is ValueError and "document fields" in str(error.value)

    hold = HoldCLI(tmp_path / "hold")
    header = hold.root / "archive.json"
    original = json.loads(header.read_bytes())
    good = {"schema": "mediahold.resolve/1", "items": []}
    for name, archive, configuration, resolved in (
        ("valid", original, hold.config, good),
        ("wrong-custodian", original, {**hold.config, "custodian": "other"}, good),
        ("wrong-archive", {**original, "archive_id": "other"}, hold.config, good),
        ("wrong-schema", {**original, "schema": "mediahold.archive/1"}, hold.config, good),
        ("untyped-case", {**original, "case_sensitive": 0}, hold.config, good),
        ("nonempty-availability", original, hold.config, {**good, "items": ["unrequested"]}),
        ("extra-availability-key", original, hold.config, {**good, "unrequested": True}),
        ("missing-availability-key", original, hold.config, {"schema": good["schema"]}),
        ("nondocument-availability", original, hold.config, []),
    ):
        header.write_bytes(json_bytes(archive))
        calls = []

        def invoke(argv, **options):
            calls.append(json.loads(options["input"]))
            assert argv[1] == "resolve"
            return CompletedProcess(argv, 0, json_bytes({"schema": "mediahold.result/1", "ok": True, "result": resolved}))

        if name == "valid":
            try:
                client = mediahold.Client(configuration, invoke=invoke)
            except mediahold.HoldUnavailable as error:
                pytest.fail(f"A verified hold could not establish availability: {error}")
            assert client.archive_id == hold.config["archive_id"] and client.case_sensitive is True
            [request] = calls
            assert request["subjects"] == request["requirements"] == []
            assert request["expected_archive_id"] == hold.config["archive_id"]
        else:
            with pytest.raises(mediahold.HoldUnavailable):
                mediahold.Client(configuration, invoke=invoke)
            assert bool(calls) is ("availability" in name)


def test_hold_deposit_keeps_incomplete_and_unavailable_authority_as_distinct_refusals(tmp_path):
    from subprocess import CompletedProcess
    from types import SimpleNamespace

    from depose import custody, mediahold
    from depose.domain import json_bytes
    from depose.stage_tools import observe

    hold = HoldCLI(tmp_path / "hold")
    source = tmp_path / "example.bin"
    source.write_bytes(b"example bytes")
    expected = observe(source)
    subject = custody.subject(expected)
    operations = []

    def invoke(argv, **options):
        operations.append(argv[1])
        if argv[1] == "resolve":
            return hold(argv, **options)
        if len(operations) == 2:
            raise OSError("synthetic unavailable process")
        return CompletedProcess(argv, 0, json_bytes({"schema": "mediahold.result/1", "ok": True, "result": {}}))

    client = mediahold.Client(hold.config, invoke=invoke)
    request = client.request("example-deposit", [subject])
    with pytest.raises((mediahold.HoldUnavailable, mediahold.CustodyError)) as unavailable:
        client.deposit(request)
    assert type(unavailable.value) is mediahold.HoldUnavailable
    assert "synthetic unavailable process" in str(unavailable.value)
    with pytest.raises(ValueError) as malformed:
        client.deposit(request)
    assert type(malformed.value) is mediahold.CustodyError
    assert "invalid or unverified custody" in str(malformed.value)
    assert operations == ["resolve", "deposit", "deposit"]

    base = {"sha256": str(expected.sha256), "size": expected.bytes}
    valid_locator = f"depose/sources/{expected.sha256}/renditions/self/media/example.bin"

    def looked_up(argv, **options):
        assert argv[1] == "resolve"
        holdings = [{**base, "holding": {"kind": kind, "locator": valid_locator}}
                    for kind in kinds]
        return CompletedProcess(argv, 0, json_bytes({"schema": "mediahold.result/1", "ok": True,
            "result": {"schema": "mediahold.resolve/1", "items": [
                {"subject": subject, "captures": [{"artifacts": holdings}]}]}}))

    kinds = ("managed",)
    acquired = SimpleNamespace(data={})
    try:
        found = custody._holdings(hold.config, acquired, expected, looked_up)
    except ValueError as error:
        pytest.fail(f"Qualified managed holding could not be recovered: {error}")
    assert found == [hold.root / valid_locator]
    kinds = ("managed", "undeclared")
    with pytest.raises((ValueError, UnboundLocalError)) as refusal:
        custody._holdings(hold.config, acquired, expected, looked_up)
    assert type(refusal.value) is ValueError and str(refusal.value) == "invalid mediahold holding"


def test_custody_attachment_list_qualifies_source_digest_and_both_failure_coordinates(tmp_path, monkeypatch):
    from depose import custody
    from depose.domain import Artifact, EvidenceRecord, IdKind, OpaqueId, Producer, Status
    from depose.jobs import CustodyLocation
    from support.evidence import bundle

    directory = tmp_path / "source"
    source_manifest = bundle(directory)
    source_digest = Sha256.of(read_bytes(directory / "manifest.json"))
    producer = Producer("fixture", "1")
    acquisition = OpaqueId.mint(IdKind.ACQUISITION)
    records, attempted = {}, []
    locations = []
    for name, processing, disposition in (
        ("success", Processing.SUCCEEDED, "held"),
        ("failed-status", Processing.FAILED, "held"),
        ("not-kept", Processing.SUCCEEDED, "not-kept"),
        ("source-digest", Processing.SUCCEEDED, "held"),
    ):
        location = CustodyLocation(str(tmp_path / name), source_digest,
            Sha256.of(b"previous source") if name == "source-digest" else source_digest,
            source_manifest.id, acquisition)
        locations.append(location)
        records[location.bundle_dir] = EvidenceRecord(OpaqueId.mint(IdKind.RECORD), "source-custody", producer,
            {}, Status(processing), (), {"disposition": disposition, "reason": name})

    def linked(manifest, location, digest):
        assert manifest.id == source_manifest.id and digest == source_digest
        attempted.append(location)
        return manifest, records[location.bundle_dir]

    monkeypatch.setattr(custody, "_custody_attachment", linked)
    warnings = []
    attached = custody.load_custody_evidence(directory, source_manifest, [location.to_dict() for location in locations],
                                              warnings=warnings)
    assert attempted == locations[:3]
    assert attached == [(locations[0], source_manifest, records[locations[0].bundle_dir])]
    assert [item["message"] for item in warnings] == ["Source custody failed: failed-status", "Source custody failed: not-kept"]

    artifact = Artifact("files/example", source_digest, 1, "retained-audio")
    evidence = replace(source_manifest, files=(artifact,))
    try:
        valid = custody._retained_identity(evidence, "not a reference", {"sha256": str(source_digest), "bytes": 1},
                                           "retained-audio")
    except (AttributeError, TypeError) as error:
        pytest.fail(f"An unqualified custody reference escaped its typed decision: {error}")
    assert valid is False


def test_mediahold_requests_distinguish_default_requirements_and_receipt_operation_id(tmp_path):
    from depose import mediahold

    hold = HoldCLI(tmp_path / "hold")
    client = mediahold.Client(hold.config, invoke=hold)
    assert client.request("probe", [])["requirements"] == ["media"]
    explicit = client.request("probe", [], requirements=[])
    assert explicit["requirements"] == []
    assert mediahold.request_digest(dict(explicit, operation_id="first")) == mediahold.request_digest(
        dict(explicit, operation_id="second"))
    assert mediahold.request_digest(explicit) != mediahold.request_digest(dict(explicit, operation_key="another"))
