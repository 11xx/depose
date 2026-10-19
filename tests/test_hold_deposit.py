import copy
import json
import shutil
import subprocess
from dataclasses import replace
from pathlib import Path

import pytest

from ai_transcribe.cloud import HTTPResponse
from ai_transcribe.custody import deposit_bundle, resolve_source
from ai_transcribe.domain import Processing, ProviderFailure, Sha256
from ai_transcribe.everyday import _records
from ai_transcribe.evidence import read_bytes, verify_bundle
from ai_transcribe.mediahold import request_digest
from ai_transcribe.provider import provide
from ai_transcribe.settings import settings_path
from test_media_stages import FakeTools
from test_provider_surface import context

ARCHIVE_ID = "00000000-0000-0000-0000-000000000001"


@pytest.fixture(autouse=True)
def custody_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))


class HoldCLI:
    def __init__(self, root):
        self.root = root
        root.mkdir()
        (root / "archive.json").write_text(json.dumps({"schema": "mediahold.archive/2", "archive_id": ARCHIVE_ID,
            "case_sensitive": True, "created_at": "2026-01-01T00:00:00Z"}))
        self.config = {"custodian": "mediahold", "root": str(root), "archive_id": ARCHIVE_ID}
        self.calls = []
        self.receipts = {}
        self.shared = False
        self.exit = None
        self.change_receipt = lambda value: value
        self.change_verification = lambda value: value
        self.duplicate_json = False
        self.corrupt_bytes = False

    def __call__(self, argv, **options):
        assert argv == ["mediahold", argv[1], "--root", str(self.root), "--request", "-", "--json"]
        assert options["timeout"] == 30
        request = json.loads(options["input"])
        self.calls.append((argv[1], request))
        if self.exit and argv[1] == self.exit[0]:
            return subprocess.CompletedProcess(argv, self.exit[1], b"{}", b"fixture failure")
        if argv[1] == "resolve":
            value = {"schema": "mediahold.resolve/1", "items": [] if not request["subjects"] else [
                {"subject": request["subjects"][0], "found": False, "captures": []}]}
        elif argv[1] == "deposit":
            [entry] = request["deposit"]
            [declared] = entry["artifacts"]
            digest = request_digest(request)
            key = request["operation_key"]
            if key in self.receipts:
                assert self.receipts[key]["request_digest"] == digest, "replay conflicts with historical request"
            else:
                locator = f"ai-transcribe/sources/{declared['sha256']}/renditions/self/{declared['format_id'] or 'media'}/{declared['sha256']}{Path(declared['source_path']).suffix}"
                held = self.root / locator
                held.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(declared["source_path"], held)
                if self.corrupt_bytes:
                    held.write_bytes(b"corrupt holding")
                artifact = {k: v for k, v in declared.items() if k != "source_path"}
                artifact.update(derived_from=[], holding={"kind": "managed", "locator": locator, "name": None,
                    "verified_at": "2026-01-01T00:00:00Z", **({"shared_with": "example/media/peer.webm"} if self.shared else {})})
                self.receipts[key] = {"schema": "mediahold.receipt/1", "archive_id": ARCHIVE_ID, "operation_id": "operation-example",
                    "caller_id": request["caller_id"], "operation_key": key, "request_digest": digest,
                    "committed_at": "2026-01-01T00:00:00Z", "acquisitions": ["capture-example"], "profile_digest": None,
                    "outcomes": [{"subject": request["subjects"][0], "status": "satisfied", "failures": [],
                        "coverage": {"fulfilled": ["media"], "missing": [], "unknown": []}}], "artifacts": [artifact]}
            value = self.change_receipt(copy.deepcopy(self.receipts[key]))
        elif argv[1] == "verify":
            artifacts = [r["artifacts"][0] for r in self.receipts.values()]
            value = self.change_verification({"schema": "mediahold.verify/1", "ok": True, "issues": [], "holdings": [
                {"artifact_id": a["artifact_id"], "capture_locator": "example/capture.json", "sha256": a["sha256"], "size": a["size"],
                    **{k: a["holding"][k] for k in ("kind", "locator", "name")}, "availability": "present",
                    "checked_at": "2026-01-01T00:00:00Z"} for a in artifacts]})
        else:
            pytest.fail("unexpected mediahold verb")
        body = json.dumps({"schema": "mediahold.result/1", "ok": True, "result": value}).encode()
        if self.duplicate_json and argv[1] == "deposit":
            body = body.replace(b'"ok": true', b'"ok": true, "ok": true', 1)
        status = 5 if argv[1] == "verify" and not value["ok"] else 0
        return subprocess.CompletedProcess(argv, status, body, b"")


def transcribe(context, *, cli=None, tools=None, **options):
    request, policy, store = context
    return provide(replace(request, engine="openai", model="gpt-transcribe", **options), store=store, policy=policy,
                   runner=tools or FakeTools(duration=1), custodian_runner=cli,
                   http_transport=lambda request: HTTPResponse(200, b'{"text":"Example"}'))


def custody_record(directory):
    return next(r for r in reversed(_records(directory)[1]) if r.kind == "source-custody")


@pytest.mark.parametrize("configured", [False, True])
def test_cite_only_never_consults_or_deposits_in_hold(context, tmp_path, configured):
    cli = HoldCLI(tmp_path / "hold")
    result = transcribe(context, custody=cli.config if configured else {},
                        cli=lambda *a, **k: pytest.fail("cite-only invoked mediahold"))
    assert result.status.processing is Processing.SUCCEEDED
    assert result.data["source_custody"]["disposition"] == "cited"
    assert custody_record(Path(context[0].bundle_dir)).data["disposition"] == "cited"


@pytest.mark.parametrize("source_type,only_hold", [("local", False), ("local", True), ("url", False), ("url", True)])
def test_explicit_deposit_binds_source_and_verifies_before_reporting_held(context, tmp_path, source_type, only_hold):
    cli = HoldCLI(tmp_path / "hold")
    cli.shared = True
    original = Path(context[0].source).read_bytes()
    options = {"source": "https://www.example.com/watch/example", "info_json": None} if source_type == "url" else {}
    result = transcribe(context, cli=cli, custody=cli.config, retain_source=not only_hold,
                        keep_source_in_hold=only_hold, **options)
    assert result.status.processing is Processing.SUCCEEDED
    assert [c[0] for c in cli.calls] == ["resolve", "deposit", "verify"]
    _, request = cli.calls[1]
    [capture] = request["deposit"]
    assert request["caller_id"] == "ai-transcribe"
    assert capture["subject"]["platform"] == "ai-transcribe"
    assert capture["subject"]["kind"] == "sources"
    assert capture["captured_at"].endswith("Z")
    assert capture["origin"] == ("web" if source_type == "url" else "local")
    assert capture["time_authority"] == ("fetched" if source_type == "url" else "import")
    assert capture["canonical_url"] == options.get("source")
    directory = Path(context[0].bundle_dir)
    manifest, records = _records(directory)
    acquisition = next(r for r in records if r.kind == "acquisition")
    assert capture["subject"] == acquisition.data["custody_subject"]
    assert capture["artifacts"][0]["sha256"] == acquisition.data["observation"]["content"]["sha256"]
    assert capture["artifacts"][0]["streams"][0]["kind"] == "audio"
    assert "acquired-media" not in {a.role for a in manifest.files}
    assert result.data["source_custody"]["disposition"] == "held"
    assert result.data["source_custody"]["shared_bytes"] == capture["artifacts"][0]["size"]
    assert any(h.path == f"records/{custody_record(directory).id}.json" for h in result.handles)
    assert not list(directory.parent.glob(".custody-source/*/source.*"))
    assert Path(context[0].source).read_bytes() == original
    assert verify_bundle(directory) == ()


@pytest.mark.parametrize("availability", ["unconfigured", "missing-root", "missing-cli", "timeout", "storage"])
def test_keep_falls_back_locally_when_hold_unavailable(context, tmp_path, availability):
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
    elif availability == "timeout":
        def timeout(*a, **k):
            raise subprocess.TimeoutExpired("mediahold", 30)
        cli = timeout
    else:
        cli.exit = ("deposit", 6)
    result = transcribe(context, cli=cli, custody=config, retain_source=True, tools=FakeTools(codec="aac", duration=1))
    assert result.status.processing is Processing.SUCCEEDED
    assert result.data["source_custody"]["disposition"] == "retained-locally"
    assert result.data["source_custody"]["reason"]
    manifest, _ = _records(Path(context[0].bundle_dir))
    assert {"acquired-media", "retained-audio"} <= {a.role for a in manifest.files}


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
    result = transcribe(context, cli=cli, custody=config, keep_source_in_hold=True, tools=tools)
    assert result.status.processing is Processing.FAILED
    assert "before acquisition" in result.problems[0].message
    assert tools.argv == []
    assert not any(r.kind == "acquisition" for r in _records(Path(context[0].bundle_dir))[1])


def test_existing_bundle_deposit_reuses_verified_attachment_and_preserves_original(context, tmp_path):
    result = transcribe(context)
    assert result.status.processing is Processing.SUCCEEDED
    directory = Path(context[0].bundle_dir)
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
    Path(context[0].source).unlink()
    manifest, evidence = _records(directory)
    acquisition = next(r for r in evidence if r.kind == "acquisition")
    work = tmp_path / "resolution"
    work.mkdir()
    resolved = resolve_source(directory, manifest, acquisition, work, custody={},
                              custodian_runner=lambda *a, **k: pytest.fail("recorded locator requires no CLI"))
    assert str(Sha256.of(resolved.read_bytes())) == acquisition.data["observation"]["content"]["sha256"]


def test_hold_failure_after_admission_refuses_without_local_source(context, tmp_path):
    cli = HoldCLI(tmp_path / "hold")
    cli.exit = ("deposit", 6)
    result = transcribe(context, cli=cli, custody=cli.config, keep_source_in_hold=True)
    assert result.status.processing is Processing.FAILED
    assert "Source hold failed" in result.problems[0].message
    manifest, records = _records(Path(context[0].bundle_dir))
    assert not {"acquired-media", "retained-audio"} & {a.role for a in manifest.files}
    assert not any(r.kind == "preparation" for r in records)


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
            holding["locator"] = holding["locator"].replace("ai-transcribe/sources", "other/sources")
        elif kind == "traversal":
            holding["locator"] = "../escape.webm"
        elif kind == "rendition":
            holding["locator"] = holding["locator"].replace("/self/media/", "/other/media/")
        elif kind == "shared":
            holding["shared_with"] = "../escape.webm"
    return receipt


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
    assert [verb for verb, _ in cli.calls] == ["resolve", "deposit"]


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


def test_cli_hold_only_refuses_before_url_metadata_or_acquisition(tmp_path, monkeypatch, capsys):
    from ai_transcribe.cli import main
    monkeypatch.setattr("ai_transcribe.everyday.inspect_source", lambda *a, **k: pytest.fail("inspected source before hold admission"))
    assert main(["https://www.example.com/watch/example", "--keep-source-in-hold", "--output-dir", str(tmp_path / "output")]) == 2
    assert "before acquisition" in capsys.readouterr().err
    assert not (tmp_path / "output").exists()


@pytest.mark.parametrize("only_hold", [False, True])
def test_held_nonopus_preserves_prepared_audio_only_for_keep_fallback_policy(context, tmp_path, only_hold):
    cli = HoldCLI(tmp_path / "hold")
    result = transcribe(context, cli=cli, custody=cli.config, retain_source=True,
                        keep_source_in_hold=only_hold, tools=FakeTools(codec="aac", duration=1))
    assert result.status.processing is Processing.SUCCEEDED
    manifest, records = _records(Path(context[0].bundle_dir))
    assert "acquired-media" not in {a.role for a in manifest.files}
    assert ("retained-audio" in {a.role for a in manifest.files}) is not only_hold
    assert next(r for r in records if r.kind == "preparation").options["retain_source"] is not only_hold


def test_custody_configuration_and_keep_default_are_frozen_on_submission(context, tmp_path):
    from ai_transcribe.provider import submit, run
    cli = HoldCLI(tmp_path / "hold")
    request, policy, store = context
    settings = settings_path()
    settings.parent.mkdir(parents=True)
    settings.write_text(f'[custody]\nretain_source = true\ncustodian = "mediahold"\nroot = "{cli.root}"\narchive_id = "{ARCHIVE_ID}"\n')
    submitted = submit(replace(request, engine="openai", model="gpt-transcribe"), store=store)
    snapshot = store.job_status(submitted.job_id).submission.request
    assert snapshot["custody"] == {**cli.config, "retain_source": True}
    assert snapshot["retain_source"] is True
    settings.write_text('[custody]\nretain_source = false\n')
    result = run(submitted.job_id, store=store, policy=policy, runner=FakeTools(duration=1), custodian_runner=cli,
                 http_transport=lambda request: HTTPResponse(200, b'{"text":"Example"}'))
    assert result.status.processing is Processing.SUCCEEDED
    assert result.data["source_custody"]["disposition"] == "held"


def test_custody_cli_deposit_reports_contribution_and_shared_bytes(context, tmp_path, monkeypatch, capsys):
    from ai_transcribe.cli import main
    from ai_transcribe.custody import report_custody
    assert transcribe(context).status.processing is Processing.SUCCEEDED
    cli = HoldCLI(tmp_path / "hold")
    cli.shared = True
    settings = settings_path()
    settings.parent.mkdir(parents=True)
    settings.write_text(f'[custody]\ncustodian = "mediahold"\nroot = "{cli.root}"\narchive_id = "{ARCHIVE_ID}"\n')
    monkeypatch.setattr("ai_transcribe.mediahold.subprocess.run", cli)
    destination = tmp_path / "custody-evidence"
    assert main(["custody", "deposit", context[0].bundle_dir, "--bundle-dir", str(destination), "--json"]) == 0
    envelope = json.loads(capsys.readouterr().out)
    assert envelope["data"]["bundle_dir"] == str(destination)
    assert envelope["data"]["source_custody"]["disposition"] == "held"
    assert envelope["data"]["source_custody"]["shared_bytes"] > 0
    report_custody(_records(destination)[1])
    output = capsys.readouterr().err
    assert "Source: held" in output and "Shared source bytes:" in output


def test_keep_flags_are_mutually_exclusive():
    from ai_transcribe.cli import _parse_args
    with pytest.raises(ProviderFailure):
        _parse_args(["/srv/media/source.webm", "--keep-source", "--keep-source-in-hold"])


@pytest.mark.parametrize("duration,expected", [("12.5", 12.5), ("0", 0.0), ("N/A", None), (None, None)])
def test_ffprobe_shaped_deposit_validates_against_mediahold_schema(context, tmp_path, monkeypatch, duration, expected):
    import sys
    monkeypatch.setattr(sys, "dont_write_bytecode", True)
    schema = pytest.importorskip("mediahold.schema")
    class ProbeTools(FakeTools):
        def __call__(self, argv):
            result = super().__call__(argv)
            if argv[0] == "ffprobe" and argv[1] != "-version":
                value = json.loads(result.stdout)
                value["streams"][0]["duration"] = duration
                return subprocess.CompletedProcess(
                    argv, result.returncode, json.dumps(value).encode(), result.stderr)
            return result
    cli = HoldCLI(tmp_path / "hold")
    result = transcribe(context, cli=cli, custody=cli.config, retain_source=True, tools=ProbeTools(duration=1))
    assert result.status.processing is Processing.SUCCEEDED
    request = next(request for verb, request in cli.calls if verb == "deposit")
    assert request["deposit"][0]["artifacts"][0]["streams"][0]["duration"] == expected
    assert schema.validate("request", request) == request


@pytest.mark.parametrize("duration", ["NaN", "inf", "-1"])
def test_invalid_stream_duration_is_refused(duration):
    from ai_transcribe.custody import _stream
    with pytest.raises(ValueError, match="finite and non-negative"):
        _stream({"index": 0, "codec_type": "audio", "duration": duration})


def test_verification_ignores_unrelated_unavailable_holding(context, tmp_path):
    cli = HoldCLI(tmp_path / "hold")
    def unrelated(value):
        value["ok"] = False
        value["issues"] = [{"code": "missing", "locator": "example/unrelated.webm"}]
        value["holdings"].append({**value["holdings"][0], "locator": "example/unrelated.webm", "availability": "missing"})
        return value
    cli.change_verification = unrelated
    result = transcribe(context, cli=cli, custody=cli.config, retain_source=True)
    assert result.status.processing is Processing.SUCCEEDED
    assert result.data["source_custody"]["disposition"] == "held"


@pytest.mark.parametrize("suffix,expected", [("abcdefghijkl", "abcdefghijkl"), ("abcdefghijklm", "bin")])
def test_source_extensions_follow_mediahold_portable_limit(suffix, expected):
    from ai_transcribe.acquire import _extension
    assert _extension(Path("/srv/media/source." + suffix)) == expected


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
        monkeypatch.setattr("ai_transcribe.custody._deposit_source", unavailable)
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
                path = Path(custody_record(Path(context[0].bundle_dir)).data["recovery_source"])
                assert path.read_bytes() == tools.download_bytes
            return original(identifier, outcome, **options)
        monkeypatch.setattr(context[2], "record_outcome", record_failure)
    config = cli.config if isinstance(cli, HoldCLI) else invoke.config
    result = transcribe(context, cli=cli, custody=config, tools=tools,
        source="https://www.example.com/watch/example", info_json=None,
        retain_source=not only_hold, keep_source_in_hold=only_hold)
    data = result.data["source_custody"]
    assert data["hold_state"] == ("not-deposited" if failure == "staging" else "indeterminate")
    assert data["reason"]
    directory = Path(context[0].bundle_dir)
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


def test_deposit_replay_survives_bundle_relocation(context, tmp_path):
    assert transcribe(context, retain_source=True).status.processing is Processing.SUCCEEDED
    directory = Path(context[0].bundle_dir)
    cli = HoldCLI(tmp_path / "hold")
    first = deposit_bundle(directory, custody=cli.config, custodian_runner=cli)
    from ai_transcribe.custody import unregister_attachment
    unregister_attachment(first.job_id, first.data["bundle_dir"], confirm=True)
    moved = tmp_path / "relocated-evidence"
    shutil.copytree(directory, moved)
    shutil.rmtree(directory)
    Path(context[0].source).unlink()
    result = deposit_bundle(moved, custody=cli.config, custodian_runner=cli)
    assert result.status.processing is Processing.SUCCEEDED
    requests = [request for verb, request in cli.calls if verb == "deposit"]
    assert requests[0] == requests[1]
    assert len(cli.receipts) == 1


def test_bundle_deposit_failure_preserves_reacquired_download(context, tmp_path):
    tools = FakeTools(duration=1)
    assert transcribe(context, source="https://www.example.com/watch/example", info_json=None, tools=tools).status.processing is Processing.SUCCEEDED
    cli = HoldCLI(tmp_path / "hold")
    cli.exit = ("deposit", 5)
    result = deposit_bundle(context[0].bundle_dir, custody=cli.config, custodian_runner=cli, runner=tools)
    assert result.status.processing is Processing.FAILED
    data = result.data["source_custody"]
    assert data["hold_state"] == "indeterminate"
    assert Path(data["recovery_source"]).read_bytes() == tools.download_bytes
    assert custody_record(Path(result.data["bundle_dir"])).data == data
    assert verify_bundle(Path(result.data["bundle_dir"])) == ()


@pytest.mark.parametrize("retained", [False, True])
def test_thin_deposit_is_registered_against_immutable_job(context, tmp_path, retained):
    from ai_transcribe.provider import job_result
    original = transcribe(context, retain_source=retained)
    directory = Path(context[0].bundle_dir)
    before = context[2].job_status(original.job_id)
    cli = HoldCLI(tmp_path / "hold")
    deposited = deposit_bundle(directory, custody=cli.config, custodian_runner=cli, store=context[2])
    thin, records = _records(Path(deposited.data["bundle_dir"]))
    assert len(thin.files) == len(thin.records) == 1
    assert thin.files[0].role == "source-manifest" and not thin.projections
    assert not {"acquired-media", "retained-audio", "reference-pcm"} & {a.role for a in thin.files}
    assert records[0].data["source_bundle"]["manifest_sha256"] == original.data["manifest_sha256"]
    assert context[2].job_status(original.job_id) == before
    found = job_result(original.job_id, store=context[2])
    assert found.data["bundle_dir"] == str(directory)
    assert found.data["source_custody"]["disposition"] == "held"
    assert found.data["custody_evidence"][0]["bundle_dir"] == deposited.data["bundle_dir"]
    from ai_transcribe.jobs import JobStore
    with JobStore(context[2].directory, create=False) as reopened:
        assert job_result(original.job_id, store=reopened).data["custody_evidence"] == found.data["custody_evidence"]


def test_job_enrichment_uses_registered_thin_custody_after_local_source_is_removed(context, tmp_path, monkeypatch):
    from ai_transcribe.provider import enrich, job_result, provide
    from test_cohere_route import install, engine_worker
    request, policy, store = context
    install(policy, tmp_path)
    calls = []
    worker = engine_worker(policy, tmp_path, monkeypatch, calls)
    tools = FakeTools(duration=61.25)
    original = provide(replace(request, engine="cohere-transcribe", model="cohere-transcribe", profile="cpu", languages=("pt",)),
        store=store, policy=policy, runner=tools, worker=worker)
    cli = HoldCLI(tmp_path / "hold")
    deposited = deposit_bundle(request.bundle_dir, custody=cli.config, custodian_runner=cli, store=store)
    Path(request.source).unlink()
    result = enrich(original.job_id, align=True, language="pt", profile="cpu", store=store, policy=policy,
                    custody={}, runner=tools, worker=worker)
    assert result.status.processing is Processing.SUCCEEDED, result.to_dict()
    assert calls == ["cohere-transcribe", "qwen3-align"]
    saved = store.job_status(result.job_id).submission.request
    assert saved["custody_evidence"][0]["bundle_dir"] == deposited.data["bundle_dir"]
    assert job_result(original.job_id, store=store).data["source_custody"]["disposition"] == "held"
    assert verify_bundle(Path(result.data["bundle_dir"])) == ()


def test_changed_thin_evidence_is_a_warning_and_not_transcript_corruption(context, tmp_path):
    from ai_transcribe.provider import job_result, enrich
    from ai_transcribe.domain import ReferenceIntegrity
    original = transcribe(context)
    cli = HoldCLI(tmp_path / "hold")
    deposited = deposit_bundle(context[0].bundle_dir, custody=cli.config, custodian_runner=cli, store=context[2])
    directory = Path(deposited.data["bundle_dir"])
    (directory / "manifest.json").write_bytes(b"changed manifest")
    found = job_result(original.job_id, store=context[2])
    assert found.status.reference_integrity is ReferenceIntegrity.INTACT and not found.problems
    assert found.data["custody_warnings"] and not found.data["custody_evidence"]
    submitted = enrich(original.job_id, identify_language=True, wait=False, store=context[2], policy=context[1])
    assert submitted.data["custody_warnings"]
    assert "custody_evidence" not in context[2].job_status(submitted.job_id).submission.request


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
    first = deposit_bundle(context[0].bundle_dir, custody=cli.config, custodian_runner=cli, store=context[2])
    assert first.status.processing is Processing.FAILED
    assert first.data["source_custody"]["hold_state"] == "indeterminate"
    second = deposit_bundle(context[0].bundle_dir, custody=cli.config, custodian_runner=cli, store=context[2])
    assert second.status.processing is Processing.SUCCEEDED
    assert second.data["source_custody"]["disposition"] == "held"
    assert len(cli.receipts) == 1


@pytest.mark.parametrize("held", [False, True])
def test_pcm_encoder_refusal_preserves_completed_source_custody(context, tmp_path, held, capsys):
    from ai_transcribe.custody import report_custody
    assert transcribe(context, tools=FakeTools(codec="aac", duration=1)).status.processing is Processing.SUCCEEDED
    cli = HoldCLI(tmp_path / "hold")
    tools = FakeTools(codec="aac", duration=1)
    def drift(argv):
        result = tools(argv)
        if argv[0] == "ffmpeg" and "libopus" in argv:
            Path(argv[-1]).write_bytes(b"different encoder bytes")
        return result
    result = deposit_bundle(context[0].bundle_dir, custody=cli.config if held else {},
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
        assert (cli.root / data["holding"]["locator"]).read_bytes() == Path(context[0].source).read_bytes()
    else:
        assert data["source"]["path"] in {r.path for r in record.references}
        assert read_bytes(directory / data["source"]["path"]) == Path(context[0].source).read_bytes()
    assert verify_bundle(directory) == ()
    report_custody(records)
    assert "Reference PCM: failed:" in capsys.readouterr().err


def test_pcm_only_encoder_refusal_fails_custody_without_changing_original_job(context):
    from ai_transcribe.provider_cli import exit_code
    original = transcribe(context, tools=FakeTools(codec="aac", duration=1))
    assert original.status.processing is Processing.SUCCEEDED
    snapshot = context[2].job_status(original.job_id)
    directory = Path(context[0].bundle_dir)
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


@pytest.mark.parametrize("held", [False, True])
def test_repeated_keep_skips_deposit_and_local_copy_after_fresh_verification(context, tmp_path, held):
    original = transcribe(context)
    cli = HoldCLI(tmp_path / "hold")
    config = cli.config if held else {}
    first = deposit_bundle(context[0].bundle_dir, custody=config, custodian_runner=cli, store=context[2], only_hold=held)
    before = {p.relative_to(tmp_path): p.read_bytes() for p in (Path(context[0].bundle_dir).parent / "custody").rglob("*") if p.is_file()}
    registered = context[2].custody_locations(original.job_id)
    Path(context[0].source).unlink()
    second = deposit_bundle(context[0].bundle_dir, custody=config, custodian_runner=cli, store=context[2], only_hold=held,
                            runner=lambda *a: pytest.fail("reused keeper acquired or encoded media"))
    assert second.data["reused"] is True and second.data["bundle_dir"] == first.data["bundle_dir"]
    assert context[2].custody_locations(original.job_id) == registered
    assert before == {p.relative_to(tmp_path): p.read_bytes() for p in (Path(context[0].bundle_dir).parent / "custody").rglob("*") if p.is_file()}
    if held:
        verbs = [verb for verb, _ in cli.calls]
        assert verbs.count("deposit") == 1 and verbs.count("verify") == 2
        assert verbs[-2:] == ["resolve", "verify"]
    else:
        assert cli.calls == []


def test_cached_local_retention_retries_available_hold_after_storage_refusal(context, tmp_path):
    assert transcribe(context).status.processing is Processing.SUCCEEDED
    cli = HoldCLI(tmp_path / "hold")
    cli.exit = ("deposit", 6)
    first = deposit_bundle(context[0].bundle_dir, custody=cli.config, custodian_runner=cli, store=context[2], only_hold=False)
    assert first.data["source_custody"]["disposition"] == "retained-locally"
    second = deposit_bundle(context[0].bundle_dir, custody=cli.config, custodian_runner=cli, store=context[2], only_hold=False)
    assert not second.data.get("reused")
    assert second.data["source_custody"]["disposition"] == "retained-locally"
    assert len([v for v, _ in cli.calls if v == "deposit"]) == 2


@pytest.mark.parametrize("outcome", ["held", "deposit-refused", "verification-refused"])
def test_local_fallback_moves_to_available_hold_and_preserves_evidence(context, tmp_path, outcome):
    assert transcribe(context).status.processing is Processing.SUCCEEDED
    cli = HoldCLI(tmp_path / "hold")
    cli.exit = ("resolve", 6)
    first = deposit_bundle(context[0].bundle_dir, custody=cli.config, custodian_runner=cli, store=context[2], only_hold=False)
    assert first.data["source_custody"]["disposition"] == "retained-locally"
    local = Path(first.data["bundle_dir"])
    before = {p.relative_to(local): p.read_bytes() for p in local.rglob("*") if p.is_file()}
    registrations = context[2].custody_locations(first.job_id)
    source_bytes = Path(context[0].source).read_bytes()
    Path(context[0].source).unlink()
    cli.exit = ("deposit", 6) if outcome == "deposit-refused" else None
    def verify(value):
        assert before == {p.relative_to(local): p.read_bytes() for p in local.rglob("*") if p.is_file()}
        assert context[2].custody_locations(first.job_id) == registrations
        if outcome == "verification-refused":
            value["holdings"][0]["availability"] = "missing"
        return value
    cli.change_verification = verify
    second = deposit_bundle(context[0].bundle_dir, custody=cli.config, custodian_runner=cli, store=context[2], only_hold=False,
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


def test_bad_current_hold_does_not_satisfy_cached_keep(context, tmp_path):
    assert transcribe(context).status.processing is Processing.SUCCEEDED
    cli = HoldCLI(tmp_path / "hold")
    first = deposit_bundle(context[0].bundle_dir, custody=cli.config, custodian_runner=cli, store=context[2])
    (cli.root / first.data["source_custody"]["holding"]["locator"]).write_bytes(b"corrupt holding")
    result = deposit_bundle(context[0].bundle_dir, custody=cli.config, custodian_runner=cli, store=context[2], only_hold=False)
    assert not result.data.get("reused")
    assert result.data["source_custody"]["disposition"] == "retained-locally"


@pytest.mark.parametrize("held", [False, True])
@pytest.mark.parametrize("alias", ["symlink", "parent"])
def test_unregister_cli_requires_confirmation_and_preserves_evidence(context, tmp_path, capsys, held, alias):
    from ai_transcribe.cli import main
    from ai_transcribe.jobs import JobStore
    assert transcribe(context).status.processing is Processing.SUCCEEDED
    cli = HoldCLI(tmp_path / "hold")
    deposited = deposit_bundle(context[0].bundle_dir, custody=cli.config if held else {}, custodian_runner=cli, only_hold=held)
    directory = Path(deposited.data["bundle_dir"])
    before = {p.relative_to(directory): p.read_bytes() for p in directory.rglob("*") if p.is_file()}
    held_path = cli.root / deposited.data["source_custody"]["holding"]["locator"] if held else None
    if alias == "symlink":
        requested = tmp_path / "attachment-alias"
        requested.symlink_to(directory, target_is_directory=True)
    else:
        (directory.parent / "unused").mkdir()
        requested = directory.parent / "unused" / ".." / directory.name
    args = ["custody", "unregister", str(deposited.job_id), str(requested), "--json"]
    assert main(args) != 0
    refusal = json.loads(capsys.readouterr().out)
    assert refusal["operation"] == "custody unregister"
    assert "--confirm" in refusal["problems"][0]["message"]
    with JobStore(create=False) as store:
        assert len(store.custody_locations(deposited.job_id)) == 1
    assert main([*args, "--confirm"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["data"] == {"unregistered": 1, "bundle_dir": str(directory.resolve())}
    assert main(["custody", "unregister", str(deposited.job_id), str(directory)]) == 0
    assert json.loads(capsys.readouterr().out)["data"]["unregistered"] == 0
    with JobStore(create=False) as store:
        assert store.custody_locations(deposited.job_id) == ()
    assert before == {p.relative_to(directory): p.read_bytes() for p in directory.rglob("*") if p.is_file()}
    if held_path:
        assert held_path.read_bytes() == Path(context[0].source).read_bytes()


@pytest.mark.parametrize("held", [False, True])
def test_store_unregister_resolves_registered_aliases_and_requires_confirmation(context, tmp_path, held):
    from ai_transcribe.jobs import CustodyLocation
    assert transcribe(context).status.processing is Processing.SUCCEEDED
    cli = HoldCLI(tmp_path / "hold")
    deposited = deposit_bundle(context[0].bundle_dir, custody=cli.config if held else {},
                              custodian_runner=cli, store=context[2], only_hold=held)
    directory = Path(deposited.data["bundle_dir"])
    alias = tmp_path / "attachment-alias"
    alias.symlink_to(directory, target_is_directory=True)
    location = CustodyLocation.from_dict(deposited.data["custody_evidence"])
    context[2].register_custody(deposited.job_id, replace(location, bundle_dir=str(alias)))
    registrations = context[2].custody_locations(deposited.job_id)
    with pytest.raises(ProviderFailure, match="requires --confirm"):
        context[2].unregister_custody(deposited.job_id, str(alias))
    assert context[2].custody_locations(deposited.job_id) == registrations
    assert context[2].unregister_custody(deposited.job_id, str(directory), confirm=True) == 2
    assert context[2].custody_locations(deposited.job_id) == ()
    assert verify_bundle(directory) == ()


def test_unregister_isolates_an_alias_that_stops_resolving(context, tmp_path):
    """A registration whose alias turns cyclic must not block unregistering others, and is removable by spelling."""
    from ai_transcribe.custody import unregister_attachment
    from ai_transcribe.jobs import CustodyLocation
    assert transcribe(context).status.processing is Processing.SUCCEEDED
    deposited = deposit_bundle(context[0].bundle_dir, custody={}, custodian_runner=HoldCLI(tmp_path / "hold"),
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


@pytest.mark.parametrize("kind", ["missing", "invalid", "failed"])
def test_unregister_cli_allows_unavailable_or_failed_attachments_without_confirmation(context, tmp_path, capsys, kind):
    from ai_transcribe.cli import main
    assert transcribe(context).status.processing is Processing.SUCCEEDED
    cli = HoldCLI(tmp_path / "hold")
    if kind == "failed":
        cli.exit = ("deposit", 5)
    deposited = deposit_bundle(context[0].bundle_dir, custody=cli.config, custodian_runner=cli)
    directory = Path(deposited.data["bundle_dir"])
    if kind == "missing":
        shutil.rmtree(directory)
    elif kind == "invalid":
        (directory / "manifest.json").write_bytes(b"invalid manifest")
    before = {p.relative_to(directory): p.read_bytes() for p in directory.rglob("*") if p.is_file()}
    assert main(["custody", "unregister", str(deposited.job_id), str(directory)]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["operation"] == "custody unregister" and result["data"]["unregistered"] == 1
    assert before == {p.relative_to(directory): p.read_bytes() for p in directory.rglob("*") if p.is_file()}


@pytest.mark.parametrize("args", [[], ["invalid-job", "/srv/media/evidence"], ["--unknown"]])
def test_unregister_cli_labels_parse_and_identity_errors(capsys, args):
    from ai_transcribe.cli import main
    assert main(["custody", "unregister", *args]) != 0
    result = json.loads(capsys.readouterr().out)
    assert result["operation"] == "custody unregister" and result["status"]["processing"] == "failed"


def test_unregister_cli_matches_unresolvable_paths_by_spelling_and_labels_errors(context, tmp_path, capsys):
    from ai_transcribe.cli import main
    original = transcribe(context)
    assert original.status.processing is Processing.SUCCEEDED
    path = tmp_path / "loop"
    path.symlink_to(path)
    assert main(["custody", "unregister", str(original.job_id), str(path)]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["operation"] == "custody unregister"
    assert result["data"] == {"unregistered": 0, "bundle_dir": str(path)}
    assert main(["custody", "unregister", "job-invalid", str(path)]) != 0
    result = json.loads(capsys.readouterr().out)
    assert result["operation"] == "custody unregister" and result["status"]["processing"] == "failed"


def test_enrichment_frozen_attachment_still_refuses_changes(context, tmp_path):
    from ai_transcribe.provider import enrich, run
    assert transcribe(context).status.processing is Processing.SUCCEEDED
    cli = HoldCLI(tmp_path / "hold")
    deposited = deposit_bundle(context[0].bundle_dir, custody=cli.config, custodian_runner=cli, store=context[2])
    submitted = enrich(deposited.job_id, identify_language=True, wait=False, store=context[2], policy=context[1])
    assert context[2].job_status(submitted.job_id).submission.request["custody_evidence"]
    (Path(deposited.data["bundle_dir"]) / "manifest.json").unlink()
    result = run(submitted.job_id, store=context[2], policy=context[1], runner=FakeTools(duration=1),
                 worker=lambda *a, **k: pytest.fail("changed frozen attachment reached inference"))
    assert result.status.processing is Processing.FAILED
