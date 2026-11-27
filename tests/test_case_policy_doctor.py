"""Case-scoped state.jobs_dir, config-relative paths, policy_sha256, and legacy path diagnostics."""
from __future__ import annotations

import io
import json
from pathlib import Path

from depose import catalog, cli, commands, doctor, jobs, keys, settings, setups
from depose.domain import Processing
from depose.pipeline import usage
from depose.provider import ProviderPolicy
from support.media_stages import FakeTools
from support.provider_list import install_assets
from support.provider_surface import fake_worker


def _write_case_config(case_dir: Path, extra: str = "") -> Path:
    transcripts = case_dir / "transcripts"
    transcripts.mkdir(parents=True, exist_ok=True)
    config = transcripts / "depose.toml"
    config.write_text(
        '[output]\n'
        'dir = "."\n'
        '[state]\n'
        'jobs_dir = ".depose/jobs"\n'
        '[regions]\n'
        'mode = "off"\n'
        f"{extra}",
        encoding="utf-8",
    )
    return config


def _source_media(directory: Path, name: str = "clip.wav") -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    media = directory / name
    media.write_bytes(b"synthetic case audio")
    return media


def test_case_config_isolates_exports_and_jobs_while_keeping_ledger_and_keys_global(
        isolated_process, tmp_path, monkeypatch, capsys):
    case_dir = tmp_path / "case-alpha"
    config = _write_case_config(case_dir)
    transcripts_dir = case_dir / "transcripts"
    other_cwd = tmp_path / "elsewhere"
    other_cwd.mkdir()
    monkeypatch.chdir(other_cwd)

    media = _source_media(tmp_path / "media")
    local_paths = ProviderPolicy(setups.resolve(call={"regions.mode": "off"}))
    assets_dir = tmp_path / "assets"
    assets_dir.mkdir()
    install_assets(local_paths, assets_dir, profile="cpu")

    orig_run = commands.run_command
    monkeypatch.setattr(
        commands,
        "run_command",
        lambda argv, **kwargs: orig_run(
            argv,
            policy=ProviderPolicy(setups.resolve(call={"regions.mode": "off"}), paths=local_paths.paths),
            runner=FakeTools(duration=2),
            worker=fake_worker,
            **kwargs,
        ),
    )

    assert cli.main(["--config", str(config), "run", str(media), "--offline", "--json"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "succeeded"

    export_path = Path(result["export_path"])
    bundle_path = Path(result["bundle"]["path"])
    job_id = result["bundle"]["job_id"]
    assert export_path.is_file() and export_path.is_relative_to(transcripts_dir)
    assert bundle_path.is_relative_to(transcripts_dir)
    assert not any(other_cwd.iterdir())

    case_jobs = transcripts_dir / ".depose" / "jobs"
    global_state = isolated_process.root / "state" / "depose"
    global_jobs = global_state / "jobs"
    assert (case_jobs / "jobs.sqlite3").is_file()
    assert not global_jobs.exists()

    global_ledger = global_state / "usage.jsonl"
    assert global_ledger.is_file()
    ledger_rows = [json.loads(line) for line in global_ledger.read_text("utf-8").splitlines() if line.strip()]
    assert len(ledger_rows) == 1 and ledger_rows[0]["outcome"] == "succeeded"
    assert not list(transcripts_dir.rglob("usage.jsonl"))

    with settings.use_config(config):
        assert keys.registry_path() == isolated_process.root / "data" / "depose" / "keys.toml"
        assert jobs.default_job_directory() == case_jobs
        assert usage._directory() == global_state

    # Job lookup, status, and reuse follow the case config's state.jobs_dir from another CWD.
    assert cli.main(["--config", str(config), "evidence", "view", job_id, "--status"]) == 0
    status_doc = json.loads(capsys.readouterr().out)
    assert status_doc["job_id"] == job_id and status_doc["status"]["processing"] == Processing.SUCCEEDED.value

    assert cli.main(["--config", str(config), "evidence", "view", job_id]) == 0
    view_doc = json.loads(capsys.readouterr().out)
    assert view_doc["bundle"]["job_id"] == job_id

    # Re-running from a third CWD reuses the job stored in the case job store.
    third_cwd = tmp_path / "third-cwd"
    third_cwd.mkdir()
    monkeypatch.chdir(third_cwd)
    assert cli.main(["--config", str(config), "run", str(media), "--offline", "--json"]) == 0
    reused = json.loads(capsys.readouterr().out)
    assert reused["reused"] is True and reused["bundle"]["job_id"] == job_id
    assert not global_jobs.exists()


def test_config_relative_paths_vs_cli_cwd_paths_and_home_expansion(isolated_process, tmp_path, monkeypatch, capsys):
    case_dir = tmp_path / "case-beta"
    config = _write_case_config(
        case_dir,
        extra=(
            '[setups.sub.output]\n'
            'dir = "../sub-exports"\n'
            '[setups.sub.state]\n'
            'jobs_dir = "../sub-jobs"\n'
            '[setups.homepaths.output]\n'
            'dir = "~/home-exports"\n'
            '[setups.homepaths.state]\n'
            'jobs_dir = "~/home-jobs"\n'
            '[setups.abs.output]\n'
            f'dir = "{tmp_path / "abs-exports"}"\n'
            '[setups.abs.state]\n'
            f'jobs_dir = "{tmp_path / "abs-jobs"}"\n'
        ),
    )
    cwd = tmp_path / "work-cwd"
    cwd.mkdir()
    monkeypatch.chdir(cwd)

    with settings.use_config(config):
        top = setups.resolve()
        assert top["output.dir"] == str(case_dir / "transcripts")
        assert top["state.jobs_dir"] == str(case_dir / "transcripts" / ".depose" / "jobs")

        sub = setups.resolve(setup="sub")
        assert sub["output.dir"] == str(case_dir / "sub-exports")
        assert sub["state.jobs_dir"] == str(case_dir / "sub-jobs")
        assert jobs.default_job_directory(sub) == case_dir / "sub-jobs"

        expanded = setups.resolve(setup="homepaths")
        assert expanded["output.dir"] == str(Path.home() / "home-exports")
        assert expanded["state.jobs_dir"] == str(Path.home() / "home-jobs")

        absolute = setups.resolve(setup="abs")
        assert absolute["output.dir"] == str(tmp_path / "abs-exports")
        assert absolute["state.jobs_dir"] == str(tmp_path / "abs-jobs")

        # Unsetting state.jobs_dir in a call returns to the global XDG jobs dir.
        unset = setups.resolve(call={"state.jobs_dir": None})
        assert unset["state.jobs_dir"] is None
        assert jobs.default_job_directory(unset) == isolated_process.root / "state" / "depose" / "jobs"

        # Top-level state.jobs_dir is stripped for non-evidence setups, while explicit overrides refuse.
        notes = setups.resolve(setup="notes")
        assert notes["output.retention"] == "receipt" and notes["state.jobs_dir"] is None

    # CLI --output-dir and --set state.jobs_dir relative paths resolve against process CWD.
    from depose.surface import admit

    media = _source_media(cwd, "local.wav")
    with settings.use_config(config):
        parsed = commands.parse_run_request([
            str(media),
            "--output-dir", "./cli-out",
            "--set", "state.jobs_dir=./cli-jobs",
        ])
    admitted = admit(parsed)
    assert admitted["output.dir"] == str(cwd / "cli-out")
    assert admitted["state.jobs_dir"] == str(cwd / "cli-jobs")
    assert jobs.default_job_directory(admitted) == cwd / "cli-jobs"

    # Global ~/.config/depose/config.toml also resolves relative paths against its own parent dir.
    global_cfg = settings.settings_path()
    global_cfg.parent.mkdir(parents=True, exist_ok=True)
    global_cfg.write_text('[output]\ndir = "rel-exports"\n[state]\njobs_dir = "rel-jobs"\n', encoding="utf-8")
    resolved_global = setups.resolve()
    assert resolved_global["output.dir"] == str(global_cfg.parent / "rel-exports")
    assert resolved_global["state.jobs_dir"] == str(global_cfg.parent / "rel-jobs")

    # OpenRouter price overlay remains in global XDG_STATE_HOME even when state.jobs_dir is redirected.
    from depose.catalog import openrouter, refresh

    with settings.use_config(config):
        quote = openrouter.PublicPrice(
            observed_at="2026-11-20T00:00:00+00:00",
            unit="second",
            endpoints={"example": "0.0001"},
        )
        baseline = next(row for row in catalog.cloud_candidates() if row.backend == "openrouter" and row.promotion is None)
        refresh._merge({baseline.model: quote}, {baseline.model: baseline})
    assert (isolated_process.root / "state" / "depose" / "openrouter-prices.json").is_file()
    assert not list(case_dir.rglob("openrouter-prices.json"))


def test_policy_sha256_invariance_and_setup_plan_agreement(tmp_path, policy, monkeypatch, capsys):
    case_dir = tmp_path / "case-policy"
    config = _write_case_config(case_dir)
    media_a = _source_media(tmp_path / "inputs", "one.wav")
    media_b = _source_media(tmp_path / "inputs", "two.wav")
    info_a = tmp_path / "inputs" / "one.info.json"
    info_a.write_text('{"id": "one", "title": "One"}\n', encoding="utf-8")

    def show_json(argv, *, stdin=None):
        assert commands.setup_command(["show", *argv, "--json"], stdin=stdin) == 0
        return json.loads(capsys.readouterr().out)

    def plan_json(argv, *, stdin=None):
        code = commands.plan_command([*argv, "--json"], policy=policy, runner=FakeTools(duration=60), stdin=stdin)
        return code, json.loads(capsys.readouterr().out)

    with settings.use_config(config):
        shown = show_json(["evidence"])
        assert setups.policy_document(setups.resolve(setup="evidence"))["schema"] == "depose-policy/1"
        code_a, planned_a = plan_json([str(media_a), "--setup", "evidence"])
        assert code_a in (0, 4)
        assert shown["policy_sha256"] == planned_a["policy_sha256"]

        # Changing source, output, state, evidence retention, and custody must not alter policy_sha256.
        code_b, planned_b = plan_json([
            str(media_b),
            "--setup", "evidence",
            "--info-json", str(info_a),
            "--bundle-dir", str(tmp_path / "bundle-b"),
            "--operation-key", "op-key-1",
            "--caller-tag", "ytev",
            "--request-retention", "full",
            "--keep-temp-media",
            "--keep-source",
            "--set", f"state.jobs_dir={tmp_path / 'alt-jobs'}",
        ])
        assert code_b in (0, 4)
        assert planned_b["policy_sha256"] == shown["policy_sha256"]

        code_c, planned_c = plan_json([
            str(media_a),
            "--setup", "evidence",
            "--output-dir", str(tmp_path / "different-exports"),
            "--force",
            "--primary",
        ])
        assert code_c in (0, 4)
        assert planned_c["policy_sha256"] == shown["policy_sha256"]

        # Sourceless setup show via --request - agrees identically with plan.
        req_doc = {"routing": {"offline": True, "for": "tech"}, "cloud": {"max_cost_usd": 0.42}}
        shown_req = show_json(["evidence", "--request", "-"], stdin=io.StringIO(json.dumps(req_doc)))
        shown_canonical = show_json(["evidence", "--offline", "--for", "technical", "--max-cost", "0.42"])
        code_d, planned_d = plan_json([
            str(media_a), "--setup", "evidence", "--offline", "--for", "tech", "--max-cost", "0.42",
        ])
        assert code_d in (0, 4)
        assert shown_req["policy_sha256"] == shown_canonical["policy_sha256"] == planned_d["policy_sha256"]

        # Sourceless plan refuses missing source while still reporting the exact same policy_sha256.
        code_nosrc, planned_nosrc = plan_json(["--setup", "evidence", "--offline", "--for", "tech", "--max-cost", "0.42"])
        assert code_nosrc == 2 and planned_nosrc["status"] == "refused"
        assert planned_nosrc["policy_sha256"] == shown_req["policy_sha256"]

        # Realized machine environment (installing local assets or changing credentials) does not alter policy_sha256.
        runtime_assets = tmp_path / "runtime-assets"
        runtime_assets.mkdir()
        install_assets(policy, runtime_assets, profile="cpu")
        code_after_install, planned_after_install = plan_json([str(media_a), "--setup", "evidence"])
        assert code_after_install == 0
        assert planned_after_install["policy_sha256"] == shown["policy_sha256"]


def test_policy_sha256_sensitivity_and_dictionary_non_leakage(tmp_path, policy, capsys):
    media = _source_media(tmp_path / "media", "speech.wav")
    cfg = settings.settings_path()
    cfg.parent.mkdir(parents=True, exist_ok=True)
    cfg.write_text(
        '[regions]\nmode = "off"\n'
        '[setups.evidence.dictionary]\nrecipients = ["openai:gpt-transcribe"]\n',
        encoding="utf-8",
    )

    def digest_show(*args):
        assert commands.setup_command(["show", "evidence", *args, "--json"]) == 0
        raw = capsys.readouterr().out
        return json.loads(raw)["policy_sha256"], raw

    def digest_plan(*args):
        code = commands.plan_command([str(media), "--setup", "evidence", *args, "--json"],
                                     policy=policy, runner=FakeTools(duration=60))
        assert code in (0, 4)
        raw = capsys.readouterr().out
        return json.loads(raw)["policy_sha256"], raw

    base_show, _ = digest_show()
    base_plan, _ = digest_plan()
    assert base_show == base_plan

    # Every policy-affecting axis changes policy_sha256 and keeps setup show == plan.
    mutations = [
        ("--preset", "fast"),                      # clears routing.setup_order and changes preset
        ("--offline",),                            # offline flag
        ("--max-cost", "0.75"),                    # spending ceiling
        ("--price-max-age-days", "30"),            # pricing policy
        ("--timestamps", "segment"),               # features.timestamps
        ("--speakers", "prefer"),                  # features.speakers
        ("--layer", "speakers=require"),           # layers
        ("--readings", "1"),                       # readings
        ("--regions", "gate"),                     # regions.*
        ("--language", "en"),                      # hints.languages
        ("--prompt", "Technical discussion"),      # hints.prompt
        ("--keyword", "Zorbium"),                  # hints.keywords
        ("--chunk-seconds", "30"),                 # audio.chunk_seconds
        ("--no-cloud",),                           # routing.cloud
        ("--zdr",),                                # routing.zdr
        ("--prefer", "cloud"),                     # routing.prefer
        ("--no-fallback",),                        # routing.fallback
        ("--no-dictionary",),                      # explicit disabled dictionary marker
    ]
    seen = {base_show}
    for flags in mutations:
        show_h, _ = digest_show(*flags)
        plan_h, _ = digest_plan(*flags)
        assert show_h == plan_h, f"setup show and plan disagreed for {flags}"
        assert show_h != base_show, f"policy_sha256 did not change for {flags}"
        seen.add(show_h)
    assert len(seen) == len(mutations) + 1

    # Different setup_order (notes: protected vs evidence: evidence) changes policy_sha256.
    assert commands.setup_command(["show", "notes", "--json"]) == 0
    notes_hash = json.loads(capsys.readouterr().out)["policy_sha256"]
    assert notes_hash != base_show

    # Adding an entry scoped ONLY to another setup leaves evidence's policy_sha256 unchanged.
    assert cli.main(["dictionary", "add", "SecretNotesTerm", "--setup", "notes", "--unambiguous", "SecretNotesMis"]) == 0
    assert digest_show()[0] == base_show

    # Adding applicable dictionary rules changes policy_sha256 without leaking raw terms anywhere.
    secret_term = "ConfidentialTermOne"
    secret_mishearing = "ConfidentialMisOne"
    assert cli.main(["dictionary", "add", secret_term, "--setup", "evidence", "--unambiguous", secret_mishearing]) == 0
    with_dict_show, raw_show = digest_show()
    with_dict_plan, raw_plan = digest_plan()
    assert with_dict_show == with_dict_plan != base_show
    assert secret_term not in raw_show and secret_mishearing not in raw_show
    assert secret_term not in raw_plan and secret_mishearing not in raw_plan

    # Modifying the applicable dictionary rule changes policy_sha256 again.
    assert cli.main(["dictionary", "remove", secret_term]) == 0
    assert cli.main(["dictionary", "add", secret_term, "--setup", "evidence", "--unambiguous", "ConfidentialMisTwo"]) == 0
    changed_dict_show, _ = digest_show()
    changed_dict_plan, _ = digest_plan()
    assert changed_dict_show == changed_dict_plan
    assert changed_dict_show not in (base_show, with_dict_show)

    # Disabling dictionary yields a distinct marker and becomes completely invariant to dictionary edits.
    disabled_before, raw_disabled = digest_show("--no-dictionary")
    assert disabled_before != base_show and disabled_before != changed_dict_show
    assert secret_term not in raw_disabled
    assert cli.main(["dictionary", "add", "AnotherSecretTerm", "--setup", "evidence", "--unambiguous", "AnotherMis"]) == 0
    disabled_after, _ = digest_show("--no-dictionary")
    disabled_plan, _ = digest_plan("--no-dictionary")
    assert disabled_before == disabled_after == disabled_plan

    # Confirm disabled dictionary skips resolution on run/resolve even with a source.
    resolved_disabled = setups.resolve(setup="evidence", call={"source.location": str(media), "hints.dictionary": False})
    assert resolved_disabled["hints.dictionary_terms"] == ()
    assert resolved_disabled.dictionary_rules is None


def test_doctor_reports_unmigrated_legacy_cache_and_exports_read_only(isolated_process, capsys):
    root = isolated_process.root
    cache_home = root / "cache"
    data_home = root / "data"

    def run_doctor():
        assert cli.main(["doctor", "--json"]) == 0
        json_out = json.loads(capsys.readouterr().out)
        assert cli.main(["doctor"]) == 0
        human = capsys.readouterr()
        return json_out, human.out, human.err

    # 1. Clean empty XDG homes: silent in human mode, ok with empty findings in JSON.
    doc, out, err = run_doctor()
    assert doc == {"schema": "depose-doctor/1", "status": "ok", "findings": []}
    assert out == "" and err == ""

    # 2. Populated canonical directories + compatibility symlinks: still silent.
    (cache_home / "depose" / "models").mkdir(parents=True)
    (cache_home / "ai-transcribe").symlink_to("depose")
    depose_data = data_home / "depose"
    for subdir in ("transcripts/example.invalid", "keys", "local/runtimes", "local/executables", "local/verification"):
        (depose_data / subdir).mkdir(parents=True)
    (depose_data / "keys.toml").write_text("timeout_seconds = 5.0\n", encoding="utf-8")
    (depose_data / "dictation-token").write_text("a" * 32 + "\n", encoding="utf-8")
    (data_home / "ai-transcribe").symlink_to("depose")

    doc, out, err = run_doctor()
    assert doc == {"schema": "depose-doctor/1", "status": "ok", "findings": []}
    assert out == "" and err == ""

    # 3. Replace cache compatibility symlink with an unmigrated real legacy cache directory with contents,
    #    and add legacy pre-transcripts exports directly under $XDG_DATA_HOME/depose/ (including under local/).
    (cache_home / "ai-transcribe").unlink()
    (cache_home / "depose" / "models").rmdir()
    (cache_home / "depose").rmdir()
    legacy_cache_file = cache_home / "ai-transcribe" / "models" / "example-model.bin"
    legacy_cache_file.parent.mkdir(parents=True)
    legacy_cache_file.write_bytes(b"cached model bytes")

    legacy_domain_export = depose_data / "example.invalid" / "creator __ 2026-01-01 __ Clip [abc123]" / "transcript.md"
    legacy_domain_export.parent.mkdir(parents=True)
    legacy_domain_export.write_text("legacy transcript\n", encoding="utf-8")

    legacy_local_export = depose_data / "local" / "unknown-uploader __ 2026-01-01 __ Note [def456]" / "transcript.md"
    legacy_local_export.parent.mkdir(parents=True)
    legacy_local_export.write_text("legacy local transcript\n", encoding="utf-8")

    doc, out, err = run_doctor()
    assert doc["schema"] == "depose-doctor/1" and doc["status"] == "warnings"
    by_code = {item["code"]: item for item in doc["findings"]}
    assert set(by_code) == {"legacy-cache-directory", "legacy-data-exports"}

    cache_finding = by_code["legacy-cache-directory"]
    assert cache_finding["path"] == str(cache_home / "ai-transcribe")
    assert cache_finding["entries"] == ["models"]

    data_finding = by_code["legacy-data-exports"]
    assert data_finding["path"] == str(depose_data)
    assert data_finding["paths"] == [
        str(depose_data / "example.invalid"),
        str(depose_data / "local" / "unknown-uploader __ 2026-01-01 __ Note [def456]"),
    ]
    assert "legacy-cache-directory" in out and "legacy-data-exports" in out and err == ""

    # Read-only invariant: nothing was moved, modified, or deleted.
    assert legacy_cache_file.read_bytes() == b"cached model bytes"
    assert not (cache_home / "depose").exists()
    assert legacy_domain_export.read_text("utf-8") == "legacy transcript\n"
    assert legacy_local_export.read_text("utf-8") == "legacy local transcript\n"


def test_doctor_stays_silent_for_empty_legacy_cache_and_reports_xdg_conflict(isolated_process, capsys):
    cache_home = isolated_process.root / "cache"
    (cache_home / "ai-transcribe").mkdir(parents=True)
    assert doctor.diagnose()["findings"] == []

    # Conflicting real directories under one XDG home are reported without crashing or mutating.
    (cache_home / "depose").mkdir()
    doc = doctor.diagnose()
    assert doc["status"] == "warnings"
    assert [item["code"] for item in doc["findings"]] == ["xdg-root-conflict"]
    assert (cache_home / "ai-transcribe").is_dir() and (cache_home / "depose").is_dir()
