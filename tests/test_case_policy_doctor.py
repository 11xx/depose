"""Case-scoped state.jobs_dir, config-relative paths, policy_sha256, and legacy path diagnostics."""
from __future__ import annotations

import io
import json
from pathlib import Path

from depose import catalog, cli, commands, dictionary, doctor, jobs, keys, provider, settings, setups
from depose.domain import Processing, Sha256, json_bytes
from depose.pipeline import usage
from depose.provider import ProviderPolicy
from depose.request import SCHEMA, Request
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

    def policy_json(argv, *, stdin=None):
        assert commands.setup_command(["policy", *argv, "--json"], stdin=stdin) == 0
        payload = json.loads(capsys.readouterr().out)
        assert payload["schema"] == "depose-policy/1"
        assert payload["policy"]["schema"] == "depose-policy/1"
        assert payload["policy_sha256"] == str(Sha256.of(json_bytes(payload["policy"])))
        return payload

    def plan_json(argv, *, stdin=None):
        code = commands.plan_command([*argv, "--json"], policy=policy, runner=FakeTools(duration=60), stdin=stdin)
        return code, json.loads(capsys.readouterr().out)

    with settings.use_config(config):
        # Named setup show preserves the strict ai-transcribe-request/1 round trip.
        assert commands.setup_command(["show", "evidence", "--json"]) == 0
        shown_request = json.loads(capsys.readouterr().out)
        assert set(shown_request) == {"schema", "request"} and shown_request["schema"] == SCHEMA
        assert Request.from_stored(shown_request) == setups.resolve(setup="evidence")

        # setup policy accepts positional NAME, --setup NAME, or default cli, and matches plan.
        shown = policy_json(["evidence"])
        assert shown["setup"] == "evidence"
        assert policy_json(["--setup", "evidence"]) == shown
        assert commands.setup_command(["policy", "evidence"]) == 0
        assert capsys.readouterr().out.strip() == shown["policy_sha256"]

        default_policy = policy_json([])
        assert default_policy["setup"] == "cli"
        code_default, planned_default = plan_json([str(media_a)])
        assert code_default in (0, 4)
        assert default_policy["policy_sha256"] == planned_default["policy_sha256"]

        assert commands.setup_command(["policy", "evidence", "--setup", "notes", "--json"]) == 2
        assert json.loads(capsys.readouterr().out)["problems"][0]["field"] == "setup"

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
            "--jobs-dir", str(tmp_path / "alt-jobs"),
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

        # Sourceless setup policy via --request - agrees identically with plan.
        req_doc = {"routing": {"offline": True, "for": "tech"}, "cloud": {"max_cost_usd": 0.42}}
        shown_req = policy_json(["evidence", "--request", "-"], stdin=io.StringIO(json.dumps(req_doc)))
        shown_canonical = policy_json(["--setup", "evidence", "--offline", "--for", "technical", "--max-cost", "0.42"])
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

    def digest_policy(*args):
        assert commands.setup_command(["policy", "evidence", *args, "--json"]) == 0
        raw = capsys.readouterr().out
        return json.loads(raw)["policy_sha256"], raw

    def digest_plan(*args):
        code = commands.plan_command([str(media), "--setup", "evidence", *args, "--json"],
                                     policy=policy, runner=FakeTools(duration=60))
        assert code in (0, 4)
        raw = capsys.readouterr().out
        return json.loads(raw)["policy_sha256"], raw

    base_policy, _ = digest_policy()
    base_plan, _ = digest_plan()
    assert base_policy == base_plan

    # Every policy-affecting axis changes policy_sha256 and keeps setup policy == plan.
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
    seen = {base_policy}
    for flags in mutations:
        policy_h, _ = digest_policy(*flags)
        plan_h, _ = digest_plan(*flags)
        assert policy_h == plan_h, f"setup policy and plan disagreed for {flags}"
        assert policy_h != base_policy, f"policy_sha256 did not change for {flags}"
        seen.add(policy_h)
    assert len(seen) == len(mutations) + 1

    # Different setup_order (notes: protected vs evidence: evidence) changes policy_sha256.
    assert commands.setup_command(["policy", "notes", "--json"]) == 0
    notes_hash = json.loads(capsys.readouterr().out)["policy_sha256"]
    assert notes_hash != base_policy

    # Adding an entry scoped ONLY to another setup leaves evidence's policy_sha256 unchanged.
    assert cli.main(["dictionary", "add", "SecretNotesTerm", "--setup", "notes", "--unambiguous", "SecretNotesMis"]) == 0
    assert digest_policy()[0] == base_policy

    # Adding applicable dictionary rules changes policy_sha256 without leaking raw terms anywhere.
    secret_term = "ConfidentialTermOne"
    secret_mishearing = "ConfidentialMisOne"
    assert cli.main(["dictionary", "add", secret_term, "--setup", "evidence", "--unambiguous", secret_mishearing]) == 0
    with_dict_policy, raw_policy = digest_policy()
    with_dict_plan, raw_plan = digest_plan()
    assert with_dict_policy == with_dict_plan != base_policy
    assert secret_term not in raw_policy and secret_mishearing not in raw_policy
    assert secret_term not in raw_plan and secret_mishearing not in raw_plan

    # Modifying the applicable dictionary rule changes policy_sha256 again.
    assert cli.main(["dictionary", "remove", secret_term]) == 0
    assert cli.main(["dictionary", "add", secret_term, "--setup", "evidence", "--unambiguous", "ConfidentialMisTwo"]) == 0
    changed_dict_policy, _ = digest_policy()
    changed_dict_plan, _ = digest_plan()
    assert changed_dict_policy == changed_dict_plan
    assert changed_dict_policy not in (base_policy, with_dict_policy)

    # Disabling dictionary yields a distinct marker and becomes completely invariant to dictionary edits.
    disabled_before, raw_disabled = digest_policy("--no-dictionary")
    assert disabled_before != base_policy and disabled_before != changed_dict_policy
    assert secret_term not in raw_disabled
    assert cli.main(["dictionary", "add", "AnotherSecretTerm", "--setup", "evidence", "--unambiguous", "AnotherMis"]) == 0
    disabled_after, _ = digest_policy("--no-dictionary")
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
    config_home = isolated_process.root / "config"
    data_home = isolated_process.root / "data"
    state_home = isolated_process.root / "state"
    (cache_home / "ai-transcribe").mkdir(parents=True)
    assert doctor.diagnose()["findings"] == []

    # Both valid compatibility-symlink directions stay silent on conflict.
    (state_home / "ai-transcribe").mkdir(parents=True)
    (state_home / "depose").symlink_to("ai-transcribe")
    (data_home / "depose").mkdir(parents=True)
    (data_home / "ai-transcribe").symlink_to("depose")
    assert doctor.diagnose()["findings"] == []

    # Conflicting real directories under one XDG home are reported without crashing or mutating.
    (cache_home / "depose").mkdir()
    doc = doctor.diagnose()
    assert doc["status"] == "warnings"
    assert [item["code"] for item in doc["findings"]] == ["xdg-root-conflict"]
    assert (cache_home / "ai-transcribe").is_dir() and (cache_home / "depose").is_dir()

    # A regular file blocking a legacy XDG root (matching xdg.root refusal) is reported.
    (config_home / "depose").mkdir(parents=True)
    (config_home / "ai-transcribe").write_text("stray file\n", encoding="utf-8")
    assert cli.main(["setup", "list", "--json"]) == 2
    capsys.readouterr()

    # A wrong-target symlink at a legacy XDG root is also reported.
    (data_home / "ai-transcribe").unlink()
    other_target = isolated_process.root / "elsewhere"
    other_target.mkdir()
    (data_home / "ai-transcribe").symlink_to(other_target)

    doc = doctor.diagnose()
    assert doc["status"] == "warnings"
    conflicts = {item["home"]: item for item in doc["findings"] if item["code"] == "xdg-root-conflict"}
    assert set(conflicts) == {"XDG_CACHE_HOME", "XDG_CONFIG_HOME", "XDG_DATA_HOME"}
    assert str(config_home / "ai-transcribe") in conflicts["XDG_CONFIG_HOME"]["paths"]
    assert str(data_home / "ai-transcribe") in conflicts["XDG_DATA_HOME"]["paths"]
    assert (config_home / "ai-transcribe").read_text("utf-8") == "stray file\n"


def test_symlink_parent_traversal_preserves_os_target_for_source_and_config(
        isolated_process, tmp_path, monkeypatch, capsys):
    base = tmp_path / "workspace"
    actual = base / "actual"
    child = actual / "child"
    child.mkdir(parents=True)
    link = base / "link"
    link.symlink_to(child)

    outer_clip = base / "clip.wav"
    inner_clip = actual / "clip.wav"
    outer_clip.write_bytes(b"OUTER_CLIP_BYTES_DO_NOT_READ")
    inner_clip.write_bytes(b"INNER_ACTUAL_CLIP_BYTES_EXPECTED")

    outer_config = base / "depose.toml"
    outer_config.write_text(
        '[output]\ndir = "outer-exports"\n[state]\njobs_dir = "outer-jobs"\n[regions]\nmode = "off"\n',
        encoding="utf-8",
    )
    inner_config = actual / "depose.toml"
    inner_config.write_text(
        '[output]\ndir = "inner-exports"\n[state]\njobs_dir = "inner-jobs"\n[regions]\nmode = "off"\n',
        encoding="utf-8",
    )

    monkeypatch.chdir(base)

    # --config link/../depose.toml opens actual/depose.toml and anchors relative paths inside actual/.
    with settings.use_config(Path("link/../depose.toml")):
        resolved = setups.resolve()
        assert resolved["output.dir"] == str(actual / "inner-exports")
        assert resolved["state.jobs_dir"] == str(actual / "inner-jobs")

    # Repeated --config compares filesystem targets, not lexical collapse.
    assert cli.main(["--config", "link/../depose.toml", "--config", "./depose.toml", "setup", "list", "--json"]) == 2
    assert "different paths" in json.loads(capsys.readouterr().out)["problems"][0]["message"]
    assert cli.main(["--config", "link/../depose.toml", "--config", "actual/depose.toml", "setup", "list", "--json"]) == 0
    capsys.readouterr()

    # Input source link/../clip.wav admits and acquires actual/clip.wav, not lexical sibling clip.wav.
    from depose.surface import admit

    admitted = admit(setups.resolve(call={"source.location": "link/../clip.wav", "regions.mode": "off"}))
    assert admitted["source.location"] == str(inner_clip)

    script = tmp_path / "fixture.json"
    script.write_text(json.dumps({
        "schema": "ai-transcribe-fixture/1",
        "windows": [{"segments": [{"text": "Symlink traversal verified."}]}],
    }), encoding="utf-8")
    monkeypatch.setenv("DEPOSE_FIXTURE", str(script))

    orig_run = commands.run_command
    monkeypatch.setattr(
        commands,
        "run_command",
        lambda argv, **kwargs: orig_run(argv, runner=FakeTools(duration=2), **kwargs),
    )

    assert cli.main(["--config", "link/../depose.toml", "run", "link/../clip.wav", "--backend", "fixture", "--json"]) == 0
    run_doc = json.loads(capsys.readouterr().out)
    assert run_doc["status"] == "succeeded"
    assert Path(run_doc["bundle"]["path"]).is_relative_to(actual / "inner-exports")
    assert (actual / "inner-jobs" / "jobs.sqlite3").is_file()
    assert not (base / "outer-exports").exists()
    assert not (base / "outer-jobs").exists()

    # Confirm the acquired bytes came from actual/clip.wav, never base/clip.wav.
    assert cli.main(["--config", "link/../depose.toml", "evidence", "view", run_doc["bundle"]["job_id"]]) == 0
    view_doc = json.loads(capsys.readouterr().out)
    assert view_doc["acquisition"]["media"]["sha256"] == str(Sha256.of(inner_clip.read_bytes()))


def test_named_setup_and_call_jobs_dir_overrides_work_across_handle_commands_without_global_store(
        isolated_process, tmp_path, monkeypatch, capsys):
    case_dir = tmp_path / "case-named-jobs"
    case_dir.mkdir()
    config = case_dir / "depose.toml"
    config.write_text(
        '[output]\n'
        'dir = "case-exports"\n'
        '[state]\n'
        'jobs_dir = "case-jobs"\n'
        '[regions]\n'
        'mode = "off"\n'
        '[setups.case.state]\n'
        'jobs_dir = "named-jobs"\n',
        encoding="utf-8",
    )
    media = _source_media(tmp_path / "media", "named.wav")
    script = tmp_path / "fixture.json"
    script.write_text(json.dumps({
        "schema": "ai-transcribe-fixture/1",
        "windows": [{"segments": [{"text": "Named setup job store."}]}],
    }), encoding="utf-8")
    monkeypatch.setenv("DEPOSE_FIXTURE", str(script))

    orig_run = commands.run_command
    monkeypatch.setattr(
        commands,
        "run_command",
        lambda argv, **kwargs: orig_run(argv, runner=FakeTools(duration=2), **kwargs),
    )

    assert cli.main(["--config", str(config), "run", str(media), "--setup", "case", "--backend", "fixture", "--json"]) == 0
    run_doc = json.loads(capsys.readouterr().out)
    assert run_doc["status"] == "succeeded"
    job_id = run_doc["bundle"]["job_id"]

    named_jobs = case_dir / "named-jobs"
    global_jobs = isolated_process.root / "state" / "depose" / "jobs"
    assert (named_jobs / "jobs.sqlite3").is_file()
    assert not (case_dir / "case-jobs").exists()
    assert not global_jobs.exists()

    # Handle-based CLI commands locate the job cleanly through --setup case or --jobs-dir.
    assert cli.main(["--config", str(config), "evidence", "view", job_id, "--status", "--setup", "case"]) == 0
    status_by_setup = json.loads(capsys.readouterr().out)
    assert status_by_setup["job_id"] == job_id and status_by_setup["status"]["processing"] == Processing.SUCCEEDED.value

    assert cli.main(["--config", str(config), "evidence", "view", job_id, "--status", "--jobs-dir", str(named_jobs)]) == 0
    status_by_dir = json.loads(capsys.readouterr().out)
    assert status_by_dir["job_id"] == job_id

    assert cli.main(["--config", str(config), "evidence", "view", job_id, "--setup", "case"]) == 0
    assert json.loads(capsys.readouterr().out)["bundle"]["job_id"] == job_id

    assert cli.main(["--config", str(config), "evidence", "verify", job_id, "--setup", "case", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["job_id"] == job_id

    assert cli.main(["--config", str(config), "evidence", "read", job_id, "manifest.json", "--setup", "case"]) == 0
    assert json.loads(capsys.readouterr().out)["job_id"] == job_id

    # Provider Python APIs locate and replay the job cleanly through setup= or jobs_dir=.
    with settings.use_config(config):
        assert provider.job_status(job_id, setup="case").status.processing is Processing.SUCCEEDED
        assert provider.job_result(job_id, setup="case").data["bundle_id"] == run_doc["bundle"]["bundle_id"]
        assert provider.run(job_id, setup="case").status.processing is Processing.SUCCEEDED
        assert str(provider.job_status(job_id, jobs_dir=named_jobs).job_id) == job_id
        assert provider.job_result(job_id, jobs_dir=named_jobs).status.processing is Processing.SUCCEEDED

    # Call-specific --jobs-dir override on run is also reachable via --jobs-dir on handle commands.
    call_jobs = tmp_path / "call-specific-jobs"
    media2 = _source_media(tmp_path / "media", "call-override.wav")
    assert cli.main([
        "--config", str(config), "run", str(media2), "--setup", "case",
        "--jobs-dir", str(call_jobs), "--backend", "fixture", "--json",
    ]) == 0
    run_doc2 = json.loads(capsys.readouterr().out)
    assert run_doc2["status"] == "succeeded"
    job_id2 = run_doc2["bundle"]["job_id"]
    assert (call_jobs / "jobs.sqlite3").is_file()

    assert cli.main(["--config", str(config), "evidence", "view", job_id2, "--status", "--jobs-dir", str(call_jobs)]) == 0
    assert json.loads(capsys.readouterr().out)["job_id"] == job_id2
    assert not global_jobs.exists()


def test_plan_uses_single_dictionary_snapshot_for_request_and_policy_digests(
        isolated_process, tmp_path, policy, monkeypatch, capsys):
    media = _source_media(tmp_path / "media", "snapshot.wav")
    cfg = settings.settings_path()
    cfg.parent.mkdir(parents=True, exist_ok=True)
    cfg.write_text(
        '[regions]\nmode = "off"\n'
        '[setups.evidence.dictionary]\nrecipients = ["openai:gpt-transcribe"]\n',
        encoding="utf-8",
    )
    assert cli.main(["dictionary", "add", "SnapshotAlpha", "--setup", "evidence", "--unambiguous", "SnapAlfa"]) == 0
    capsys.readouterr()

    # Compute ground-truth digests for snapshot #1 before any mutation.
    snap1_request = setups.resolve(
        setup="evidence",
        call={"source.location": str(media), "routing.model": "openai:gpt-transcribe"},
    )
    snap1_request_sha = str(snap1_request.digest())
    snap1_policy_sha = str(setups.policy_digest(snap1_request))

    real_read = dictionary.read
    read_count = 0

    def read_once_then_mutate():
        nonlocal read_count
        read_count += 1
        loaded = real_read()
        if read_count == 1:
            # Mutate the on-disk dictionary immediately after the first read.
            dictionary.update("SnapshotBeta", entry=dictionary.Entry("SnapshotBeta", setups=("evidence",), unambiguous=("SnapBeta",)))
        return loaded

    monkeypatch.setattr(dictionary, "read", read_once_then_mutate)

    # Successful plan path: single read, both request_sha256 and policy_sha256 match snapshot #1.
    code = commands.plan_command(
        [str(media), "--setup", "evidence", "--model", "openai:gpt-transcribe", "--json"],
        policy=policy,
        runner=FakeTools(duration=10),
    )
    assert code == 0
    planned = json.loads(capsys.readouterr().out)
    assert read_count == 1
    assert planned["request_sha256"] == snap1_request_sha
    assert planned["policy_sha256"] == snap1_policy_sha

    # Verify snapshot #2 would indeed have produced different hashes.
    monkeypatch.setattr(dictionary, "read", real_read)
    snap2_request = setups.resolve(
        setup="evidence",
        call={"source.location": str(media), "routing.model": "openai:gpt-transcribe"},
    )
    assert str(snap2_request.digest()) != snap1_request_sha
    assert str(setups.policy_digest(snap2_request)) != snap1_policy_sha

    # Refused plan path (with source + invalid use case): single read and consistent policy_sha256.
    snap2_policy_for_refused = str(setups.policy_digest(
        setups.resolve(setup="evidence", call={"routing.for": "nonexistent"}, resolve_dictionary=False)
    ))
    read_count = 0

    def read_once_then_mutate_again():
        nonlocal read_count
        read_count += 1
        loaded = real_read()
        if read_count == 1:
            dictionary.update("SnapshotGamma", entry=dictionary.Entry("SnapshotGamma", setups=("evidence",), unambiguous=("SnapGamma",)))
        return loaded

    monkeypatch.setattr(dictionary, "read", read_once_then_mutate_again)
    refused_code = commands.plan_command(
        [str(media), "--setup", "evidence", "--for", "nonexistent", "--json"],
        policy=policy,
        runner=FakeTools(duration=10),
    )
    assert refused_code == 2
    refused_doc = json.loads(capsys.readouterr().out)
    assert read_count == 1
    assert refused_doc["policy_sha256"] == snap2_policy_for_refused

    # Sourceless refused plan path: single read and consistent policy_sha256.
    monkeypatch.setattr(dictionary, "read", real_read)
    snap3_policy = str(setups.policy_digest(setups.resolve(setup="evidence", resolve_dictionary=False)))
    read_count = 0

    def read_once_sourceless():
        nonlocal read_count
        read_count += 1
        loaded = real_read()
        if read_count == 1:
            dictionary.update("SnapshotDelta", entry=dictionary.Entry("SnapshotDelta", setups=("evidence",), unambiguous=("SnapDelta",)))
        return loaded

    monkeypatch.setattr(dictionary, "read", read_once_sourceless)
    nosrc_code = commands.plan_command(["--setup", "evidence", "--json"], policy=policy, runner=FakeTools(duration=10))
    assert nosrc_code == 2
    nosrc_doc = json.loads(capsys.readouterr().out)
    assert read_count == 1
    assert nosrc_doc["policy_sha256"] == snap3_policy
