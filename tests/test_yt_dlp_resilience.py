"""Tests for yt-dlp diagnostics, staleness detection, agent-safe updates, single metadata fetch, and reuse hints."""
import io
import json
import subprocess
from datetime import date
from pathlib import Path

import pytest

from depose import cli, commands, doctor, settings, yt_dlp
from depose.cloud import HTTPResponse
from depose.domain import ProviderFailure
from depose.evidence import read_bytes, verify_bundle
from depose.everyday import CURRENT
from depose.stage_tools import _reason, run as run_tool
from support.everyday import run_with, transcript
from support.media_stages import FakeTools
from support.provider_surface import fake_worker, records

YOUTUBE_JSC_STDERR = (
    b'WARNING: [youtube] [jsc] Error solving n challenge request using "deno" provider: '
    b"Error running deno process (returncode: 1): error: Uncaught (in promise) "
    b"TypeError: a.addOnDisposeCallback is not a function\n"
    b"    at Object.g.W (eval at <anonymous>, <anonymous>:4495:7)\n"
    b"    Confirm you are on the latest version using  yt-dlp -U\n"
    b"WARNING: [youtube] example123: n challenge solving failed: Some formats may be missing.\n"
    b"WARNING: Only images are available for download. use --list-formats to see them\n"
    b"ERROR: [youtube] example123: Requested format is not available. Use --list-formats for a list of available formats\n"
)

NODE_JSC_STDERR = (
    b'WARNING: [youtube] [jsc] Error solving n challenge request using "node" provider: '
    b"Error running node process (returncode: 1): <anonymous_script>:4495\n"
    b"    a.addOnDisposeCallback(g.Gb(g.Ok, b));\n"
    b"      ^\n"
    b"TypeError: a.addOnDisposeCallback is not a function\n"
    b"    at g.W (eval at <anonymous>)\n"
    b"WARNING: Only images are available for download. use --list-formats to see them\n"
    b"ERROR: [youtube] example123: Requested format is not available.\n"
)


def _write_config(text: str) -> Path:
    path = settings.settings_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def test_yt_dlp_config_validation_env_override_and_policy_digest_invariance(capsys, monkeypatch):
    # Baseline policy digest with no [yt_dlp] table.
    assert cli.main(["setup", "policy", "--json"]) == 0
    baseline_policy = json.loads(capsys.readouterr().out)["policy_sha256"]

    _write_config(
        '[yt_dlp]\nupdate = "auto"\nprompt_timeout_seconds = 7.5\nstale_after_days = 14\n'
    )
    loaded = settings.read()
    assert loaded.yt_dlp == yt_dlp.Policy(update="auto", prompt_timeout_seconds=7.5, stale_after_days=14)
    assert yt_dlp.effective_policy(loaded.yt_dlp, environ={"DEPOSE_YT_DLP_UPDATE": "never"}).update == "never"

    # Changing [yt_dlp] must not change policy_sha256.
    assert cli.main(["setup", "policy", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["policy_sha256"] == baseline_policy

    # Invalid env override refuses cleanly.
    with pytest.raises(ProviderFailure) as bad_env:
        yt_dlp.effective_policy(loaded.yt_dlp, environ={"DEPOSE_YT_DLP_UPDATE": "sometimes"})
    assert bad_env.value.problem.field == "yt_dlp.update"

    # Invalid config values refuse with typed field names.
    for body, field in (
        ('yt_dlp = "auto"\n', "yt_dlp"),
        ('[yt_dlp]\nextra = 1\n', "yt_dlp"),
        ('[yt_dlp]\nupdate = "always"\n', "yt_dlp.update"),
        ('[yt_dlp]\nprompt_timeout_seconds = true\n', "yt_dlp.prompt_timeout_seconds"),
        ('[yt_dlp]\nprompt_timeout_seconds = 0\n', "yt_dlp.prompt_timeout_seconds"),
        ('[yt_dlp]\nprompt_timeout_seconds = 999\n', "yt_dlp.prompt_timeout_seconds"),
        ('[yt_dlp]\nstale_after_days = false\n', "yt_dlp.stale_after_days"),
        ('[yt_dlp]\nstale_after_days = 0\n', "yt_dlp.stale_after_days"),
        ('[yt_dlp]\nstale_after_days = 12.5\n', "yt_dlp.stale_after_days"),
    ):
        _write_config(body)
        with pytest.raises(ProviderFailure) as refused:
            settings.read()
        assert refused.value.problem.field == field


def test_version_date_parsing_warnings_and_failure_classification():
    today = date(2026, 12, 8)
    assert yt_dlp.parse_version_date("2026.10.10.233141") == date(2026, 10, 10)
    assert yt_dlp.parse_version_date("nightly@2026.12.07.232651") == date(2026, 12, 7)
    assert yt_dlp.parse_version_date("2026.02.30") is None
    assert yt_dlp.parse_version_date("yt-dlp fixture version 1") is None
    assert yt_dlp.version_age_days("2026.10.10.233141", today=today) == 59
    assert yt_dlp.version_age_days("2026.12.20", today=today) == 0

    deno_formatted = yt_dlp.format_failure(YOUTUBE_JSC_STDERR, version="2026.10.10.233141", today=today)
    assert "Requested format is not available" in deno_formatted
    assert "a.addOnDisposeCallback is not a function" in deno_formatted
    assert "Only images are available" in deno_formatted
    assert "59 days old" in deno_formatted and "yt-dlp -U" in deno_formatted

    node_formatted = yt_dlp.format_failure(NODE_JSC_STDERR, version="2026.12.07", today=today)
    assert "TypeError: a.addOnDisposeCallback is not a function" in node_formatted
    assert "Try updating yt-dlp with 'yt-dlp -U'" in node_formatted

    # Plain ERROR without warnings or extractor triggers keeps exact formatting.
    plain = b"start\nERROR: precise cause\ntrailing details\n"
    assert yt_dlp.format_failure(plain, version="2026.12.07", today=today) == ": ERROR: precise cause"
    assert _reason(subprocess.CalledProcessError(1, ["yt-dlp"], stderr=plain)) == ": ERROR: precise cause"

    # Classification: extractor/bot/403/stale -> candidate; network/private/bad-url/cookies -> not candidate.
    assert yt_dlp.is_update_candidate(YOUTUBE_JSC_STDERR, version="2026.12.07", today=today)
    assert yt_dlp.is_update_candidate(
        b"ERROR: [youtube] id: Sign in to confirm you\xe2\x80\x99re not a bot.\n",
        version="2026.12.07",
        today=today,
    )
    assert yt_dlp.is_update_candidate(b"ERROR: HTTP Error 403: Forbidden\n", version="2026.12.07", today=today)
    assert yt_dlp.is_update_candidate(b"ERROR: unexpected extractor layout\n", version="2026.10.10", today=today)

    for non_version in (
        b"ERROR: Unable to download webpage: <urlopen error [Errno -3] Temporary failure in name resolution>\n",
        b"ERROR: [youtube] id: Private video. Sign in if you've been granted access\n",
        b"ERROR: [youtube] id: Video unavailable\n",
        b"ERROR: [generic] 'not-a-url' is not a valid URL\n",
        b"ERROR: could not find firefox cookies database in /home/user/.mozilla\n",
    ):
        assert not yt_dlp.is_update_candidate(non_version, version="2026.01.01", today=today), non_version


def test_interactive_environment_and_timed_prompt():
    class FakeTTY(io.StringIO):
        def __init__(self, content="", *, tty=True, fd=0):
            super().__init__(content)
            self._tty = tty
            self._fd = fd

        def isatty(self):
            return self._tty

        def fileno(self):
            return self._fd

    tty_in, tty_err = FakeTTY(tty=True), FakeTTY(tty=True)
    assert yt_dlp.is_interactive_environment(stdin=tty_in, stderr=tty_err, environ={"TERM": "xterm-256color"})
    assert not yt_dlp.is_interactive_environment(stdin=FakeTTY(tty=False), stderr=tty_err, environ={})
    assert not yt_dlp.is_interactive_environment(stdin=tty_in, stderr=FakeTTY(tty=False), environ={})
    assert not yt_dlp.is_interactive_environment(stdin=tty_in, stderr=tty_err, environ={"TERM": "dumb"})
    assert not yt_dlp.is_interactive_environment(stdin=tty_in, stderr=tty_err, environ={"CI": "true"})
    assert not yt_dlp.is_interactive_environment(stdin=tty_in, stderr=tty_err, environ={"DEPOSE_NONINTERACTIVE": "1"})
    assert not yt_dlp.is_interactive_environment(stdin=tty_in, stderr=tty_err, environ={"NONINTERACTIVE": "1"})

    # Timeout returns "timeout" without blocking and informs stderr.
    err = FakeTTY()
    assert yt_dlp.prompt_update("Update? ", timeout_seconds=0.5, stdin=FakeTTY(), stderr=err,
                                select_fn=lambda r, w, x, t: ([], [], [])) == "timeout"
    assert "timed out, skipping update." in err.getvalue()

    # Yes / No / blank Enter / EOF / non-fileno StringIO.
    assert yt_dlp.prompt_update("Update? ", timeout_seconds=1.0, stdin=FakeTTY("y\n"), stderr=FakeTTY(),
                                select_fn=lambda r, w, x, t: (r, [], [])) == "yes"
    assert yt_dlp.prompt_update("Update? ", timeout_seconds=1.0, stdin=FakeTTY("YES\n"), stderr=FakeTTY(),
                                select_fn=lambda r, w, x, t: (r, [], [])) == "yes"
    assert yt_dlp.prompt_update("Update? ", timeout_seconds=1.0, stdin=FakeTTY("\n"), stderr=FakeTTY(),
                                select_fn=lambda r, w, x, t: (r, [], [])) == "no"
    assert yt_dlp.prompt_update("Update? ", timeout_seconds=1.0, stdin=FakeTTY(""), stderr=FakeTTY(),
                                select_fn=lambda r, w, x, t: (r, [], [])) == "eof"
    assert yt_dlp.prompt_update("Update? ", timeout_seconds=1.0, stdin=io.StringIO("y\n"), stderr=FakeTTY()) == "no"


def test_self_update_classifications():
    updated = yt_dlp.run_self_update(
        before_version="2026.10.10.233141",
        updater=lambda: subprocess.CompletedProcess(
            ["yt-dlp", "-U"], 0,
            b"Updated yt-dlp to nightly@2026.12.07.232651 from yt-dlp/yt-dlp-nightly-builds\n", b"",
        ),
        version_probe=lambda: "2026.12.07.232651",
    )
    assert updated.status == "updated" and updated.after_version == "2026.12.07.232651"

    up_to_date = yt_dlp.run_self_update(
        before_version="2026.12.07.232651",
        updater=lambda: subprocess.CompletedProcess(
            ["yt-dlp", "-U"], 0, b"yt-dlp is up to date (nightly@2026.12.07.232651)\n", b"",
        ),
        version_probe=lambda: "2026.12.07.232651",
    )
    assert up_to_date.status == "up-to-date" and "already up to date" in up_to_date.detail

    pkg = yt_dlp.run_self_update(
        before_version="2026.10.10",
        updater=lambda: subprocess.CompletedProcess(
            ["yt-dlp", "-U"], 0, b"",
            b"ERROR: You installed yt-dlp with pip or using the wheel from PyPi; Use that to update\n",
        ),
    )
    assert pkg.status == "package-managed" and "package manager" in pkg.detail

    def deny():
        raise PermissionError(13, "Permission denied")

    assert yt_dlp.run_self_update(before_version="2026.10.10", updater=deny).status == "package-managed"

    def hang():
        raise subprocess.TimeoutExpired(["yt-dlp", "-U"], 60)

    assert yt_dlp.run_self_update(before_version="2026.10.10", updater=hang).status == "failed"


def _url_metadata(url="https://example.invalid/watch/VIDEO_ID"):
    return {
        "id": "VIDEO_ID",
        "title": "Example recording",
        "upload_date": "20261208",
        "uploader": "Example channel",
        "webpage_url": url,
        "duration": 60,
    }


def test_fresh_url_run_fetches_yt_dlp_metadata_only_once(command, capsys, monkeypatch):
    argv, _, policy, store, _, _ = command
    metadata = _url_metadata()

    class CountingURLTools(FakeTools):
        def __call__(self, args):
            result = super().__call__(args)
            if args[0] == "yt-dlp" and "--dump-single-json" in args:
                result.stdout = json.dumps({**metadata, "formats": self.formats}).encode()
            return result

    tools = CountingURLTools(duration=1)
    tools.actual_override = metadata
    run_with(monkeypatch, store=store, policy=policy, runner=tools, worker=fake_worker,
             http_transport=lambda payload: HTTPResponse(200, b'{"text":"Single fetch"}'))
    assert cli.main([metadata["webpage_url"], *argv[1:]]) == 0
    path, _ = transcript(capsys)
    dump_calls = [args for args in tools.argv if args[0] == "yt-dlp" and "--dump-single-json" in args]
    assert len(dump_calls) == 1
    bundle = path.parent / json.loads(read_bytes(path.parent / CURRENT))["bundle"]
    assert verify_bundle(bundle) == ()
    acquired = next(r for r in records(bundle) if r.kind == "acquisition")
    assert acquired.data["selection_info"]["path"].startswith("files/")


def test_prompt_auto_timeout_and_retry_flows_through_cli(command, capsys, monkeypatch):
    argv, _, policy, store, _, _ = command
    metadata = _url_metadata()

    class FlakyYtdlpTools(FakeTools):
        def __init__(self, *, fail_on="metadata", fail_after_update=False):
            super().__init__(duration=1)
            self.version = "2026.10.10.233141"
            self.fail_on = fail_on
            self.fail_after_update = fail_after_update
            self.actual_override = metadata

        def __call__(self, args):
            self.argv.append(list(args))
            if args[0] == "yt-dlp" and args[1] == "--version":
                return subprocess.CompletedProcess(args, 0, f"{self.version}\n".encode(), b"")
            if args[0] == "yt-dlp" and "--dump-single-json" in args:
                if self.fail_on == "metadata" and (self.version.startswith("2026.10.") or self.fail_after_update):
                    raise subprocess.CalledProcessError(1, args, stderr=YOUTUBE_JSC_STDERR)
                return subprocess.CompletedProcess(
                    args, 0, json.dumps({**metadata, "formats": self.formats}).encode(), b""
                )
            if args[0] == "yt-dlp" and "-f" in args:
                if self.fail_on == "download" and (self.version.startswith("2026.10.") or self.fail_after_update):
                    raise subprocess.CalledProcessError(1, args, stderr=b"ERROR: HTTP Error 403: Forbidden\n")
            self.argv.pop()
            return super().__call__(args)

    # 1. Interactive prompt -> user answers yes -> updates and succeeds.
    tools = FlakyYtdlpTools(fail_on="metadata")
    prompts = []
    updates = []

    def do_update():
        updates.append(tools.version)
        tools.version = "2026.12.07.232651"
        return subprocess.CompletedProcess(["yt-dlp", "-U"], 0, b"Updated yt-dlp to nightly@2026.12.07.232651\n", b"")

    run_with(monkeypatch, store=store, policy=policy, runner=tools, worker=fake_worker,
             http_transport=lambda payload: HTTPResponse(200, b'{"text":"Recovered"}'))
    with yt_dlp.interaction_scope(
        updater=do_update,
        version_probe=lambda: tools.version,
        prompt_fn=lambda msg, timeout: (prompts.append((msg, timeout)), "yes")[1],
        today=date(2026, 12, 8),
    ):
        assert cli.main([metadata["webpage_url"], *argv[1:]]) == 0
    _, err = transcript(capsys)
    assert len(prompts) == 1 and "59 days old" in prompts[0][0] and prompts[0][1] == 15.0
    assert updates == ["2026.10.10.233141"]
    assert "Updated yt-dlp from 2026.10.10.233141 to 2026.12.07.232651; retrying..." in err

    # 2. Prompt times out -> skips update and surfaces warnings + auto-update hint.
    tools_timeout = FlakyYtdlpTools(fail_on="metadata")
    updates_timeout = []
    run_with(monkeypatch, store=store, policy=policy, runner=tools_timeout, worker=fake_worker,
             http_transport=lambda payload: HTTPResponse(200, b'{"text":"Unused"}'))
    with yt_dlp.interaction_scope(
        updater=lambda: updates_timeout.append(1),
        version_probe=lambda: tools_timeout.version,
        prompt_fn=lambda msg, timeout: "timeout",
        today=date(2026, 12, 8),
    ):
        assert cli.main([metadata["webpage_url"], *argv[1:], "--force"]) == 2
    captured = capsys.readouterr()
    assert not updates_timeout
    assert "a.addOnDisposeCallback is not a function" in captured.err
    assert 'update = "auto"' in captured.err

    # 3. --json suppresses prompt under default mode.
    tools_json = FlakyYtdlpTools(fail_on="metadata")
    prompted_in_json = []
    run_with(monkeypatch, store=store, policy=policy, runner=tools_json, worker=fake_worker,
             http_transport=lambda payload: HTTPResponse(200, b'{"text":"Unused"}'))
    with yt_dlp.interaction_scope(
        updater=lambda: pytest.fail("should not update in prompt mode under --json"),
        version_probe=lambda: tools_json.version,
        prompt_fn=lambda msg, timeout: (prompted_in_json.append(msg), "yes")[1],
        today=date(2026, 12, 8),
    ):
        assert cli.main([metadata["webpage_url"], *argv[1:], "--json"]) == 2
    assert not prompted_in_json
    doc = json.loads(capsys.readouterr().out)
    assert "a.addOnDisposeCallback is not a function" in doc["problems"][0]["message"]

    # 4. Opt-in [yt_dlp] update = "auto" updates on download failure, refreshes metadata, and records new version.
    _write_config('[yt_dlp]\nupdate = "auto"\n')
    tools_dl = FlakyYtdlpTools(fail_on="download")
    dl_updates = []

    def do_dl_update():
        dl_updates.append(tools_dl.version)
        tools_dl.version = "2026.12.07.232651"
        return subprocess.CompletedProcess(["yt-dlp", "-U"], 0, b"Updated yt-dlp to nightly@2026.12.07.232651\n", b"")

    run_with(monkeypatch, store=store, policy=policy, runner=tools_dl, worker=fake_worker,
             http_transport=lambda payload: HTTPResponse(200, b'{"text":"Auto recovered"}'))
    with yt_dlp.interaction_scope(
        updater=do_dl_update,
        version_probe=lambda: tools_dl.version,
        today=date(2026, 12, 8),
    ):
        assert cli.main([metadata["webpage_url"], *argv[1:], "--force", "--json"]) == 0
    auto_out = capsys.readouterr()
    assert auto_out.err == ""  # --json keeps stderr free of update chatter
    auto_doc = json.loads(auto_out.out)
    assert auto_doc["status"] == "succeeded" and dl_updates == ["2026.10.10.233141"]
    # Metadata was fetched once in inspect_source, reused first, then re-fetched fresh after download-triggered update.
    dump_calls = [args for args in tools_dl.argv if args[0] == "yt-dlp" and "--dump-single-json" in args]
    assert len(dump_calls) == 2
    bundle = Path(auto_doc["bundle"]["path"])
    acquired = next(r for r in records(bundle) if r.kind == "acquisition")
    assert acquired.data["yt_dlp"]["version"] == "2026.12.07.232651"

    # 5. Single-retry cap: if retry still fails, updater runs only once and says retry still failed.
    tools_loop = FlakyYtdlpTools(fail_on="metadata", fail_after_update=True)
    loop_updates = []

    def do_loop_update():
        loop_updates.append(tools_loop.version)
        tools_loop.version = "2026.12.07.232651"
        return subprocess.CompletedProcess(["yt-dlp", "-U"], 0, b"Updated yt-dlp to nightly@2026.12.07.232651\n", b"")

    run_with(monkeypatch, store=store, policy=policy, runner=tools_loop, worker=fake_worker,
             http_transport=lambda payload: HTTPResponse(200, b'{"text":"Unused"}'))
    with yt_dlp.interaction_scope(
        updater=do_loop_update,
        version_probe=lambda: tools_loop.version,
        today=date(2026, 12, 8),
    ):
        assert cli.main([metadata["webpage_url"], *argv[1:], "--force"]) == 2
    loop_err = capsys.readouterr().err
    assert len(loop_updates) == 1
    assert "but the retry still failed" in loop_err

    # 6. --offline never runs updater even under update = "auto".
    tools_offline = FlakyYtdlpTools(fail_on="metadata")
    run_with(monkeypatch, store=store, policy=policy, runner=tools_offline, worker=fake_worker,
             http_transport=lambda payload: HTTPResponse(200, b'{"text":"Unused"}'))
    with yt_dlp.interaction_scope(
        updater=lambda: pytest.fail("offline run must not invoke yt-dlp -U"),
        version_probe=lambda: tools_offline.version,
        today=date(2026, 12, 8),
    ):
        assert cli.main([metadata["webpage_url"], *argv[1:], "--offline"]) == 2
    capsys.readouterr()

    # 7. Package-managed and already-up-to-date outcomes do not retry.
    for label, updater_result, expected_text in (
        (
            "pkg",
            subprocess.CompletedProcess(
                ["yt-dlp", "-U"], 1, b"",
                b"ERROR: You installed yt-dlp with pip or using the wheel from PyPi; Use that to update\n",
            ),
            "package manager",
        ),
        (
            "uptodate",
            subprocess.CompletedProcess(["yt-dlp", "-U"], 0, b"yt-dlp is up to date\n", b""),
            "already up to date",
        ),
    ):
        tools_no_retry = FlakyYtdlpTools(fail_on="metadata")
        calls = []
        run_with(monkeypatch, store=store, policy=policy, runner=tools_no_retry, worker=fake_worker,
                 http_transport=lambda payload: HTTPResponse(200, b'{"text":"Unused"}'))
        with yt_dlp.interaction_scope(
            updater=lambda r=updater_result, c=calls: (c.append(1), r)[1],
            version_probe=lambda t=tools_no_retry: t.version,
            today=date(2026, 12, 8),
        ):
            assert cli.main([metadata["webpage_url"], *argv[1:], "--force"]) == 2, label
        err_text = capsys.readouterr().err
        assert len(calls) == 1 and expected_text in err_text
        assert len([a for a in tools_no_retry.argv if "--dump-single-json" in a]) == 1

    # 8. --request - disables prompting even under update = "prompt", and `plan` honors update = "auto".
    _write_config('[yt_dlp]\nupdate = "prompt"\n')
    tools_stdin = FlakyYtdlpTools(fail_on="metadata")
    stdin_prompts = []
    run_with(monkeypatch, store=store, policy=policy, runner=tools_stdin, worker=fake_worker,
             http_transport=lambda payload: HTTPResponse(200, b'{"text":"Unused"}'))
    with yt_dlp.interaction_scope(
        updater=lambda: pytest.fail("should not update when stdin carries --request -"),
        version_probe=lambda: tools_stdin.version,
        prompt_fn=lambda msg, timeout: (stdin_prompts.append(msg), "yes")[1],
        today=date(2026, 12, 8),
    ):
        req_stream = io.StringIO(json.dumps({"source": {"location": metadata["webpage_url"]}}))
        assert commands.run_command(["--request", "-"], stdin=req_stream, store=store, policy=policy,
                                    runner=tools_stdin, worker=fake_worker) == 2
    assert not stdin_prompts
    capsys.readouterr()

    tools_plan = FlakyYtdlpTools(fail_on="metadata")
    plan_updates = []

    def do_plan_update():
        plan_updates.append(tools_plan.version)
        tools_plan.version = "2026.12.07.232651"
        return subprocess.CompletedProcess(["yt-dlp", "-U"], 0, b"Updated yt-dlp to nightly@2026.12.07.232651\n", b"")

    monkeypatch.setenv("DEPOSE_YT_DLP_UPDATE", "auto")
    with yt_dlp.interaction_scope(
        updater=do_plan_update,
        version_probe=lambda: tools_plan.version,
        today=date(2026, 12, 8),
    ):
        assert commands.plan_command(
            [metadata["webpage_url"], "--json"], policy=policy, runner=tools_plan
        ) == 0
    assert plan_updates == ["2026.10.10.233141"]
    assert json.loads(capsys.readouterr().out)["status"] == "planned"


def test_reused_refused_job_surfaces_force_hint_while_succeeded_reuse_does_not(command, capsys, monkeypatch):
    argv, _, policy, store, _, _ = command
    metadata = _url_metadata("https://example.invalid/watch/REFUSED_ID")
    metadata["id"] = "REFUSED_ID"

    class FailDownloadOnceTools(FakeTools):
        def __init__(self):
            super().__init__(duration=1)
            self.fail_download = True
            self.actual_override = metadata

        def __call__(self, args):
            if args[0] == "yt-dlp" and "--dump-single-json" in args:
                self.argv.append(list(args))
                return subprocess.CompletedProcess(
                    args, 0, json.dumps({**metadata, "formats": self.formats}).encode(), b""
                )
            if args[0] == "yt-dlp" and "-f" in args and self.fail_download:
                self.argv.append(list(args))
                raise subprocess.CalledProcessError(1, args, stderr=b"ERROR: [youtube] REFUSED_ID: Sign in to confirm\n")
            return super().__call__(args)

    tools = FailDownloadOnceTools()
    run_with(monkeypatch, store=store, policy=policy, runner=tools, worker=fake_worker,
             http_transport=lambda payload: HTTPResponse(200, b'{"text":"Recovered transcript"}'))

    # First run fails during acquire inside the job, pinning a refused job in current.json.
    assert cli.main([metadata["webpage_url"], *argv[1:]]) == 2
    first_err = capsys.readouterr().err
    assert "Status: refused\n" in first_err
    assert "pass --force" not in first_err

    # Fix the external condition and re-run without --force: strict reuse replays the refused job AND hints --force.
    tools.fail_download = False
    assert cli.main([metadata["webpage_url"], *argv[1:]]) == 2
    reused_err = capsys.readouterr().err
    assert "Status: refused (reused job)" in reused_err
    assert "Reused prior refused job " in reused_err
    assert "pass --force to submit a new job" in reused_err

    # Same diagnostic is exposed in --json.
    assert cli.main([metadata["webpage_url"], *argv[1:], "--json"]) == 2
    reused_doc = json.loads(capsys.readouterr().out)
    assert reused_doc["reused"] is True
    assert any("pass --force to submit a new job" in line for line in reused_doc["diagnostics"])

    # Passing --force submits a new job and succeeds; subsequent reuse of the succeeded job has no --force hint.
    assert cli.main([metadata["webpage_url"], *argv[1:], "--force"]) == 0
    _, forced_err = transcript(capsys)
    assert "pass --force" not in forced_err

    assert cli.main([metadata["webpage_url"], *argv[1:]]) == 0
    _, ok_reused_err = transcript(capsys)
    assert "Task cost: $0 (reused job)" in ok_reused_err
    assert "pass --force" not in ok_reused_err


def test_doctor_reports_missing_and_stale_yt_dlp_read_only(isolated_process, monkeypatch, capsys):
    today = date(2026, 12, 8)

    # 1. Missing yt-dlp.
    monkeypatch.setattr(doctor, "_probe_yt_dlp", lambda: None)
    missing = doctor.diagnose(today=today)
    assert missing["status"] == "warnings"
    assert [f["code"] for f in missing["findings"]] == ["yt-dlp-missing"]

    # 2. Stale yt-dlp (59 days old > default 30).
    monkeypatch.setattr(doctor, "_probe_yt_dlp", lambda: "2026.10.10.233141")
    stale = doctor.diagnose(today=today)
    assert stale["status"] == "warnings"
    finding = stale["findings"][0]
    assert finding["code"] == "yt-dlp-stale"
    assert finding["version"] == "2026.10.10.233141"
    assert finding["age_days"] == 59
    assert finding["stale_after_days"] == 30

    # 3. Custom [yt_dlp].stale_after_days raises the threshold so 59 days is accepted.
    _write_config("[yt_dlp]\nstale_after_days = 90\n")
    assert doctor.diagnose(today=today)["status"] == "ok"

    # 4. Lower threshold triggers warning via CLI.
    _write_config("[yt_dlp]\nstale_after_days = 10\n")
    monkeypatch.setattr(doctor, "_probe_yt_dlp", lambda: "2026.11.20")
    assert cli.main(["doctor"]) == 0
    out = capsys.readouterr().out
    assert "yt-dlp-stale" in out and "yt-dlp -U" in out

    # 5. Unparseable custom version does not produce a false staleness warning.
    monkeypatch.setattr(doctor, "_probe_yt_dlp", lambda: "custom-dev-build")
    assert doctor.diagnose(today=today)["status"] == "ok"


def test_stage_tools_run_enriches_yt_dlp_warnings_without_breaking_plain_errors():
    def failing_yt_dlp(argv):
        raise subprocess.CalledProcessError(1, argv, stderr=YOUTUBE_JSC_STDERR)

    with pytest.raises(ProviderFailure) as exc:
        run_tool(failing_yt_dlp, ["yt-dlp", "--dump-single-json", "--", "https://example.invalid/v"])
    msg = exc.value.problem.message
    assert "Requested format is not available" in msg
    assert "a.addOnDisposeCallback is not a function" in msg
    assert "Only images are available" in msg
    assert "yt-dlp -U" in msg
