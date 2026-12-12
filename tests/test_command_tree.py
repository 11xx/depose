import json

import pytest

from depose import cli, engine

GROUPS = {
    "dictation": ("start", "stop", "retry", "paste", "list", "dictionary", "collect"),
    "evidence": ("verify", "read", "view", "export", "correct", "enrich", "reconcile", "custody"),
    "model": ("list", "show", "compare", "refresh", "install", "update", "local"),
    "batch": ("--files-from", "--json"),
    "setup": ("list", "show", "policy"),
    "key": ("list", "set", "use"),
    "dictionary": ("list", "add", "remove", "check", "amend", "share"),
    "usage": ("--by", "--json"),
    "local": ("runtime", "model"),
}


def test_group_help_discovery_and_no_settings_reads(monkeypatch, capsys):
    def forbidden(*args, **kwargs):
        pytest.fail("help tried to read settings or execute a request")

    monkeypatch.setattr(engine, "execute", forbidden)
    monkeypatch.setattr("depose.settings.read", forbidden)
    assert cli.main([]) == 0
    root = capsys.readouterr()
    advertised = " ".join(root.out.split()).split("Commands: ", 1)[1].split(".", 1)[0].split(", ")
    assert set(advertised) == set(GROUPS) | {"run", "plan", "serve", "replay", "doctor"}
    for name, verbs in GROUPS.items():
        assert cli.main([name]) == 0
        shown = capsys.readouterr()
        assert all(verb in shown.out for verb in verbs)
        assert not shown.err


def test_unknown_commands_and_retired_options_refuse_before_acquisition(monkeypatch, capsys):
    def forbidden(*args, **kwargs):
        pytest.fail("an invalid invocation reached transcription")

    monkeypatch.setattr(engine, "execute", forbidden)
    for argv in (["ruun"], ["models", "verify"], ["provider", "list"], ["features"], ["provide", "./audio.wav"],
                 ["jobs", "status"], ["settings"], ["--list-presets"], ["--check-auth"], ["./audio.wav", "--render-only"],
                 ["model", "lsit"], ["usage", "--bogus"], ["evidence", "cat", "example", "manifest.json"],
                 ["local", "install", "example"], ["dictionary", "lsit"], ["setup", "sho"], ["key", "lsit"]):
        assert cli.main(argv) == 2
        refusal = capsys.readouterr()
        assert not refusal.out
        assert "invalid-request" in refusal.err or "unknown-key" in refusal.err

    assert cli.main(["run", "./audio.wav", "--max-cost", "private-invalid-value", "--json"]) == 2
    output = capsys.readouterr()
    assert json.loads(output.out)["problems"][0]["code"] == "invalid-request"
    assert "private-invalid-value" not in output.out + output.err


def test_bare_and_run_use_the_same_request_and_output(monkeypatch, capsys):
    from depose.result import Result

    requests = []

    def execute(request, **kwargs):
        requests.append(request)
        return Result("run", "succeeded", text="Example transcript")

    monkeypatch.setattr(engine, "execute", execute)
    monkeypatch.setattr(engine, "result", lambda operation, outcome: outcome)
    assert cli.main(["./example.wav"]) == cli.main(["run", "./example.wav", "--setup", "cli"]) == 0
    assert requests[0] == requests[1]
    assert capsys.readouterr().out == "Example transcript\n" * 2
