"""Configuration selection and refusal at public command and native intake boundaries."""
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from subprocess import TimeoutExpired
from types import SimpleNamespace

import pytest

from depose import cli, commands, dictation, dictionary, intake_cli, intake_desktop, intake_engine, settings
from depose.domain import ProviderFailure
from depose.intake_worker import RecordingEngine, _send
from support.media_stages import FakeTools


def write_config(path, cost=0.01):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"[cloud]\nmax_cost_usd = {cost}\n")
    return path


def test_cli_override_precedes_environment_and_discovery_and_restores_scope(tmp_path, monkeypatch, capsys):
    # Setup show reports and uses one selected file. Empty environment values permit default discovery.
    default = write_config(settings.settings_path(), 0.01)
    env = write_config(tmp_path / "environment.toml", 0.02)
    cli_path = write_config(Path.home() / "selected.toml", 0.03)
    monkeypatch.chdir(cli_path.parent)

    def show(args, path, cost):
        assert cli.main([*args, "--json"]) == 0
        result = json.loads(capsys.readouterr().out)
        assert result["file"] == str(path)
        assert result["request"]["cloud"]["max_cost_usd"] == cost

    monkeypatch.setenv("DEPOSE_CONFIG", "")
    show(["setup", "show"], default, 0.01)
    monkeypatch.setenv("DEPOSE_CONFIG", str(env))
    show(["setup", "show"], env, 0.02)
    assert settings.config_path(environ={}) == (default, False)
    assert settings.config_path(environ={"DEPOSE_CONFIG": ""}) == (default, False)
    show(["--config", "~/selected.toml", "setup", "show"], cli_path, 0.03)
    show(["setup", "show", "--config=~/selected.toml", "--config", "./selected.toml"], cli_path, 0.03)
    show(["setup", "show"], env, 0.02)
    assert cli.main(["setup", "show", "--config", str(cli_path)]) == 0
    assert capsys.readouterr().out.startswith(f"# Config file: {cli_path}\n")

    with settings.use_config(cli_path):
        assert settings.config_path() == (cli_path, True)
        assert settings.config_path(env) == (env, True)
        assert settings.read(env).values["cloud.max_cost_usd"] == 0.02
    assert settings.config_path() == (env, True)


@pytest.mark.parametrize(("args", "operation", "message"), [
    (["--config", "", "setup", "show", "--json"], "setup show", "nonempty"),
    (["plan", "--config", "--json"], "plan", "nonempty"),
    (["run", "--json", "--config="], "run", "nonempty"),
    (["--config=first.toml", "setup", "list", "--config=second.toml", "--json"], "setup list", "different paths"),
])
def test_invalid_cli_config_options_use_the_command_result(args, operation, message, capsys):
    assert cli.main(args) == 2
    result = json.loads(capsys.readouterr().out)
    assert result["operation"] == operation and result["status"] == "refused"
    assert result["problems"][0]["field"] == "config"
    assert message in result["problems"][0]["message"]


@pytest.mark.parametrize("selection", ["--config", "DEPOSE_CONFIG"])
@pytest.mark.parametrize("unavailable", ["missing", "directory", "unreadable"])
def test_explicit_unavailable_config_does_not_fall_back(selection, unavailable, tmp_path, monkeypatch, capsys):
    write_config(settings.settings_path())
    path = tmp_path / "selected.toml"
    if unavailable == "directory":
        path.mkdir()
    elif unavailable == "unreadable":
        write_config(path)
        open_file = Path.open

        def open_config(self, *args, **kwargs):
            if self == path:
                raise PermissionError(13, "Permission denied")
            return open_file(self, *args, **kwargs)

        monkeypatch.setattr(Path, "open", open_config)
    args = ["setup", "show", "--json"]
    if selection == "DEPOSE_CONFIG":
        monkeypatch.setenv(selection, str(path))
    else:
        args.extend((selection, str(path)))
    assert cli.main(args) == 2
    problem = json.loads(capsys.readouterr().out)["problems"][0]
    assert problem["field"] == "config" and str(path) in problem["message"]


@pytest.mark.parametrize("layout", ["legacy-only", "both", "dangling"])
def test_stranded_config_refuses_requests_and_native_intake(layout, capsys):
    # Discovery refuses before a request, capture, transcription or paste can use defaults.
    config = settings.settings_path()
    legacy = config.with_name("settings.toml")
    if layout == "dangling":
        legacy.parent.mkdir()
        legacy.symlink_to("missing.toml")
    else:
        write_config(legacy, 0)
    if layout == "both":
        write_config(config)

    for args in (["setup", "show"], ["plan", "example.wav"], ["run", "example.wav"]):
        assert cli.main([*args, "--json"]) == 2
        problem = json.loads(capsys.readouterr().out)["problems"][0]
        assert problem["field"] == "config"
        assert str(legacy) in problem["message"] and str(config) in problem["message"]

    with pytest.raises(ProviderFailure, match="found legacy settings.toml"):
        dictation.resolve({}, 0.02)
    assert intake_cli.main(["daemon"]) == 2
    assert "found legacy settings.toml" in capsys.readouterr().err
    with pytest.raises(intake_engine.NativeTranscriptionError, match="settings|setup") as native:
        intake_engine.NativeEngine()
    assert native.value.code == "settings"
    with pytest.raises(intake_desktop.PasteError) as paste:
        intake_desktop._action(intake_desktop.Target("0x123", 42, "Example"))
    assert paste.value.code == "paste-settings-invalid"

    # An intentional selection bypasses default discovery, including the migration guard.
    selected = write_config(config.parent.parent / "selected.toml", 0.03)
    assert cli.main(["setup", "show", "--config", str(selected), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["request"]["cloud"]["max_cost_usd"] == 0.03


@pytest.mark.parametrize("alias", [False, True])
def test_ai_transcribe_root_config_and_stranded_guard(isolated_process, alias):
    parent = isolated_process.root / "config"
    old = parent / "ai-transcribe"
    config = write_config(old / "config.toml", 0.04)
    if alias:
        (parent / "depose").symlink_to(old.name)
    assert settings.config_path() == (config, False)
    assert settings.read().values["cloud.max_cost_usd"] == 0.04
    write_config(old / "settings.toml", 0)
    with pytest.raises(ProviderFailure, match="found legacy settings.toml"):
        settings.read()


@pytest.mark.parametrize("selection", ["--config", "DEPOSE_CONFIG"])
def test_external_config_leaves_dictionary_reads_and_writes_in_xdg(selection, tmp_path, monkeypatch, capsys):
    # The public dictionary commands keep using the XDG document with either kind of override.
    path = write_config(tmp_path / "selected.toml")
    args = []
    if selection == "DEPOSE_CONFIG":
        monkeypatch.setenv(selection, str(path))
    else:
        args = [selection, str(path)]
    assert cli.main(["dictionary", "add", "Exampleword", *args]) == 0
    dictionary_file = dictionary.dictionary_path()
    assert dictionary_file.parent == settings.config_path(environ={})[0].parent
    assert json.loads(dictionary_file.read_text())["entries"][0]["term"] == "Exampleword"
    assert not (path.parent / "dictionary.json").exists()
    assert cli.main([*args, "dictionary", "list"]) == 0
    assert json.loads(capsys.readouterr().out)["entries"][0]["term"] == "Exampleword"


def test_plan_positions_and_bare_source_after_end_of_options(context, tmp_path, monkeypatch, capsys):
    # Planning and execution see the same cost ceiling for both flag placements.
    request, policy, store = context
    path = write_config(tmp_path / "selected.toml", 0.03)
    plan = commands.plan_command
    run = commands.run_command
    monkeypatch.setattr(commands, "plan_command", lambda argv: plan(argv, policy=policy, runner=FakeTools(duration=1)))
    monkeypatch.setattr(commands, "run_command", lambda argv, **kwargs: run(
        argv, policy=policy, store=store, runner=FakeTools(duration=1), **kwargs))
    args = ["--setup", "cli", "--regions", "off", "--json", request["source.location"]]
    for argv in (["--config", str(path), "plan", *args], ["plan", *args, f"--config={path}"]):
        assert cli.main(argv) == 0
        planned = json.loads(capsys.readouterr().out)
        assert planned["plan"]["max_cost_usd"] == 0.03

    # A literal filename named --config reaches the request as a positional source.
    monkeypatch.chdir(tmp_path)
    Path("--config").write_bytes(b"synthetic audio")
    captured = []
    def inspect_request(request, **_):
        captured.append(request)
        raise KeyboardInterrupt
    monkeypatch.setattr("depose.engine.execute", inspect_request)
    assert cli.main(["--config", str(path), "--json", "--", "--config"]) == 130
    assert len(captured) == 1
    assert captured[0]["source.location"] == "--config"
    assert captured[0]["cloud.max_cost_usd"] == 0.03


def test_native_worker_inherits_its_explicit_config_in_a_child_process(tmp_path):
    # A selected daemon config reaches the worker even when its default lookup would refuse.
    write_config(settings.settings_path().with_name("settings.toml"), 0)
    explicit = write_config(tmp_path / "selected.toml")
    engine = RecordingEngine({}, config=explicit)
    worker = engine.warm()
    try:
        _send(worker.stream, {"stop": True})
        try:
            assert worker.process.wait(timeout=5) == 0
        except TimeoutExpired:
            pytest.fail("native worker did not exit on the stop message")
        assert worker.stream.peek() == b""  # A failed startup replies with a settings error.
    finally:
        worker.stream.close()
        if worker.process.poll() is None:
            worker.process.kill()
            worker.process.wait()


def test_native_daemon_scopes_capture_and_background_paste(tmp_path, monkeypatch):
    # A daemon launched with the flag uses the same config for capture, paste and its worker.
    write_config(settings.settings_path().with_name("settings.toml"), 0)
    path = tmp_path / "selected.toml"
    path.write_text('[dictation]\nkeep_history = true\n[dictation.paste."Example"]\nshortcut = "SHIFT+Insert"\n')
    socket_api = intake_cli.socket

    class Listener:
        family = socket_api.AF_UNIX
        type = socket_api.SOCK_SEQPACKET

        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def getsockname(self):
            return str(intake_cli.socket_path())

    monkeypatch.setattr(intake_cli, "socket", SimpleNamespace(
        AF_UNIX=socket_api.AF_UNIX, SOCK_SEQPACKET=socket_api.SOCK_SEQPACKET,
        socket=lambda *, fileno: Listener(), socketpair=socket_api.socketpair))
    monkeypatch.setenv("LISTEN_PID", str(intake_cli.os.getpid()))
    monkeypatch.setenv("LISTEN_FDS", "1")
    target = intake_desktop.Target("0x123", 42, "Example")
    def paste_text(_, target):
        action = intake_desktop._action(target)
        assert (action.mods, action.key) == ("SHIFT", "Insert")

    monkeypatch.setattr(intake_desktop, "paste_text", paste_text)

    def controller(history, capture, salvage, engine, indicator, focused, paste, keep, timing, *, routes):
        snapshot, keep_history = routes.current()
        assert snapshot.setup == "dictation"
        assert keep_history == settings.Retention()
        return SimpleNamespace(paste=paste, close=engine.close)

    def serve(listener, controller, shutdown):
        with ThreadPoolExecutor() as executor:
            executor.submit(controller.paste, "example", target).result(timeout=5)

    def recording_engine(credentials, *, config):
        assert config == path
        return RecordingEngine(credentials, config=config)

    monkeypatch.setattr("depose.intake_worker.RecordingEngine", recording_engine)
    monkeypatch.setattr(intake_desktop, "Indicator", object)
    monkeypatch.setattr(intake_cli, "Controller", controller)
    monkeypatch.setattr(intake_cli, "serve", serve)
    assert cli.main(["dictation", "daemon", "--config", str(path)]) == 0


@pytest.mark.parametrize("command", cli.COMMANDS)
def test_subcommand_help_advertises_global_config(command, capsys):
    assert cli.main([command, "--help"]) == 0
    assert "--config PATH" in capsys.readouterr().out
