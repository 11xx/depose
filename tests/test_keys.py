"""Witnesses for the key resolver. Every store here is a fake executable under a private home."""
import io
import json
import math
import os
import re
import shutil
import stat
import struct
import subprocess
import time
import wave
from pathlib import Path

import httpx
import pytest
from support.everyday import run_with

from depose import cli, keys
from depose.domain import ProviderFailure
from depose.setups import resolve

SENTINEL = "sk-example-SENTINEL-0123456789abcdefghij"
BACKENDS = ("openai", "openrouter", "elevenlabs")
ENTRY = "example/openai-key"
ITEM = "service_ai-transcribe_provider_{backend}"


def content(path: Path) -> bytes:
    """A file's bytes as stored, followed by its logical bytes when it is a compressed evidence file."""
    from depose._archive import PREFIX, read_bytes
    stored = path.read_bytes()
    return stored + read_bytes(path) if stored.startswith(PREFIX) else stored


def holding(root: Path, value: str) -> list[str]:
    """Every regular file under the root that contains the value, stored or logical."""
    return sorted(str(path.relative_to(root)) for path in root.rglob("*")
                  if path.is_file() and not path.is_symlink() and value.encode() in content(path))


class Stores:
    """Fake `pass`, `secret-tool` and `gdbus` on a private PATH, backed by files; every call is logged.

    `ffmpeg` and `ffprobe` are links to the real tools until `log_tools` puts them behind logging commands.
    """

    def __init__(self, root: Path, monkeypatch):
        self.root, self.bin, self.data = root, root / "bin", root / "store"
        self.calls, self.environments = root / "calls.log", root / "environments.log"
        self.bin.mkdir()
        self.data.mkdir()
        prelude = self.prelude = f'#!/bin/sh\necho "$0 $*" >> "{self.calls}"\nenv >> "{self.environments}"\n'
        self.script("pass", prelude + f"""for name; do :; done
name=$(echo "$name" | tr / _)
case "$1" in
  show) cat "{self.data}/pass-$name" 2>/dev/null || exit 1 ;;
  insert) IFS= read -r line; printf '%s\\n' "$line" > "{self.data}/pass-$name" ;;
esac
""")
        self.script("secret-tool", prelude + f"""case "$1" in
  lookup) shift; name=$(echo "$*" | tr ' ' '_'); cat "{self.data}/ss-$name" 2>/dev/null || exit 1 ;;
  store) shift; shift; shift; name=$(echo "$*" | tr ' ' '_'); cat > "{self.data}/ss-$name" ;;
esac
""")
        self.script("gdbus", prelude + f"""for wanted; do :; done
name=$(echo "$wanted" | tr -d "{{}}',:" | tr ' ' '_')
if [ -f "{self.data}/ss-$name" ]; then echo "([objectpath '/org/freedesktop/secrets/collection/example/1'], @ao [])"
else echo "(@ao [], @ao [])"; fi
""")
        self.script("hang", prelude + f'sleep 3 &\necho $! > "{root}/hang.pid"\nwait\n')
        self.tools = {tool: real for tool in ("ffmpeg", "ffprobe") if (real := shutil.which(tool))}
        for tool, real in self.tools.items():
            (self.bin / tool).symlink_to(real)
        monkeypatch.setenv("PATH", f"{self.bin}{os.pathsep}/usr/bin{os.pathsep}/bin")
        monkeypatch.setattr(keys, "_tool", lambda name: shutil.which(name, path=str(self.bin)))
        self.home = Path(os.environ["XDG_DATA_HOME"]) / "depose"
        monkeypatch.setattr(keys, "data_directory", lambda: self.home)
        self.registry, self.key_files = self.home / "keys.toml", self.home / "keys"
        self.settings = Path(os.environ["XDG_CONFIG_HOME"]) / "depose" / "config.toml"
        self.settings.parent.mkdir(parents=True)

    def log_tools(self):
        """Log every `ffmpeg` and `ffprobe` call and the environment it is given."""
        for tool, real in self.tools.items():
            (self.bin / tool).unlink()
            self.script(tool, self.prelude + f'exec "{real}" "$@"\n')

    def script(self, name, text):
        path = self.bin / name
        path.write_text(text)
        path.chmod(0o755)

    def pass_entry(self, name=ENTRY, value=SENTINEL):
        (self.data / ("pass-" + name.replace("/", "_"))).write_text(value + "\nnotes on a second line\n")

    def secret(self, backend, value=SENTINEL):
        (self.data / ("ss-" + ITEM.format(backend=backend))).write_text(value)

    def holding(self, value=SENTINEL):
        """Every file under the test's root that contains the value."""
        return holding(self.root, value)

    def called(self):
        return self.calls.read_text() if self.calls.exists() else ""


@pytest.fixture
def stores(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    for name in ("CONFIG", "DATA", "STATE", "CACHE"):
        monkeypatch.setenv(f"XDG_{name}_HOME", str(home / name.lower()))
    return Stores(tmp_path, monkeypatch)


@pytest.fixture
def media_tools_in_process(monkeypatch):
    """Answer `ffmpeg` and `ffprobe` in process, for a transcription whose claim is not about the children it starts."""
    from support.media_stages import FakeTools
    run_with(monkeypatch, runner=FakeTools(duration=1))


def mode(path):
    return stat.S_IMODE(path.stat().st_mode)


def alive(pid):
    """True while the process runs. One that has exited and waits for whoever adopted it to collect it is not alive."""
    try:
        return Path(f"/proc/{pid}/stat").read_text().rpartition(")")[2].split()[0] != "Z"
    except OSError:
        return False


def recorded_pass(stores):
    stores.pass_entry()
    before = stores.called()
    assert keys.main(["use", "openai", f"pass:{ENTRY}"]) == 0
    assert stores.called() == before  # recording a store starts no process, so it cannot read the key


def recorded_secret_service(stores):
    stores.secret("openai")
    assert keys.main(["use", "openai", "secret-service"]) == 0


def recorded_file(stores):
    assert keys.main(["set", "openai", "--store", "file"], stdin=io.StringIO(SENTINEL)) == 0


def recorded_command(stores):
    stores.pass_entry()
    before = stores.called()
    assert keys.main(["use", "openai", "command", "--", f"{stores.bin}/pass", "show", ENTRY]) == 0
    assert stores.called() == before


def default_secret_service(stores):
    stores.secret("openai")


def default_secret_service_unsearchable(stores):
    (stores.bin / "gdbus").unlink()
    stores.secret("openai")


def environment(stores):
    os.environ["AI_TRANSCRIBE_OPENAI_API_KEY"] = SENTINEL


SOURCES = [recorded_pass, recorded_secret_service, recorded_file, recorded_command, default_secret_service,
           default_secret_service_unsearchable, environment]


@pytest.mark.parametrize("configure", SOURCES, ids=lambda function: function.__name__)
def test_a_key_dispatch_finds_is_never_absent_in_a_plan(stores, configure):
    # Claim: planning and dispatch read one configuration. Rejects a plan-time check that knows fewer sources
    # than the resolver, which reports credential-absent for a key a request would be sent with.
    from depose.provider import ProviderBounds, ProviderPolicy, _credentials, provider_list
    assert _credentials(ProviderPolicy(resolve())) == dict.fromkeys(BACKENDS, "credential-absent")
    with pytest.raises(keys.KeyUnavailable) as absent:
        keys.resolve("openai")
    assert absent.value.reason == "absent"
    configure(stores)
    assert keys.resolve("openai").value == SENTINEL
    # A default store that cannot be searched may hold any backend's key, so a plan calls none of them absent.
    others = configure is default_secret_service_unsearchable
    unknown = None if others else "credential-absent"
    assert _credentials(ProviderPolicy(resolve())) == {"openai": None, "openrouter": unknown, "elevenlabs": unknown}
    plan = provider_list(ProviderPolicy(resolve()), 60, bounds=ProviderBounds(limit=100)).to_dict()
    absent = {route["id"].split(":")[0] for route in plan["data"]["routes"] if "credential-absent" in route["reasons"]}
    cloud = {route["id"].split(":")[0] for route in plan["data"]["routes"]} & set(BACKENDS)
    assert "openai" in cloud and absent == (set() if others else cloud - {"openai"})


def test_planning_starts_no_process_that_reads_a_key(stores):
    # Claim: the configured question is cheap. Rejects a plan that runs pass, a command or secret-tool.
    recorded_pass(stores)
    assert keys.main(["use", "elevenlabs", "command", f"{stores.bin}/hang"]) == 0
    stores.secret("openrouter")
    assert all(keys.configured(backend) for backend in BACKENDS)
    calls = stores.called()
    assert "pass" not in calls and "secret-tool" not in calls and "hang" not in calls and "SearchItems" in calls


def test_the_recorded_store_wins_and_its_failure_is_final(stores):
    # Rejects falling through to another key when the recorded store refuses.
    assert keys.main(["use", "openai", "pass:example/missing"]) == 0
    stores.secret("openai", "example-other-key")
    os.environ["AI_TRANSCRIBE_OPENAI_API_KEY"] = "example-one-off-key"
    with pytest.raises(keys.KeyUnavailable) as refused:
        keys.resolve("openai")
    assert refused.value.reason == "store-refused" and "openai" in str(refused.value)
    assert keys.main(["forget", "openai"]) == 0
    assert keys.resolve("openai").source.kind == "secret-service"
    (stores.data / ("ss-" + ITEM.format(backend="openai"))).unlink()
    assert keys.resolve("openai").source.kind == "environment"


def test_a_hanging_key_command_is_credential_unavailable_within_the_timeout_and_leaves_no_child(stores):
    # Claim: a locked store fails fast. Rejects a lookup without a deadline, and one that kills only its
    # direct child and leaves the store's own children running.
    assert keys.main(["timeout", "0.2"]) == 0
    assert keys.main(["use", "openai", "command", f"{stores.bin}/hang"]) == 0
    started = time.monotonic()
    with pytest.raises(keys.KeyUnavailable) as locked:
        keys.resolve("openai")
    elapsed = time.monotonic() - started
    problem = locked.value.problem
    assert problem.code.value == "credential-unavailable" and locked.value.reason == "store-timeout"
    assert "openai" in problem.message and "did not answer" in problem.message and "may be locked" in problem.message
    assert 0.2 <= elapsed < 2  # the store itself would answer after 3 seconds
    child = int((stores.root / "hang.pid").read_text())
    deadline = time.monotonic() + 0.5
    while time.monotonic() < deadline and alive(child):
        time.sleep(0.01)
    assert not alive(child)


def test_a_store_child_has_no_terminal_and_no_display(stores, monkeypatch):
    # Rejects a lookup that hands the store a way to raise a passphrase prompt.
    monkeypatch.setenv("GPG_TTY", "/dev/example-tty")
    monkeypatch.setenv("DISPLAY", ":example")
    monkeypatch.setenv("WAYLAND_DISPLAY", "example-display")
    recorded_pass(stores)
    stores.script("pass", f'#!/bin/sh\nenv > "{stores.environments}"\n[ -t 0 ] && exit 9\necho example-key\n')
    assert keys.resolve("openai").value == "example-key"
    seen = stores.environments.read_text()
    assert "example-tty" not in seen and ":example" not in seen and "example-display" not in seen


def tone(path, seconds=1):
    with wave.open(str(path), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(16000)
        out.writeframes(b"".join(struct.pack("<h", int(8000 * math.sin(index / 10))) for index in range(16000 * seconds)))
    return path


@pytest.mark.skipif(shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None, reason="needs ffmpeg and ffprobe")
def test_a_key_used_for_a_whole_transcription_reaches_no_file_output_or_child(stores, tmp_path, monkeypatch, capfd):
    # Claim: a key never leaks. Rejects a run that leaves the one-off variable in the environment its
    # children inherit, or writes the key into a bundle, the job store, a recipe or a log line.
    from depose.cloud import HTTPTransport
    stores.log_tools()
    monkeypatch.setenv("AI_TRANSCRIBE_OPENROUTER_API_KEY", SENTINEL)
    sent = []

    def provider(request):
        sent.append(request.headers["authorization"])
        return httpx.Response(200, stream=httpx.ByteStream(b'{"text":"An example","usage":{"cost":0.001}}'))
    monkeypatch.setattr("depose.surface.HTTPTransport",
                        lambda: HTTPTransport(transport=httpx.MockTransport(provider)))
    assert cli.main([str(tone(tmp_path / "tone.wav")), "--model", "openrouter:microsoft/mai-transcribe-2",
                     "--request-retention", "full", "--output-dir", str(tmp_path / "output")]) == 0
    assert sent == [f"Bearer {SENTINEL}"]
    assert "ffmpeg" in stores.calls.read_text() and stores.environments.read_text()
    assert list((tmp_path / "output").rglob("transcript.md"))
    captured = capfd.readouterr()
    assert SENTINEL not in captured.out + captured.err
    assert holding(tmp_path, SENTINEL) == []
    assert SENTINEL not in os.environ.values()
    assert SENTINEL not in subprocess.run(["env"], capture_output=True, text=True, check=True).stdout
    from depose.local.runtime import isolated_environment
    assert SENTINEL not in isolated_environment().values()


@pytest.mark.skipif(shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None, reason="needs ffmpeg and ffprobe")
def test_a_locked_store_refuses_a_transcription_instead_of_hanging_it(stores, tmp_path, capfd):
    # Claim: a run whose key store does not answer ends with credential-unavailable. Rejects a dispatch that
    # waits on the store, and a refusal that does not say which backend's store was silent.
    assert keys.main(["timeout", "0.2"]) == 0
    assert keys.main(["use", "openrouter", "command", f"{stores.bin}/hang"]) == 0
    assert cli.main([str(tone(tmp_path / "tone.wav", seconds=5)), "--model", "openrouter:microsoft/mai-transcribe-2",
                     "--chunk-seconds", "2", "--output-dir", str(tmp_path / "output")]) == 4
    assert stores.calls.read_text().count("/hang") == 1  # the silent store is asked once, not once per chunk
    error = capfd.readouterr().err
    assert "credential-unavailable: The key store for openrouter did not answer within 0.2 seconds" in error


def test_a_transport_asks_a_backends_store_once(stores):
    # Rejects a job that waits out the store's timeout again for every chunk it sends.
    from depose.cloud import HTTPRequest, HTTPTransport, KeyRefused
    assert keys.main(["use", "openai", f"pass:{ENTRY}"]) == 0

    def send():
        transport = HTTPTransport(transport=httpx.MockTransport(
            lambda request: httpx.Response(200, stream=httpx.ByteStream(b"{}"))))
        return transport, HTTPRequest("openai", "https://example.invalid/v1", "application/json", b"{}")
    transport, request = send()
    for _ in range(3):
        with pytest.raises(KeyRefused) as refused:
            transport(request)
        assert refused.value.problem.recovery[0].arguments["reason"] == "store-refused"
    assert stores.called().count("pass show") == 1
    stores.pass_entry()
    transport, request = send()
    assert [transport(request).status for _ in range(3)] == [200] * 3
    assert stores.called().count("pass show") == 2


def openrouter_key(request):
    if request.url.host != "openrouter.ai":
        return httpx.Response(200, json={})
    assert request.headers["authorization"] == f"Bearer {SENTINEL}"
    # The provider's own label carries part of the key.
    return httpx.Response(200, json={"data": {"label": SENTINEL[:14] + "...ghij", "usage": 1.5, "limit": 10,
                                              "limit_remaining": 8.5}})


def test_keys_lists_sources_and_never_emits_a_key(stores, capsys):
    # Claim: `key list` shows where a key comes from and whether it works, never the key. Rejects a listing that
    # prints the value, a part of it, or the label a provider derives from it.
    stores.pass_entry("example/openrouter-key")
    assert keys.main(["use", "openrouter", "pass:example/openrouter-key"]) == 0
    assert keys.main(["use", "elevenlabs", "pass:example/missing"]) == 0
    assert keys.main(["set", "openai", "--store", "file"], stdin=io.StringIO("example-file-key")) == 0
    capsys.readouterr()
    transport = httpx.MockTransport(openrouter_key)
    assert keys.main(["list"], transport=transport) == 0
    table = capsys.readouterr()
    assert "pass:example/openrouter-key" in table.out and "ACCEPTED" not in table.out
    assert "file (unencrypted on this disk)" in table.out and "example-file-key" not in table.out
    assert keys.main(["list", "--check"], transport=transport) == 0
    checked = capsys.readouterr()
    assert "$8.50" in checked.out
    assert keys.main(["list", "--check", "--json"], transport=transport) == 0
    document = capsys.readouterr()
    everything = "".join(part for output in (table, checked, document) for part in output)
    assert SENTINEL not in everything and SENTINEL[:14] not in everything and SENTINEL[-4:] not in everything
    rows = {row["backend"]: row for row in json.loads(document.out)["backends"]}
    assert list(rows) == list(BACKENDS)
    assert rows["openai"]["store"] == "file" and rows["openai"]["source"]["encrypted"] is False
    assert rows["openrouter"]["resolves"] and rows["openrouter"]["store"] == "pass:example/openrouter-key"
    assert rows["openrouter"]["live"] == {"accepted": True, "status": 200,
                                          "credit": {"unit": "usd", "remaining": 8.5, "limit": 10, "used": 1.5}}
    assert rows["elevenlabs"]["reason"] == "store-refused" and rows["elevenlabs"]["live"] is None


@pytest.mark.parametrize("backend,answer,expected", [
    ("openai", httpx.Response(401, json={"error": {"message": "example"}}),
     {"accepted": False, "status": 401, "credit": None}),
    ("elevenlabs", httpx.Response(200, json={"character_count": 2500, "character_limit": 10000}),
     {"accepted": True, "status": 200, "credit": {"unit": "credits", "remaining": 7500, "limit": 10000, "used": 2500}}),
    ("elevenlabs", httpx.Response(401, json={"detail": {"status": "missing_permissions"}}),
     {"accepted": True, "status": 401, "credit": None}),
    ("elevenlabs", httpx.Response(401, json={"detail": {"status": "invalid_api_key"}}),
     {"accepted": False, "status": 401, "credit": None}),
])
def test_live_check_reads_acceptance_and_credit(backend, answer, expected):
    key = keys.Key(SENTINEL, keys.Source("environment", "EXAMPLE", "environment"))
    assert keys.live(backend, key, transport=httpx.MockTransport(lambda request: answer)) == expected
    assert SENTINEL not in repr(key)


def test_the_bare_group_prints_its_verbs_and_asks_no_store(stores, capsys):
    # Claim: `key` alone is help. Rejects a bare group that lists keys, and so asks every store for one.
    recorded_pass(stores)
    stores.secret("openrouter")
    capsys.readouterr()
    before = stores.called()
    for arguments in (["key"], ["key", "--help"]):
        assert cli.main(arguments) == 0
        captured = capsys.readouterr()
        assert captured.out.startswith("usage: depose key VERB") and captured.err == ""
        for verb in ("list", "set BACKEND", "use BACKEND STORE", "forget BACKEND", "timeout SECONDS"):
            assert f"\n  {verb}" in captured.out
        assert str(stores.registry) in captured.out and SENTINEL not in captured.out
    assert stores.called() == before


def test_keys_is_not_a_command_and_no_unknown_verb_asks_a_store(stores, capsys):
    # Claim: the group has one spelling. Rejects `keys` kept as an alias, and a refusal that resolves a key
    # or repeats a word that may be one.
    recorded_pass(stores)
    stores.secret("openrouter")
    capsys.readouterr()
    before = stores.called()
    for arguments in (["keys"], ["keys", "list"], ["keys", "set", "openai"], ["key", "keys"], ["key", SENTINEL]):
        assert cli.main(arguments) == 2
        captured = capsys.readouterr()
        assert captured.out == "" and "depose: invalid-request" in captured.err and SENTINEL not in captured.err
    assert stores.called() == before
    assert stores.holding() == ["store/pass-example_openai-key", "store/ss-" + ITEM.format(backend="openrouter")]


class Terminal(io.StringIO):
    def isatty(self):
        return True


def test_keys_set_writes_to_the_store_and_never_emits_or_accepts_a_key_argument(stores, capsys, monkeypatch):
    # Claim: `key set` takes a key from a hidden prompt or standard input and hands it to the store on standard
    # input. Rejects a key accepted or echoed as an argument, put in an environment, or printed back.
    for arguments in (["set", "openai", SENTINEL], ["set", SENTINEL], ["set", "openai", "--key", SENTINEL],
                      ["set", "openai", "--store", SENTINEL], ["set", "openai", "--store", f"pass:{SENTINEL}"],
                      ["use", "openai", SENTINEL], ["use", "openai", f"pass:{SENTINEL}"],
                      ["use", "openai", "command", "echo", SENTINEL], ["forget", SENTINEL], ["timeout", SENTINEL]):
        assert keys.main(arguments) == 2
    assert not list(stores.data.iterdir()) and stores.called() == "" and not stores.home.exists()
    assert keys.main(["set", "openai", "--store", f"pass:{ENTRY}"], stdin=io.StringIO(SENTINEL + "\n")) == 0
    assert (stores.data / "pass-example_openai-key").read_text() == SENTINEL + "\n"
    monkeypatch.setattr("getpass.getpass", lambda prompt: SENTINEL)
    assert keys.main(["set", "openrouter", "--store", "secret-service"], stdin=Terminal()) == 0
    assert keys.main(["set", "elevenlabs"], stdin=io.StringIO(SENTINEL)) == 0  # a Secret Service answers
    for backend in ("openrouter", "elevenlabs"):
        assert (stores.data / ("ss-" + ITEM.format(backend=backend))).read_text() == SENTINEL
    assert keys.main(["set", "openai"], stdin=io.StringIO(SENTINEL)) == 0  # the recorded store
    assert keys.main(["list"]) == 0
    captured = capsys.readouterr()
    assert captured.out.count("stored in") == 4 and captured.err.count("invalid-request") == 10
    assert SENTINEL not in captured.out + captured.err
    # Only the fake stores hold the key: not the registry, and not the argv or environment of a store child.
    assert all(name.startswith("store/") for name in stores.holding())
    assert {name: keys.resolve(name).source.kind for name in BACKENDS} == {
        "openai": "pass", "openrouter": "secret-service", "elevenlabs": "secret-service"}


def test_the_registry_is_private_owned_data_that_never_holds_a_key(stores, capsys):
    # Claim: what the tool records about keys is its own data, under the data home, readable by the owner
    # only, and never a key. Rejects a registry or key file other users can read, and a record of the key.
    assert keys.main(["set", "openai", "--store", "file"], stdin=io.StringIO(SENTINEL)) == 0
    assert keys.main(["use", "openrouter", f"pass:{ENTRY}"]) == 0
    assert keys.main(["use", "elevenlabs", "command", "example-helper", "--print"]) == 0
    assert keys.main(["timeout", "2.5"]) == 0
    assert stores.registry == Path(os.environ["XDG_DATA_HOME"]) / "depose" / "keys.toml"
    assert mode(stores.home) == 0o700 and mode(stores.registry) == 0o600
    assert mode(stores.key_files) == 0o700 and mode(stores.key_files / "openai") == 0o600
    text = stores.registry.read_text()
    assert SENTINEL not in text and f'store = "pass:{ENTRY}"' in text and 'command = ["example-helper", "--print"]' in text
    registry = keys.read_registry()
    assert registry.timeout_seconds == 2.5 and {name: kept.spec for name, kept in registry.stores.items()} == {
        "openai": "file", "openrouter": f"pass:{ENTRY}", "elevenlabs": "command"}
    assert sorted(path.name for path in stores.home.rglob("*")) == ["keys", "keys.toml", "openai"]  # no scratch left
    # Claim: with the file store, the key is in exactly one place on disk.
    assert stores.holding() == ["home/data/depose/keys/openai"]
    out = capsys.readouterr().out
    assert "unencrypted on this disk" in out and SENTINEL not in out
    (stores.key_files / "openai").chmod(0o644)
    with pytest.raises(ValueError) as exposed:  # a key file other users can read is not trusted
        keys.resolve("openai")
    assert "readable by other users" in str(exposed.value) and "depose key forget openai" in str(exposed.value)


def test_keys_set_without_a_store_or_a_secret_service_refuses_and_writes_nothing(stores, capsys):
    # Claim: the unencrypted file is never chosen implicitly. Rejects a set that, finding no keyring,
    # quietly keeps the key in a file.
    for missing in ("gdbus", "secret-tool"):
        (stores.bin / missing).unlink()
        assert keys.main(["set", "openai"], stdin=io.StringIO(SENTINEL)) == 2
    error = capsys.readouterr().err
    assert "--store" in error and "pass:ENTRY" in error and "unencrypted on this disk" in error
    assert stores.holding() == [] and not stores.home.exists() and not list(stores.data.iterdir())


def test_keys_set_refuses_a_command_store_and_says_why(stores, capsys):
    assert keys.main(["use", "openai", "command", "example-helper"]) == 0
    for arguments in (["set", "openai"], ["set", "openrouter", "--store", "command"]):
        assert keys.main(arguments, stdin=io.StringIO(SENTINEL)) == 2
    assert capsys.readouterr().err.count("a command only prints a key") == 2 and stores.holding() == []


def test_keys_forget_removes_the_record_and_only_a_file_stores_key(stores, capsys):
    # Claim: forgetting removes what the tool owns. Rejects a forget that leaves the unencrypted key file
    # behind, and one that claims or attempts to delete from a store it does not own.
    recorded_file(stores)
    recorded_secret_service_for = "openrouter"
    stores.secret(recorded_secret_service_for)
    assert keys.main(["use", "openrouter", "secret-service"]) == 0
    capsys.readouterr()
    assert keys.main(["forget", "openai"]) == 0
    assert not (stores.key_files / "openai").exists() and stores.holding() == ["store/ss-" + ITEM.format(backend="openrouter")]
    assert "its key file is deleted" in capsys.readouterr().out
    calls = stores.called()
    assert keys.main(["forget", "openrouter"]) == 0
    assert "nothing is deleted from pass, the Secret Service" in capsys.readouterr().out
    assert stores.called() == calls and stores.holding() == ["store/ss-" + ITEM.format(backend="openrouter")]
    assert keys.read_registry().stores == {} and "[stores" not in stores.registry.read_text()
    assert keys.main(["forget", "openai"]) == 0 and "no store is recorded" in capsys.readouterr().out


@pytest.mark.parametrize("text", [
    f'[keys]\nopenai = "{SENTINEL}"\n',
    f'[keys.openai]\nstore = "pass:{SENTINEL}"\n',
    f'[keys.openai]\ncommand = ["echo", "{SENTINEL}"]\n',
    f'[keys]\n{SENTINEL} = "openai"\n',
    '[keys.openai]\nstore = "pass:example/entry-name"\n',
    '[keys]\ntimeout_seconds = 5\n',
], ids=range(6))
def test_a_settings_file_with_a_keys_table_is_refused_without_its_values(stores, capsys, tmp_path, text):
    # Claim: settings know nothing about keys, not even a pointer to one. Rejects reading a keys table from
    # settings, and a refusal that repeats anything the table holds.
    from depose.settings import read as read_settings
    stores.settings.write_text(text)
    with pytest.raises(ProviderFailure) as refused:
        read_settings()
    message = str(refused.value)
    assert str(stores.settings) in message and "depose key set" in message and "depose key use" in message
    assert cli.main([str(tmp_path / "example.wav")]) == 2
    for output in (message, *capsys.readouterr()):
        assert SENTINEL not in output and "entry-name" not in output and "echo" not in output
    assert keys.source("openai") is None  # nothing in settings configures a key


@pytest.mark.parametrize("text", [
    f'timeout_seconds = 5\n[stores.openai]\nstore = "pass:{SENTINEL}"\n',
    f'[stores.openai]\nstore = "command"\ncommand = ["echo", "{SENTINEL}"]\n',
    f'[stores.openai]\nstore = "file"\nkey = "{SENTINEL}"\n',
    f'[stores]\nopenai = "{SENTINEL}"\n',
    f'openai = "{SENTINEL}"\n',
    f'openai = {SENTINEL}\n',
], ids=range(6))
def test_a_registry_edited_to_hold_a_key_is_refused_without_the_value(stores, capsys, text):
    # Rejects a hand-edited registry that carries a key, and a refusal that repeats it.
    stores.home.mkdir(parents=True)
    stores.registry.write_text(text)
    for read in (keys.read_registry, lambda: keys.resolve("openai"), lambda: keys.configured("openai")):
        with pytest.raises(ValueError) as refused:
            read()
        assert SENTINEL not in str(refused.value) and str(stores.registry) in str(refused.value)
    assert cli.main(["key", "list"]) == 2
    captured = capsys.readouterr()
    assert "invalid-request" in captured.err and SENTINEL not in captured.out + captured.err


def test_removed_key_inputs_are_ignored_or_refused(stores, monkeypatch, tmp_path, capsys):
    # Rejects spending a key meant for another tool, and reading plaintext credential files.
    monkeypatch.setenv("OPENAI_API_KEY", SENTINEL)
    monkeypatch.setenv("OPENROUTER_API_KEY", SENTINEL)
    monkeypatch.setenv("AI_TRANSCRIBE_OPENAI_API_KEY_CMD", "echo example")
    for name in (".authinfo", ".netrc"):
        path = Path(os.environ["HOME"]) / name
        path.write_text(f"machine api.openai.com login apikey password {SENTINEL}\n")
        path.chmod(0o600)
    assert not any(keys.configured(backend) for backend in BACKENDS)
    for flag in ("--check-auth", "--authinfo"):
        assert cli.main([flag]) == 2
    assert cli.main(["evidence", "reconcile", str(tmp_path), "--authinfo", "example"]) == 2
    assert SENTINEL not in "".join(capsys.readouterr())


# --- a provider's response ------------------------------------------------------------------

MASKED = SENTINEL[:6] + "..." + SENTINEL[-4:]


@pytest.mark.skipif(shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None, reason="needs ffmpeg and ffprobe")
@pytest.mark.landing_cases("401-masked", "403-masked", "200-key")
@pytest.mark.parametrize("answer", [
    lambda: httpx.Response(401, json={"error": {"message": f"Incorrect API key provided: {SENTINEL}"}}),
    lambda: httpx.Response(401, json={"error": {"message": f"Incorrect API key provided: {MASKED}"}}),
    lambda: httpx.Response(403, json={"error": {"message": f"Key {MASKED} may not use this model"}}),
    lambda: httpx.Response(200, json={"text": f"An example {SENTINEL}", "usage": {"cost": 0.001}}),
    lambda: httpx.Response(500, headers={"x-request-id": SENTINEL}, json={"error": {"message": "example"}}),
], ids=["401-key", "401-masked", "403-masked", "200-key", "header-key"])
def test_a_response_that_could_carry_the_key_is_never_retained(stores, media_tools_in_process, tmp_path, monkeypatch, capfd, answer):
    # Claim: no provider response puts a key, or a part of one, in evidence. Rejects retaining the body of an
    # authentication failure, where providers repeat a masked key, and any response that contains the key sent.
    from depose.cloud import HTTPTransport
    monkeypatch.setenv("AI_TRANSCRIBE_OPENROUTER_API_KEY", SENTINEL)
    sent = []

    def provider(request):
        sent.append(request.headers["authorization"])
        response = answer()
        return httpx.Response(response.status_code, headers=dict(response.headers),
                              stream=httpx.ByteStream(response.content))
    monkeypatch.setattr("depose.surface.HTTPTransport",
                        lambda: HTTPTransport(transport=httpx.MockTransport(provider)))
    assert cli.main([str(tone(tmp_path / "tone.wav")), "--model", "openrouter:microsoft/mai-transcribe-2",
                     "--set", "cloud.retry_max_attempts=1", "--output-dir", str(tmp_path / "output")]) != 0
    assert sent and set(sent) == {f"Bearer {SENTINEL}"}
    assert stores.holding() == [] and stores.holding(MASKED) == []
    captured = capfd.readouterr()
    assert SENTINEL not in captured.out + captured.err and MASKED not in captured.out + captured.err
    manifests = list((tmp_path / "output").rglob("manifest.json"))
    assert manifests and all(b"withheld because it could carry a credential" in content(path) for path in manifests)


# --- every entry point ----------------------------------------------------------------------

def pytest_generate_tests(metafunc):
    if metafunc.function is test_every_main_removes_the_one_off_key_before_anything_else:
        from support.isolation import package_mains
        metafunc.parametrize("module", package_mains(metafunc.config))


def test_every_main_removes_the_one_off_key_before_anything_else(module, monkeypatch, capsys):
    # Claim: no entry point of the package hands the one-off key to a child. Rejects a main, a worker's
    # included, that starts a child or reads its arguments with the variable still in its environment.
    import argparse
    import importlib
    seen = []
    popen, parse = subprocess.Popen, argparse.ArgumentParser.parse_known_args

    class Recording(popen):  # every child, at its creation
        def __init__(self, *args, **options):
            seen.append(dict(os.environ if options.get("env") is None else options["env"]))
            super().__init__(*args, **options)

    def parsing(self, *args, **options):  # the first thing a main does after the removal
        seen.append(dict(os.environ))
        return parse(self, *args, **options)
    entry = importlib.import_module(module).main
    monkeypatch.setattr(subprocess, "Popen", Recording)
    monkeypatch.setattr(argparse.ArgumentParser, "parse_known_args", parsing)
    for backend in BACKENDS:
        monkeypatch.setenv(f"AI_TRANSCRIBE_{backend.upper()}_API_KEY", SENTINEL)
        monkeypatch.setenv(keys.BACKENDS[backend].variable, MASKED)
    try:
        entry(["--help"])
    except (SystemExit, Exception):
        pass
    subprocess.run(["true"], check=True)
    assert len(seen) >= 2 or module == "depose.keys"  # the group's own parser is by hand
    for secret in (SENTINEL, MASKED):
        assert all(secret not in environment.values() for environment in seen)
        assert secret not in os.environ.values()
    captured = "".join(capsys.readouterr())
    assert SENTINEL not in captured and MASKED not in captured


def test_canonical_key_wins_and_both_inputs_are_scrubbed(monkeypatch):
    backend = keys.BACKENDS["openrouter"]
    legacy = "AI_TRANSCRIBE_OPENROUTER_API_KEY"
    monkeypatch.setenv(legacy, SENTINEL)
    monkeypatch.setenv(backend.variable, MASKED)
    assert keys.resolve("openrouter").value == MASKED
    assert legacy not in os.environ and backend.variable not in os.environ

    monkeypatch.setenv(legacy, SENTINEL)
    monkeypatch.setenv(backend.variable, "")
    assert keys.source("openrouter") is None
    assert legacy not in os.environ and backend.variable not in os.environ


WORKER_DRIVER = """
import importlib, json, os, subprocess, sys
log, name = sys.argv[1:3]

class Recording(subprocess.Popen):
    def __init__(self, *args, **options):
        with open(log, "a") as stream:
            stream.write(json.dumps(dict(os.environ if options.get("env") is None else options["env"])) + "\\n")
        super().__init__(*args, **options)
subprocess.Popen = Recording
worker = importlib.import_module(name)  # imported with the key still in the environment
from depose.local import gpu
worker.run_worker = lambda *args, **options: 0 if gpu.measure_gpu() else 1  # the worker's own probe starts a child
sys.exit(worker.main(["--request", "example", "--output", "example", "--model", "example", "--hub-cache", "example",
                      "--model-manifest-digest", "example", "--device", "cpu", "--compute-type", "int8"]))
"""


@pytest.mark.parametrize("module", ["depose.local.worker", "depose.local.transformer_worker", "depose.local.fast_worker"])
def test_a_worker_started_directly_gives_its_children_no_key(module, tmp_path):
    # Claim: a worker run as its own process, without the launcher, starts no child that has the key.
    # Rejects a child started before the removal, and an environment captured when the worker was imported.
    import sys
    tools = tmp_path / "bin"
    tools.mkdir()
    probe = tools / "nvidia-smi"
    probe.write_text(f'#!/bin/sh\nenv > "{tmp_path}/probe.env"\necho "0, GPU-example, 1, 2"\n')
    probe.chmod(0o755)
    environment = {**os.environ, "PATH": f"{tools}{os.pathsep}/usr/bin{os.pathsep}/bin", "CUDA_VISIBLE_DEVICES": "0",
                   **{f"AI_TRANSCRIBE_{backend.upper()}_API_KEY": SENTINEL for backend in BACKENDS}}
    done = subprocess.run([sys.executable, "-c", WORKER_DRIVER, str(tmp_path / "children.jsonl"), module],
                          env=environment, capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr
    children = [json.loads(line) for line in (tmp_path / "children.jsonl").read_text().splitlines()]
    assert children and all(SENTINEL not in child.values() for child in children)
    assert "PATH=" in (tmp_path / "probe.env").read_text() and SENTINEL not in (tmp_path / "probe.env").read_text()
    assert SENTINEL not in done.stdout + done.stderr


# --- private files --------------------------------------------------------------------------

def test_private_files_never_follow_a_planted_link(stores, capsys):
    # Claim: the key file and the registry are written and read as regular files in directories the user
    # owns. Rejects a write through a planted scratch link, and a read or rename that follows a link.
    victim = stores.root / "victim"
    victim.write_text("untouched\n")
    stores.home.mkdir(parents=True)
    stores.key_files.mkdir()
    (stores.key_files / f".openai.{os.getpid()}").symlink_to(victim)
    assert keys.main(["set", "openai", "--store", "file"], stdin=io.StringIO(SENTINEL)) == 0
    assert victim.read_text() == "untouched\n"
    assert not (stores.key_files / "openai").is_symlink() and keys.resolve("openai").value == SENTINEL
    recorded = stores.registry.read_bytes()
    for planted in (stores.key_files / "openrouter", stores.registry):
        planted.unlink(missing_ok=True)
        planted.symlink_to(victim)
        assert keys.main(["set", "openrouter", "--store", "file"], stdin=io.StringIO(SENTINEL)) != 0
        assert victim.read_text() == "untouched\n" and planted.is_symlink()
        planted.unlink()
    stores.registry.write_bytes(recorded)
    assert stores.holding() == ["home/data/depose/keys/openai"] and keys.resolve("openai").value == SENTINEL
    victim.write_text(SENTINEL + "\n")
    victim.chmod(0o600)
    (stores.key_files / "openai").unlink()
    (stores.key_files / "openai").symlink_to(victim)
    with pytest.raises(ValueError) as linked:  # the record is still there; its key file is now a link
        keys.resolve("openai")
    assert "a link is refused" in str(linked.value)
    stores.registry.unlink()
    stores.registry.symlink_to(victim)
    with pytest.raises(ValueError) as linked:
        keys.read_registry()
    assert "a link is refused" in str(linked.value)
    assert SENTINEL not in "".join(capsys.readouterr())


def test_the_key_directories_are_verified_and_tightened(stores):
    # Claim: the data directory and its keys directory are real directories with mode 0700 before any key
    # I/O. Rejects trusting a directory that already exists, a looser mode left in place, and a linked directory.
    stores.home.mkdir(parents=True)
    stores.key_files.mkdir()
    stores.home.chmod(0o755)
    stores.key_files.chmod(0o755)
    assert keys.main(["set", "openai", "--store", "file"], stdin=io.StringIO(SENTINEL)) == 0
    assert mode(stores.home) == 0o700 and mode(stores.key_files) == 0o700
    elsewhere = stores.root / "elsewhere"
    elsewhere.mkdir()
    (stores.key_files / "openai").unlink()
    stores.key_files.rmdir()
    stores.key_files.symlink_to(elsewhere, target_is_directory=True)
    assert keys.main(["set", "openai", "--store", "file"], stdin=io.StringIO(SENTINEL)) != 0
    assert list(elsewhere.iterdir()) == [] and stores.holding() == []


def promptly(function, release, seconds=1.0):
    """The function's result or exception; fails when it has not returned within the limit."""
    import threading
    outcome = []

    def run():
        try:
            outcome.append(function())
        except Exception as exc:
            outcome.append(exc)
    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    thread.join(seconds)
    blocked = thread.is_alive()
    if blocked:  # let the reader go
        os.close(os.open(release, os.O_WRONLY | os.O_NONBLOCK))
        thread.join(seconds)
    assert not blocked, "the read blocked"
    return outcome[0]


@pytest.mark.parametrize("place", ["key file", "registry"])
def test_a_fifo_where_a_file_should_be_is_refused_at_once(stores, place):
    # Claim: the registry and a key file are read without blocking. Rejects an open that waits on a FIFO,
    # which no store timeout bounds.
    stores.home.mkdir(parents=True, mode=0o700)
    stores.key_files.mkdir(mode=0o700)
    fifo = stores.key_files / "openai" if place == "key file" else stores.registry
    if place == "key file":
        stores.registry.write_text('[stores.openai]\nstore = "file"\n')
        stores.registry.chmod(0o600)
    os.mkfifo(fifo, 0o600)
    for read in (lambda: keys.resolve("openai"), lambda: keys.configured("openai"), keys.read_registry):
        assert isinstance(promptly(read, fifo), (ValueError, keys.KeyUnavailable))
    stores.registry.unlink()
    stores.registry.write_bytes(b"#" * (1 << 20))
    stores.registry.chmod(0o600)
    assert isinstance(promptly(keys.read_registry, fifo), ValueError)  # a registry is small


# --- what may be recorded and shown ---------------------------------------------------------

def test_a_key_inside_an_argument_is_refused_and_command_arguments_are_never_shown(stores, capsys):
    # Claim: nothing key-shaped is recorded, wherever it sits in a word, and a command store is shown as its
    # program only. Rejects a whole-word check, and a listing, message or repr that carries the arguments.
    for arguments in (["use", "openai", "command", "example-helper", f"Authorization: Bearer {SENTINEL}"],
                      ["use", "openai", "command", "example-helper", f"--key={SENTINEL}"],
                      ["use", "openai", f"pass:example/prefix.{SENTINEL}"],
                      ["use", "openai", f"secret-service={SENTINEL}"],
                      ["set", "openai", "--store", f"pass:example/{SENTINEL}/entry"]):
        assert keys.main(arguments, stdin=io.StringIO("example-key")) == 2
    assert not stores.home.exists() and SENTINEL not in "".join(capsys.readouterr())
    assert keys.main(["use", "openai", "command", f"{stores.bin}/pass", "show", "--example-account", ENTRY]) == 0
    stores.pass_entry(ENTRY, "example-key")
    assert keys.main(["list"]) == 0 and keys.main(["list", "--json"]) == 0
    shown = "".join(capsys.readouterr()) + repr(keys.read_registry()) + str(keys.source("openai"))
    assert "command: pass" in shown and "example-account" not in shown and ENTRY not in shown
    assert "--example-account" in stores.registry.read_text()  # the registry is where the arguments are
    assert "must not carry a secret" in keys.help_text()
    (stores.bin / "pass").unlink()
    with pytest.raises(keys.KeyUnavailable) as missing:
        keys.resolve("openai")
    assert "example-account" not in str(missing.value) and "example-account" not in json.dumps(missing.value.problem.to_dict())


@pytest.mark.parametrize("text,told", [
    (f'[{SENTINEL}]\nexample = 1\n\n[keys]\nopenai = "example"\n', "keys: settings hold nothing about keys"),
    (f'[cloud]\n{SENTINEL} = 1\n', "cloud"),
    (f'[features]\n{SENTINEL} = "prefer"\n', "features"),
    (f'[regions]\n{SENTINEL} = 1\n', "regions"),
    (f'[custody]\n{SENTINEL} = 1\n', "custody"),
    (f'[{SENTINEL}]\nexample = 1\n', "unknown"),
    (f'[routing]\n"{MASKED}" = 1\n', "routing"),
], ids=range(7))
def test_settings_errors_never_repeat_a_name_that_could_be_a_key(stores, text, told):
    # Claim: a table or field name in settings is untrusted text. Rejects a diagnostic that quotes a
    # key-shaped name, and a keys-table refusal that depends on the table coming first.
    from depose.settings import read as read_settings
    stores.settings.write_text(text)
    with pytest.raises(ProviderFailure) as refused:
        read_settings()
    assert SENTINEL not in str(refused.value) and MASKED not in str(refused.value) and told in str(refused.value)
    stores.settings.write_text("[cloud]\nexample_field = 1\n")
    with pytest.raises(ProviderFailure) as plain:
        read_settings()
    assert "example_field" in str(plain.value)  # a short plain name is still named


# --- the file store and entry names ---------------------------------------------------------

def test_key_use_refuses_the_file_store_so_forget_deletes_only_what_set_wrote(stores, capsys):
    # Claim: the file store holds only what `key set --store file` wrote. Rejects adopting a file made
    # elsewhere, which `key forget` would then delete, and trusting a hand-edited record of one.
    stores.home.mkdir(parents=True, mode=0o700)
    stores.key_files.mkdir(mode=0o700)
    existing = stores.key_files / "openai"
    existing.write_text("example-existing-key\n")
    existing.chmod(0o600)
    assert keys.main(["use", "openai", "file"]) == 2
    assert "depose key set openai --store file" in capsys.readouterr().err
    assert keys.main(["forget", "openai"]) == 0
    assert existing.read_text() == "example-existing-key\n" and not stores.registry.exists()
    stores.registry.write_text('[stores.openai]\nstore = "file"\n')
    stores.registry.chmod(0o600)
    existing.chmod(0o644)
    with pytest.raises(ValueError) as refused:
        keys.read_registry()
    assert "example-existing-key" not in str(refused.value)
    assert keys.main(["forget", "openai"]) == 0  # the record goes; a file that fails the checks is left alone
    assert existing.exists() and "left in place" in capsys.readouterr().out


@pytest.mark.parametrize("entry", ["../outside", "/absolute/example", "example/../../outside", "example//entry",
                                   "./example", "example/.", "example/"])
def test_a_pass_entry_name_is_confined_to_the_password_store(stores, entry):
    # Claim: an entry name is a relative path inside the password store. Rejects an absolute path, an empty
    # component and a `.` or `..` component, on the command line and in a hand-edited registry.
    assert keys.main(["use", "openai", f"pass:{entry}"]) == 2
    assert keys.main(["set", "openai", "--store", f"pass:{entry}"], stdin=io.StringIO("example-key")) == 2
    assert not stores.home.exists() and stores.called() == ""
    stores.home.mkdir(parents=True, mode=0o700)
    stores.registry.write_text(f'[stores.openai]\nstore = "pass:{entry}"\n')
    stores.registry.chmod(0o600)
    with pytest.raises(ValueError):
        keys.resolve("openai")
    assert stores.called() == ""


# --- planning and the default store ---------------------------------------------------------

RECORDS = {"pass": f'store = "pass:{ENTRY}"', "secret-service": 'store = "secret-service"', "file": 'store = "file"',
           "command": 'store = "command"\ncommand = ["example-missing-helper", "--print"]'}


@pytest.mark.parametrize("store,reason", [("pass", "store-missing"), ("secret-service", "store-missing"),
                                          ("command", "store-missing"), ("file", "store-empty")])
def test_planning_reports_a_recorded_store_that_cannot_run_as_dispatch_would(stores, store, reason):
    # Claim: a plan calls a key available only when its store can be asked. Rejects a plan that counts a
    # recorded store whose helper is missing, or whose key file is, and one that then falls through.
    from depose.provider import ProviderBounds, ProviderPolicy, _credentials, provider_list
    stores.secret("openai", "example-other-key")
    os.environ["AI_TRANSCRIBE_OPENAI_API_KEY"] = "example-one-off-key"
    stores.home.mkdir(parents=True, mode=0o700)
    stores.registry.write_text(f"[stores.openai]\n{RECORDS[store]}\n")
    stores.registry.chmod(0o600)
    for tool in {"pass": ["pass"], "secret-service": ["secret-tool"]}.get(store, []):
        (stores.bin / tool).unlink()
    with pytest.raises(keys.KeyUnavailable) as dispatch:
        keys.resolve("openai")
    assert dispatch.value.reason == reason
    assert not keys.configured("openai")
    assert _credentials(ProviderPolicy(resolve()))["openai"] == f"credential-{reason}"
    with pytest.raises(keys.KeyUnavailable) as plan:
        keys.check("openai")
    assert plan.value.problem == dispatch.value.problem
    listed = provider_list(ProviderPolicy(resolve()), 60, bounds=ProviderBounds(limit=100)).to_dict()
    reasons = {reason for route in listed["data"]["routes"] if route["id"].startswith("openai:") for reason in route["reasons"]}
    assert f"credential-{reason}" in reasons and "credential-absent" not in reasons


def test_a_failed_search_does_not_skip_the_default_store(stores):
    # Claim: only a search that ran and found nothing means the default item is absent. Rejects taking a
    # failing metadata helper as proof, and spending the one-off key while the store holds one.
    stores.script("gdbus", "#!/bin/sh\nexit 1\n")
    stores.secret("openai")
    os.environ["AI_TRANSCRIBE_OPENAI_API_KEY"] = "example-one-off-key"
    found = keys.resolve("openai")
    assert found.source.kind == "secret-service" and found.value == SENTINEL and "secret-tool lookup" in stores.called()
    (stores.data / ("ss-" + ITEM.format(backend="openai"))).unlink()
    assert keys.resolve("openai").source.kind == "environment"


# --- no terminal ----------------------------------------------------------------------------

def test_a_store_child_cannot_open_the_terminal_its_parent_controls():
    # Claim: a store command runs in its own session. Rejects a child that inherits a controlling terminal,
    # on which a passphrase prompt could appear and wait.
    import fcntl
    import pty
    import sys
    import termios
    master, slave = pty.openpty()
    probe = "if (: < /dev/tty) 2>/dev/null; then echo has-terminal; else echo no-terminal; fi"
    code = ("import subprocess\nfrom depose import keys\n"
            f"print(subprocess.run(['/bin/sh', '-c', {probe!r}], capture_output=True, text=True).stdout.strip())\n"
            f"print(keys._ask(['/bin/sh', '-c', {probe!r}], 5)[1].strip())\n")

    def take_terminal():
        os.setsid()
        fcntl.ioctl(slave, termios.TIOCSCTTY, 0)
    try:
        result = subprocess.run([sys.executable, "-c", code], stdin=slave, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                preexec_fn=take_terminal, text=True, timeout=30)
    finally:
        os.close(master)
        os.close(slave)
    assert result.stdout.split() == ["has-terminal", "no-terminal"], result.stderr


# --- withholding changes what is kept, never what is decided ---------------------------------

def cloud_requests(root: Path) -> list[dict]:
    """Every retained cloud-request record under the root, in dispatch order."""
    from depose._archive import PREFIX, read_bytes
    found = []
    for path in root.rglob("records/*.json"):
        value = json.loads(read_bytes(path) if path.read_bytes().startswith(PREFIX) else path.read_bytes())
        if value.get("kind") == "cloud-request":
            found.append(value["data"])
    return sorted(found, key=lambda data: (data.get("dispatched_at_utc") or "", data["attempt_number"]))


def run_against(monkeypatch, tmp_path, answers, *arguments):
    """Transcribe a tone with automatic cloud routing against a fake provider; the POSTs it received and the exit code."""
    from depose.cloud import HTTPTransport
    monkeypatch.setenv("AI_TRANSCRIBE_OPENROUTER_API_KEY", SENTINEL)
    posts, waits = [], []

    def provider(request):
        posts.append(json.loads(request.content)["model"])
        status, headers, body = answers[min(len(posts), len(answers)) - 1]
        return httpx.Response(status, headers=headers, stream=httpx.ByteStream(json.dumps(body).encode()))
    monkeypatch.setattr("depose.surface.HTTPTransport",
                        lambda: HTTPTransport(transport=httpx.MockTransport(provider)))
    monkeypatch.setattr("depose.cloud.time.sleep", waits.append)
    code = cli.main([str(tone(tmp_path / "tone.wav")), "--prefer", "cloud", "--output-dir", str(tmp_path / "output"),
                     *arguments])
    return posts, waits, code


# A provider can repeat the key, whole or masked, in any field the tool would otherwise record.
CHARGED = {"error": {"message": f"Example failure for {SENTINEL}"}, "model": f"example/{MASKED}", "provider": MASKED,
           "language": MASKED, "usage": {"cost": 0.003, "note": MASKED}}


@pytest.mark.skipif(shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None, reason="needs ffmpeg and ffprobe")
@pytest.mark.parametrize("status", [401, 520])
def test_a_withheld_response_that_reports_a_charge_stops_dispatch(stores, media_tools_in_process, tmp_path, monkeypatch, capfd, status):
    # Claim: billing is decided from the whole response before its body is dropped. Rejects reading a withheld
    # response as unbilled, which sends a second request, to another model or as a retry, after a charge.
    posts, waits, code = run_against(monkeypatch, tmp_path, [(status, {}, CHARGED)])
    assert len(posts) == 1 and code != 0
    requests = cloud_requests(tmp_path / "output")
    assert [(data["http_status"], data["billing"], data["provider_reported_cost_usd"], data["retry_scheduled"])
            for data in requests] == [(status, "reported-charge", 0.003, False)]
    assert requests[0]["response"] is None and requests[0].get("usage") is None
    captured = capfd.readouterr()
    assert "$0.003" in captured.err and MASKED not in captured.out + captured.err
    assert stores.holding() == [] and stores.holding(MASKED) == []


@pytest.mark.skipif(shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None, reason="needs ffmpeg and ffprobe")
def test_a_withheld_rate_limit_is_retried_as_its_retry_after_asks(stores, media_tools_in_process, tmp_path, monkeypatch, capfd):
    # Claim: a retry is decided from the whole response too. Rejects dropping what a rate limit asked for
    # because its body repeated the key.
    limited = (429, {"retry-after": "3", f"x-ratelimit-{SUFFIX}": "1", "x-request-id": MASKED},
               {"error": {"message": f"Rate limited: {SENTINEL}", "code": 429}})
    posts, waits, code = run_against(monkeypatch, tmp_path, [
        limited, (200, {}, {"text": "An example", "usage": {"cost": 0.001}})])
    assert code == 0 and len(posts) == 2 and posts[0] == posts[1] and 3 in waits
    first, second = cloud_requests(tmp_path / "output")
    assert (first["billing"], first["wait_reason"], first["wait_seconds"], first["retry_scheduled"]) == (
        "documented-unbilled", "retry-after", 3, True)
    assert first["response"] is None and second["status"] == "succeeded"
    # The headers that set the pace came with a withheld response: the next request's record shows none of them.
    assert second["pacing"]["interval_seconds"] > 0 and second["pacing"]["learned_headers"] == {}
    assert stores.holding(SUFFIX) == [] and stores.holding(MASKED) == []
    assert stores.holding() == [] and SENTINEL not in "".join(capfd.readouterr())


@pytest.mark.skipif(shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None, reason="needs ffmpeg and ffprobe")
def test_a_key_in_any_wire_header_withholds_the_body(stores, media_tools_in_process, tmp_path, monkeypatch, capfd):
    # Claim: the key screen sees everything that came over the wire. Rejects screening only the headers the
    # tool retains, which keeps a body whose masked key the unretained header gives away.
    posts, waits, code = run_against(monkeypatch, tmp_path, [
        (200, {"x-debug-credential": SENTINEL}, {"text": f"An example {MASKED}", "usage": {"cost": 0.001}})])
    assert code != 0 and len(posts) == 1
    assert stores.holding(MASKED) == [] and stores.holding() == []
    captured = capfd.readouterr()
    assert MASKED not in captured.out + captured.err
    (request,) = cloud_requests(tmp_path / "output")
    assert request["response"] is None and request["provider_reported_cost_usd"] == 0.001


def test_the_transport_screens_wire_bytes_before_it_filters_truncates_or_decodes():
    # Rejects a screen that runs after the header allowlist, after the size limit, or only on raw bytes.
    from depose import cloud
    from depose.cloud_generation import MAX_BYTES
    request = cloud.HTTPRequest("openrouter", "https://example.invalid/v1", "application/json", b"{}")
    os.environ["AI_TRANSCRIBE_OPENROUTER_API_KEY"] = SENTINEL
    escaped = json.dumps({"error": SENTINEL}).replace("-", "\\u002d").encode()
    assert SENTINEL.encode() not in escaped
    cases = [
        ({"x-debug-credential": SENTINEL}, MASKED.encode()),
        ({f"x-{SENTINEL}": "example"}, b"{}"),
        ({}, b"x" * (cloud.RESPONSE_MAX_BYTES - 10) + SENTINEL.encode()),
        ({}, b"x" * (MAX_BYTES - 10) + SENTINEL.encode()),
        ({}, escaped),
        ({"x-request-id": f"example-{SENTINEL}"}, b"{}"),
    ]
    for headers, body in cases:
        transport = cloud.HTTPTransport(transport=httpx.MockTransport(
            lambda request: httpx.Response(200, headers=headers, stream=httpx.ByteStream(body))))
        for response in (transport(request), transport.generation("gen-example", timeout=2)):
            assert response.credential and cloud.withheld(response)
            assert SENTINEL not in repr(response) and SENTINEL not in json.dumps(response.headers)
    transport = cloud.HTTPTransport(transport=httpx.MockTransport(lambda request: httpx.Response(
        200, headers={"x-request-id": "example"}, stream=httpx.ByteStream(b'{"text": "An example"}'))))
    plain = transport(request)
    assert not plain.credential and not cloud.withheld(plain) and plain.headers == {"x-request-id": "example"}


def test_a_generation_lookup_decides_from_a_response_it_does_not_retain(tmp_path):
    # Claim: the cost lookup follows the same rule. Rejects retaining a credential-bearing answer, and losing
    # the cost it reported.
    from depose.cloud import HTTPResponse
    from depose.cloud_generation import GenerationLookup
    from depose.domain import IdKind, OpaqueId, Producer
    from depose.evidence import EvidenceWriter
    answers = {"gen-denied": HTTPResponse(401, f'{{"error": "{MASKED}"}}'.encode()),
               "gen-charged": HTTPResponse(200, json.dumps({"data": {
                   "id": "gen-charged", "api_type": "stt", "total_cost": 0.004, "provider_name": MASKED}}).encode(),
                   credential=True)}

    class Lookup:
        def generation(self, generation_id, *, timeout):
            return answers[generation_id]
    with EvidenceWriter(tmp_path / "bundle", job_id=OpaqueId.mint(IdKind.JOB), producer=Producer("example", "1")) as writer:
        lookup = GenerationLookup(writer, Lookup(), sleep=lambda seconds: None)
        assert lookup.get("gen-denied")[0]["state"] == "unavailable"
        charged = lookup.get("gen-charged")[0]
        assert charged["state"] == "available" and MASKED not in json.dumps(charged)
        assert charged["attempts"][-1]["response"] is None
    assert b'"total_cost":0.004' in json.dumps(charged, separators=(",", ":")).encode()
    assert holding(tmp_path, MASKED) == []


# --- a file that does not parse -------------------------------------------------------------

@pytest.mark.parametrize("text", [
    f"[{SENTINEL}]\nexample = 1\n\n[{SENTINEL}]\nexample = 2\n",
    f'[cloud]\nmax_cost_usd = 1\n"{MASKED}" = 1\n"{MASKED}" = 2\n',
    f"[cloud]\n{SENTINEL} = \n",
    f"{SENTINEL}\n",
], ids=range(4))
def test_a_file_that_does_not_parse_is_reported_by_position_only(stores, capsys, tmp_path, text):
    # Claim: no message is built from a parser's own words about a file a person wrote. Rejects repeating a
    # decode error, which quotes the name it tripped on.
    from depose.settings import read as read_settings
    stores.settings.write_text(text)
    with pytest.raises(ProviderFailure) as refused:
        read_settings()
    message = str(refused.value)
    assert SENTINEL not in message and MASKED not in message
    assert str(stores.settings) in message and "does not parse" in message and "line " in message
    assert cli.main([str(tmp_path / "example.wav")]) == 2
    stores.home.mkdir(parents=True, mode=0o700)
    stores.registry.write_text(text)
    stores.registry.chmod(0o600)
    with pytest.raises(ValueError) as refused:
        keys.read_registry()
    assert cli.main(["key", "list"]) == 2
    for output in (str(refused.value), *capsys.readouterr()):
        assert SENTINEL not in output and MASKED not in output


# --- a withheld response keeps only what the tool computed -----------------------------------

SUFFIX = SENTINEL[3:].lower()  # a key's tail, as a provider could use it for a name
EVERYWHERE_HEADERS = {f"x-ratelimit-{SUFFIX}": "1", "x-request-id": MASKED, "x-generation-id": f"gen-{SUFFIX}",
                      "x-debug-credential": SENTINEL, "retry-after": "2",
                      "x-ratelimit-reset": "4", "x-ratelimit-remaining": "2"}  # a pace to learn at any status
EVERYWHERE_BODY = ('{"error": {"message": "' + SENTINEL + '", "' + SUFFIX + '": 1, "code": "' + MASKED + '"}, '
                   '"model": "' + MASKED + '", "provider": "' + SUFFIX + '", "language": "' + MASKED + '", '
                   '"' + SUFFIX + '": {"' + MASKED + '": [1, {"' + SUFFIX + '": "' + SENTINEL + '"}]}, '
                   'DUPLICATED'
                   '"usage": {"cost": 0.003, "' + SUFFIX + '": 2, "detail": "' + MASKED + '"}}')
DUPLICATED = '"note": "' + SENTINEL.replace("-", "\\u002d") + '", "note": null, '
BILLING_WORDS = {"reported-charge", "output-present", "unverified", "documented-unbilled", "indeterminate"}
# The request record of a withheld response, complete: every name at the top, every name below it, and every
# string the tool writes there, as a literal or as the form of a value the tool makes.
RECORD_FIELDS = {
    "attempt_id", "attempt_limit", "attempt_number", "attempt_state", "authority", "billing",
    "cumulative_job_wait_seconds", "cumulative_wait_seconds", "dispatch_job_offset_seconds", "dispatched_at_utc",
    "estimated_cost_usd", "http_status", "interval", "pacing", "payload_sha256", "problems", "provider_options",
    "provider_reported_cost_usd", "request", "request_retention", "request_sha256", "requested_model", "response",
    "response_bytes", "response_headers", "response_interrupted", "response_truncated", "response_withheld",
    "retried", "retry_after_seconds", "retry_policy", "retry_scheduled", "route", "status", "wait_reason",
    "wait_seconds", "wait_state"}
NESTED_NAMES = {
    "interval": {"core_end", "core_start", "id", "input_end", "input_start", "parent_id", "region_id"},
    "pacing": {"allowance_seconds", "basis", "cumulative_wait_seconds", "interval_seconds", "learned_headers",
               "planned_chunks", "rate_limit_eligible", "wait_seconds"},
    "problems": {"code", "field", "message", "recovery", "remaining_capabilities", "arguments", "operation",
                 "capabilities", "http_status", "route", "attempt_id", "bytes"},
    "provider_options": {"azure", "diarization", "enabled"},
    "transcription_controls": {"response_format", "timestamp_granularities"},
    "request": {"path"},
    "retry_policy": {
        "generation_lookup_max_seconds", "pacing_max_interval_seconds", "pacing_wait_seconds_per_chunk",
        "rate_limit_chunk_fallback", "retry_base_seconds", "retry_job_max_wait_seconds", "retry_max_attempts",
        "retry_max_wait_seconds", "retry_rate_limit_max_attempts", "retry_wait_cap_seconds"},
    "timing": {"basis", "provider_options", "azure", "diarization", "enabled", "qualification", "fixture",
               "fixture_sha256", "granularities", "observed_on", "reported_model", "reported_provider",
               "requested_model", "requested_provider", "response_format", "reason", "status"},
}
ROUTE = "microsoft/mai-transcribe-2"
RECORD_WORDS = {
    ROUTE, f"openrouter:{ROUTE}", f"{ROUTE}-20260903", "Azure", "azure", "2026-10-06", "chunk-1", "chunk-only",
    "completed", "credential", "credential-unavailable", "cloud-unavailable", "route-exhausted", "digest", "failed", "not-scheduled",
    "scheduled", "model list", "standalone-local", "unavailable", "verbose_json", "segment", "word", "retry-after",
    "tests/fixtures/cloud/mai-qualification-2026-10-06.json",
    "HTTP response body was withheld because it could carry a credential",
    *BILLING_WORDS, *(f"billing-{word}" for word in BILLING_WORDS),
    *(f"{form}{status}" for form in ("http-", "Cloud transcription returned HTTP ") for status in (401, 429, 500))}
RECORD_FORMS = [re.compile(form) for form in (
    r"[0-9a-f]{64}", r"(attempt|record)-[0-9a-f]{32}", r"files/sha256-[0-9a-f]{64}\.json",
    r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(\.\d+)?\+00:00")]
PACE_STATE = {"interval": float, "last_dispatch": float, "last_accepted_dispatch": (float, type(None)),
              "interval_basis": dict, "rate_limit_eligible": bool, "cooldown_until": float, "headers": dict,
              "learned": int, "mark": (bytes, type(None))}
PACE_BASIS = {"reason": str, "retry_after_seconds": float, "accepted_to_response_seconds": float,
              "reset_seconds": float, "capacity": float}
PACE_REASONS = {"retry-after", "retry-after-from-accepted-dispatch", "request-reset-capacity"}


def foreign(value, names, where="record"):
    """Every name below the top that is not listed, and every string that is not a tool word or tool-made form."""
    if isinstance(value, dict):
        return [f"{where}: name {name!r}" for name in value if name not in names] + [
            found for name, item in value.items() for found in foreign(item, names, f"{where}.{name}")]
    if isinstance(value, list):
        return [found for item in value for found in foreign(item, names, where)]
    if isinstance(value, str) and value not in RECORD_WORDS and not any(form.fullmatch(value) for form in RECORD_FORMS):
        return [f"{where}: string {value!r}"]
    return []


EVERYWHERE_BODIES = {"plain": EVERYWHERE_BODY.replace("DUPLICATED", ""),
                     # Two members of one name: not a response the tool reads a cost from, kept or withheld.
                     "duplicated": EVERYWHERE_BODY.replace("DUPLICATED", DUPLICATED),
                     "key-first": '{"' + SENTINEL + '": 1, ' + EVERYWHERE_BODY.replace("DUPLICATED", "")[1:]}


@pytest.mark.skipif(shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None, reason="needs ffmpeg and ffprobe")
@pytest.mark.landing_cases("key-first-401", "plain-429", "duplicated-500", "duplicated-200")
@pytest.mark.parametrize("status", [401, 429, 500, 200])
@pytest.mark.parametrize("body", EVERYWHERE_BODIES)
def test_a_withheld_response_leaves_a_record_of_fixed_shape_in_the_tools_own_words(stores, media_tools_in_process, tmp_path, monkeypatch, capfd,
                                                                                    status, body):
    # Claim: what survives a withheld response, in its record and in the pacer's memory, is computed by the tool
    # under the tool's names. Rejects any copy of what the provider sent: a header by name or value, a member
    # name, a string; and any field beyond the fixed ones.
    from depose import cloud
    monkeypatch.setenv("AI_TRANSCRIBE_OPENROUTER_API_KEY", SENTINEL)
    posts, sent = [], EVERYWHERE_BODIES[body].encode()

    def provider(request):
        posts.append(json.loads(request.content)["model"])
        clean = len(posts) > 1
        return httpx.Response(200 if clean else status, headers={} if clean else EVERYWHERE_HEADERS, stream=httpx.ByteStream(
            b'{"text": "An example", "usage": {"cost": 0.001}}' if clean else sent))
    monkeypatch.setattr("depose.surface.HTTPTransport",
                        lambda: cloud.HTTPTransport(transport=httpx.MockTransport(provider)))
    monkeypatch.setattr("depose.cloud.time.sleep", lambda seconds: None)
    cli.main([str(tone(tmp_path / "tone.wav")), "--prefer", "cloud", "--output-dir", str(tmp_path / "output")])
    for part in (SENTINEL, MASKED, SUFFIX, SUFFIX.upper(), SENTINEL[3:]):
        assert stores.holding(part) == []
    captured = capfd.readouterr()
    assert all(part not in captured.out + captured.err for part in (SENTINEL, MASKED, SUFFIX))
    first = cloud_requests(tmp_path / "output")[0]
    # What the response contributed: these fields, each of this type or one of these words.
    assert {name: first[name] for name in ("http_status", "response", "response_withheld", "response_bytes",
                                           "response_truncated", "response_interrupted", "response_headers")} == {
        "http_status": status, "response": None, "response_withheld": "credential", "response_bytes": len(sent),
        "response_truncated": False, "response_interrupted": False, "response_headers": {}}
    assert first["retry_after_seconds"] == 2.0 and type(first["retry_after_seconds"]) is float
    assert first["billing"] in BILLING_WORDS
    assert first["provider_reported_cost_usd"] == (None if body == "duplicated" else 0.003)
    # The whole record: no field beyond the fixed ones, no name or string below them that is not the tool's.
    controls = first.get("transcription_controls")
    if controls is not None:
        assert controls == {"response_format": "verbose_json", "timestamp_granularities": ["segment", "word"]}
    assert set(first) - {"timing", "wait_elapsed_seconds", "transcription_controls"} == RECORD_FIELDS
    assert [found for name, value in first.items()
            for found in foreign(value, NESTED_NAMES.get(name, set()), name)] == []
    # The pacer's memory after the job: numbers and the tool's words, and none of the headers it learned from.
    paces = list(cloud.PACER.routes.values())
    assert paces and any(pace.learned for pace in paces)
    for pace in paces:
        state = {name: value for name, value in vars(pace).items() if name != "lock"}
        assert set(state) == set(PACE_STATE) and all(isinstance(state[name], PACE_STATE[name]) for name in state)
        assert pace.headers == {}
        assert all(isinstance(value, PACE_BASIS[name]) for name, value in pace.interval_basis.items())
        assert pace.interval_basis.get("reason", "retry-after") in PACE_REASONS
        assert all(part not in repr(state) for part in (SENTINEL, MASKED, SUFFIX))


COST_SHAPES = [
    {"cost": 0.007, "usage": {"cost": None, "total_cost": 0.003}},
    {"cost": 0.007, "usage": {"cost": None, "total_cost": None}},
    {"cost": None, "usage": {"cost": None, "total_cost": 0.003}},
    {"cost": 0.007, "usage": {"total_cost": 0.003}},
    {"cost": 0.007, "usage": {"cost": 0.002, "total_cost": 0.003}},
    {"cost": 0.007, "usage": {"cost": "0.002", "total_cost": 0.003}},
    {"cost": "0.007", "usage": {}},
    {"cost": 0.007, "usage": None},
    {"cost": 0.007, "usage": "example"},
    {"cost": True}, {"cost": -1}, {"cost": 0}, {"usage": {"cost": 0}}, {},
    {"usage": {"total_cost": 0.003}, "text": "An example"},
    {"error": {"message": "example"}}, {"error": "example"},
]


@pytest.mark.parametrize("shape", COST_SHAPES, ids=range(len(COST_SHAPES)))
def test_the_same_decisions_come_out_whether_a_response_is_kept_or_withheld(shape):
    # Claim: withholding never changes a decision. Rejects computing the cost, the billing treatment or the
    # rate-limit wait from a reduced copy of the response, which reads a null, a non-number or an absent
    # member differently from the whole.
    from dataclasses import replace
    from depose import cloud
    for status, headers in ((200, {}), (401, {}), (429, {"retry-after": "7"}), (500, {}), (520, {})):
        for backend in ("openrouter", "openai"):
            kept = cloud.HTTPResponse(status, json.dumps(shape).encode(), headers=headers)
            marked = replace(kept, credential=True)
            assert cloud.computed(marked, backend, wall=0.0) == cloud.computed(kept, backend, wall=0.0)
            decided = cloud.computed(marked, backend, wall=0.0)
            assert decided.reported_cost_usd == cloud._reported_cost(shape)
            assert decided.retry_after_seconds == (7 if status == 429 else None)
            assert decided.billing == cloud.billing(kept, shape, backend)
            recorded = decided.recorded(withheld_success=200 <= status < 300)
            assert set(recorded) == {"billing", "provider_reported_cost_usd", "retry_after_seconds"}
            assert recorded["billing"] in BILLING_WORDS


@pytest.mark.skipif(shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None, reason="needs ffmpeg and ffprobe")
@pytest.mark.landing_cases("200")
@pytest.mark.parametrize("status", [200, 500])
def test_a_null_beside_a_number_gives_the_same_charge_kept_or_withheld(stores, media_tools_in_process, tmp_path, monkeypatch, capfd, status):
    # Rejects a recorded or printed charge that differs only because the response was withheld.
    body = {"text": "An example", "cost": 0.007, "usage": {"cost": None, "total_cost": 0.003}}
    costs, printed = [], []
    for name, headers in (("kept", {}), ("withheld", {"x-debug-credential": SENTINEL})):
        (tmp_path / name).mkdir()
        run_against(monkeypatch, tmp_path / name, [(status, headers, body)], "--set", "cloud.retry_max_attempts=1",
                    "--model", "openrouter:microsoft/mai-transcribe-2")
        request = cloud_requests(tmp_path / name / "output")[0]
        assert (request["response"] is None) == (name == "withheld")
        costs.append(request["provider_reported_cost_usd"])
        printed.append("$0.007" in capfd.readouterr().err)
    assert costs == [0.007, 0.007] and printed == [True, True]


def test_the_screen_sees_every_member_of_a_body():
    # Claim: the key screen walks the whole body. Rejects a parse that keeps the last of two same-named
    # members, skips names, or stops at a depth.
    from depose.cloud import carries
    escaped = SENTINEL.replace("-", "\\u002d")
    bodies = [
        '{"note": "' + escaped + '", "note": null}',
        '{"a": {"note": "' + escaped + '", "note": 1}, "a": null}',
        '{"' + escaped + '": 1, "' + escaped + '": 2}',
        '[[[{"deep": [{"' + escaped + '": null}]}]]]',
        '{"a": ["' + escaped + '"], "a": []}',
        "not json " + SENTINEL,
        "[" * 5000 + '"' + SENTINEL + '"' + "]" * 5000,
    ]
    for body in bodies:
        assert carries(SENTINEL, [], body.encode()), body[:60]
    assert not carries(SENTINEL, [("x-request-id", MASKED)], b'{"note": "example", "note": null}')
    assert carries(SENTINEL, [(f"x-ratelimit-{SENTINEL.lower()}", "1")], b"{}")


def test_a_withheld_generation_answer_keeps_fixed_fields_only(tmp_path):
    # Claim: the cost lookup keeps, of a withheld answer, the tool's own list of numeric fields. Rejects
    # keeping a field because its name merely looks plain: a provider can make a name out of a key.
    from depose.cloud import HTTPResponse
    from depose.cloud_generation import WITHHELD_FIELDS, GenerationLookup
    from depose.domain import IdKind, OpaqueId, Producer
    from depose.evidence import EvidenceWriter
    suffix = "abcdef0123456789" * 4
    data = {"id": "gen-example", "api_type": "stt", "total_cost": 0.004, "upstream_inference_cost": 0.001, "latency": 12,
            "generation_time": 34, "cancelled": False, suffix: 1, "model": MASKED, "provider_name": suffix,
            "created_at": suffix, "request_id": MASKED, "provider_responses": [{"id": suffix, "status": 200}]}

    class Lookup:
        def generation(self, generation_id, *, timeout):
            return HTTPResponse(200, json.dumps({"data": data}).encode(), credential=True,
                                headers={"x-request-id": suffix, "retry-after": "2"})
    with EvidenceWriter(tmp_path / "bundle", job_id=OpaqueId.mint(IdKind.JOB), producer=Producer("example", "1")) as writer:
        found = GenerationLookup(writer, Lookup(), sleep=lambda seconds: None).get("gen-example")[0]
    assert found["state"] == "available"
    assert found["metadata"] == {"id": "gen-example", "api_type": "stt", "total_cost": 0.004,
                                 "upstream_inference_cost": 0.001, "latency": 12, "generation_time": 34, "cancelled": False}
    assert set(found["metadata"]) == {"id", "api_type", *WITHHELD_FIELDS}
    attempt = found["attempts"][-1]
    assert attempt["response"] is None and attempt["response_headers"] == {} and attempt["retry_after_seconds"] == 2
    for part in (suffix, MASKED):
        assert part not in json.dumps(found) and holding(tmp_path, part) == []


def test_pass_lookup_sets_pinentry_cancel_and_classifies_locked_and_missing(stores, capsys):
    # Claim: non-interactive pass lookups prevent pinentry crashes and distinguish locked keys from missing entries.
    assert keys.main(["use", "openai", f"pass:{ENTRY}"]) == 0
    secret_noise = "sk-noise-NEVER-ECHO-0123456789abcdefgh"
    stores.script("pass", stores.prelude + f"""
case "$PASSWORD_STORE_GPG_OPTS" in
  *"--pinentry-mode cancel"*) ;;
  *) echo "missing pinentry-mode cancel" >&2; exit 9 ;;
esac
echo "gpg: public key decryption failed: Operation cancelled ({secret_noise})" >&2
exit 2
""")
    with pytest.raises(keys.KeyUnavailable) as locked:
        keys.resolve("openai")
    assert locked.value.reason == "store-locked"
    assert "depose key unlock openai" in locked.value.problem.message
    assert secret_noise not in locked.value.problem.message
    capsys.readouterr()
    assert keys.main(["list"]) == 0
    table = capsys.readouterr().out
    assert "GPG locked" in table and "pass uses GPG" in table and "depose key unlock openai" in table
    assert secret_noise not in table

    # Missing private key is not classified as a locked passphrase cache.
    stores.script("pass", stores.prelude + 'echo "gpg: decryption failed: No secret key" >&2\nexit 2\n')
    with pytest.raises(keys.KeyUnavailable) as no_key:
        keys.resolve("openai")
    assert no_key.value.reason == "store-refused"

    # A nonexistent pass entry reports store-empty with a `key set` hint.
    stores.script("pass", stores.prelude + f'echo "Error: {ENTRY} is not in the password store." >&2\nexit 1\n')
    with pytest.raises(keys.KeyUnavailable) as missing:
        keys.resolve("openai")
    assert missing.value.reason == "store-empty"
    assert "depose key set openai" in missing.value.problem.message


def test_secret_service_locked_collection_is_classified_as_store_locked(stores):
    assert keys.main(["use", "openai", "secret-service"]) == 0
    stores.script("secret-tool", stores.prelude + "exit 1\n")
    stores.script("gdbus", stores.prelude + """
case "$*" in
  *SearchItems*) echo "(@ao [], [objectpath '/org/freedesktop/secrets/collection/default/1'])" ;;
  *Locked*) echo "(<true>,)" ;;
esac
""")
    with pytest.raises(keys.KeyUnavailable) as locked:
        keys.resolve("openai")
    assert locked.value.reason == "store-locked"
    assert "depose key unlock openai" in locked.value.problem.message


def test_key_unlock_allows_prompt_and_never_prints_secret(stores, monkeypatch, capsys):
    # Claim: `key unlock` is the sole prompting lookup, unlocks locked stores, and never prints the secret.
    monkeypatch.setenv("WAYLAND_DISPLAY", "wayland-example")
    marker = stores.root / "unlocked"
    assert keys.main(["use", "openai", f"pass:{ENTRY}"]) == 0
    assert keys.main(["use", "openrouter", "pass:example/openrouter-key"]) == 0
    stores.script("pass", stores.prelude + f"""
if [ -f "{marker}" ]; then
  echo "{SENTINEL}"
  exit 0
fi
case "$PASSWORD_STORE_GPG_OPTS" in
  *"--pinentry-mode cancel"*)
    echo "gpg: public key decryption failed: Operation cancelled" >&2
    exit 2
    ;;
esac
if [ -n "$WAYLAND_DISPLAY" ]; then
  touch "{marker}"
  echo "{SENTINEL}"
  exit 0
fi
echo "gpg: public key decryption failed: No pinentry" >&2
exit 2
""")
    with pytest.raises(keys.KeyUnavailable) as locked:
        keys.resolve("openai")
    assert locked.value.reason == "store-locked"

    capsys.readouterr()
    assert keys.main(["unlock"]) == 0
    captured = capsys.readouterr()
    assert "openai: unlocked (pass:example/openai-key)" in captured.out
    assert "openrouter: already unlocked (pass:example/openrouter-key)" in captured.out
    assert SENTINEL not in captured.out + captured.err
    assert keys.resolve("openai").value == SENTINEL

    # Unlocking an already-unlocked backend reports status cleanly without prompting again.
    assert keys.main(["unlock", "openai"]) == 0
    again = capsys.readouterr()
    assert "openai: already unlocked (pass:example/openai-key)" in again.out
    assert SENTINEL not in again.out + again.err
