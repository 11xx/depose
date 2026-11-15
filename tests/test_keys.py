"""Witnesses for the key resolver. Every store here is a fake executable under a private home."""
import io
import json
import math
import os
import shutil
import struct
import subprocess
import time
import wave
from pathlib import Path

import httpx
import pytest

from ai_transcribe import cli, keys

SENTINEL = "sk-example-SENTINEL-0123456789abcdefghij"
BACKENDS = ("openai", "openrouter", "elevenlabs")
DEFAULT_ITEM = "service_ai-transcribe_provider_{backend}"


class Stores:
    """Fake `pass`, `secret-tool` and `gdbus` on a private PATH, backed by files; every call is logged."""

    def __init__(self, root: Path, monkeypatch):
        self.root, self.bin, self.data = root, root / "bin", root / "store"
        self.calls, self.environments = root / "calls.log", root / "environments.log"
        self.bin.mkdir()
        self.data.mkdir()
        prelude = f'#!/bin/sh\necho "$0 $*" >> "{self.calls}"\nenv >> "{self.environments}"\n'
        self.script("pass", prelude + f'''case "$1" in
  show) cat "{self.data}/pass-$2" 2>/dev/null || exit 1 ;;
  insert) for name; do :; done; IFS= read -r line; printf '%s\\n' "$line" > "{self.data}/pass-$name" ;;
esac
''')
        self.script("secret-tool", prelude + f'''case "$1" in
  lookup) shift; name=$(echo "$*" | tr ' ' '_'); cat "{self.data}/ss-$name" 2>/dev/null || exit 1 ;;
  store) shift; shift; shift; name=$(echo "$*" | tr ' ' '_'); cat > "{self.data}/ss-$name" ;;
esac
''')
        self.script("gdbus", prelude + f'''for wanted; do :; done
name=$(echo "$wanted" | tr -d "{{}}',:" | tr ' ' '_')
if [ -f "{self.data}/ss-$name" ]; then echo "([objectpath '/org/freedesktop/secrets/collection/example/1'], @ao [])"
else echo "(@ao [], @ao [])"; fi
''')
        self.script("hang", prelude + f'sleep 3 &\necho $! > "{root}/hang.pid"\nwait\n')
        for tool in ("ffmpeg", "ffprobe"):
            real = shutil.which(tool)
            if real:
                self.script(tool, prelude + f'exec "{real}" "$@"\n')
        monkeypatch.setenv("PATH", f"{self.bin}{os.pathsep}/usr/bin{os.pathsep}/bin")
        monkeypatch.setattr(keys, "_tool", lambda name: shutil.which(name, path=str(self.bin)))
        self.settings = Path(os.environ["XDG_CONFIG_HOME"]) / "ai-transcribe" / "settings.toml"
        self.settings.parent.mkdir(parents=True)

    def script(self, name, text):
        path = self.bin / name
        path.write_text(text)
        path.chmod(0o755)

    def configure(self, text):
        self.settings.write_text(text)

    def pass_entry(self, name, value=SENTINEL):
        (self.data / f"pass-{name}").write_text(value + "\nnotes on a second line\n")

    def secret(self, name, value=SENTINEL):
        (self.data / f"ss-{name}").write_text(value)

    def written(self):
        return b"".join(path.read_bytes() for path in self.root.rglob("*")
                        if path.is_file() and self.data not in path.parents).decode("utf-8", "replace")


@pytest.fixture
def stores(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    for name in ("CONFIG", "DATA", "STATE", "CACHE"):
        monkeypatch.setenv(f"XDG_{name}_HOME", str(home / name.lower()))
    return Stores(tmp_path, monkeypatch)


def settings_command(stores):
    stores.configure(f'[keys.openai]\ncommand = ["{stores.bin}/pass", "show", "example-entry"]\n')
    stores.pass_entry("example-entry")


def settings_secret_service(stores):
    stores.configure('[keys.openai]\nsecret_service = { service = "example", account = "example-account" }\n')
    stores.secret("account_example-account_service_example")


def default_secret_service(stores):
    stores.secret(DEFAULT_ITEM.format(backend="openai"))


def default_secret_service_unsearchable(stores):
    (stores.bin / "gdbus").unlink()
    stores.secret(DEFAULT_ITEM.format(backend="openai"))


def environment(stores):
    os.environ["AI_TRANSCRIBE_OPENAI_API_KEY"] = SENTINEL


SOURCES = [settings_command, settings_secret_service, default_secret_service, default_secret_service_unsearchable,
           environment]


@pytest.mark.parametrize("configure", SOURCES, ids=lambda function: function.__name__)
def test_a_key_dispatch_finds_is_never_absent_in_a_plan(stores, configure):
    # Claim: planning and dispatch read one configuration. Rejects a plan-time check that knows fewer sources
    # than the resolver, which reports credential-absent for a key a request would be sent with.
    from ai_transcribe.provider import ProviderBounds, ProviderPolicy, ProviderQuery, _credentials, provider_list
    assert _credentials(ProviderPolicy()) == dict.fromkeys(BACKENDS, False)
    with pytest.raises(keys.KeyUnavailable) as absent:
        keys.resolve("openai")
    assert absent.value.reason == "absent"
    configure(stores)
    assert keys.resolve("openai").value == SENTINEL
    # A default store that cannot be searched may hold any backend's key, so a plan calls none of them absent.
    others = configure is default_secret_service_unsearchable
    assert _credentials(ProviderPolicy()) == {"openai": True, "openrouter": others, "elevenlabs": others}
    plan = provider_list(ProviderQuery(60), ProviderPolicy(), bounds=ProviderBounds(limit=100)).to_dict()
    absent = {route["id"].split(":")[0] for route in plan["data"]["routes"] if "credential-absent" in route["reasons"]}
    cloud = {route["id"].split(":")[0] for route in plan["data"]["routes"]} & set(BACKENDS)
    assert "openai" in cloud and absent == (set() if others else cloud - {"openai"})


def test_planning_starts_no_process_that_reads_a_key(stores):
    # Claim: the configured question is cheap. Rejects a plan that runs the lookup command or secret-tool.
    settings_command(stores)
    stores.secret(DEFAULT_ITEM.format(backend="openrouter"))
    assert keys.configured("openai") and keys.configured("openrouter") and not keys.configured("elevenlabs")
    calls = stores.calls.read_text()
    assert "pass" not in calls and "secret-tool" not in calls and "SearchItems" in calls


def test_first_configured_source_wins_and_its_failure_is_final(stores):
    # Rejects falling through to another key when the store settings name refuses.
    stores.configure(f'[keys.openai]\ncommand = ["{stores.bin}/pass", "show", "example-missing"]\n')
    stores.secret(DEFAULT_ITEM.format(backend="openai"), "example-other-key")
    os.environ["AI_TRANSCRIBE_OPENAI_API_KEY"] = "example-one-off-key"
    with pytest.raises(keys.KeyUnavailable) as refused:
        keys.resolve("openai")
    assert refused.value.reason == "store-refused" and "openai" in str(refused.value)
    stores.configure("")
    assert keys.resolve("openai").source.kind == "secret-service"
    (stores.data / ("ss-" + DEFAULT_ITEM.format(backend="openai"))).unlink()
    assert keys.resolve("openai").source.kind == "environment"


def test_a_hanging_key_command_is_credential_unavailable_within_the_timeout_and_leaves_no_child(stores):
    # Claim: a locked store fails fast. Rejects a lookup without a deadline, and one that kills only its
    # direct child and leaves the store's own children running.
    stores.configure(f'[keys]\ntimeout_seconds = 0.2\n[keys.openai]\ncommand = ["{stores.bin}/hang"]\n')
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
    while time.monotonic() < deadline and Path(f"/proc/{child}").exists():
        time.sleep(0.01)
    assert not Path(f"/proc/{child}").exists()


def test_a_store_child_has_no_terminal_and_no_display(stores, monkeypatch):
    # Rejects a lookup that hands the store a way to raise a passphrase prompt.
    monkeypatch.setenv("GPG_TTY", "/dev/example-tty")
    monkeypatch.setenv("DISPLAY", ":example")
    monkeypatch.setenv("WAYLAND_DISPLAY", "example-display")
    settings_command(stores)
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
    from ai_transcribe.cloud import HTTPTransport
    monkeypatch.setenv("AI_TRANSCRIBE_OPENROUTER_API_KEY", SENTINEL)
    sent = []

    def provider(request):
        sent.append(request.headers["authorization"])
        return httpx.Response(200, stream=httpx.ByteStream(b'{"text":"An example","usage":{"cost":0.001}}'))
    monkeypatch.setattr("ai_transcribe.surface.HTTPTransport",
                        lambda: HTTPTransport(transport=httpx.MockTransport(provider)))
    assert cli.main([str(tone(tmp_path / "tone.wav")), "--model", "openrouter:microsoft/mai-transcribe-2",
                     "--request-retention", "full", "--output-dir", str(tmp_path / "output")]) == 0
    assert sent == [f"Bearer {SENTINEL}"]
    assert "ffmpeg" in stores.calls.read_text() and stores.environments.read_text()
    assert list((tmp_path / "output").rglob("transcript.md"))
    captured = capfd.readouterr()
    assert SENTINEL not in captured.out + captured.err
    leaked = [str(path) for path in tmp_path.rglob("*") if path.is_file() and SENTINEL.encode() in path.read_bytes()]
    assert leaked == []
    assert SENTINEL not in os.environ.values()
    assert SENTINEL not in subprocess.run(["env"], capture_output=True, text=True, check=True).stdout
    from ai_transcribe.local.runtime import isolated_environment
    assert SENTINEL not in isolated_environment().values()


@pytest.mark.skipif(shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None, reason="needs ffmpeg and ffprobe")
def test_a_locked_store_refuses_a_transcription_instead_of_hanging_it(stores, tmp_path, capfd):
    # Claim: a run whose key store does not answer ends with credential-unavailable. Rejects a dispatch that
    # waits on the store, and a refusal that does not say which backend's store was silent.
    stores.configure(f'[keys]\ntimeout_seconds = 0.2\n[keys.openrouter]\ncommand = ["{stores.bin}/hang"]\n')
    assert cli.main([str(tone(tmp_path / "tone.wav", seconds=5)), "--model", "openrouter:microsoft/mai-transcribe-2",
                     "--chunk-seconds", "2", "--output-dir", str(tmp_path / "output")]) == 4
    assert stores.calls.read_text().count("/hang") == 1  # the silent store is asked once, not once per chunk
    error = capfd.readouterr().err
    assert "credential-unavailable: The key store for openrouter did not answer within 0.2 seconds" in error


def test_a_transport_asks_a_backends_store_once(stores):
    # Rejects a job that waits out the store's timeout again for every chunk it sends.
    from ai_transcribe.cloud import HTTPRequest, HTTPTransport, KeyRefused
    stores.configure(f'[keys.openai]\ncommand = ["{stores.bin}/pass", "show", "example-entry"]\n')
    transport = HTTPTransport(transport=httpx.MockTransport(lambda request: httpx.Response(200, stream=httpx.ByteStream(b"{}"))))
    for _ in range(3):
        with pytest.raises(KeyRefused) as refused:
            transport(HTTPRequest("openai", "https://example.invalid/v1", "application/json", b"{}"))
        assert refused.value.problem.recovery[0].arguments["reason"] == "store-refused"
    assert stores.calls.read_text().count("pass show") == 1
    stores.pass_entry("example-entry")
    transport = HTTPTransport(transport=httpx.MockTransport(lambda request: httpx.Response(200, stream=httpx.ByteStream(b"{}"))))
    assert [transport(HTTPRequest("openai", "https://example.invalid/v1", "application/json", b"{}")).status
            for _ in range(3)] == [200] * 3
    assert stores.calls.read_text().count("pass show") == 2


def openrouter_key(request):
    assert request.headers["authorization"] == f"Bearer {SENTINEL}"
    # The provider's own label carries part of the key.
    return httpx.Response(200, json={"data": {"label": SENTINEL[:14] + "...ghij", "usage": 1.5, "limit": 10,
                                              "limit_remaining": 8.5}})


def test_keys_lists_sources_and_never_emits_a_key(stores, capsys):
    # Claim: `keys` shows where a key comes from and whether it works, never the key. Rejects a listing that
    # prints the value, a part of it, or the label a provider derives from it.
    stores.configure(f'''[keys.openrouter]
command = ["{stores.bin}/pass", "show", "example-entry"]
[keys.elevenlabs]
command = ["{stores.bin}/pass", "show", "example-missing"]
''')
    stores.pass_entry("example-entry")
    transport = httpx.MockTransport(openrouter_key)
    assert keys.main([], transport=transport) == 0
    table = capsys.readouterr()
    assert "example-entry" in table.out and "ACCEPTED" not in table.out
    assert keys.main(["--check"], transport=transport) == 0
    checked = capsys.readouterr()
    assert "$8.50" in checked.out
    assert keys.main(["--check", "--json"], transport=transport) == 0
    document = capsys.readouterr()
    everything = "".join(part for output in (table, checked, document) for part in output)
    assert SENTINEL not in everything and SENTINEL[:14] not in everything and SENTINEL[-4:] not in everything
    rows = {row["backend"]: row for row in json.loads(document.out)["backends"]}
    assert list(rows) == list(BACKENDS)
    assert rows["openai"]["source"] is None and not rows["openai"]["resolves"] and rows["openai"]["reason"] == "absent"
    assert rows["openrouter"]["resolves"] and rows["openrouter"]["source"]["kind"] == "command"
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


class Terminal(io.StringIO):
    def isatty(self):
        return True


def test_keys_set_writes_to_the_named_store_and_never_emits_or_accepts_a_key_argument(stores, capsys, monkeypatch):
    # Claim: `keys set` takes a key from a hidden prompt or standard input and hands it to the store on standard
    # input. Rejects a key accepted or echoed as an argument, put in an environment, or printed back.
    stores.configure(f'''[keys.openai]
command = ["{stores.bin}/pass", "show", "example-entry"]
set_command = ["{stores.bin}/pass", "insert", "--echo", "--force", "example-entry"]
[keys.openrouter]
secret_service = {{ service = "example", account = "example-account" }}
''')
    assert keys.main(["set", "openai", SENTINEL]) == 2
    assert keys.main(["set", SENTINEL]) == 2
    assert keys.main(["set", "openai", "--key", SENTINEL]) == 2
    assert not list(stores.data.iterdir()) and not stores.calls.exists()
    assert keys.main(["set", "openai"], stdin=io.StringIO(SENTINEL + "\n")) == 0
    assert (stores.data / "pass-example-entry").read_text() == SENTINEL + "\n"
    monkeypatch.setattr("getpass.getpass", lambda prompt: SENTINEL)
    assert keys.main(["set", "openrouter"], stdin=Terminal()) == 0
    assert (stores.data / "ss-account_example-account_service_example").read_text() == SENTINEL
    assert keys.main(["set", "elevenlabs"], stdin=io.StringIO(SENTINEL)) == 0
    assert (stores.data / ("ss-" + DEFAULT_ITEM.format(backend="elevenlabs"))).read_text() == SENTINEL
    assert keys.main([]) == 0
    captured = capsys.readouterr()
    assert captured.out.count("stored") == 3 and captured.err.count("invalid-request") == 3
    assert SENTINEL not in captured.out + captured.err
    assert SENTINEL not in stores.written()  # the argv and environment of every store child


def test_keys_set_refuses_a_lookup_command_without_a_set_command(stores, capsys):
    stores.configure(f'[keys.openai]\ncommand = ["{stores.bin}/pass", "show", "example-entry"]\n')
    assert keys.main(["set", "openai"], stdin=io.StringIO(SENTINEL)) == 1
    assert "set_command" in capsys.readouterr().err and not list(stores.data.iterdir())


@pytest.mark.parametrize("text", [
    f'[keys]\nopenai = "{SENTINEL}"\n',
    f'[keys.openai]\nkey = "{SENTINEL}"\n',
    f'[keys.openai]\ncommand = ["echo", "{SENTINEL}"]\n',
    f'[keys.openai]\ncommand = "echo {SENTINEL}"\n',
    f'[keys.openai]\nsecret_service = {{ password = "{SENTINEL}" }}\n',
    f'[keys]\n{SENTINEL} = "openai"\n',
    f'[keys.openai]\ncommand = ["example"]\n{SENTINEL} = true\n',
    f'[keys]\nopenai = {SENTINEL}\n',
    '[keys]\nopenai = "0123456789abcdef0123456789abcdef"\n',
], ids=range(9))
def test_settings_holding_what_looks_like_a_key_are_refused_without_the_value(stores, capsys, text):
    # Claim: a settings file never holds a key. Rejects accepting one, and a refusal that repeats it.
    from ai_transcribe.settings import read_settings
    stores.configure(text)
    value = text.split('"')[1] if "0123456789abcdef0123" in text else SENTINEL
    for read in (keys.read_table, read_settings, lambda: keys.resolve("openai"), lambda: keys.configured("openai")):
        with pytest.raises(ValueError) as refused:
            read()
        assert value not in str(refused.value) and str(stores.settings) in str(refused.value)
    assert cli.main(["keys"]) == 2
    captured = capsys.readouterr()
    assert "invalid-request" in captured.err and value not in captured.out + captured.err


def test_keys_table_shape(stores):
    stores.configure(f'''[keys]
timeout_seconds = 2
[keys.openai]
command = ["{stores.bin}/pass", "show", "example-entry"]
set_command = ["{stores.bin}/pass", "insert", "--echo", "--force", "example-entry"]
[keys.elevenlabs]
secret_service = {{ service = "example", account = "example-account" }}
''')
    table = keys.read_table()
    assert table.timeout_seconds == 2 and set(table.named) == {"openai", "elevenlabs"}
    assert keys.source("elevenlabs").detail == "account=example-account service=example"
    for text in ("[keys]\ntimeout_seconds = 0\n", "[keys.example]\ncommand = ['example']\n",
                 "[keys.openai]\n", "[keys.openai]\ncommand = ['a']\nsecret_service = { a = 'b' }\n",
                 "[keys.openai]\nsecret_service = { a = 'b' }\nset_command = ['a']\n"):
        stores.configure(text)
        with pytest.raises(ValueError):
            keys.read_table()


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
    assert cli.main(["reconcile", str(tmp_path), "--authinfo", "example"]) == 2
    assert SENTINEL not in "".join(capsys.readouterr())
