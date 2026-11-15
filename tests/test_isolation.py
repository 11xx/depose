import json
import os
import shutil
import socket
import subprocess
import tempfile
from pathlib import Path

import pytest

from ai_transcribe.auth import MissingCredentialError, PROVIDERS, resolve_api_key
from support.isolation import KEY_STORE_COMMANDS, PRIVATE_DIRECTORIES, NetworkRefused

REAL_ENVIRONMENT = dict(os.environ)


def test_home_xdg_roots_and_temporary_directory_are_private_and_empty(isolated_process):
    for name, leaf in PRIVATE_DIRECTORIES.items():
        assert os.environ[name] == str(isolated_process.root / leaf) != REAL_ENVIRONMENT.get(name)
        assert not list(Path(os.environ[name]).iterdir())
    assert Path.home() == isolated_process.root / "home" == Path("~").expanduser()
    assert tempfile.gettempdir() == str(isolated_process.root / "tmp")
    with tempfile.NamedTemporaryFile() as stream:
        assert Path(stream.name).parent == isolated_process.root / "tmp"


def test_a_child_process_inherits_the_private_directories(isolated_process):
    script = "import os, pathlib, tempfile; print(pathlib.Path.home()); print(tempfile.gettempdir()); print(os.environ['XDG_DATA_HOME'])"
    printed = subprocess.run([shutil.which("python3"), "-I", "-c", script], check=True, capture_output=True, text=True, timeout=30)
    assert printed.stdout.split() == [str(isolated_process.root / leaf) for leaf in ("home", "tmp", "data")]


def test_no_credential_or_key_store_is_reachable():
    for config in PROVIDERS.values():
        assert not any(name in os.environ for name in (*config.env_names, config.command_env_name))
    for name in KEY_STORE_COMMANDS:
        assert subprocess.run([name, "--version"], capture_output=True, timeout=30).returncode == 97
    with pytest.raises(MissingCredentialError):
        resolve_api_key("openrouter")


@pytest.mark.parametrize("attempt", [
    lambda: socket.create_connection(("192.0.2.1", 443), timeout=1),
    lambda: socket.socket(socket.AF_INET, socket.SOCK_DGRAM).sendto(b"example", ("192.0.2.1", 53)),
    lambda: socket.getaddrinfo("example.invalid", 443),
])
def test_a_network_attempt_is_refused_and_recorded_against_the_test(isolated_process, attempt):
    with pytest.raises(NetworkRefused):
        attempt()
    assert len(isolated_process.refused) == 1
    isolated_process.refused.clear()


def test_a_unix_socket_stays_usable(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # a socket path is limited to about a hundred bytes
    with socket.socket(socket.AF_UNIX) as server, socket.socket(socket.AF_UNIX) as client:
        server.bind("socket")
        server.listen()
        client.connect("socket")


CHILD_ATTEMPTS = """
import json, socket, sys
outcomes = {}
for name, attempt in {
    "listener": lambda: socket.create_connection(("127.0.0.1", int(sys.argv[1])), timeout=5),
    "address": lambda: socket.create_connection(("192.0.2.1", 443), timeout=5),
    "datagram": lambda: socket.socket(socket.AF_INET, socket.SOCK_DGRAM).sendto(b"example", ("192.0.2.1", 53)),
    "lookup": lambda: socket.getaddrinfo("example.invalid", 443),
    "unix": lambda: socket.socket(socket.AF_UNIX).connect("socket"),
}.items():
    try:
        attempt()
        outcomes[name] = "reached"
    except OSError as error:
        outcomes[name] = type(error).__name__
    if outcomes == {"listener": "reached"}:
        break  # not isolated: say so without sending anything beyond loopback
print(json.dumps(outcomes))
"""


def test_a_child_process_cannot_reach_the_network(tmp_path, monkeypatch, command_timeout):
    """The claim is about the process tree, so the attempts are made by an isolated child of this test.

    It holds only inside a network namespace, which is where the gates run the tests. Anywhere else a
    child reaches this test's own listener, and the test says so by skipping; a gate fails on a skip.
    """
    monkeypatch.chdir(tmp_path)
    with socket.socket(socket.AF_INET) as listener, socket.socket(socket.AF_UNIX) as local:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        local.bind("socket")
        local.listen()
        child = subprocess.run([shutil.which("python3"), "-I", "-c", CHILD_ATTEMPTS, str(listener.getsockname()[1])],
                               check=True, capture_output=True, text=True, timeout=command_timeout)
    outcomes = json.loads(child.stdout)
    if outcomes["listener"] == "reached":
        pytest.skip("this run is outside a network namespace, so a child process can reach the network; "
                    "the gates run inside `unshare --map-current-user --net`")
    assert outcomes == {"listener": "OSError", "address": "OSError", "datagram": "OSError", "lookup": "gaierror",
                        "unix": "reached"}


@pytest.fixture(scope="module")
def smoke_setting():
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("AI_TRANSCRIBE_SMOKE_MODEL", "example-digest")
        patch.setenv("AI_TRANSCRIBE_OPENROUTER_API_KEY", "example-key")
        yield


@pytest.mark.owned_runtime
def test_an_owned_runtime_test_keeps_the_real_directories_and_its_settings_but_no_credentials(
        smoke_setting, isolated_process):
    for name in PRIVATE_DIRECTORIES:
        assert os.environ.get(name) == REAL_ENVIRONMENT.get(name)
    assert os.environ.get("AI_TRANSCRIBE_SMOKE_MODEL") == "example-digest"
    assert os.environ.get("AI_TRANSCRIBE_OPENROUTER_API_KEY") is None
    assert subprocess.run(["secret-tool", "--version"], capture_output=True, timeout=30).returncode == 97
    with pytest.raises(NetworkRefused):
        socket.getaddrinfo("example.invalid", 443)
    isolated_process.refused.clear()


def test_any_other_test_loses_those_settings(smoke_setting):
    assert os.environ.get("AI_TRANSCRIBE_SMOKE_MODEL") is None
    assert os.environ.get("AI_TRANSCRIBE_OPENROUTER_API_KEY") is None
