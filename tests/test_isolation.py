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


def test_a_unix_socket_stays_usable(tmp_path):
    with socket.socket(socket.AF_UNIX) as server, socket.socket(socket.AF_UNIX) as client:
        server.bind(str(tmp_path / "socket"))
        server.listen()
        client.connect(str(tmp_path / "socket"))
