"""The process every test runs in: private directories, no credentials, no key stores, no network."""
import os
import socket
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import pytest

from ai_transcribe.auth import PROVIDERS

COMMAND_TIMEOUT = "AI_TRANSCRIBE_TEST_COMMAND_TIMEOUT"
PRIVATE_DIRECTORIES = {
    "HOME": "home",
    "XDG_CONFIG_HOME": "config",
    "XDG_DATA_HOME": "data",
    "XDG_CACHE_HOME": "cache",
    "XDG_STATE_HOME": "state",
    "TMPDIR": "tmp",
}
KEY_STORE_COMMANDS = ("secret-tool", "gpg", "pass")


class NetworkRefused(OSError):
    pass


@dataclass(frozen=True)
class Isolation:
    root: Path
    refused: list[str] = field(default_factory=list)


@pytest.fixture(scope="session")
def refused_key_stores(tmp_path_factory):
    """A directory of commands that shadow the key store clients on PATH and always fail."""
    directory = tmp_path_factory.mktemp("refused-key-stores")
    for name in KEY_STORE_COMMANDS:
        command = directory / name
        command.write_text(f"#!/bin/sh\necho 'tests have no {name}' >&2\nexit 97\n")
        command.chmod(0o755)
    return directory


@pytest.fixture(autouse=True)
def isolated_process(request, tmp_path_factory, monkeypatch, refused_key_stores):
    """Give the test a private home, XDG roots and temporary directory, no credentials, and no network.

    A child process inherits the directories and the missing credentials. The refusal here covers this
    process, and a refused attempt fails the test even when the code under test recovers from it. A child
    is refused by the network namespace the gates run in, which `test_isolation` witnesses.

    A test marked `owned_runtime` exercises what is installed on the machine, so it keeps the real
    directories and its `AI_TRANSCRIBE_*` settings; it still gets no credentials, key stores or network.
    """
    owned_runtime = request.node.get_closest_marker("owned_runtime") is not None
    root = tmp_path_factory.mktemp("isolated")
    for name, leaf in {} if owned_runtime else PRIVATE_DIRECTORIES.items():
        (root / leaf).mkdir()
        monkeypatch.setenv(name, str(root / leaf))
    monkeypatch.setattr(tempfile, "tempdir", None)
    credentials = {name for config in PROVIDERS.values() for name in (*config.env_names, config.command_env_name)}
    for name in list(os.environ):
        if name in credentials or name == "DBUS_SESSION_BUS_ADDRESS" or (
                name.startswith("AI_TRANSCRIBE_") and name != COMMAND_TIMEOUT and not owned_runtime):
            monkeypatch.delenv(name)
    monkeypatch.setenv("PATH", f"{refused_key_stores}{os.pathsep}{os.environ['PATH']}")

    isolation = Isolation(root)

    def refuse(what):
        isolation.refused.append(what)
        raise NetworkRefused(f"tests have no network: {what}")

    def guarded(method):
        def call(self, address, *args, **kwargs):
            if self.family != socket.AF_UNIX:
                refuse(f"{method.__name__} to {address!r}")
            return method(self, address, *args, **kwargs)
        return call

    for method in (socket.socket.connect, socket.socket.connect_ex, socket.socket.sendto):
        monkeypatch.setattr(socket.socket, method.__name__, guarded(method))
    monkeypatch.setattr(socket, "getaddrinfo", lambda host, *args, **kwargs: refuse(f"lookup of {host!r}"))
    yield isolation
    if isolation.refused:
        pytest.fail(f"the test reached for the network: {'; '.join(isolation.refused)}", pytrace=False)
