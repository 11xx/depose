"""The process every test runs in: private directories, no key, no key store, no network."""
import os
import socket
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import pytest

from depose import keys

COMMAND_TIMEOUT = "AI_TRANSCRIBE_TEST_COMMAND_TIMEOUT"
PRIVATE_DIRECTORIES = {
    "HOME": "home",
    "XDG_CONFIG_HOME": "config",
    "XDG_DATA_HOME": "data",
    "XDG_CACHE_HOME": "cache",
    "XDG_STATE_HOME": "state",
    "TMPDIR": "tmp",
}
KEY_STORE_COMMANDS = ("secret-tool", "gpg", "pass", "gdbus")
# Variables a key or a key store's location can arrive in, beside each backend's own one-off variable.
KEY_VARIABLES = ("OPENAI_API_KEY", "OPENROUTER_API_KEY", "ELEVENLABS_API_KEY", "PASSWORD_STORE_DIR", "GNUPGHOME")
NO_SESSION_BUS = "unix:path=/nonexistent/ai-transcribe-test-bus"
# Variables that place the Hugging Face home, where a token is kept beside the hub cache.
HUB_LOCATIONS = ("HF_HOME", "HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE")
# What the hardware smoke test is given from the session's environment.
OWNED_RUNTIME_INPUTS = ("AI_TRANSCRIBE_SMOKE_MODEL", "AI_TRANSCRIBE_SMOKE_AUDIO", "AI_TRANSCRIBE_SMOKE_SECONDS",
                        "AI_TRANSCRIBE_SMOKE_LANGUAGE", "AI_TRANSCRIBE_SMOKE_PROFILE",
                        "AI_TRANSCRIBE_SMOKE_COMPUTE_TYPE")


class NetworkRefused(OSError):
    pass


# Workers collect the same package. Distribute a single AST inventory with
# the session configuration so that every worker sees the same ordered IDs.
_PACKAGE_MAINS = pytest.StashKey[list[str]]()


def _scan_package_mains():
    import ast
    root = Path(keys.__file__).parent
    return [".".join(("depose", *path.relative_to(root).with_suffix("").parts))
            for path in sorted(root.rglob("*.py"))
            if any(isinstance(node, ast.FunctionDef) and node.name == "main" for node in ast.parse(path.read_text()).body)]



@pytest.hookimpl(optionalhook=True)
def pytest_configure_node(node):
    if _PACKAGE_MAINS not in node.config.stash:
        node.config.stash[_PACKAGE_MAINS] = _scan_package_mains()
    node.workerinput["depose_package_mains"] = node.config.stash[_PACKAGE_MAINS]


def package_mains(config):
    if hasattr(config, "workerinput"):
        return config.workerinput["depose_package_mains"]
    return _scan_package_mains()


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


def installed_runtime(environment):
    """Where an environment keeps the owned runtimes, the imported models and the hub cache, as `LocalPaths` finds them."""
    home = Path(environment["HOME"])
    data = Path(environment.get("XDG_DATA_HOME") or home / ".local/share")
    cache = Path(environment.get("XDG_CACHE_HOME") or home / ".cache")
    hub = environment.get("HF_HUB_CACHE") or environment.get("HUGGINGFACE_HUB_CACHE") or Path(
        environment.get("HF_HOME") or cache / "huggingface") / "hub"
    data_name = "depose" if (data / "depose").is_dir() else "ai-transcribe"
    cache_name = "depose" if (cache / "depose").is_dir() else "ai-transcribe"
    return {"data/depose/local": data / data_name / "local",
            "cache/depose/models": cache / cache_name / "models"}, Path(hub)


@pytest.fixture(autouse=True)
def isolated_process(request, tmp_path_factory, monkeypatch, refused_key_stores):
    """Give the test a private home, XDG roots and temporary directory, no key, no key store, and no network.

    No variable carries a key or a key store's location; the key registry and key files resolve inside the
    private data home; the resolver finds no store tool; no session bus answers; and `pass`, `secret-tool`,
    `gdbus` and `gpg` on `PATH` are commands that fail. A test of the stores puts its own fakes in front.

    A child process inherits the directories and the missing keys. The network refusal here covers this
    process, and a refused attempt fails the test even when the code under test recovers from it. A child
    is refused by the network namespace the gates run in, which `test_isolation` witnesses.

    A test marked `owned_runtime` exercises what is installed on the machine. Its home, XDG roots and
    temporary directory are as private as any test's; inside them two links lead to the machine's owned
    runtimes and its imported models, `HF_HUB_CACHE` names the machine's hub cache, and the variables in
    `OWNED_RUNTIME_INPUTS` are kept. Nothing else of the machine is in reach: no configuration, no
    key registry or key file, no Hugging Face home, no key store, no network.
    """
    owned_runtime = request.node.get_closest_marker("owned_runtime") is not None
    links, hub = installed_runtime(os.environ) if owned_runtime else ({}, None)
    root = tmp_path_factory.mktemp("isolated")
    for name, leaf in PRIVATE_DIRECTORIES.items():
        (root / leaf).mkdir()
        monkeypatch.setenv(name, str(root / leaf))
    monkeypatch.setattr(tempfile, "tempdir", None)
    for name in (*HUB_LOCATIONS, "CREDENTIALS_DIRECTORY"):
        monkeypatch.delenv(name, raising=False)
    for link, target in links.items():
        (root / link).parent.mkdir(parents=True, exist_ok=True)
        (root / link).symlink_to(target)
    if owned_runtime:
        monkeypatch.setenv("HF_HUB_CACHE", str(hub))
    credentials = {backend.variable for backend in keys.BACKENDS.values()} | set(KEY_VARIABLES)
    for name in list(os.environ):
        if name in credentials or (
                name.startswith(("DEPOSE_", "AI_TRANSCRIBE_")) and name != COMMAND_TIMEOUT
                and not (owned_runtime and name in OWNED_RUNTIME_INPUTS)):
            monkeypatch.delenv(name)
    monkeypatch.setenv("PATH", f"{refused_key_stores}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("DBUS_SESSION_BUS_ADDRESS", NO_SESSION_BUS)
    monkeypatch.setattr(keys, "_tool", lambda name: None)
    keys.forget_environment()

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
    keys.forget_environment()
    if isolation.refused:
        pytest.fail(f"the test reached for the network: {'; '.join(isolation.refused)}", pytrace=False)
