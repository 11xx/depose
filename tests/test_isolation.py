import io
import json
import os
import shutil
import socket
import subprocess
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest

import support
from ai_transcribe import keys
from ai_transcribe.local.assets import LocalError, LocalPaths
from ai_transcribe.local.preflight import preflight
from support.isolation import (KEY_STORE_COMMANDS, KEY_VARIABLES, NO_SESSION_BUS, OWNED_RUNTIME_INPUTS, PRIVATE_DIRECTORIES,
                               NetworkRefused)
from support.provider_list import install_assets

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
    for name in (*(backend.variable for backend in keys.BACKENDS.values()), *KEY_VARIABLES):
        assert os.environ.get(name) is None
    assert os.environ["DBUS_SESSION_BUS_ADDRESS"] == NO_SESSION_BUS
    assert keys.data_directory().is_relative_to(Path(os.environ["XDG_DATA_HOME"])) and not keys.registry_path().exists()
    for name in KEY_STORE_COMMANDS:
        assert keys._tool(name) is None
        assert subprocess.run([name, "--version"], capture_output=True, timeout=30).returncode == 97
    for backend in keys.BACKENDS:
        assert keys.source(backend) is None
        with pytest.raises(keys.KeyUnavailable):
            keys.resolve(backend)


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


SMOKE_INPUTS = {"AI_TRANSCRIBE_SMOKE_AUDIO": "/srv/media/example.wav", "AI_TRANSCRIBE_SMOKE_SECONDS": "1"}
OWNED_RUNTIME_TESTS = {
    ("test_local_worker.py", "test_real_owned_worker_smoke"),
    ("test_isolation.py", "test_an_owned_runtime_test_reaches_the_installed_runtime_its_models_and_its_inputs"),
    ("test_isolation.py", "test_an_owned_runtime_test_reaches_no_credential_the_machine_holds"),
}


@pytest.fixture(scope="module")
def machine(tmp_path_factory):
    """A machine this module owns, standing where the real one stands for the tests that use it: an installed
    runtime, an imported model and a hub cache; a key in a file store the registry records, in one-off variables and in a Hugging Face token; the
    settings a smoke test is given."""
    home = tmp_path_factory.mktemp("machine")
    hub = home / ".cache/huggingface/hub"
    hub.mkdir(parents=True)
    (hub.parent / "token").write_text("example-token\n")
    paths = LocalPaths(data=home / ".local/share/ai-transcribe", cache=home / ".cache/ai-transcribe",
                       config=home / ".config/ai-transcribe", hub=hub)
    with pytest.MonkeyPatch.context() as patch:
        for name in ("XDG_CONFIG_HOME", "XDG_DATA_HOME", "XDG_CACHE_HOME", "XDG_STATE_HOME", "HF_HUB_CACHE",
                     "HUGGINGFACE_HUB_CACHE"):
            patch.delenv(name, raising=False)
        patch.setenv("HOME", str(home))
        patch.setenv("HF_HOME", str(hub.parent))
        model = install_assets(SimpleNamespace(paths=paths), home, profile="cpu")["manifest_digest"]
        assert keys.main(["set", "openrouter", "--store", "file"], stdin=io.StringIO("example-key")) == 0
        assert keys.resolve("openrouter").value == "example-key"
        for name, value in {**SMOKE_INPUTS, "AI_TRANSCRIBE_SMOKE_MODEL": model, "AI_TRANSCRIBE_NO_FALLBACK": "1",
                            "AI_TRANSCRIBE_OPENROUTER_API_KEY": "example-key", "OPENROUTER_API_KEY": "example-key",
                            "PASSWORD_STORE_DIR": str(home / ".password-store")}.items():
            patch.setenv(name, value)
        yield SimpleNamespace(home=home, paths=paths, model=model)


@pytest.mark.owned_runtime
def test_an_owned_runtime_test_reaches_the_installed_runtime_its_models_and_its_inputs(machine, isolated_process):
    assets = preflight("cpu", os.environ["AI_TRANSCRIBE_SMOKE_MODEL"])
    assert Path(assets.model["path"]).resolve() == machine.paths.models / machine.model
    assert assets.python.resolve().is_relative_to(machine.paths.runtimes)
    assert LocalPaths().hub == machine.paths.hub
    assert {name: os.environ.get(name) for name in SMOKE_INPUTS} == SMOKE_INPUTS
    assert set(SMOKE_INPUTS) | {"AI_TRANSCRIBE_SMOKE_MODEL"} <= set(OWNED_RUNTIME_INPUTS)


@pytest.mark.owned_runtime
def test_an_owned_runtime_test_reaches_no_credential_the_machine_holds(machine, isolated_process):
    for name, leaf in PRIVATE_DIRECTORIES.items():
        assert os.environ.get(name) == str(isolated_process.root / leaf)
    assert Path.home() == isolated_process.root / "home" and not list(Path.home().iterdir())
    assert not list((isolated_process.root / "config").iterdir())
    linked = {str(path.relative_to(isolated_process.root)) for leaf in ("data", "cache")
              for path in (isolated_process.root / leaf).rglob("*") if path.is_symlink()}
    assert linked == {"data/ai-transcribe/local", "cache/ai-transcribe/models"}
    assert os.environ.get("HF_HOME") is None and os.environ.get("HF_HUB_CACHE") == str(machine.paths.hub)
    for name in ("AI_TRANSCRIBE_OPENROUTER_API_KEY", "OPENROUTER_API_KEY", "PASSWORD_STORE_DIR", "AI_TRANSCRIBE_NO_FALLBACK"):
        assert os.environ.get(name) is None
    for name in KEY_STORE_COMMANDS:
        assert subprocess.run([name, "--version"], capture_output=True, timeout=30).returncode == 97
    assert keys.source("openrouter") is None
    with pytest.raises(keys.KeyUnavailable):
        keys.resolve("openrouter")
    with pytest.raises(NetworkRefused):
        socket.getaddrinfo("example.invalid", 443)
    isolated_process.refused.clear()


def test_any_other_test_reaches_nothing_of_the_machine(machine, isolated_process):
    assert not [name for name in os.environ if name.startswith("AI_TRANSCRIBE_SMOKE_")]
    assert os.environ.get("HF_HOME") is None and os.environ.get("HF_HUB_CACHE") is None
    assert not [path for leaf in PRIVATE_DIRECTORIES.values() for path in (isolated_process.root / leaf).iterdir()]
    with pytest.raises(LocalError):
        preflight("cpu", machine.model)
    assert keys.source("openrouter") is None
    with pytest.raises(keys.KeyUnavailable):
        keys.resolve("openrouter")


def test_only_the_hardware_smoke_test_and_the_tests_of_the_marker_are_owned_runtime(request):
    """Claims: nothing but those three tests runs with the machine's runtime in reach. The collected tests say
    which carry the marker; the source says where it is written, so a test this run did not collect counts too."""
    marked = {(item.path.name, item.originalname) for item in request.session.items
              if item.get_closest_marker("owned_runtime")}
    assert marked <= OWNED_RUNTIME_TESTS
    written = {path.relative_to(support.TESTS).as_posix(): path.read_text("utf-8").count("owned_runtime")
               for path in support.TESTS.rglob("*.py") if "owned_runtime" in path.read_text("utf-8")}
    assert set(written) == {"test_isolation.py", "publication/test_local_worker.py", "support/isolation.py"}
    assert written["publication/test_local_worker.py"] == 1
