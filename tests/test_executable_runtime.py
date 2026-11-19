import json
import os
from pathlib import Path

import pytest

from ai_transcribe.local.assets import LocalError, LocalPaths, file_digest
from ai_transcribe.cli import main
from ai_transcribe.local.executable import executable_status, register_executable, verify_executable


@pytest.fixture
def executable(tmp_path):
    path = tmp_path / "example-detector"
    path.write_text('#!/bin/sh\nprintf "example-detector 1\\n"\n')
    path.chmod(0o755)
    paths = LocalPaths(data=tmp_path / "data", cache=tmp_path / "cache", config=tmp_path / "config")
    return path, paths


def test_pin_version_digest_and_verify_each_use(executable, monkeypatch):
    path, paths = executable
    registered = register_executable("phonotope", path, paths=paths)
    assert registered.identity["sha256"] == file_digest(path)
    assert registered.identity["version"] == "example-detector 1"
    assert registered.verification["kind"] == "full-sha256"
    assert verify_executable("phonotope", paths=paths).verification["kind"] == "stat-matched-record"
    assert registered.run(["--version"]).stdout == b"example-detector 1\n"
    old = path.stat()
    path.write_text('#!/bin/sh\nprintf "example-detector 2\\n"\n')
    os.utime(path, ns=(old.st_atime_ns, old.st_mtime_ns))
    with pytest.raises(LocalError, match="executable-changed") as caught:
        registered.run(["--version"])
    assert "Re-register" in caught.value.recovery
    assert not executable_status(paths)[0]["verified"]
    replacement = register_executable("phonotope", path, paths=paths)
    assert replacement.identity["sha256"] != registered.identity["sha256"]
    with pytest.raises(LocalError, match="executable-changed"):
        registered.run([])


def test_rehash_force_and_stat_invalidation(executable):
    path, paths = executable
    registered = register_executable("phonotope", path, paths=paths)
    path.chmod(0o750)
    assert verify_executable("phonotope", paths=paths).verification["kind"] == "full-sha256"
    assert verify_executable("phonotope", paths=paths, force=True).verification["kind"] == "full-sha256"
    path.unlink()
    with pytest.raises(LocalError, match="executable-changed"):
        registered.run([])


def test_registration_refuses_relative_nonexecutable_and_failed_version(executable):
    path, paths = executable
    for invalid in (Path("relative"), path.parent):
        with pytest.raises(LocalError, match="executable-invalid"):
            register_executable("phonotope", invalid, paths=paths)
    path.chmod(0o644)
    with pytest.raises(LocalError, match="executable-invalid"):
        register_executable("phonotope", path, paths=paths)
    path.chmod(0o755)
    path.write_text("#!/bin/sh\nexit 1\n")
    with pytest.raises(LocalError, match="executable-invalid"):
        register_executable("phonotope", path, paths=paths)
    assert not (paths.executables / "phonotope.json").exists()


def test_symlink_retarget_and_registration_tampering_are_refused(executable):
    path, paths = executable
    register_executable("phonotope", path, paths=paths)
    moved = path.with_name("replacement")
    path.rename(moved)
    path.symlink_to(moved)
    with pytest.raises(LocalError, match="executable-changed"):
        verify_executable("phonotope", paths=paths)
    record_path = paths.executables / "phonotope.json"
    identity = json.loads(record_path.read_text())
    identity["version"] = "modified"
    record_path.write_text(json.dumps(identity))
    with pytest.raises(LocalError, match="executable-changed"):
        verify_executable("phonotope", paths=paths)


def test_cli_registration_and_status(executable, monkeypatch, capsys):
    path, paths = executable
    monkeypatch.setattr("ai_transcribe.local.cli.LocalPaths", lambda: paths)
    assert main(["local", "runtime", "register", "phonotope", str(path)]) == 0
    assert json.loads(capsys.readouterr().out)["kind"] == "pinned-executable"
    assert main(["local", "runtime", "status", "--verify"]) == 0
    status = json.loads(capsys.readouterr().out)["executables"][0]
    assert status["verified"] and status["verification"]["kind"] == "full-sha256"


def test_failed_execution_still_verifies_executable_after_exit(executable):
    path, paths = executable
    path.write_text('#!/bin/sh\nif [ "$1" = "--version" ]; then printf "example 1\\n"; exit 0; fi\n'
                    'printf "changed" > "$0"\nexit 1\n')
    registered = register_executable("phonotope", path, paths=paths)
    with pytest.raises(LocalError, match="executable-changed"):
        registered.run([])
