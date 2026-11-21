"""The public stores select one XDG root and preserve the old path at cutover."""
import os

import pytest

from depose import _durability, dictation, dictionary, everyday, keys, settings
from depose.jobs import default_job_directory
from depose.local.assets import LocalPaths
from depose.pipeline import usage


def test_new_and_legacy_roots_share_the_public_defaults(isolated_process):
    root = isolated_process.root
    assert settings.config_path() == (root / "config" / "depose" / "config.toml", False)
    defaults = {
        "config": (settings.settings_path, dictionary.dictionary_path, lambda: LocalPaths().names),
        "data": (everyday.transcripts_directory, keys.registry_path, dictation._token_path),
        "state": (default_job_directory, usage._directory),
        "cache": (lambda: LocalPaths().models,),
    }
    for home, lookups in defaults.items():
        parent = root / home
        new, old = parent / "depose", parent / "ai-transcribe"
        canonical = [read() for read in lookups]
        assert all(path.is_relative_to(new) for path in canonical), canonical
        assert not list(parent.iterdir())
        old.mkdir()
        paths = [read() for read in lookups]
        assert paths == [old / path.relative_to(new) for path in canonical]
        assert not new.exists()

        old.rename(new)
        old.symlink_to(new.name)
        assert [read() for read in lookups] == canonical
        fd = _durability.open_directory(old)
        os.close(fd)
        assert not list(new.iterdir())

        old.unlink()
        new.rename(old)
        new.symlink_to(old.name)
        assert [read() for read in lookups] == paths
        fd = _durability.open_directory(new)
        os.close(fd)
        assert not list(old.iterdir())


def test_conflicting_roots_refuse_and_an_arbitrary_link_stays_forbidden(isolated_process):
    parent = isolated_process.root / "state"
    old, new = parent / "ai-transcribe", parent / "depose"
    old.mkdir()
    new.mkdir()
    original = {old: b"old receipt", new: b"new receipt"}
    for directory, value in original.items():
        (directory / "usage.jsonl").write_bytes(value)
    with pytest.raises(OSError, match="XDG_STATE_HOME"):
        with usage.read_ledger():
            pytest.fail("selected one of two independent ledgers")
    assert {directory: (directory / "usage.jsonl").read_bytes() for directory in original} == original
    outside = parent / "elsewhere"
    outside.mkdir()
    (outside / "link").symlink_to(new)
    with pytest.raises(OSError):
        _durability.open_directory(outside / "link")
