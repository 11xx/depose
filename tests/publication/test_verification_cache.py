from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from ai_transcribe.local import assets, snapshot as snapshots
from ai_transcribe.local.assets import LocalError, LocalPaths, digest, read_json, write_json
from ai_transcribe.local.models import fetch_model, verify_manifest, verify_model
from ai_transcribe.local.runtime import install_runtime, verify_runtime
from ai_transcribe.provider import ProviderPolicy, provider_list
from ai_transcribe.resolution import resolve_plan
from support.hf_snapshot import register
from support.local_assets import FakeFetcher, REPO, REVISION, fake_installer
import support
from ai_transcribe.setups import resolve


def records(paths):
    return {read_json(path)["identity"]["kind"]: path for path in paths.verifications.glob("*.json")}


def child(code, *args):
    env = {**os.environ, "PYTHONPATH": str(support.REPOSITORY / "src")}
    return subprocess.Popen([sys.executable, "-B", "-c", code, *map(str, args)],
                            env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)


def completed(process, timeout):
    stdout, stderr = process.communicate(timeout=timeout)
    assert process.returncode == 0, stderr
    return json.loads(stdout)


@pytest.mark.parametrize("asset", ["runtime", "owned-model", "borrowed-hf-snapshot"])
@pytest.mark.parametrize("field", assets.STAT_FIELDS)
def test_every_entry_stat_field_invalidates_persistent_record(paths, snapshot, monkeypatch, asset, field):
    if asset == "borrowed-hf-snapshot":
        paths, *_ = snapshot
        model = register(snapshot)
        observe = lambda: verify_model(model["manifest_digest"], paths=paths, force=False)
        module = snapshots
    elif asset == "runtime":
        install_runtime("cpu", paths=paths, installer=fake_installer)
        observe = lambda: verify_runtime("cpu", paths=paths)
        module = assets
    else:
        model = fetch_model(REPO, REVISION, paths=paths, fetcher=FakeFetcher())
        observe = lambda: verify_model(model["manifest_digest"], paths=paths, force=False)
        module = assets
    before = observe()["verification"]
    stamp_name = "_snapshot_stamp" if asset == "borrowed-hf-snapshot" else "_inventory_stamp"
    original_stamp = getattr(module, stamp_name)

    def changed(*args):
        stamp = original_stamp(*args)
        facts = stamp["entries"] if isinstance(stamp, dict) else stamp
        index = assets.STAT_FIELDS.index(field)
        facts[-1][index] = facts[-1][index] + (".changed" if index == 0 else 1)
        return stamp

    monkeypatch.setattr(module, stamp_name, changed)
    calls = []
    original_digest = module.file_digest

    def hashed(path):
        calls.append(path)
        return original_digest(path)

    monkeypatch.setattr(module, "file_digest", hashed)
    after = observe()["verification"]
    assert calls and after["kind"] == "full-sha256"
    assert after["hashed_at"] >= before["hashed_at"]
    assert observe()["verification"]["kind"] == "stat-matched-record"
    record = read_json(records(paths)[asset])
    args = (Path(record["identity"]["root"]), paths.hub) if asset == "borrowed-hf-snapshot" else (
        Path(record["identity"]["root"]),)
    stamp = changed(*args)
    assert record["stat_facts"]["entries"] == (stamp["entries"] if isinstance(stamp, dict) else stamp)


@pytest.mark.parametrize("field", assets.STAT_FIELDS)
def test_every_resolved_blob_stat_field_invalidates_record(snapshot, monkeypatch, field):
    paths, *_ = snapshot
    model = register(snapshot)
    original_stamp = snapshots._snapshot_stamp

    def changed(root, hub):
        facts = original_stamp(root, hub)
        index = assets.STAT_FIELDS.index(field)
        facts["blobs"][0][index] += ".changed" if index == 0 else 1
        return facts

    monkeypatch.setattr(snapshots, "_snapshot_stamp", changed)
    calls = []
    original_digest = snapshots.file_digest
    monkeypatch.setattr(snapshots, "file_digest", lambda path: (calls.append(path), original_digest(path))[1])
    after = verify_model(model["manifest_digest"], paths=paths, force=False)["verification"]
    assert len(calls) == len(model["manifest"]["files"])
    assert after["kind"] == "full-sha256"
    assert verify_model(model["manifest_digest"], paths=paths, force=False)["verification"]["kind"] == "stat-matched-record"


@pytest.mark.parametrize("asset", ["runtime", "owned-model", "borrowed-hf-snapshot"])
def test_fresh_process_reuses_record_without_hashing_asset_bytes(paths, snapshot, command_timeout, asset):
    if asset == "borrowed-hf-snapshot":
        paths, *_ = snapshot
        model = register(snapshot)
    elif asset == "runtime":
        install_runtime("cpu", paths=paths, installer=fake_installer)
    else:
        model = fetch_model(REPO, REVISION, paths=paths, fetcher=FakeFetcher())
    record = read_json(records(paths)[asset])
    code = """
import json, sys
from pathlib import Path
from ai_transcribe.local import assets, snapshot
from ai_transcribe.local.models import verify_model
from ai_transcribe.local.runtime import verify_runtime
kind, data, cache, config, hub, selector = sys.argv[1:]
paths = assets.LocalPaths(data=Path(data), cache=Path(cache), config=Path(config), hub=Path(hub))
def forbidden(path):
    raise AssertionError('unchanged inventory was hashed')
assets.file_digest = snapshot.file_digest = forbidden
value = verify_runtime('cpu', paths=paths) if kind == 'runtime' else verify_model(selector, paths=paths, force=False)
print(json.dumps(value['verification']))
"""
    observation = completed(child(code, asset, paths.data, paths.cache, paths.config, paths.hub,
                                  "" if asset == "runtime" else model["manifest_digest"]), command_timeout)
    assert observation["kind"] == "stat-matched-record"
    assert observation["hashed_at"] == record["hashed_at"] <= observation["observed_at"]


@pytest.mark.parametrize("asset", ["runtime", "owned-model", "borrowed-hf-snapshot"])
def test_cache_directory_aliases_share_parent_and_worker_records(paths, snapshot, tmp_path, monkeypatch, asset):
    if asset == "borrowed-hf-snapshot":
        paths, *_ = snapshot
        model = register(snapshot)
        original = paths.hub
    elif asset == "runtime":
        installed = install_runtime("cpu", paths=paths, installer=fake_installer)
        original = paths.data
    else:
        model = fetch_model(REPO, REVISION, paths=paths, fetcher=FakeFetcher())
        original = paths.cache
    alias = tmp_path / "cache-alias"
    alias.symlink_to(original, target_is_directory=True)
    aliased = LocalPaths(data=alias if asset == "runtime" else paths.data,
                         cache=alias if asset == "owned-model" else paths.cache,
                         config=paths.config, hub=alias if asset == "borrowed-hf-snapshot" else paths.hub)
    before = read_json(records(paths)[asset])
    monkeypatch.setattr(assets, "file_digest", lambda *args: pytest.fail("alias caused inventory hashing"))
    monkeypatch.setattr(snapshots, "file_digest", lambda *args: pytest.fail("alias caused blob hashing"))
    if asset == "runtime":
        observation = verify_runtime("cpu", paths=aliased)["verification"]
        assert before["identity"]["root"] == str(Path(installed["path"]).resolve())
    else:
        observation = verify_model(model["manifest_digest"], paths=aliased, force=False)["verification"]
        if asset == "borrowed-hf-snapshot":
            root, worker_observation = snapshots.verify_snapshot(model["manifest"], aliased.hub.resolve(),
                model["manifest_digest"], use_cache=True, verification_dir=aliased.verifications)
            assert root == Path(model["path"]).resolve()
        else:
            worker_observation = verify_manifest(Path(model["path"]).resolve(), model["manifest"],
                model["manifest_digest"], use_cache=True, verification_dir=aliased.verifications)
        assert worker_observation["kind"] == "stat-matched-record"
        assert worker_observation["hashed_at"] == before["hashed_at"]
    assert observation["kind"] == "stat-matched-record"
    assert observation["hashed_at"] == before["hashed_at"]
    assert len(list(paths.verifications.glob("*.json"))) == 1


@pytest.mark.parametrize("damage", ["missing", "invalid-json", "schema", "checksum", "inventory",
                                   "timestamp", "missing-facts", "stat-type", "unreadable"])
@pytest.mark.parametrize("asset", ["runtime", "owned-model", "borrowed-hf-snapshot"])
def test_unusable_records_rehash_and_repair(paths, snapshot, monkeypatch, damage, asset):
    if asset == "borrowed-hf-snapshot":
        paths, *_ = snapshot
        model = register(snapshot)
        module = snapshots
        observe = lambda: verify_model(model["manifest_digest"], paths=paths, force=False)
    elif asset == "runtime":
        install_runtime("cpu", paths=paths, installer=fake_installer)
        module = assets
        observe = lambda: verify_runtime("cpu", paths=paths)
    else:
        model = fetch_model(REPO, REVISION, paths=paths, fetcher=FakeFetcher())
        module = assets
        observe = lambda: verify_model(model["manifest_digest"], paths=paths, force=False)
    path = records(paths)[asset]
    record = read_json(path)
    if damage == "missing":
        path.unlink()
    elif damage == "invalid-json":
        path.write_text('{"schema":')
    elif damage == "unreadable":
        original_read = assets.read_json
        def unreadable(source):
            if source == path:
                raise PermissionError
            return original_read(source)
        monkeypatch.setattr(assets, "read_json", unreadable)
    else:
        record.pop("record_digest")
        if damage == "schema":
            record["schema"] = "unsupported/1"
        elif damage == "inventory":
            record["inventory_digest"] = "0" * 64
        elif damage == "timestamp":
            record["hashed_at"] = "unknown"
        elif damage == "missing-facts":
            record.pop("stat_facts")
        elif damage == "stat-type":
            record["stat_facts"]["entries"][0][1] = str(record["stat_facts"]["entries"][0][1])
        record["record_digest"] = "0" * 64 if damage == "checksum" else digest(record)
        write_json(path, record)
    calls = []
    original_digest = module.file_digest
    monkeypatch.setattr(module, "file_digest", lambda path: (calls.append(path), original_digest(path))[1])
    assert observe()["verification"]["kind"] == "full-sha256"
    assert calls
    repaired = read_json(path)
    checksum = repaired.pop("record_digest")
    assert checksum == digest(repaired)
    assert repaired["schema"] == assets.VERIFICATION_SCHEMA
    assert repaired["stat_facts"]["entries"]
    assert repaired["inventory_digest"]
    if asset == "borrowed-hf-snapshot":
        assert repaired["stat_facts"]["blobs"]
    if damage != "unreadable":
        assert observe()["verification"]["kind"] == "stat-matched-record"


@pytest.mark.parametrize("force", [False, True])
def test_concurrent_process_writers_publish_complete_records(tmp_path, command_timeout, force):
    root, verification_dir = tmp_path / "asset", tmp_path / "data/local/verification"
    root.mkdir()
    (root / "weights.bin").write_bytes(b"example weights")
    inventory = assets.inventory(root)
    request = tmp_path / "inventory.json"
    write_json(request, {"files": inventory})
    code = """
import json, sys, time
from pathlib import Path
from ai_transcribe.local.assets import verify_files, read_json
root, directory, request, ready, gate, force = map(Path, sys.argv[1:7])
ready.touch()
deadline = time.monotonic() + float(sys.argv[7])
while not gate.exists():
    assert time.monotonic() < deadline
    time.sleep(.01)
value = verify_files(root, read_json(request)['files'], use_cache=str(force) != 'True', verification_dir=directory)
print(json.dumps(value))
"""
    gate = tmp_path / "go"
    processes = [child(code, root, verification_dir, request, tmp_path / f"ready-{i}", gate, force, command_timeout)
                 for i in range(6)]
    try:
        deadline = time.monotonic() + command_timeout
        while len(list(tmp_path.glob("ready-*"))) < len(processes):
            assert time.monotonic() < deadline
            time.sleep(.01)
        gate.touch()
        while any(process.poll() is None for process in processes):
            for path in verification_dir.glob("*.json"):
                try:
                    record = read_json(path)
                except FileNotFoundError:
                    continue
                checksum = record.pop("record_digest")
                assert checksum == digest(record)
            assert time.monotonic() < deadline
            time.sleep(.001)
        observations = [completed(process, command_timeout) for process in processes]
    finally:
        for process in processes:
            if process.poll() is None:
                process.kill()
                process.wait()
    assert sum(row["kind"] == "full-sha256" for row in observations) == (6 if force else 1)
    if not force:
        assert len({row["hashed_at"] for row in observations}) == 1
    path, = verification_dir.glob("*.json")
    record = read_json(path)
    assert record["inventory_digest"] == digest(inventory)
    assert record["stat_facts"]["entries"] == assets._inventory_stamp(root)
    assert not list(verification_dir.glob(".verification-*"))
    assert assets.verify_files(root, inventory, use_cache=True, verification_dir=verification_dir)["kind"] == "stat-matched-record"


def test_failed_atomic_publication_leaves_no_success_or_partial_record(paths, monkeypatch):
    model = fetch_model(REPO, REVISION, paths=paths, fetcher=FakeFetcher())
    path = records(paths)["owned-model"]
    def failed(*args):
        raise OSError("example write failure")
    monkeypatch.setattr(assets.os, "replace", failed)
    with pytest.raises(LocalError, match="write failure"):
        verify_model(model["manifest_digest"], paths=paths)
    assert not path.exists()
    assert not list(paths.verifications.glob(".verification-*"))


def test_cloud_first_plan_and_provider_listing_reuse_persistent_assets(paths, monkeypatch):
    install_runtime("cpu", paths=paths, installer=fake_installer)
    fetch_model(REPO, REVISION, paths=paths, fetcher=FakeFetcher(), name="large-v3")
    policy = ProviderPolicy(resolve(), paths=paths, credentials={"openai": True}, as_of="2026-10-05")
    monkeypatch.setattr(assets, "file_digest", lambda *args: pytest.fail("unchanged inventory was hashed"))
    listed = provider_list(policy=policy)
    planned = resolve_plan(policy.with_values({"routing.prefer": "cloud"}), 1)
    assert any(row["eligible"] and row["backend"] == "local" for row in listed.data["routes"])
    assert any(row["route"]["backend"] == "local" for row in planned.data["routes"])
