import os
import shutil
import subprocess
from pathlib import Path

import pytest
import zstandard as zstd

from ai_transcribe import _archive as archive, _durability as disk
from ai_transcribe.domain import EvidenceManifest, Sha256
from ai_transcribe.evidence import verify_bundle
from support.evidence import bundle, writer


def test_archival_marker_preserves_literal_zstd_frames(tmp_path):
    raw = zstd.ZstdCompressor().compress(b'Example payload')
    path = tmp_path / 'response.bin'
    path.write_bytes(raw)
    assert archive.read_bytes(path) == raw
    path.write_bytes(archive.PREFIX + raw)
    assert archive.read_bytes(path) == b'Example payload'


def test_compression_roundtrip_and_standard_inspection(tmp_path, command_timeout):
    directory = tmp_path / 'bundle'
    manifest = bundle(directory)
    original = archive.read_bytes(directory / 'manifest.json')
    archive.compress_bundle(directory)
    assert archive.read_bytes(directory / 'manifest.json') == original
    assert verify_bundle(directory) == ()
    assert EvidenceManifest.from_bytes(original) == manifest
    assert archive.read_bytes(directory / manifest.files[0].path) == b' audio\x00\xff\n'
    assert not list(tmp_path.glob('*.partial'))
    archive.compress_bundle(directory)
    if shutil.which('zstd'):
        assert subprocess.run(['zstd', '-dc', str(directory / 'manifest.json')],
                              capture_output=True, check=True, timeout=command_timeout).stdout == original


def test_level_three_members_remain_readable_with_level_eleven_writer(tmp_path, monkeypatch):
    directory = tmp_path / "historical"
    with monkeypatch.context() as patch:
        patch.setattr(archive, "LEVEL", 3)
        manifest = bundle(directory)
    physical = {a.path: (directory / a.path).read_bytes() for group in ("files", "records", "projections")
                for a in getattr(manifest, group)}
    assert any(body.startswith(archive.PREFIX) for body in physical.values())
    archive.compress_bundle(directory)
    assert archive.read_bytes(directory / "manifest.json") == manifest.to_bytes()
    assert verify_bundle(directory) == ()
    assert all((directory / path).read_bytes() == body for path, body in physical.items())


@pytest.mark.parametrize('damage', ['truncated', 'checksum', 'trailing', 'logical'])
def test_corrupt_compressed_members_fail_verification(tmp_path, damage):
    directory = tmp_path / 'bundle'
    bundle(directory)
    archive.compress_bundle(directory)
    path = next((directory / 'records').iterdir())
    stored = path.read_bytes()
    assert stored.startswith(archive.PREFIX)
    if damage == 'truncated':
        stored = stored[:-1]
    elif damage == 'checksum':
        stored = stored[:-1] + bytes([stored[-1] ^ 1])
    elif damage == 'trailing':
        stored += b'garbage'
    else:
        stored = archive.PREFIX + zstd.ZstdCompressor(write_checksum=True).compress(b'{}')
    path.write_bytes(stored)
    assert verify_bundle(directory)


def test_compression_interrupt_is_valid_and_retryable(tmp_path, monkeypatch):
    directory = tmp_path / 'bundle'
    with monkeypatch.context() as patch:
        patch.setattr(archive, "compress_closure", lambda *args: None)
        manifest = bundle(directory)
    original = archive.read_bytes(directory / 'manifest.json')
    real_replace = os.replace
    calls = []
    def interrupt(*args, **kwargs):
        if calls:
            raise OSError('Example interrupted publication')
        calls.append(args)
        return real_replace(*args, **kwargs)
    monkeypatch.setattr(archive.os, 'replace', interrupt)
    with pytest.raises(OSError):
        archive.compress_bundle(directory)
    assert verify_bundle(directory) == ()
    assert archive.read_bytes(directory / 'manifest.json') == original
    assert len(calls) == 1
    assert not list(tmp_path.glob('*.partial'))
    monkeypatch.setattr(archive.os, 'replace', real_replace)
    archive.compress_bundle(directory)
    assert verify_bundle(directory) == ()
    assert archive.read_bytes(directory / 'manifest.json') == manifest.to_bytes()


@pytest.mark.parametrize("failure", ["before", "after-member"])
def test_successful_compression_retry_removes_deferral_diagnostic(tmp_path, monkeypatch, failure):
    directory = tmp_path / "bundle"
    report = tmp_path / "bundle.compression.json"
    def interrupted(parent, root, manifest):
        if failure == "after-member":
            folder = os.open("records", disk._DIRECTORY_FLAGS, dir_fd=root)
            try:
                archive.compress_member(parent, folder, Path(manifest.records[0].path).name)
            finally:
                os.close(folder)
        raise OSError("Example compression interruption")
    with monkeypatch.context() as patch:
        patch.setattr(archive, "compress_closure", interrupted)
        manifest = bundle(directory)
        diagnostic = report.read_bytes()
        assert verify_bundle(directory) == ()
        with pytest.raises(OSError, match="Example compression interruption"):
            archive.compress_bundle(directory)
        assert report.read_bytes() == diagnostic
    archive.compress_bundle(directory)
    assert not report.exists()
    assert verify_bundle(directory) == ()
    assert archive.read_bytes(directory / "manifest.json") == manifest.to_bytes()
    archive.compress_bundle(directory)
    assert not report.exists()


def test_incompressible_media_and_useful_tracks(tmp_path):
    with writer(tmp_path / 'bundle') as output:
        media = output.add_bytes(b'Example media' * 1000, extension='ogg', role='retained-audio')
        random = output.add_bytes(os.urandom(4096), extension='bin', role='http-response-body')
        track = output.add_bytes(b'\0' * 100000, extension='bin', role='phonotope-track')
        output.finish()
    archive.compress_bundle(output.directory)
    assert not (output.directory / media.path).read_bytes().startswith(archive.PREFIX)
    assert not (output.directory / random.path).read_bytes().startswith(archive.PREFIX)
    assert (output.directory / track.path).read_bytes().startswith(archive.PREFIX)
    assert Sha256.of(archive.read_bytes(output.directory / track.path)) == Sha256.of(b'\0' * 100000)
    assert verify_bundle(output.directory) == ()


def test_archival_reader_rejects_symlink_and_logical_overrun(tmp_path):
    path = tmp_path / 'record.json'
    path.write_bytes(archive.PREFIX + zstd.ZstdCompressor().compress(b'x' * 10000))
    folder = disk.open_directory(tmp_path)
    try:
        with pytest.raises(OSError):
            archive.read_regular(folder, path.name, limit=100)
    finally:
        os.close(folder)
    link = tmp_path / 'alias.json'
    link.symlink_to(path)
    with pytest.raises(OSError):
        archive.read_bytes(link)


def test_cli_read_and_verify_read_both_storage_forms(tmp_path, capsys, monkeypatch):
    from ai_transcribe.cli import main

    directory = tmp_path / 'bundle'
    with monkeypatch.context() as patch:
        patch.setattr(archive, 'compress_closure', lambda *args: None)
        manifest = bundle(directory)
    for compress in (False, True):
        if compress:
            archive.compress_bundle(directory)
        assert main(['evidence', 'read', str(directory), 'manifest.json']) == 0
        assert capsys.readouterr().out.encode() == manifest.to_bytes()
        path = manifest.records[0].path
        assert main(['evidence', 'read', str(directory), path]) == 0
        assert capsys.readouterr().out.encode() == archive.read_bytes(directory / path)
        assert main(['evidence', 'verify', str(directory)]) == 0
        assert capsys.readouterr().out == 'Bundle verified\n'
        assert main(['evidence', 'read', str(directory), '../outside.json']) == 2
        captured = capsys.readouterr()
        assert not captured.out and captured.err
    (directory / manifest.records[0].path).write_bytes(b'corrupt')
    assert main(['evidence', 'read', str(directory), 'manifest.json']) == 1
    assert not capsys.readouterr().out


def test_historical_cloud_input_artifacts_remain_valid(tmp_path, monkeypatch):
    directory = tmp_path / 'bundle'
    with monkeypatch.context() as patch:
        patch.setattr(archive, 'compress_closure', lambda *args: None)
        with writer(directory) as output:
            upload = output.add_bytes(b'Example historical upload', extension='ogg', role='cloud-input')
            manifest = output.finish()
    assert verify_bundle(directory) == ()
    archive.compress_bundle(directory)
    assert verify_bundle(directory) == ()
    assert archive.read_bytes(directory / upload.path) == b'Example historical upload'
    assert EvidenceManifest.from_bytes(archive.read_bytes(directory / 'manifest.json')) == manifest


def test_readers_accept_symlinked_ancestors_and_refuse_final_symlink(tmp_path):
    real = tmp_path / "real"
    real.mkdir()
    alias = tmp_path / "alias"
    alias.symlink_to(real, target_is_directory=True)
    path = real / "evidence.json"
    path.write_bytes(archive.PREFIX + zstd.ZstdCompressor().compress(b"Example bytes"))
    assert archive.read_bytes(alias / path.name) == b"Example bytes"
    with archive.open_reader(alias / path.name) as reader:
        assert reader.read() == b"Example bytes"
    final = real / "member.json"
    final.symlink_to(path)
    with pytest.raises(OSError):
        archive.read_bytes(alias / final.name)


@pytest.mark.parametrize("storage", ["literal", "known", "unknown"])
def test_manifest_cap_applies_to_all_consumers(tmp_path, monkeypatch, storage):
    from ai_transcribe.cli import main
    from ai_transcribe.convert import read_projection
    from ai_transcribe.everyday import _records
    from ai_transcribe.domain import ProviderFailure

    directory = tmp_path / "bundle"
    bundle(directory)
    body = archive.read_bytes(directory / "manifest.json") + b" " * 4096
    monkeypatch.setattr(archive, "MANIFEST_MAX_BYTES", 2048)
    if storage != "literal":
        body = archive.PREFIX + zstd.ZstdCompressor(write_content_size=storage == "known").compress(body)
    (directory / "manifest.json").write_bytes(body)
    with pytest.raises(OSError):
        archive.read_bytes(directory / "manifest.json")
    assert verify_bundle(directory)
    with pytest.raises(OSError):
        _records(directory)
    with pytest.raises(ProviderFailure):
        read_projection(directory)
    assert main(["evidence", "verify", str(directory)]) == 1


@pytest.mark.parametrize("content_size", [True, False])
def test_manifest_cap_boundary_preserves_valid_bytes(tmp_path, monkeypatch, content_size):
    data = b"Example" * 100
    monkeypatch.setattr(archive, "MANIFEST_MAX_BYTES", 1024)
    path = tmp_path / "manifest.json"
    path.write_bytes(archive.PREFIX + zstd.ZstdCompressor(write_content_size=content_size).compress(data))
    assert archive.read_bytes(path) == data


@pytest.mark.parametrize("extension", [
    ".aac", ".aiff", ".alac", ".caf", ".flac", ".m4a", ".mka", ".mkv",
    ".mov", ".mp3", ".mp4", ".oga", ".ogg", ".opus", ".wav", ".webm",
])
def test_media_allowlist_keeps_each_extension_literal(tmp_path, extension):
    directory = tmp_path / "bundle"
    data = b"Example media" * 1000
    with writer(directory) as output:
        reference = output.add_bytes(data, extension=extension[1:], role="retained-audio")
        output.finish()
    assert (directory / reference.path).read_bytes() == data


def test_manifest_reader_distinguishes_storage_window_and_logical_limits(tmp_path, monkeypatch):
    from ai_transcribe import _archive as archive

    limit = 1024
    monkeypatch.setattr(archive, "MANIFEST_MAX_BYTES", limit)
    path = tmp_path / "manifest.json"
    literal = b"x" * limit
    for body in (literal, archive.PREFIX + zstd.ZstdCompressor().compress(literal)):
        path.write_bytes(body)
        try:
            restored = archive.read_bytes(path)
        except OSError as error:
            pytest.fail(f"A manifest at the exact logical limit was refused: {error}")
        assert restored == literal

    window = zstd.ZstdCompressor().compress(literal + b"x")
    params = zstd.get_frame_parameters(window)
    assert params.window_size > limit and params.content_size == limit + 1
    sized = zstd.ZstdCompressor(compression_params=zstd.ZstdCompressionParameters.from_level(1, window_log=10))
    oversized = sized.compress(b"x" * (2 * limit))
    params = zstd.get_frame_parameters(oversized)
    assert params.window_size <= limit and params.content_size > limit
    decoder = zstd.ZstdDecompressor
    calls = []

    def observed_decoder():
        calls.append(True)
        return decoder()

    for frame, message in (
        (window, "Manifest exceeds decompression window limit"),
        (oversized, "Manifest exceeds logical size limit"),
        (b"not a compressed frame", "Invalid or oversized compressed manifest"),
        (b"x" * (limit + 1024 * 1024), "Invalid or oversized compressed manifest"),
        (b"x" * (limit + 1024 * 1024 + 1), "Manifest exceeds stored size limit"),
    ):
        path.write_bytes(archive.PREFIX + frame)
        with monkeypatch.context() as patch, pytest.raises((OSError, UnboundLocalError)) as caught:
            patch.setattr(zstd, "ZstdDecompressor", observed_decoder)
            archive.read_bytes(path)
        assert type(caught.value) is OSError and str(caught.value) == message
    assert calls == []


def test_compress_member_refuses_replacement_races_and_keeps_exact_threshold(tmp_path, monkeypatch):
    import random

    from ai_transcribe import _archive as archive, _durability

    def member(name, body):
        path = tmp_path / name
        path.write_bytes(body)
        return path

    stationary = member("eligible.txt", b"evidence recorded\n" * 200)
    incompressible = member("large.bin", random.Random(0).randbytes(2048))
    noisy = incompressible.read_bytes()
    racing = member("racing.txt", b"unchanged logical bytes\n" * 100)
    previous = racing.read_bytes()
    replacement = member("replacement.txt", previous)
    descriptor = _durability.open_directory(tmp_path)
    original_encoder = zstd.ZstdCompressor

    try:
        assert archive.compress_member(descriptor, descriptor, stationary.name) is True
        assert stationary.read_bytes().startswith(archive.PREFIX)
        logical = archive.read_bytes(stationary)
        assert logical == b"evidence recorded\n" * 200

        with monkeypatch.context() as patch:
            def forbid_encoder(*args, **kwargs):
                assert False, "A retained checksummed frame must not be encoded again"
            patch.setattr(zstd, "ZstdCompressor", forbid_encoder)
            assert archive.compress_member(descriptor, descriptor, stationary.name) is False

        assert archive.compress_member(descriptor, descriptor, incompressible.name) is False
        assert incompressible.read_bytes() == noisy

        publish = _durability.publish_chunks
        with monkeypatch.context() as patch:
            def changed(*args, **kwargs):
                receipt = publish(*args, **kwargs)
                replacement.replace(racing)
                return receipt
            patch.setattr(_durability, "publish_chunks", changed)
            with pytest.raises(OSError, match="Artifact changed during compression"):
                archive.compress_member(descriptor, descriptor, racing.name)
        assert racing.read_bytes() == previous
        assert not list(tmp_path.glob(".archive-*.partial"))

        for length in (200, 400, 800, 1600):
            noise = random.Random(12).randbytes(length)
            for count in range(max(0, int(length * .95) - 100), int(length * .95)):
                body = noise[:count] + b"\0" * (length - count)
                encoder = original_encoder(level=archive.LEVEL, write_checksum=True).compressobj(size=len(body))
                encoded = archive.PREFIX + encoder.compress(body) + encoder.flush()
                if len(encoded) * 20 == len(body) * 19:
                    exact = body
                    break
            else:
                continue
            break
        else:
            pytest.fail("No exact five-percent comparison frame within the supported local codec")
        threshold = member("threshold.txt", exact)
        assert archive.compress_member(descriptor, descriptor, threshold.name) is True
        assert archive.read_bytes(threshold) == exact
    finally:
        os.close(descriptor)


def test_compress_closure_checks_both_boundaries_and_obeys_manifest_inventory(tmp_path, monkeypatch):
    from ai_transcribe import _archive as archive, _durability
    from dataclasses import replace
    from ai_transcribe.domain import Artifact, ErrorCode, ProviderFailure

    def observe(name, *, damage=None):
        directory = tmp_path / name
        seeded = bundle(directory)
        retained = b"closed text artifact"
        digest = Sha256.of(retained)
        logical = f"files/sha256-{digest}.txt"
        (directory / logical).write_bytes(retained)
        seeded = replace(seeded, files=(*seeded.files, Artifact(logical, digest, len(retained), "text")))
        (directory / "manifest.json").write_bytes(seeded.to_bytes())
        observed = []
        canonical = seeded.records[0].path
        if damage == "before":
            (directory / canonical).write_bytes(b"invalid canonical record")

        def compression(parent, member_folder, member):
            observed.append(member)
            if damage == "after" and member == Path(canonical).name:
                (directory / canonical).write_bytes(b"invalid encoded record")
            return False

        parent = _durability.open_directory(tmp_path)
        root = archive.open_bundle(directory)
        try:
            with monkeypatch.context() as patch:
                patch.setattr(archive, "compress_member", compression)
                if damage is not None:
                    with pytest.raises(ProviderFailure) as refused:
                        archive.compress_closure(parent, root, seeded)
                    assert refused.value.problem.code is ErrorCode.BUNDLE_INVALID
                else:
                    archive.compress_closure(parent, root, seeded)
        finally:
            os.close(root)
            os.close(parent)
        expected = [Path(logical).name, *(Path(item.path).name for item in (*seeded.records, *seeded.projections)),
                    "manifest.json"]
        assert observed == ([] if damage == "before" else expected)

    observe("verified")
    observe("wrong-before", damage="before")
    observe("wrong-after", damage="after")


def test_logical_chunks_enforces_prefix_length_and_qualifies_compressed_ending():
    from io import BytesIO
    from types import SimpleNamespace

    from ai_transcribe import _archive

    plain = b"exact bytes"
    assert b"".join(_archive.logical_chunks(BytesIO(plain), limit=len(plain))) == plain
    with pytest.raises(OSError, match="exceeds logical byte limit"):
        tuple(_archive.logical_chunks(BytesIO(plain), limit=len(plain) - 1))

    compressed = _archive.zstd.ZstdCompressor().compress(plain)

    def stream(parts):
        return SimpleNamespace(read=lambda _: next(parts, b""))

    assert b"".join(_archive.logical_chunks(stream(iter((_archive.PREFIX, compressed))), limit=len(plain))) == plain
    for parts, message in (
        ((_archive.PREFIX, compressed, b"trailing"), "Trailing compressed artifact bytes"),
        ((_archive.PREFIX, compressed[:-1]), "Truncated compressed artifact"),
        ((_archive.PREFIX, b"not a zstd frame"), "Invalid compressed artifact"),
    ):
        with pytest.raises(OSError, match=message):
            tuple(_archive.logical_chunks(stream(iter(parts))))


def test_regular_archive_descriptor_refuses_directory_member(tmp_path):
    import os
    from contextlib import suppress

    from ai_transcribe import _durability

    (tmp_path / "not-a-file").mkdir()
    (tmp_path / "member").write_bytes(b"data")
    parent = _durability.open_directory(tmp_path)
    try:
        with os.fdopen(_durability.open_regular(parent, "member"), "rb") as handle:
            assert handle.read() == b"data"
        try:
            unexpected = _durability.open_regular(parent, "not-a-file")
        except OSError as error:
            assert str(error) == "expected regular file"
        else:
            with suppress(OSError):
                os.close(unexpected)
            pytest.fail("A directory was opened as an inventoried file")
    finally:
        os.close(parent)


def test_deferred_compression_keeps_a_digest_bound_diagnostic_outside_the_bundle(tmp_path):
    import json

    from ai_transcribe import _archive, _durability
    from ai_transcribe.domain import Sha256
    from support.evidence import bundle

    root = tmp_path / "evidence"
    manifest = bundle(root)
    parent = _durability.open_directory(tmp_path)
    try:
        _archive.record_compression_failure(parent, root.name, manifest, OSError("synthetic write failure"))
    finally:
        os.close(parent)
    assert json.loads((tmp_path / "evidence.compression.json").read_bytes()) == {
        "schema": "ai-transcribe-compression/1", "event": "compression-deferred",
        "bundle_id": str(manifest.id), "manifest_sha256": str(Sha256.of(manifest.to_bytes())),
        "detail": "synthetic write failure",
    }
    assert verify_bundle(root) == ()
