import json
import os
import signal
import subprocess
import sys

import pytest

from ai_transcribe.evidence import read_bytes
from ai_transcribe.domain import (
    Coverage, CoverageState, ErrorCode, EvidenceRecord, IdKind, OpaqueId, ProviderFailure, Reference, ReferenceIntegrity, ReviewFlag, Sha256,
    TranscriptHeader,
)
from ai_transcribe.evidence import verify_bundle
from support.evidence import PRODUCER, writer, record, bundle


def rewrite_manifest(directory, transform):
    path = directory / "manifest.json"
    value = json.loads(read_bytes(path))
    transform(value)
    path.write_text(json.dumps(value))


def assert_invalid(directory, field=None):
    problems = verify_bundle(directory)
    assert problems
    assert all(p.code is ErrorCode.BUNDLE_INVALID and p.field and not p.recovery for p in problems)
    if field:
        assert any(field in p.field for p in problems), problems
    return problems


def test_verbatim_bundle_closure_and_manifest_last(tmp_path):
    directory = tmp_path / "bundle"
    manifest = bundle(directory)
    assert verify_bundle(directory) == ()
    assert read_bytes(directory / manifest.files[0].path) == b' audio\x00\xff\n'
    assert manifest.status.reference_integrity is ReferenceIntegrity.INTACT
    assert not list(tmp_path.glob("*.partial"))
    with pytest.raises(ProviderFailure) as exc:
        writer(directory)
    assert exc.value.problem.code is ErrorCode.PUBLICATION_CONFLICT


@pytest.mark.parametrize("missing", [False, True])
def test_coverage_reviews_require_a_retained_subject(tmp_path, missing):
    with writer(tmp_path / "bundle") as output:
        segmentation, plan = record(kind=IdKind.SEGMENTATION), record(kind=IdKind.PLAN)
        output.add_record(segmentation)
        output.add_record(plan)
        header = TranscriptHeader(OpaqueId.mint(IdKind.PROJECTION), output.manifest.job_id,
                                  PRODUCER, (), segmentation.id, plan.id, {})
        coverage = Coverage(OpaqueId.mint(IdKind.RECORD), 0, 1, CoverageState.TRANSCRIBED_EMPTY, (), "example empty output")
        flag = ReviewFlag(OpaqueId.mint(IdKind.RECORD), None, PRODUCER, "example review", (),
                          coverage_id=OpaqueId.mint(IdKind.RECORD) if missing else coverage.id)
        output.add_projection(header, (coverage, flag))
        if missing:
            with pytest.raises(ProviderFailure) as exc:
                output.finish()
            assert "coverage_id" in exc.value.problem.field
        else:
            output.finish()
            assert verify_bundle(output.directory) == ()


def test_verbatim_record_bytes_and_identical_blob_reuse(tmp_path):
    with writer(tmp_path / "bundle") as output:
        first = output.add_bytes(b"Example", extension="bin", role="source")
        assert output.add_bytes(b"Example", extension="bin", role="source") == first
        stage = record(first)
        data = json.dumps(stage.to_dict(), indent=4).encode()
        ref = output.add_record_bytes(data)
        assert read_bytes(output.directory / ref.path) == data
        assert len(output.manifest.files) == 1
        output.finish()
    assert verify_bundle(tmp_path / "bundle") == ()


def test_writer_claim_refuses_concurrency_and_unpublished_remnants(tmp_path):
    directory = tmp_path / "bundle"
    with writer(directory) as output:
        with pytest.raises(ProviderFailure) as error:
            writer(directory)
        assert error.value.problem.code is ErrorCode.PUBLICATION_CONFLICT
        output.add_bytes(b"Example", extension="bin", role="source")
    before = sorted(directory.rglob("*"))
    with pytest.raises(ProviderFailure) as error:
        writer(directory)
    assert error.value.problem.code is ErrorCode.PUBLICATION_CONFLICT
    assert before == sorted(directory.rglob("*"))


def test_writer_claim_is_shared_across_processes(tmp_path, command_timeout):
    directory = tmp_path / "bundle"
    with writer(directory) as output:
        script = '''
from pathlib import Path
import sys
from ai_transcribe.domain import IdKind, OpaqueId, Producer, ProviderFailure
from ai_transcribe.evidence import EvidenceWriter
try:
    EvidenceWriter(Path(sys.argv[1]), job_id=OpaqueId.mint(IdKind.JOB), producer=Producer("example", "1"))
except ProviderFailure as error:
    print(error.problem.code.value)
'''
        result = subprocess.run([sys.executable, "-c", script, str(directory)], capture_output=True, text=True, check=True,
                                timeout=command_timeout)
        assert result.stdout.strip() == "publication-conflict"
        output.finish()
    assert verify_bundle(directory) == ()


@pytest.mark.parametrize("folder", ["files", "records"])
def test_conflicting_existing_file_is_refused_without_replacement(tmp_path, folder):
    with writer(tmp_path / "bundle") as output:
        stage = record()
        name = f"sha256-{Sha256.of(b'Example')}.bin" if folder == "files" else f"{stage.id}.json"
        target = output.directory / folder / name
        target.write_bytes(b"conflict")
        with pytest.raises(ProviderFailure) as exc:
            if folder == "files":
                output.add_bytes(b"Example", extension="bin", role="source")
            else:
                output.add_record(stage)
        assert exc.value.problem.code is ErrorCode.PUBLICATION_CONFLICT
        assert read_bytes(target) == b"conflict"
        assert not output.manifest.gaps


def test_source_failure_is_invalid_without_partial_bytes_or_storage_gap(tmp_path):
    def broken():
        yield b"partial"
        raise OSError("Example read failure")
    with writer(tmp_path / "bundle") as output:
        with pytest.raises(ProviderFailure) as error:
            output.add_chunks(broken(), extension="bin", role="source")
        assert error.value.problem.code is ErrorCode.INVALID_REQUEST
        assert not output.manifest.gaps
        manifest = output.finish()
    assert not list((tmp_path / "bundle" / "files").iterdir())
    assert manifest.status.reference_integrity is ReferenceIntegrity.INTACT
    assert verify_bundle(tmp_path / "bundle") == ()
    assert not list(tmp_path.glob("*.partial"))


def test_generator_programming_failure_propagates_without_storage_gap(tmp_path):
    with writer(tmp_path / "bundle") as output:
        header = TranscriptHeader(OpaqueId.mint(IdKind.PROJECTION), output.manifest.job_id,
                                  PRODUCER, (), OpaqueId.mint(IdKind.SEGMENTATION), OpaqueId.mint(IdKind.PLAN), {})
        def broken():
            raise RuntimeError("Example worker failure")
            yield
        with pytest.raises(RuntimeError, match="Example worker failure"):
            output.add_projection(header, broken())
        assert not output.manifest.gaps
        output.finish()
    assert verify_bundle(tmp_path / "bundle") == ()


@pytest.mark.parametrize("mutation,field", [
    ("missing", "path"), ("corrupt", "sha256"), ("truncated", "bytes"),
    ("extra", "extra.bin"), ("schema", "schema"), ("traversal", "path"),
    ("duplicate", "path"), ("digest-name", "sha256"), ("negative-length", "files"),
])
def test_bad_closure_members(tmp_path, mutation, field):
    directory = tmp_path / "bundle"
    manifest = bundle(directory)
    target = directory / manifest.files[0].path
    if mutation == "missing":
        target.unlink()
    elif mutation == "corrupt":
        target.write_bytes(b'x' * target.stat().st_size)
    elif mutation == "truncated":
        target.write_bytes(b'x')
    elif mutation == "extra":
        (directory / "extra.bin").write_bytes(b"extra")
    elif mutation == "schema":
        rewrite_manifest(directory, lambda value: value.update(schema="unknown"))
    elif mutation == "traversal":
        rewrite_manifest(directory, lambda value: value["files"][0].update(path="../outside"))
    elif mutation == "duplicate":
        rewrite_manifest(directory, lambda value: value["files"].append(value["files"][0]))
    elif mutation == "digest-name":
        rewrite_manifest(directory, lambda value: value["files"][0].update(sha256=str(Sha256.of(b"other"))))
    elif mutation == "negative-length":
        rewrite_manifest(directory, lambda value: value["files"][0].update(bytes=-1))
    assert_invalid(directory, field)


@pytest.mark.parametrize("member", ["manifest", "file", "folder", "root", "ancestor", "extra", "fifo"])
def test_symlinks_and_nonregular_files_are_never_followed(tmp_path, member):
    directory = tmp_path / "bundle"
    manifest = bundle(directory)
    outside = tmp_path / "outside"
    outside.write_bytes(b"Example outside file")
    if member == "manifest":
        target = directory / "manifest.json"
    elif member == "file":
        target = directory / manifest.files[0].path
    elif member == "folder":
        target = directory / "files"
        target.rename(tmp_path / "saved-files")
        target.symlink_to(tmp_path / "saved-files", target_is_directory=True)
        assert_invalid(directory, "files")
        return
    elif member in ("root", "ancestor"):
        alias = tmp_path / "alias"
        alias.symlink_to(directory if member == "root" else tmp_path, target_is_directory=True)
        if member == "root":
            assert_invalid(alias)
        else:
            assert verify_bundle(alias / "bundle") == ()
        return
    else:
        target = directory / "files" / "extra.bin"
    target.unlink(missing_ok=True)
    if member == "fifo":
        os.mkfifo(target)
    else:
        target.symlink_to(outside)
    assert_invalid(directory)
    assert read_bytes(outside) == b"Example outside file"


def test_writer_accepts_external_symlinks_but_refuses_bundle_root_symlink(tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    (tmp_path / "alias").symlink_to(outside, target_is_directory=True)
    with writer(tmp_path / "alias" / "bundle") as output:
        output.finish()
    with pytest.raises(OSError):
        writer(tmp_path / "alias")
    source = tmp_path / "audio.bin"
    source.write_bytes(b"Example audio")
    (tmp_path / "source-alias").symlink_to(source)
    with writer(tmp_path / "bundle") as output:
        ref = output.add_file(tmp_path / "source-alias", extension="bin", role="source")
        assert read_bytes(output.directory / ref.path) == read_bytes(source)
        output.finish()
    assert verify_bundle(tmp_path / "bundle") == ()
    assert verify_bundle(outside / "bundle") == ()


def test_source_under_symlinked_ancestor_and_invalid_chunks(tmp_path):
    source_dir = tmp_path / "media"
    source_dir.mkdir()
    (source_dir / "audio.bin").write_bytes(b"Example audio")
    alias = tmp_path / "home-alias"
    alias.symlink_to(source_dir, target_is_directory=True)
    with writer(tmp_path / "bundle") as output:
        assert output.add_file(alias / "audio.bin", extension="bin", role="source")
        for chunks in (("invalid bytes",),):
            with pytest.raises(ProviderFailure) as error:
                output.add_chunks(chunks, extension="bin", role="source")
            assert error.value.problem.code is ErrorCode.INVALID_REQUEST
        with pytest.raises(ProviderFailure) as error:
            output.add_file(alias / "missing.bin", extension="bin", role="source")
        assert error.value.problem.code is ErrorCode.INVALID_REQUEST
        assert not output.manifest.gaps
        output.finish()
    assert verify_bundle(tmp_path / "bundle") == ()


def test_dangling_reference_prevents_manifest_publication(tmp_path):
    with writer(tmp_path / "bundle") as output:
        output.add_record(record(Reference("files/missing.bin")))
        with pytest.raises(ProviderFailure) as exc:
            output.finish()
        assert exc.value.problem.code is ErrorCode.BUNDLE_INVALID
        assert "references" in exc.value.problem.field
        assert not (output.directory / "manifest.json").exists()


def test_projection_implicit_references_and_review_flags_are_checked(tmp_path):
    with writer(tmp_path / "bundle") as output:
        header = TranscriptHeader(OpaqueId.mint(IdKind.PROJECTION), output.manifest.job_id,
                                  PRODUCER, (), OpaqueId.mint(IdKind.SEGMENTATION), OpaqueId.mint(IdKind.PLAN), {})
        flag = ReviewFlag(OpaqueId.mint(IdKind.RECORD), OpaqueId.mint(IdKind.RECORD), PRODUCER, "Example concern", ())
        output.add_projection(header, (flag,))
        with pytest.raises(ProviderFailure):
            output.finish()


def test_corrupt_record_shape_is_checked_even_with_matching_digest(tmp_path):
    directory = tmp_path / "bundle"
    manifest = bundle(directory)
    artifact = manifest.records[0]
    data = b'{"id": "invalid"}'
    (directory / artifact.path).write_bytes(data)
    rewrite_manifest(directory, lambda value: value["records"][0].update(bytes=len(data), sha256=str(Sha256.of(data))))
    assert_invalid(directory, artifact.path)


@pytest.mark.parametrize("fault", ["write", "fsync", "link", "unlink"])
def test_io_failure_at_each_publication_step_leaves_gap_or_no_manifest(tmp_path, monkeypatch, fault):
    original = getattr(os, fault)
    for step in range(1, 12):
        directory = tmp_path / f"{fault}-{step}"
        count = 0
        def fail_once(*args, **kwargs):
            nonlocal count
            count += 1
            if count == step:
                raise OSError("Example interruption")
            return original(*args, **kwargs)
        with writer(directory) as output:
            with monkeypatch.context() as patch:
                patch.setattr(os, fault, fail_once)
                try:
                    output.add_bytes(b"Example", extension="bin", role="source")
                    output.finish()
                except OSError:
                    pass
            if (directory / "manifest.json").exists():
                assert verify_bundle(directory) == ()
            for path in (directory / "files").iterdir():
                assert read_bytes(path) == b"Example"
        assert not list(tmp_path.glob("*.partial"))


CRASH_SCRIPT = r'''
import os, sys
from pathlib import Path
from ai_transcribe.domain import EvidenceRecord, IdKind, OpaqueId, Producer, Status, TranscriptHeader
from ai_transcribe.evidence import EvidenceWriter


def publish(directory, stop):
    count = 0
    for name in ("write", "fsync", "link", "unlink"):
        original = getattr(os, name)
        def wrapped(*args, _original=original, **kwargs):
            nonlocal count
            result = _original(*args, **kwargs)
            count += 1
            if count == stop:
                os._exit(77)
            return result
        setattr(os, name, wrapped)
    with EvidenceWriter(directory, job_id=OpaqueId.mint(IdKind.JOB), producer=Producer("example", "1")) as writer:
        audio = writer.add_bytes(b"Example bytes", extension="bin", role="source")
        producer = Producer("example", "1")
        segmentation = EvidenceRecord(OpaqueId.mint(IdKind.SEGMENTATION), "example", producer, {}, Status(), (audio,))
        plan = EvidenceRecord(OpaqueId.mint(IdKind.PLAN), "example", producer, {}, Status(), (audio,))
        writer.add_record(segmentation)
        writer.add_record(plan)
        header = TranscriptHeader(OpaqueId.mint(IdKind.PROJECTION), writer.manifest.job_id, producer,
                                  (audio,), segmentation.id, plan.id, {})
        writer.add_projection(header, ())
        writer.finish()
    return count


root, boundaries = Path(sys.argv[1]), int(sys.argv[2])
if boundaries == 0:
    print(publish(root / "complete", 0))
else:
    for first in range(1, boundaries + 1, 8):
        children = []
        for step in range(first, min(first + 8, boundaries + 1)):
            child = os.fork()
            if child == 0:
                publish(root / f"crash-{step}", step)
                os._exit(0)
            children.append(child)
        for child in children:
            _, status = os.waitpid(child, 0)
            print(os.waitstatus_to_exitcode(status))
'''


def test_process_crash_at_every_durability_boundary(tmp_path, command_timeout):
    def run(boundaries):
        with subprocess.Popen([sys.executable, "-c", CRASH_SCRIPT, str(tmp_path), str(boundaries)],
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True) as child:
            try:
                stdout, stderr = child.communicate(timeout=command_timeout)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.communicate()
                raise
            assert child.returncode == 0, stderr
        return [int(line) for line in stdout.splitlines()]

    [boundaries] = run(0)
    assert boundaries > 10

    # Each crash forks from an imported, idle process with its own output directory.
    exits = run(boundaries)
    assert exits == [77] * boundaries
    crashed = (tmp_path / f"crash-{step}" for step in range(1, boundaries + 1))
    for directory in crashed:
        for path in (directory / "files").glob("*"):
            assert read_bytes(path) == b"Example bytes"
        for path in (directory / "records").glob("*"):
            EvidenceRecord.from_bytes(read_bytes(path))
        for path in (directory / "projections").glob("*"):
            TranscriptHeader.from_bytes(read_bytes(path))
        if (directory / "manifest.json").exists():
            assert verify_bundle(directory) == ()
        else:
            assert_invalid(directory)


def test_publication_refuses_an_existing_symlink(tmp_path):
    with writer(tmp_path / "bundle") as output:
        outside = tmp_path / "outside.bin"
        outside.write_bytes(b"Example")
        target = output.directory / "files" / f"sha256-{Sha256.of(b'Example')}.bin"
        target.symlink_to(outside)
        with pytest.raises(ProviderFailure) as exc:
            output.add_bytes(b"Example", extension="bin", role="source")
        assert exc.value.problem.code is ErrorCode.PUBLICATION_CONFLICT
        assert target.is_symlink()
        assert read_bytes(outside) == b"Example"


def test_deep_projection_json_returns_a_typed_problem(tmp_path):
    directory = tmp_path / "bundle"
    manifest = bundle(directory)
    projection = manifest.projections[0]
    target = directory / projection.path
    data = read_bytes(target).splitlines()[0] + b'\n' + b'[' * 1100 + b'0' + b']' * 1100 + b'\n'
    target.write_bytes(data)
    rewrite_manifest(directory, lambda value: value["projections"][0].update(bytes=len(data), sha256=str(Sha256.of(data))))
    assert_invalid(directory, "line[1]")


def test_closure_diagnoses_inventory_binding_and_transcript_subjects(tmp_path):
    from copy import deepcopy
    from ai_transcribe.domain import CostEstimate, Fallback, Gap, Problem
    from ai_transcribe.evidence import verify_bundle

    directory = tmp_path / "bundle"
    manifest = bundle(directory)
    manifest_path = directory / "manifest.json"
    retained = manifest.to_dict()
    assert verify_bundle(directory) == ()

    def changed_manifest(update):
        value = deepcopy(retained)
        update(value)
        manifest_path.write_text(json.dumps(value))

    def expect(field, detail):
        problems = verify_bundle(directory)
        assert any(p.code is ErrorCode.BUNDLE_INVALID and field in p.field
                   and detail in p.message for p in problems), problems

    reason = Problem.make(ErrorCode.INVALID_REQUEST, "Fixture refusal", field="fixture")
    audio = directory / manifest.files[0].path
    duplicate = Gap("files/lost.wav", reason).to_dict()
    for gaps in ([Gap("files/..", reason).to_dict()], [Gap(manifest.files[0].path, reason).to_dict()],
                 [duplicate, duplicate]):
        changed_manifest(lambda value: value.update(gaps=gaps))
        expect("gaps", "Invalid, duplicate or inventoried gap")
    changed_manifest(lambda value: value["files"][0].update(sha256="0" * 64))
    expect("files[0].sha256", "File name and digest differ")
    changed_manifest(lambda value: value["files"][0].update(role="http-request-recipe"))
    expect(manifest.files[0].path, "Retained HTTP recipe is invalid")

    fallback = Fallback("route-a", "route-b", reason, CostEstimate(1, 0.1, 0.01,
                        price_evidence=Reference(f"records/{OpaqueId.mint(IdKind.RECORD)}.json"))).to_dict()
    changed_manifest(lambda value: value.update(fallbacks=[fallback]))
    expect("fallbacks[0].estimate.price_evidence", "absent artifact or declared gap")
    changed_manifest(lambda value: None)
    extra = directory / "files" / "unexpected"
    extra.touch()
    expect("files/unexpected", "Uninventoried bundle member")
    extra.unlink()

    saved_audio = audio.read_bytes()
    audio.unlink()
    audio.symlink_to(extra)
    expect(manifest.files[0].path, "Artifact is not a regular file")
    audio.unlink()
    audio.write_bytes(saved_audio)

    def changed_artifact(member, body, group):
        (directory / member.path).write_bytes(body)
        changed_manifest(lambda value: next(a for a in value[group] if a["path"] == member.path)
                         .update(bytes=len(body), sha256=str(Sha256.of(body))))

    artifact = manifest.records[0]
    saved_record = read_bytes(directory / artifact.path)
    parsed = json.loads(saved_record)
    changed_artifact(artifact, json.dumps({**parsed, "id": str(OpaqueId.mint(IdKind.RECORD))}).encode(), "records")
    expect(f"{artifact.path}.id", "Record ID and file name differ")
    changed_artifact(artifact, json.dumps({**parsed, "fallbacks": [fallback]}).encode(), "records")
    expect("fallbacks[0].estimate.price_evidence", "absent artifact or declared gap")
    (directory / artifact.path).write_bytes(saved_record)

    projection = manifest.projections[0]
    saved_projection = read_bytes(directory / projection.path)
    header, utterance = saved_projection.splitlines(keepends=True)
    for key, kind in (("id", IdKind.PROJECTION), ("job_id", IdKind.JOB)):
        value = {**json.loads(header), key: str(OpaqueId.mint(kind))}
        changed_artifact(projection, json.dumps(value).encode() + b"\n" + utterance, "projections")
        expect(f"{projection.path}.id", "Projection ID or job differs")
    changed_artifact(projection, saved_projection + utterance, "projections")
    expect(f"{projection.path}.id", "Duplicate transcript record ID")
    coverage = Coverage(OpaqueId.mint(IdKind.RECORD), 1, 2, CoverageState.TRANSCRIBED_EMPTY, (), "fixture")
    wrong_speaker = ReviewFlag(OpaqueId.mint(IdKind.RECORD), coverage.id, PRODUCER, "fixture", ())
    wrong_coverage = ReviewFlag(OpaqueId.mint(IdKind.RECORD), None, PRODUCER, "fixture", (),
                                coverage_id=OpaqueId.parse(json.loads(utterance)["id"]))
    changed_artifact(projection, saved_projection + coverage.to_bytes() + wrong_speaker.to_bytes()
                     + wrong_coverage.to_bytes(), "projections")
    expect("utterance_id", "Review flag names an absent utterance")
    expect("coverage_id", "Review flag names absent coverage")
    (directory / projection.path).write_bytes(saved_projection)
    changed_manifest(lambda value: None)
    assert verify_bundle(directory) == ()


def test_bundle_verify_dispatches_by_record_kind_and_refuses_an_early_manifest(tmp_path):
    from dataclasses import replace
    from ai_transcribe.evidence import EvidenceWriter, verify_bundle

    directory = tmp_path / "bundle"
    manifest = bundle(directory)
    member = manifest.records[0]
    base = json.loads(read_bytes(directory / member.path))

    def verify_variant(**changes):
        data = json.dumps({**base, **changes}).encode()
        (directory / member.path).write_bytes(data)
        changed = replace(manifest, records=tuple(
            replace(a, bytes=len(data), sha256=Sha256.of(data)) if a == member else a for a in manifest.records))
        (directory / "manifest.json").write_bytes(changed.to_bytes())
        return verify_bundle(directory)

    problems = verify_variant(kind="evidence-pass", data={"kind": "unrecognized", "inputs": [], "outputs": []})
    assert any(p.field.endswith(".pass") and "Unsupported evidence pass kind" in p.message for p in problems)
    problems = verify_variant(kind="layer-selection", data={"schema": "unrecognized", "units": []})
    assert any(p.field.endswith(".selection") and "Unsupported layer selection schema" in p.message for p in problems)
    assert verify_variant(options={"schema": "phonotope-regions/1", "bundle": {"path": "files/example"}}) == ()

    with EvidenceWriter(tmp_path / "premature", job_id=OpaqueId.mint(IdKind.JOB), producer=PRODUCER) as output:
        status = replace(output.manifest.status, reference_integrity=ReferenceIntegrity.INTACT)
        prior = replace(output.manifest, status=status).to_bytes()
        (output.directory / "manifest.json").write_bytes(prior)
        with pytest.raises(ProviderFailure) as blocked:
            output.finish()
        assert blocked.value.problem.field == "manifest.json"
        assert "Uninventoried bundle member" in blocked.value.problem.message


def test_retained_detector_documents_bind_the_same_prepared_reference(tmp_path):
    from copy import deepcopy
    from ai_transcribe.domain import Artifact, SampleClock, Status
    from ai_transcribe.evidence import _check_phonotope
    from support.phonotope_fixture import bundle as detector_bundle, canonical

    descriptor = {"samples": 800, "sample_rate": 16_000, "format": "s16le-mono", "pcm_sha256": "ab" * 32,
                  "clock": SampleClock(-1, 1 / 16_000).to_dict()}
    detector = tmp_path / "detector"
    detector_bundle(detector, descriptor, "music")
    original = json.loads(read_bytes(detector / "evidence.json"))
    original_partition = json.loads(read_bytes(detector / "partition.json"))
    manifest = json.loads(read_bytes(detector / "manifest.json"))
    name_roles = {item["path"]: item["role"] for item in manifest["files"]}

    def check(*, amend_evidence=None, amend_partition=None, amend_members=None, amend_binding=None,
              amend_preparation=None, amend_segmentation=None):
        evidence = deepcopy(original)
        if amend_evidence:
            amend_evidence(evidence)
        partition = deepcopy(original_partition)
        partition["evidence_sha256"] = str(Sha256.of(canonical(evidence)))
        if amend_partition:
            amend_partition(partition)
        documents = {name: read_bytes(detector / name) for name in name_roles}
        documents.update({"evidence.json": canonical(evidence), "partition.json": canonical(partition)})

        def add(name, body, role):
            sha = Sha256.of(body)
            address = f"files/sha256-{sha}.{name.rsplit('.', 1)[-1]}"
            entries[address] = (Artifact(address, sha, len(body), f"phonotope-{role}"), name)
            contents[address] = body
            return {"path": address}

        entries, contents, members = {}, {}, []
        files = {}
        for name, body in documents.items():
            files[name] = add(name, body, name_roles[name])
            members.append({"path": name, "role": name_roles[name], "bytes": len(body), "sha256": str(Sha256.of(body))})
        if amend_members:
            amend_members(members)
        manifest_bytes = canonical({**manifest, "files": members})
        native = add("manifest.json", manifest_bytes, "manifest")
        binding = {"manifest": native, "files": files, "evidence_sha256": str(Sha256.of(documents["evidence.json"])),
                   "manifest_sha256": str(Sha256.of(manifest_bytes)), "samples": 800, "passes": 2}
        preparation = {"output": {"sha256": descriptor["pcm_sha256"]}, "samples": 800,
                       "sample_rate": 16_000, "clock": deepcopy(descriptor["clock"])}
        segmentation = {"reference_pcm": {"sha256": descriptor["pcm_sha256"]},
                        "samples": 800, "sample_rate": 16_000}
        for values, edit in ((binding, amend_binding), (preparation, amend_preparation), (segmentation, amend_segmentation)):
            if edit:
                edit(values)
        prepared = EvidenceRecord(OpaqueId.mint(IdKind.RECORD), "preparation", PRODUCER, {}, Status(), (), preparation)
        reference = Reference(f"records/{prepared.id}.json")
        contents[reference.path] = prepared.to_bytes()
        value = EvidenceRecord(OpaqueId.mint(IdKind.SEGMENTATION), "segmentation", PRODUCER,
                               {"bundle": binding}, Status(), (reference,), segmentation)
        problems = []
        _check_phonotope(value, entries, contents, problems)
        return problems

    assert check() == []
    cases = (
        ("inventory binding differs", {"amend_binding": lambda x: x["files"].pop("aed.track")}),
        ("inventory binding differs", {"amend_binding": lambda x: x["files"].update(extra=x["files"]["evidence.json"])}),
        ("member binding differs", {"amend_members": lambda x: x[0].update(sha256="0" * 64)}),
        ("member binding differs", {"amend_members": lambda x: x[0].update(bytes=x[0]["bytes"] + 1)}),
        ("member binding differs", {"amend_members": lambda x: x[0].update(role="partition")}),
        ("document binding differs", {"amend_binding": lambda x: x.update(manifest_sha256="0" * 64)}),
        ("document binding differs", {"amend_partition": lambda x: x.update(evidence_sha256="0" * 64)}),
        ("document binding differs", {"amend_partition": lambda x: x.update(evidence_sha256="0" * 64),
                                      "amend_binding": lambda x: x.update(evidence_sha256="0" * 64)}),
        ("document binding differs", {"amend_partition": lambda x: x["input"].update(samples=799)}),
        ("document binding differs", {"amend_partition": lambda x: x["fusion"].update(input_passes=[])}),
        ("document binding differs", {"amend_partition": lambda x: x.update(partition=[])}),
        ("reference identity differs", {"amend_preparation": lambda x: x["output"].update(sha256="0" * 64)}),
        ("reference identity differs", {"amend_preparation": lambda x: x.update(samples=799)}),
        ("reference identity differs", {"amend_preparation": lambda x: x.update(sample_rate=8_000)}),
        ("reference identity differs", {"amend_preparation": lambda x: x["clock"].update(offset=0)}),
        ("reference identity differs", {"amend_preparation": lambda x: x["clock"].update(rate=0.0001)}),
        ("reference identity differs", {"amend_segmentation": lambda x: x["reference_pcm"].update(sha256="0" * 64)}),
        ("reference identity differs", {"amend_segmentation": lambda x: x.update(samples=799)}),
        ("reference identity differs", {"amend_segmentation": lambda x: x.update(sample_rate=8_000)}),
        ("reference identity differs", {"amend_binding": lambda x: x.update(samples=799)}),
        ("reference identity differs", {"amend_binding": lambda x: x.update(passes=3)}),
        ("reference identity differs", {"amend_evidence": lambda x: x["input"].update(format="f32"),
                                        "amend_partition": lambda x: x["input"].update(format="f32")}),
    )
    for message, edits in cases:
        problems = check(**edits)
        assert len(problems) == 1
        assert problems[0].code is ErrorCode.BUNDLE_INVALID and message in problems[0].message


def test_layer_selection_validates_projections_units_and_each_supplier():
    from copy import deepcopy
    from dataclasses import replace
    from ai_transcribe.domain import Status, TimingOrigin, TranscriptWord, Utterance
    from ai_transcribe.evidence import _check_selection

    identifier = OpaqueId.mint(IdKind.RECORD)
    reference = Reference(f"records/{OpaqueId.mint(IdKind.RECORD)}.json")
    unknown = Reference(f"records/{OpaqueId.mint(IdKind.RECORD)}.json")
    binding = Reference(f"records/{identifier}.json")
    header = TranscriptHeader(OpaqueId.mint(IdKind.PROJECTION), OpaqueId.mint(IdKind.JOB), PRODUCER, (),
                              OpaqueId.mint(IdKind.SEGMENTATION), OpaqueId.mint(IdKind.PLAN),
                              {"layer_selection": binding.to_dict(), "region_attribution": reference.to_dict()})
    projected = f"projections/{header.id}.jsonl"
    word = TranscriptWord("example", 0, 1, TimingOrigin.ENGINE)
    utterance = Utterance(OpaqueId.mint(IdKind.RECORD), "example", 0, 1, TimingOrigin.ENGINE, (), (),
                          words=(word,), label_set="example")
    supplier = reference.to_dict()
    unit = {"utterance_id": str(utterance.id), "text": supplier, "timing": supplier, "language": supplier,
            "speaker": {"source": supplier}, "region_labels": {"source": supplier, "label_set": "example"},
            "words": [{"index": 0, "text": supplier, "timing": supplier}]}
    word_row = utterance.to_bytes()
    contents = {projected: header.to_bytes() + word_row}

    def check(*, amend=None, files=contents):
        data = {"schema": "ai-transcribe-layer-selection/2", "projection_id": str(header.id),
                "units": [deepcopy(unit)]}
        if amend:
            amend(data)
        value = EvidenceRecord(identifier, "layer-selection", PRODUCER, {}, Status(), (reference,), data)
        problems = []
        _check_selection(value, files, problems)
        return problems

    assert check() == []
    second = replace(header, id=OpaqueId.mint(IdKind.PROJECTION))
    other = f"projections/{second.id}.jsonl"
    duplicate = {**contents, other: second.to_bytes() + word_row}
    assert check(files=duplicate) == []
    assert check(amend=lambda d: d.update(schema="ai-transcribe-layer-selection/1")) == []
    legacy_record = EvidenceRecord(identifier, "example", PRODUCER, {}, Status()).to_bytes()
    assert check(amend=lambda d: d.pop("projection_id"), files={**contents, binding.path: legacy_record}) == []
    unrelated = replace(second, options={}).to_bytes() + b"{invalid-unrelated-row}\n"
    assert check(amend=lambda d: d.pop("projection_id"), files={**contents, other: unrelated}) == []
    assert check(amend=lambda d: d["units"][0]["region_labels"].pop("label_set")) == []

    def verify(message, *, amend=None, files=contents):
        problems = check(amend=amend, files=files)
        assert len(problems) == 1
        assert problems[0].code is ErrorCode.BUNDLE_INVALID and message in problems[0].message

    verify("Unsupported layer selection schema", amend=lambda d: d.update(schema="unknown"))
    verify("must belong to exactly one projection", amend=lambda d: d.pop("projection_id"), files=duplicate)
    verify("projection identity differs", files={projected: second.to_bytes() + word_row})
    verify("must describe every projected utterance", amend=lambda d: d["units"].append(deepcopy(unit)))
    verify("must describe every projected utterance", amend=lambda d: d["units"][0].update(utterance_id=str(unknown)))
    second_utterance = replace(utterance, id=OpaqueId.mint(IdKind.RECORD), start=1, end=2, words=())
    two_rows = {projected: header.to_bytes() + word_row + second_utterance.to_bytes()}
    verify("must describe every projected utterance", amend=lambda d: d["units"].append(deepcopy(unit)), files=two_rows)
    verify("word count differs", amend=lambda d: d["units"][0].update(words=[]))
    verify("word indexes differ", amend=lambda d: d["units"][0]["words"][0].update(index=1))
    verify("Layer region attribution differs", amend=lambda d: d["units"][0]["region_labels"].update(label_set="wrong"))
    verify("Layer region attribution differs", amend=lambda d: d["units"][0]["region_labels"].update(source=unknown.to_dict()))

    for key in ("text", "timing", "language"):
        verify("must be closure references", amend=lambda d: d["units"][0].update({key: unknown.to_dict()}))
    verify("must be closure references", amend=lambda d: d["units"][0]["speaker"].update(source=unknown.to_dict()))
    verify("must be closure references",
           amend=lambda d: d["units"][0].update(region_labels={"source": unknown.to_dict()}))


def test_evidence_pass_uses_declared_kinds_and_exact_input_and_output_members():
    from ai_transcribe.domain import Artifact, Status
    from ai_transcribe.evidence import _check_pass

    sha = Sha256.of(b"example")
    artifact = Artifact(f"files/sha256-{sha}.txt", sha, 7, "source")
    inventory = {artifact.path: (artifact, "files[0]")}

    def check(kind, *, inputs=(), outputs=()):
        value = EvidenceRecord(OpaqueId.mint(IdKind.RECORD), "evidence-pass", PRODUCER, {}, Status(), (),
                               {"kind": kind, "inputs": inputs, "outputs": outputs})
        problems = []
        _check_pass(value, inventory, problems)
        return problems

    for kind in ("transcribe", "align", "identify-language", "classify-regions", "identify-speakers"):
        assert check(kind, inputs=[artifact.to_dict()], outputs=[artifact.to_dict()]) == []
    problems = check("unrecognized")
    assert len(problems) == 1 and "Unsupported evidence pass kind" in problems[0].message
    for changed in ({**artifact.to_dict(), "path": "files/absent"}, {**artifact.to_dict(), "bytes": 8}):
        problems = check("transcribe", outputs=[changed])
        assert len(problems) == 1
        assert problems[0].code is ErrorCode.BUNDLE_INVALID and "Pass artifact digest or identity differs" in problems[0].message


def test_contribution_binds_source_inventory_and_each_corrected_projection_reference(tmp_path):
    from copy import deepcopy
    from dataclasses import replace
    from ai_transcribe import _archive as archive
    from ai_transcribe.evidence import _check_contribution

    source_path = tmp_path / "source"
    with writer(source_path) as original:
        original.add_bytes(b"original media", extension="bin", role="acquired-media")
        source = original.finish()
    body = read_bytes(source_path / "manifest.json")

    directory = tmp_path / "contribution"
    with writer(directory) as output:
        output.add_bytes(b"original media", extension="bin", role="acquired-media")
        source_ref = output.add_bytes(body, extension="json", role="source-manifest")
        transformation = output.add_bytes(b"{}", extension="json", role="text-transformation")
        segmentation, plan = record(kind=IdKind.SEGMENTATION), record(kind=IdKind.PLAN)
        output.add_record(segmentation)
        output.add_record(plan)
        merged_header = TranscriptHeader(OpaqueId.mint(IdKind.PROJECTION), output.manifest.job_id,
                                         PRODUCER, (), segmentation.id, plan.id, {})
        corrected_header = replace(merged_header, id=OpaqueId.mint(IdKind.PROJECTION))
        merged = output.add_projection(merged_header, ())
        corrected = output.add_projection(corrected_header, ())
        summary = output.add_record(record())
        corrected_artifact = next(a for a in output.manifest.projections if a.path == corrected.path)
        data = {
            "schema": "ai-transcribe-contribution/1", "operation_job_id": str(output.manifest.job_id),
            "request_sha256": str(Sha256.of(b"request")),
            "source": {"manifest": source_ref.to_dict(), "manifest_sha256": str(Sha256.of(body)),
                       "bundle_id": str(source.id), "job_id": str(source.job_id)},
            "consumed": [source.files[0].to_dict()],
            "projection": {"id": str(merged_header.id), "path": merged.path}, "summary": summary.to_dict(),
            "correction": {"transformation": transformation.to_dict(),
                           "projection": {**corrected_artifact.to_dict(), "id": str(corrected_header.id)}},
        }
        references = (source_ref, merged, summary, transformation, corrected)
        contribution = EvidenceRecord(OpaqueId.mint(IdKind.RECORD), "contribution", PRODUCER,
                                      {}, record().status, references, data)
        output.add_record(contribution)
        try:
            manifest = output.finish()
        except ProviderFailure as reason:
            pytest.fail(f"A valid contribution did not verify its source and projection: {reason}")
    assert verify_bundle(directory) == ()

    inventory = {a.path: (a, None) for a in (*manifest.files, *manifest.records, *manifest.projections)}
    root = archive.open_bundle(directory)
    try:
        def verify(edits=None, *, omit=None, missing=None, differing=None):
            copied = deepcopy(data)
            if edits:
                edits(copied)
            refs = tuple(ref for ref in references if ref != omit)
            entries = inventory.copy()
            if missing:
                del entries[missing]
            if differing:
                artifact = entries[differing][0]
                entries[differing] = (replace(artifact, bytes=artifact.bytes + 1), None)
            problems = []
            _check_contribution(root, replace(contribution, data=copied, references=refs), entries, problems)
            return problems

        assert verify() == []
        for options, cause in (
            ({"edits": lambda d: d.update(schema="other")}, "Unsupported contribution schema"),
            ({"omit": merged}, "Contribution outputs"),
            ({"omit": summary}, "Contribution outputs"),
            ({"omit": transformation}, "Corrected projection"),
            ({"omit": corrected}, "Corrected projection"),
            ({"missing": corrected.path}, "Corrected projection"),
            ({"edits": lambda d: d["correction"]["projection"].update(id=str(merged_header.id))}, "Corrected projection"),
            ({"edits": lambda d: d["correction"]["projection"].update(bytes=0)}, "Corrected projection"),
            ({"omit": source_ref}, "inventoried closure reference"),
            ({"missing": source_ref.path}, "inventoried closure reference"),
            ({"edits": lambda d: d["source"].update(manifest=summary.to_dict())}, "inventoried closure reference"),
            ({"missing": source.files[0].path}, "Inherited source artifact differs"),
            ({"differing": source.files[0].path}, "Inherited source artifact differs"),
            ({"edits": lambda d: d["consumed"][0].update(bytes=0)}, "Consumed evidence differs"),
            ({"edits": lambda d: d["source"].update(bundle_id=str(manifest.id))}, "manifest identities differ"),
            ({"edits": lambda d: d["source"].update(job_id=str(manifest.job_id))}, "manifest identities differ"),
            ({"edits": lambda d: d["source"].update(manifest_sha256="0" * 64)}, "manifest digest differs"),
        ):
            problems = verify(**options)
            assert len(problems) == 1
            problem = problems[0]
            assert problem.code is ErrorCode.BUNDLE_INVALID
            assert problem.field.endswith(".contribution") and cause in problem.message
    finally:
        os.close(root)


def test_bundle_closure_preserves_recorded_gaps_only_at_canonical_member_paths(tmp_path):
    from dataclasses import replace

    from ai_transcribe.domain import Gap, Problem
    from ai_transcribe.evidence import EvidenceWriter

    def open_bundle(directory):
        return EvidenceWriter(directory, job_id=OpaqueId.mint(IdKind.JOB), producer=PRODUCER)

    problem = Problem.make(ErrorCode.STORAGE_FAILURE, "Synthetic file could not be retained")
    paths = ("files/unavailable-audio.bin", "records/unavailable-record.json", "projections/unavailable_utterance.jsonl")
    with open_bundle(tmp_path / "valid-gaps") as output:
        output.manifest = replace(output.manifest, gaps=tuple(Gap(path, problem) for path in paths))
        try:
            manifest = output.finish()
        except ProviderFailure as error:
            pytest.fail(f"A canonical gap was refused by manifest verification: {error}")
    assert [gap.path for gap in manifest.gaps] == list(paths)
    assert verify_bundle(output.directory) == ()

    for index, malformed in enumerate(("files", "elsewhere/file.bin", "files/more/file.bin", "records/.json space",
                                       "records/", "files/.", "files/..")):
        with open_bundle(tmp_path / f"invalid-{index}") as output:
            output.manifest = replace(output.manifest, gaps=(Gap(malformed, problem),))
            with pytest.raises((ProviderFailure, IndexError)) as caught:
                output.finish()
        assert type(caught.value) is ProviderFailure
        assert caught.value.problem.code is ErrorCode.BUNDLE_INVALID
        assert caught.value.problem.field == "gaps[0].path"
        assert not (output.directory / "manifest.json").exists()


def test_contained_artifact_paths_require_exact_namespace_identifier_and_extension():
    from ai_transcribe.evidence import _artifact_path

    record = OpaqueId.mint(IdKind.RECORD)
    projection = OpaqueId.mint(IdKind.PROJECTION)
    digest = Sha256.of(b"observed artifact")
    valid = (("records", f"records/{record}.json"), ("projections", f"projections/{projection}.jsonl"),
             ("files", f"files/sha256-{digest}.wav"))
    assert all(_artifact_path(path, folder) for folder, path in valid)
    invalid = (("records", "records"), ("records", f"records/{record}.json/nested"),
               ("records", f"files/{record}.json"), ("records", f"records/{record}.jpeg"),
               ("records", "records/invalid-identifier.json"), ("projections", f"projections/{record}.jsonl"))
    for folder, path in invalid:
        try:
            result = _artifact_path(path, folder)
        except (IndexError, TypeError, ValueError) as error:
            pytest.fail(f"Invalid inventory path did not receive a typed refusal: {error}")
        assert result is False, path


def test_atomic_publication_requires_write_progress_and_never_replaces_a_foreign_entry(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from ai_transcribe import _durability

    destination = tmp_path / "destination"
    staging = tmp_path / "staging"
    destination.mkdir()
    staging.mkdir()
    left, right = (_durability.open_directory(path) for path in (staging, destination))
    plain = b"exact"
    actual_write = os.write

    def publish(name):
        return _durability.publish_chunks(left, right, lambda _: name, (plain,))

    try:
        for first_result in (0, 1):
            writes = []

            def partial(descriptor, body):
                writes.append(len(body))
                if len(writes) == 1:
                    return actual_write(descriptor, body[:first_result])
                return actual_write(descriptor, body)

            observed_os = SimpleNamespace(**{**vars(os), "write": partial})
            with monkeypatch.context() as patch:
                patch.setattr(_durability, "os", observed_os)
                if first_result == 0:
                    with pytest.raises(OSError, match="write made no progress"):
                        publish("unchanged")
                    assert writes == [len(plain)] and not (destination / "unchanged").exists()
                else:
                    try:
                        receipt = publish("one-byte-first")
                    except OSError as error:
                        pytest.fail(f"A partial write making progress did not retain its bytes: {error}")
                    assert receipt == ("one-byte-first", Sha256.of(plain), len(plain))
                    assert (destination / "one-byte-first").read_bytes() == plain
                    assert writes == [len(plain), len(plain) - 1]
            assert not list(staging.iterdir())

        foreign = destination / "foreign"
        foreign.mkdir()
        with pytest.raises((ProviderFailure, OSError, UnboundLocalError)) as rejected:
            publish(foreign.name)
        assert type(rejected.value) is ProviderFailure
        assert rejected.value.problem.code is ErrorCode.PUBLICATION_CONFLICT
        assert rejected.value.problem.field == foreign.name
        assert foreign.is_dir() and not list(staging.iterdir())
    finally:
        os.close(right)
        os.close(left)


def test_bundle_writer_preserves_namespace_and_typed_lock_source_and_closure_failures(tmp_path, monkeypatch):
    from ai_transcribe import evidence

    directory = tmp_path / "owned"
    with writer(directory) as output:
        assert {path.name for path in directory.iterdir()} == {"files", "records", "projections"}
        locking = evidence.fcntl.flock
        with monkeypatch.context() as patch:
            def blocked(*args, **options):
                raise BlockingIOError("Synthetic competing lock")
            patch.setattr(evidence.fcntl, "flock", blocked)
            empty = tmp_path / "lock-witness"
            with pytest.raises(ProviderFailure) as lock:
                writer(empty)
            assert lock.value.problem.code is ErrorCode.PUBLICATION_CONFLICT
            assert empty.is_dir() and not list(empty.iterdir())
        assert evidence.fcntl.flock is locking
        with pytest.raises(ValueError, match="extension must be"):
            output.add_chunks([b"invalid extension"], extension="Upper", role="example")
        assert output.manifest.files == ()

        def source_raises(error):
            yield b"partial"
            raise error

        for issue in (OSError("input unavailable"), TypeError("invalid bytes"), ValueError("invalid source")):
            with pytest.raises((ProviderFailure, UnboundLocalError, OSError, TypeError, ValueError)) as refused:
                output.add_chunks(source_raises(issue), extension="bin", role="example")
            assert isinstance(refused.value, ProviderFailure)
            assert refused.value.problem.code is ErrorCode.INVALID_REQUEST
            assert refused.value.problem.field.startswith("files/unavailable-record-")
            assert output.manifest.files == output.manifest.gaps == ()

        callback_failure = RuntimeError("Synthetic application exception")
        with pytest.raises((ProviderFailure, RuntimeError)) as raised:
            output.add_chunks(source_raises(callback_failure), extension="bin", role="example")
        assert raised.value is callback_failure
        assert not tuple(directory.rglob("*.partial"))

        missing = output.add_bytes(b"will disappear", extension="bin", role="example")
        assert missing is not None
        (directory / missing.path).unlink()
        with pytest.raises(ProviderFailure) as closure:
            output.finish()
        assert closure.value.problem.code is ErrorCode.BUNDLE_INVALID
        assert not (directory / "manifest.json").exists()

    def closed(action):
        with pytest.raises((ValueError, OSError, ProviderFailure)) as failure:
            action()
        assert type(failure.value) is ValueError and str(failure.value) == "writer is closed"

    closed(output.finish)
    closed(lambda: output.add_bytes(b"late bytes", extension="bin", role="example"))

    with writer(tmp_path / "corrupted-after-manifest") as output:
        member = output.add_bytes(b"stable before manifest", extension="bin", role="example")
        assert member is not None

        def failed_compression(*args):
            (output.directory / member.path).write_bytes(b"damaged by compression")
            raise OSError("Synthetic compensation failure")

        monkeypatch.setattr(evidence.archive, "compress_closure", failed_compression)
        with pytest.raises(ProviderFailure) as failure:
            output.finish()
        assert failure.value.problem.code is ErrorCode.BUNDLE_INVALID
        assert failure.value.problem.field.startswith("files[")


def test_bundle_publication_checks_both_header_and_requested_projection_identity(tmp_path):
    from dataclasses import replace

    with writer(tmp_path / "bundle") as output:
        segmentation, plan = record(kind=IdKind.SEGMENTATION), record(kind=IdKind.PLAN)
        output.add_record(segmentation)
        output.add_record(plan)
        header = TranscriptHeader(OpaqueId.mint(IdKind.PROJECTION), output.manifest.job_id,
                                  PRODUCER, (), segmentation.id, plan.id, {})
        foreign = replace(header, job_id=OpaqueId.mint(IdKind.JOB))
        different = OpaqueId.mint(IdKind.PROJECTION)
        with pytest.raises(ValueError, match="projection job does not match publication"):
            output.add_projection(foreign, ())
        for key, document in ((different, header), (header.id, foreign)):
            with pytest.raises(ValueError, match="projection identity does not match publication"):
                output.add_projection_bytes(key, document.to_bytes())
        assert output.manifest.projections == ()
        saved = output.add_projection_bytes(header.id, header.to_bytes())
        assert saved == Reference(f"projections/{header.id}.jsonl")
        output.finish()
    assert verify_bundle(output.directory) == ()


def test_durable_sink_matches_latest_child_by_parent_and_payload_and_checks_file_identity(tmp_path):
    from dataclasses import replace
    from types import SimpleNamespace

    from ai_transcribe.domain import json_bytes
    from ai_transcribe.jobs import AttemptRecord
    from ai_transcribe.pipeline.effects import File
    from ai_transcribe.pipeline.retention import EvidenceSink
    from ai_transcribe.stage_tools import ByteObservation

    with writer(tmp_path / "bundle") as output:
        job = output.manifest.job_id
        parent = OpaqueId.mint(IdKind.ATTEMPT)
        elsewhere = OpaqueId.mint(IdKind.ATTEMPT)

        def attempted(owner, digest):
            request = {"payload_sha256": digest}
            return AttemptRecord(OpaqueId.mint(IdKind.ATTEMPT), job, "openai:example",
                                 request, Sha256.of(json_bytes(request)), parent_id=owner)

        original = attempted(parent, "expected")
        latest = attempted(parent, "expected")
        sibling = attempted(elsewhere, "expected")
        another = attempted(parent, "other")
        attempts = (original, latest, sibling, another)
        store = SimpleNamespace(job_status=lambda identifier: SimpleNamespace(attempts=attempts))
        sink = EvidenceSink(output, store=store, attempt=SimpleNamespace(job_id=job, id=parent))
        assert sink.latest_dispatch("expected") is latest
        assert sink.latest_dispatch("other") is another
        assert sink.latest_dispatch("missing") is None
        assert EvidenceSink(output, store=store, attempt=SimpleNamespace(job_id=job, id=elsewhere)).latest_dispatch(
            "expected") is sibling

        path = tmp_path / "source.bin"
        payload = b"actual bytes"
        path.write_bytes(payload)
        expected = ByteObservation(Sha256.of(payload), len(payload))
        effect = File(path, "bin", "synthetic-input", "source", expected, None)
        ref, artifact = sink.retain(effect)
        assert ref.path.read_bytes() == payload and artifact.sha256 == expected.sha256
        for changed in (ByteObservation(Sha256.of(b"changed"), expected.bytes),
                        ByteObservation(expected.sha256, expected.bytes + 1)):
            with pytest.raises(ProviderFailure) as refused:
                sink.retain(replace(effect, expected=changed))
            assert refused.value.problem.code is ErrorCode.INVALID_REQUEST
            assert refused.value.problem.field == "source"


def test_closure_uses_the_exact_detector_document_cap_without_truncating_records(tmp_path, monkeypatch):
    from dataclasses import replace

    from ai_transcribe import _archive, evidence
    from ai_transcribe.domain import Artifact

    limit = 64 * 1024 * 1024
    extended = []

    class TrackedBody(bytearray):
        def extend(self, blocks):
            extended.append(len(blocks))
            super().extend(blocks)

    monkeypatch.setattr(evidence, "bytearray", TrackedBody, raising=False)
    compressor = _archive.zstd.ZstdCompressor()

    with writer(tmp_path / "bundle") as output:
        initial = output.manifest

        def padded(prefix, length):
            return prefix.ljust(length - 1) + b"}"

        for label, length in (("at-cap", limit), ("past-cap", limit + 1)):
            body = padded(b'{"schema":"phonotope-bundle/1","files":[]', length)
            digest = Sha256.of(body)
            path = f"files/sha256-{digest}.json"
            target = output.directory / path
            target.write_bytes(_archive.PREFIX + compressor.compress(body))
            del body
            extended.clear()
            seen = evidence._verify(output._root, replace(initial, files=(Artifact(
                path, digest, length, "phonotope-manifest"),)), require_manifest=False)
            if label == "at-cap":
                assert seen == ()
                assert sum(extended) == length
            else:
                assert len(seen) == 1 and seen[0].field == path
                assert "document exceeds contract limit" in seen[0].message
                assert extended == []
            target.unlink()

        item = record()
        logical = padded(item.to_bytes().rstrip()[:-1], limit + 1)
        content = Sha256.of(logical)
        path = f"records/{item.id}.json"
        (output.directory / path).write_bytes(_archive.PREFIX + compressor.compress(logical))
        del logical
        extended.clear()
        assert evidence._verify(output._root, replace(initial, records=(Artifact(
            path, content, limit + 1, item.kind),)), require_manifest=False) == ()
        assert sum(extended) == limit + 1


def test_projection_validation_names_missing_header_and_exact_row_location():
    from ai_transcribe.domain import SchemaError, Utterance, TimingOrigin
    from ai_transcribe.evidence import _projection

    header = TranscriptHeader(OpaqueId.mint(IdKind.PROJECTION), OpaqueId.mint(IdKind.JOB), PRODUCER, (),
                              OpaqueId.mint(IdKind.SEGMENTATION), OpaqueId.mint(IdKind.PLAN), {})
    with pytest.raises((IndexError, SchemaError)) as missing:
        _projection(b"")
    assert isinstance(missing.value, SchemaError) and missing.value.field == "header"

    utterance = Utterance(OpaqueId.mint(IdKind.RECORD), "Fixture", 0, 1, TimingOrigin.ENGINE, (), ())
    assert _projection(header.to_bytes() + utterance.to_bytes()) == (header, [utterance])
    wrong = utterance.to_dict()
    wrong["text"] = False
    data = header.to_bytes() + json.dumps(wrong).encode() + b"\n"
    with pytest.raises(SchemaError) as bad_row:
        _projection(data)
    assert bad_row.value.field == "line[1]$.text"
