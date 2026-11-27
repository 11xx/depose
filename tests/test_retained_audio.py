"""Independent evidence.retained_audio retention for prepared Opus bundle members."""
from __future__ import annotations

import hashlib
import io
import json
import shutil
import subprocess
from pathlib import Path

import pytest

from depose import cli, commands, engine, setups
from depose.adapters import fixture
from depose.cloud import HTTPResponse
from depose.custody import prepared_input
from depose.domain import ErrorCode, Processing, ProviderFailure, Sha256, json_bytes
from depose.evidence import read_bytes, verify_bundle
from depose.evidence_view import view as view_bundle
from depose.everyday import _records
from depose.jobs import JobStore
from depose.local.assets import LocalPaths
from depose.pipeline.effects import File
from depose.pipeline.retention import MemorySink
from depose.pipeline.runner import Runner
from depose.provider import ProviderPolicy, provide
from depose.request import Request
from depose.surface import _pipeline
from support.cloud import TransportTools
from support.hold_deposit import HoldCLI
from support.media_stages import FakeTools
from support.provider_list import install_assets
from support.provider_surface import fake_worker
from support.settings import configure

ARCHIVE_ID = "00000000-0000-0000-0000-0000000000c3"
FIXTURE_SCRIPT = {
    "schema": "ai-transcribe-fixture/1",
    "windows": [{"language": "en", "segments": [{"text": "Prepared audio evidence.", "start": 0.0, "end": 0.15}]}],
}


def _run_ffmpeg(*args: str) -> None:
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", *args], check=True)


def _ffprobe_json(path: Path) -> dict:
    completed = subprocess.run(
        ["ffprobe", "-v", "error", "-protocol_whitelist", "file", "-show_format", "-show_streams", "-of", "json", str(path)],
        check=True,
        capture_output=True,
    )
    return json.loads(completed.stdout)


def _sha256_file(path: Path) -> tuple[str, int]:
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
            size += len(chunk)
    return digest.hexdigest(), size


class _LazyMediaSamples:
    def __init__(self, directory: Path):
        self._dir = directory
        self._cache: dict[str, Path] = {}

    def __getitem__(self, key: str) -> Path:
        if key not in self._cache:
            if key == "aac_m4a":
                path = self._dir / "sample.m4a"
                _run_ffmpeg(
                    "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=0.20",
                    "-c:a", "aac", "-b:a", "96k", str(path),
                )
            elif key == "muxed_aac_mkv":
                path = self._dir / "muxed_aac.mkv"
                _run_ffmpeg(
                    "-f", "lavfi", "-i", "color=c=black:s=16x16:r=5:d=0.20",
                    "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=0.20",
                    "-map", "0:v:0", "-map", "1:a:0",
                    "-c:v", "mpeg4", "-c:a", "aac", "-b:a", "96k", str(path),
                )
            elif key == "muxed_opus_mkv":
                path = self._dir / "muxed_opus.mkv"
                _run_ffmpeg(
                    "-f", "lavfi", "-i", "color=c=black:s=16x16:r=5:d=0.20",
                    "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=0.20",
                    "-map", "0:v:0", "-map", "1:a:0",
                    "-c:v", "mpeg4", "-c:a", "libopus", "-b:a", "32k", str(path),
                )
            elif key == "native_opus_webm":
                path = self._dir / "native_opus.webm"
                _run_ffmpeg(
                    "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=0.20",
                    "-c:a", "libopus", "-b:a", "32k", str(path),
                )
            else:
                raise KeyError(key)
            self._cache[key] = path
        return self._cache[key]


@pytest.fixture
def store(tmp_path):
    with JobStore(tmp_path / "jobs") as job_store:
        yield job_store


@pytest.fixture(scope="module")
def media_samples(tmp_path_factory):
    return _LazyMediaSamples(tmp_path_factory.mktemp("retained-audio-media"))


class _ScratchHold:
    """Minimal offline mediahold archive + resolve shim for held-input tests."""

    def __init__(self, root: Path, *, archive_id: str = ARCHIVE_ID):
        self.root = root
        self.archive_id = archive_id
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / "archive.json").write_text(
            json.dumps({
                "schema": "mediahold.archive/2",
                "archive_id": archive_id,
                "case_sensitive": True,
                "created_at": "2026-01-01T00:00:00Z",
            }),
            encoding="utf-8",
        )
        self.subjects: dict[str, list[dict]] = {}
        self.calls: list[tuple[str, dict]] = []

    def add_artifact(self, subject_text: str, *, acquisition_id: str, artifact_id: str,
                     role: str, format_id: str, container: str, locator: str,
                     source_path: Path, streams: list[dict]) -> dict:
        dest = self.root / locator
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source_path, dest)
        sha, size = _sha256_file(dest)
        artifact = {
            "artifact_id": artifact_id,
            "child_id": None,
            "role": role,
            "format_id": format_id,
            "container": container,
            "streams": streams,
            "size": size,
            "sha256": sha,
            "holding": {"kind": "managed", "locator": locator, "name": None, "verified_at": "2026-01-02T00:00:00Z"},
            "derived_from": [],
        }
        platform, kind, native_id = subject_text.split("/", 2)
        subject_obj = {"platform": platform, "kind": kind, "native_id": native_id}
        capture = {
            "schema": "mediahold.capture/1",
            "acquisition_id": acquisition_id,
            "operation_id": f"op-{acquisition_id}",
            "object": subject_obj,
            "captured_at": "2026-01-02T00:00:00Z",
            "time_authority": "fetched",
            "producer": {"name": "mediahold", "version": "0.1.0", "downloader": {"name": "yt-dlp", "version": "2026.01.01"}},
            "profile_digest": None,
            "bounds": {},
            "outcome": {
                "subject": subject_obj,
                "status": "satisfied",
                "coverage": {"fulfilled": ["media"], "missing": [], "unknown": []},
                "failures": [],
            },
            "artifacts": [artifact],
            "transformations": [],
            "origin": "web",
            "canonical_url": f"https://www.youtube.com/watch?v={native_id}",
        }
        self.subjects.setdefault(subject_text, []).append(capture)
        return artifact

    def __call__(self, argv, **options):
        verb = argv[1]
        request = json.loads(options["input"])
        self.calls.append((verb, request))
        if verb != "resolve":
            pytest.fail(f"Unexpected mediahold write verb {verb!r} when custody.retain_source is false")
        items = []
        for subject in request["subjects"]:
            key = f"{subject['platform']}/{subject['kind']}/{subject['native_id']}"
            captures = self.subjects.get(key, [])
            items.append({"subject": subject, "found": bool(captures), "captures": captures})
        envelope = {
            "schema": "mediahold.result/1",
            "ok": True,
            "result": {"schema": "mediahold.resolve/1", "archive_id": self.archive_id, "items": items},
        }
        return subprocess.CompletedProcess(argv, 0, json.dumps(envelope).encode("utf-8"), b"")


def _install_fixture_script(tmp_path: Path, monkeypatch) -> Path:
    script = tmp_path / "fixture.json"
    script.write_text(json.dumps(FIXTURE_SCRIPT), encoding="utf-8")
    monkeypatch.setenv(fixture.SCRIPT_ENV, str(script))
    return script


def _cli_view(bundle: Path, capsysbinary, *extra: str) -> dict:
    assert cli.main(["evidence", "view", str(bundle), *extra]) == 0
    return json.loads(capsysbinary.readouterr().out)


def _cli_read(bundle: Path, member_path: str, manifest_sha256: str, capsysbinary) -> bytes:
    assert cli.main(["evidence", "read", str(bundle), member_path, "--manifest-sha256", manifest_sha256]) == 0
    return capsysbinary.readouterr().out


def test_request_identity_policy_digest_and_retention_conflicts(tmp_path, policy, capsys):
    """Default false elides from identity_document; toggling never alters policy_sha256; private retention rejects it."""
    source = tmp_path / "clip.m4a"
    source.write_bytes(b"synthetic aac bytes")

    plain = Request.over({"source.location": str(source)})
    assert plain["evidence.retained_audio"] is False
    assert plain.document()["evidence"]["retained_audio"] is False
    assert "retained_audio" not in plain.identity_document()["evidence"]

    # Legacy stored request without evidence.retained_audio round-trips identically with default False.
    legacy_stored = plain.stored()
    assert "retained_audio" not in legacy_stored["request"]["evidence"]
    reloaded = Request.from_stored(legacy_stored)
    assert reloaded == plain
    assert reloaded["evidence.retained_audio"] is False
    assert reloaded.digest() == plain.digest()

    # Enabling via flag, --set, JSON --request, and TOML config produces the exact same request & digest.
    enabled = plain.with_values({"evidence.retained_audio": True})
    assert enabled["evidence.retained_audio"] is True
    assert enabled.identity_document()["evidence"]["retained_audio"] is True
    assert enabled.digest() != plain.digest()
    assert Request.from_stored(enabled.stored()) == enabled

    from_flag = commands.parse_run_request([str(source), "--keep-prepared-audio"])
    from_set = commands.parse_run_request([str(source), "--set", "evidence.retained_audio=true"])
    from_doc = commands.parse_run_request(
        ["--request", "-"],
        stdin=io.StringIO(json.dumps({"source": {"location": str(source)}, "evidence": {"retained_audio": True}})),
    )
    assert from_flag["evidence.retained_audio"] is True
    assert from_flag == from_set == from_doc
    assert from_flag.digest() == from_set.digest() == from_doc.digest()

    disabled_flag = commands.parse_run_request([str(source), "--keep-prepared-audio", "--no-keep-prepared-audio"])
    assert disabled_flag["evidence.retained_audio"] is False
    assert disabled_flag.digest() == setups.resolve(setup="cli", call={"source.location": str(source)}).digest()

    # policy_sha256 must stay strictly identical when toggling evidence.retained_audio.
    assert plain.policy_digest() == enabled.policy_digest()
    assert commands.setup_command(["policy", "evidence", "--json"]) == 0
    base_policy = json.loads(capsys.readouterr().out)["policy_sha256"]
    assert commands.setup_command(["policy", "evidence", "--set", "evidence.retained_audio=true", "--json"]) == 0
    toggled_policy = json.loads(capsys.readouterr().out)["policy_sha256"]
    assert toggled_policy == base_policy

    assert commands.plan_command([str(source), "--setup", "evidence", "--json"], policy=policy, runner=FakeTools(duration=10)) in (0, 4)
    plan_default = json.loads(capsys.readouterr().out)
    assert commands.plan_command(
        [str(source), "--setup", "evidence", "--keep-prepared-audio", "--json"],
        policy=policy,
        runner=FakeTools(duration=10),
    ) in (0, 4)
    plan_retained = json.loads(capsys.readouterr().out)
    assert plan_default["policy_sha256"] == plan_retained["policy_sha256"] == base_policy
    assert plan_default["request_sha256"] != plan_retained["request_sha256"]

    # Explicit evidence.retained_audio conflicts with output.retention none/receipt.
    for mode in ("none", "receipt"):
        with pytest.raises(ProviderFailure) as refused:
            Request.over({"source.location": str(source), "output.retention": mode, "evidence.retained_audio": True})
        assert refused.value.problem.code is ErrorCode.INVALID_REQUEST
        assert refused.value.problem.field == "evidence.retained_audio"
        assert "--keep-prepared-audio" in refused.value.problem.message

    # Top-level config [evidence] retained_audio = true applies to evidence setups and strips cleanly for receipt/none setups.
    configure("[evidence]\nretained_audio = true\n")
    assert setups.resolve(setup="cli")["evidence.retained_audio"] is True
    assert setups.resolve(setup="evidence")["evidence.retained_audio"] is True
    assert setups.resolve(setup="notes")["evidence.retained_audio"] is False
    assert setups.resolve(setup="dictation")["evidence.retained_audio"] is False


def test_local_aac_retains_prepared_opus_without_acquired_media(
        media_samples, tmp_path, store, monkeypatch, capsysbinary):
    """Local AAC with custody.retain_source=false, evidence.retained_audio=true keeps verified transcoded Opus only."""
    _install_fixture_script(tmp_path, monkeypatch)
    aac_copy = tmp_path / "input.m4a"
    shutil.copyfile(media_samples["aac_m4a"], aac_copy)
    source_sha, source_size = _sha256_file(aac_copy)
    bundle = tmp_path / "bundle-aac"

    request = setups.resolve(
        setup="evidence",
        call={
            "source.location": str(aac_copy),
            "output.bundle_dir": str(bundle),
            "routing.backend": fixture.BACKEND,
            "routing.offline": True,
            "regions.mode": "off",
            "custody.retain_source": False,
            "evidence.retained_audio": True,
        },
    )
    outcome = provide(request, store=store)
    assert outcome.status.processing is Processing.SUCCEEDED, outcome.problems
    assert verify_bundle(bundle) == ()

    manifest, records = _records(bundle)
    roles = {artifact.role for artifact in manifest.files}
    assert "retained-audio" in roles
    assert "acquired-media" not in roles

    custody_record = next(record for record in records if record.kind == "source-custody")
    assert custody_record.data["disposition"] == "cited"

    view = _cli_view(bundle, capsysbinary, "--manifest-sha256", outcome.data["manifest_sha256"])
    assert view["schema"] == "ai-transcribe-view/1"
    assert view["acquisition"]["media"]["member"] is None
    assert view["acquisition"]["media"]["sha256"] == source_sha
    assert view["acquisition"]["media"]["bytes"] == source_size
    assert view["acquisition"]["media"]["codec"] == "aac"
    assert view["acquisition"]["media"]["duration_ms"] > 0

    retained = view["retained_audio"]
    assert retained["codec"] == "opus"
    assert retained["derivation"] == "transcode"
    assert retained["derived_from_sha256"] == source_sha
    member = retained["member"]
    assert member is not None
    assert member["role"] == "retained-audio"
    assert member["path"].startswith("files/sha256-") and member["path"].endswith(".opus")
    assert member["sha256"] == retained["sha256"]
    assert member["bytes"] == retained["bytes"]
    assert member["sha256"] != source_sha

    # Read verified bytes through `evidence read` and confirm audio-only Opus with ffprobe.
    exported = tmp_path / "extracted.opus"
    exported.write_bytes(_cli_read(bundle, member["path"], outcome.data["manifest_sha256"], capsysbinary))
    probed = _ffprobe_json(exported)
    assert len(probed["streams"]) == 1
    assert probed["streams"][0]["codec_type"] == "audio"
    assert probed["streams"][0]["codec_name"] == "opus"
    assert hashlib.sha256(exported.read_bytes()).hexdigest() == member["sha256"]

    # Detached prepared_input succeeds from the bundle even after the raw AAC source is deleted.
    aac_copy.unlink()
    preparation = next(record for record in records if record.kind == "preparation")
    work = tmp_path / "prepared-reuse"
    work.mkdir()
    reused_audio = prepared_input(bundle, manifest, records, preparation, work)
    assert _sha256_file(reused_audio) == (member["sha256"], member["bytes"])


@pytest.mark.landing_cases("muxed-opus-mkv")
@pytest.mark.parametrize(
    "sample_key,expected_derivation,expected_ext,expected_source_codec",
    [
        pytest.param("muxed_aac_mkv", "transcode", ".opus", "aac", id="muxed-aac-mkv"),
        pytest.param("muxed_opus_mkv", "remux", ".mka", "opus", id="muxed-opus-mkv"),
    ],
)
def test_local_muxed_mkv_retains_prepared_opus_without_raw_video(
        media_samples, tmp_path, store, monkeypatch, capsysbinary,
        sample_key, expected_derivation, expected_ext, expected_source_codec):
    """Muxed .mkv with custody.retain_source=false, evidence.retained_audio=true retains Opus/MKA only, never raw .mkv."""
    _install_fixture_script(tmp_path, monkeypatch)
    source = media_samples[sample_key]
    source_sha, source_size = _sha256_file(source)
    bundle = tmp_path / f"bundle-{sample_key}"

    request = setups.resolve(
        setup="evidence",
        call={
            "source.location": str(source),
            "output.bundle_dir": str(bundle),
            "routing.backend": fixture.BACKEND,
            "routing.offline": True,
            "regions.mode": "off",
            "custody.retain_source": False,
            "evidence.retained_audio": True,
        },
    )
    outcome = provide(request, store=store)
    assert outcome.status.processing is Processing.SUCCEEDED, outcome.problems
    assert verify_bundle(bundle) == ()

    manifest, records = _records(bundle)
    roles = {artifact.role for artifact in manifest.files}
    assert "retained-audio" in roles
    assert "acquired-media" not in roles
    assert not any(artifact.path.endswith(".mkv") for artifact in manifest.files)

    view = _cli_view(bundle, capsysbinary, "--manifest-sha256", outcome.data["manifest_sha256"])
    assert view["acquisition"]["media"]["member"] is None
    assert view["acquisition"]["media"]["sha256"] == source_sha
    assert view["acquisition"]["media"]["bytes"] == source_size
    assert view["acquisition"]["media"]["codec"] == expected_source_codec
    assert view["acquisition"]["media"]["duration_ms"] >= 100

    retained = view["retained_audio"]
    assert retained["codec"] == "opus"
    assert retained["derivation"] == expected_derivation
    assert retained["derived_from_sha256"] == source_sha
    member = retained["member"]
    assert member is not None
    assert member["role"] == "retained-audio"
    assert member["path"].endswith(expected_ext)
    assert member["sha256"] == retained["sha256"]
    assert member["bytes"] == retained["bytes"]

    reading, = view["readings"]
    assert reading["clock"]["unit"] == "seconds"
    assert reading["clock"]["domain"] == "source-time"
    assert reading["clock"]["reference_sample_rate"] == 16000
    assert reading["clock"]["reference_sample_clock"]["rate"] == 1 / 16000
    assert reading["coverage"]["covered"]

    extracted = tmp_path / f"extracted-{sample_key}{expected_ext}"
    extracted.write_bytes(_cli_read(bundle, member["path"], outcome.data["manifest_sha256"], capsysbinary))
    probed = _ffprobe_json(extracted)
    assert all(stream["codec_type"] == "audio" for stream in probed["streams"])
    assert probed["streams"][0]["codec_name"] == "opus"


def test_native_opus_retains_single_verified_member_without_duplication(
        media_samples, tmp_path, store, monkeypatch, capsysbinary):
    """Native audio-only Opus retains one verified retained-audio member with zero acquired-media duplication."""
    _install_fixture_script(tmp_path, monkeypatch)
    source = media_samples["native_opus_webm"]
    source_sha, source_size = _sha256_file(source)

    # Case 1: custody.retain_source=false, evidence.retained_audio=true -> ONE retained-audio file, ZERO acquired-media.
    bundle = tmp_path / "bundle-native-opus"
    request = setups.resolve(
        setup="evidence",
        call={
            "source.location": str(source),
            "output.bundle_dir": str(bundle),
            "routing.backend": fixture.BACKEND,
            "routing.offline": True,
            "regions.mode": "off",
            "custody.retain_source": False,
            "evidence.retained_audio": True,
        },
    )
    outcome = provide(request, store=store)
    assert outcome.status.processing is Processing.SUCCEEDED, outcome.problems
    assert verify_bundle(bundle) == ()

    manifest, records = _records(bundle)
    audio_files = [artifact for artifact in manifest.files if artifact.role in ("acquired-media", "retained-audio")]
    assert len(audio_files) == 1
    assert audio_files[0].role == "retained-audio"
    assert str(audio_files[0].sha256) == source_sha
    assert audio_files[0].bytes == source_size

    custody_record = next(record for record in records if record.kind == "source-custody")
    assert custody_record.data["disposition"] == "cited"

    view = _cli_view(bundle, capsysbinary, "--manifest-sha256", outcome.data["manifest_sha256"])
    retained = view["retained_audio"]
    assert retained["codec"] == "opus"
    assert retained["derivation"] == "native"
    assert retained["derived_from_sha256"] is None
    assert retained["member"] is not None
    assert retained["member"]["role"] == "retained-audio"
    assert retained["member"]["sha256"] == source_sha
    assert retained["member"]["bytes"] == source_size

    read_data = _cli_read(bundle, retained["member"]["path"], outcome.data["manifest_sha256"], capsysbinary)
    assert read_data == source.read_bytes()

    # Case 2: custody.retain_source=true AND evidence.retained_audio=true -> still ONE media file, never duplicated.
    bundle_both = tmp_path / "bundle-native-opus-both"
    both_request = request.with_values({
        "output.bundle_dir": str(bundle_both),
        "custody.retain_source": True,
        "evidence.retained_audio": True,
    })
    both_outcome = provide(both_request, store=store, runner=FakeTools(duration=1, codec="opus"))
    assert both_outcome.status.processing is Processing.SUCCEEDED, both_outcome.problems
    assert verify_bundle(bundle_both) == ()
    manifest_both, _ = _records(bundle_both)
    both_audio = [artifact for artifact in manifest_both.files if artifact.role in ("acquired-media", "retained-audio")]
    assert len(both_audio) == 1
    assert both_audio[0].role == "acquired-media"
    both_view = _cli_view(bundle_both, capsysbinary, "--manifest-sha256", both_outcome.data["manifest_sha256"])
    assert both_view["retained_audio"]["member"]["path"] == both_audio[0].path


@pytest.mark.landing_cases("hold-muxed-aac")
@pytest.mark.parametrize(
    "sample_key,role,format_id,container,locator,streams,expected_derivation,expected_ext",
    [
        pytest.param(
            "aac_m4a",
            "media",
            "140",
            "m4a",
            "youtube/videos/example0010/renditions/self/140/audio.m4a",
            [{"index": 0, "kind": "audio", "codec": "aac", "language": "en", "width": None, "height": None, "duration": 0.2}],
            "transcode",
            ".opus",
            id="hold-aac",
        ),
        pytest.param(
            "muxed_aac_mkv",
            "derivative",
            "assembled",
            "mkv",
            "youtube/videos/example0011/renditions/self/assembled/video.mkv",
            [
                {"index": 0, "kind": "video", "codec": "mpeg4", "language": None, "width": 16, "height": 16, "duration": 0.2},
                {"index": 1, "kind": "audio", "codec": "aac", "language": "en", "width": None, "height": None, "duration": 0.2},
            ],
            "transcode",
            ".opus",
            id="hold-muxed-aac",
        ),
        pytest.param(
            "muxed_opus_mkv",
            "derivative",
            "assembled",
            "mkv",
            "youtube/videos/example0012/renditions/self/assembled/video.mkv",
            [
                {"index": 0, "kind": "video", "codec": "mpeg4", "language": None, "width": 16, "height": 16, "duration": 0.2},
                {"index": 1, "kind": "audio", "codec": "opus", "language": "en", "width": None, "height": None, "duration": 0.2},
            ],
            "remux",
            ".mka",
            id="hold-muxed-opus",
        ),
    ],
)
def test_hold_input_with_retained_audio_keeps_prepared_opus_with_zero_redeposit(
        media_samples, tmp_path, store, monkeypatch, capsysbinary,
        sample_key, role, format_id, container, locator, streams, expected_derivation, expected_ext):
    """--hold ROOT SUBJECT with custody.retain_source=false, evidence.retained_audio=true never deposits and retains Opus."""
    _install_fixture_script(tmp_path, monkeypatch)
    hold = _ScratchHold(tmp_path / f"hold-{sample_key}")
    subject = locator.split("/renditions/", 1)[0]
    artifact = hold.add_artifact(
        subject,
        acquisition_id=f"acq_{sample_key}",
        artifact_id=f"art_{sample_key}",
        role=role,
        format_id=format_id,
        container=container,
        locator=locator,
        source_path=media_samples[sample_key],
        streams=streams,
    )
    bundle = tmp_path / f"bundle-hold-{sample_key}"

    request = setups.resolve(
        setup="evidence",
        call={
            "source.hold": (str(hold.root), subject),
            "output.bundle_dir": str(bundle),
            "routing.backend": fixture.BACKEND,
            "routing.offline": True,
            "regions.mode": "off",
            "custody.retain_source": False,
            "evidence.retained_audio": True,
        },
    )
    outcome = provide(request, store=store, custodian_runner=hold)
    assert outcome.status.processing is Processing.SUCCEEDED, outcome.problems
    assert [verb for verb, _ in hold.calls] == ["resolve"]
    assert verify_bundle(bundle) == ()

    manifest, records = _records(bundle)
    roles = {item.role for item in manifest.files}
    assert "retained-audio" in roles
    assert "acquired-media" not in roles

    custody_record = next(record for record in records if record.kind == "source-custody")
    assert custody_record.data["disposition"] == "cited"
    assert custody_record.data["archive_id"] == ARCHIVE_ID

    # Delete the scratch hold archive completely before inspecting to prove detached bundle verification & read.
    shutil.rmtree(hold.root)
    assert verify_bundle(bundle) == ()
    view = _cli_view(bundle, capsysbinary, "--manifest-sha256", outcome.data["manifest_sha256"])
    assert view["acquisition"]["hold"]["archive_id"] == ARCHIVE_ID
    assert view["acquisition"]["hold"]["disposition"] == "cited"
    assert view["acquisition"]["media"]["member"] is None
    assert view["acquisition"]["media"]["sha256"] == artifact["sha256"]
    assert view["acquisition"]["media"]["bytes"] == artifact["size"]

    retained = view["retained_audio"]
    assert retained["codec"] == "opus"
    assert retained["derivation"] == expected_derivation
    assert retained["derived_from_sha256"] == artifact["sha256"]
    assert retained["member"] is not None
    assert retained["member"]["role"] == "retained-audio"
    assert retained["member"]["path"].endswith(expected_ext)
    assert retained["member"]["sha256"] == retained["sha256"]
    assert retained["member"]["bytes"] == retained["bytes"]

    body = _cli_read(bundle, retained["member"]["path"], outcome.data["manifest_sha256"], capsysbinary)
    assert hashlib.sha256(body).hexdigest() == retained["member"]["sha256"]
    assert len(body) == retained["member"]["bytes"]


def test_hold_aac_retained_audio_fast_zero_redeposit(tmp_path, store, monkeypatch, capsysbinary):
    """Held AAC with custody.retain_source=false, evidence.retained_audio=true retains prepared Opus with zero redeposit."""
    _install_fixture_script(tmp_path, monkeypatch)
    source = tmp_path / "held.m4a"
    source.write_bytes(b"synthetic held aac audio")
    hold = _ScratchHold(tmp_path / "hold-aac-fast")
    subject = "youtube/videos/example0013"
    artifact = hold.add_artifact(
        subject,
        acquisition_id="acq_aac_fast",
        artifact_id="art_aac_fast",
        role="media",
        format_id="140",
        container="m4a",
        locator="youtube/videos/example0013/renditions/self/140/audio.m4a",
        source_path=source,
        streams=[{"index": 0, "kind": "audio", "codec": "aac", "language": "en", "width": None, "height": None, "duration": 1.0}],
    )
    bundle = tmp_path / "bundle-hold-aac-fast"
    request = setups.resolve(
        setup="evidence",
        call={
            "source.hold": (str(hold.root), subject),
            "output.bundle_dir": str(bundle),
            "routing.backend": fixture.BACKEND,
            "routing.offline": True,
            "regions.mode": "off",
            "custody.retain_source": False,
            "evidence.retained_audio": True,
        },
    )
    outcome = provide(request, store=store, runner=FakeTools(duration=1, codec="aac"), custodian_runner=hold)
    assert outcome.status.processing is Processing.SUCCEEDED, outcome.problems
    assert [verb for verb, _ in hold.calls] == ["resolve"]
    assert verify_bundle(bundle) == ()
    manifest, _ = _records(bundle)
    roles = {item.role for item in manifest.files}
    assert "retained-audio" in roles and "acquired-media" not in roles
    view = _cli_view(bundle, capsysbinary, "--manifest-sha256", outcome.data["manifest_sha256"])
    assert view["acquisition"]["hold"]["disposition"] == "cited"
    assert view["acquisition"]["media"]["member"] is None
    assert view["retained_audio"]["derivation"] == "transcode"
    assert view["retained_audio"]["derived_from_sha256"] == artifact["sha256"]
    assert view["retained_audio"]["member"]["role"] == "retained-audio"


def test_tampering_or_deleting_retained_audio_member_fails_verification(
        tmp_path, store, monkeypatch, capsysbinary):
    """Mutating or removing the retained-audio file fails verify_bundle, verify, view, and read cleanly."""
    _install_fixture_script(tmp_path, monkeypatch)
    source = tmp_path / "clip.m4a"
    source.write_bytes(b"synthetic aac bytes for tamper check")
    bundle = tmp_path / "bundle-tamper"
    request = setups.resolve(
        setup="evidence",
        call={
            "source.location": str(source),
            "output.bundle_dir": str(bundle),
            "routing.backend": fixture.BACKEND,
            "routing.offline": True,
            "regions.mode": "off",
            "custody.retain_source": False,
            "evidence.retained_audio": True,
        },
    )
    outcome = provide(request, store=store, runner=FakeTools(duration=1, codec="aac"))
    assert outcome.status.processing is Processing.SUCCEEDED
    manifest_digest = outcome.data["manifest_sha256"]
    view = view_bundle(bundle, manifest_sha256=Sha256.parse(manifest_digest))
    member_path = view["retained_audio"]["member"]["path"]
    target = bundle / member_path
    original_bytes = target.read_bytes()

    # Tamper bytes while keeping length identical.
    flipped = bytes([original_bytes[0] ^ 0xFF]) + original_bytes[1:]
    target.write_bytes(flipped)
    problems = verify_bundle(bundle)
    assert problems and problems[0].code is ErrorCode.BUNDLE_INVALID

    for argv in (
        ["evidence", "verify", str(bundle)],
        ["evidence", "view", str(bundle), "--manifest-sha256", manifest_digest],
        ["evidence", "read", str(bundle), member_path, "--manifest-sha256", manifest_digest],
    ):
        assert cli.main(argv) == 1
        captured = capsysbinary.readouterr()
        assert captured.out == b""
        assert b"bundle-invalid:" in captured.err

    # Deleting the retained-audio member also fails closed across all inspection commands.
    target.unlink()
    problems = verify_bundle(bundle)
    assert problems and problems[0].code is ErrorCode.BUNDLE_INVALID
    assert cli.main(["evidence", "view", str(bundle)]) == 1
    captured = capsysbinary.readouterr()
    assert captured.out == b""
    assert b"bundle-invalid:" in captured.err


def test_pipeline_retention_matrix_preserves_custody_compatibility_and_decouples_retained_audio(tmp_path):
    """Matrix verifying evidence.retained_audio independently and in combination with custody.retain_source / hold_only."""
    source = tmp_path / "source.bin"
    source.write_bytes(b"synthetic source payload")
    source_sha = Sha256.of(source.read_bytes())
    derived_sha = Sha256.of(b"derived opus audio")

    cases = (
        ("cited-retained-aac", "aac", False, False, False, True, "cited", True, (("retained-audio", derived_sha),)),
        ("cited-retained-video", "opus", True, False, False, True, "cited", True, (("retained-audio", derived_sha),)),
        ("cited-retained-opus", "opus", False, False, False, True, "cited", True, (("retained-audio", source_sha),)),
        ("held-opus-with-retained-audio", "opus", False, True, False, True, "held", True, (("retained-audio", source_sha),)),
        ("hold-only-aac-with-retained-audio", "aac", False, True, True, True, "held", True, (("retained-audio", derived_sha),)),
        ("compat-local-aac-retain-source-only", "aac", False, True, False, False, "retained-locally", True,
         (("acquired-media", source_sha), ("retained-audio", derived_sha))),
        ("compat-held-opus-retain-source-only", "opus", False, True, False, False, "held", False, ()),
    )

    for label, codec, has_video, keep_source, hold_only, retain_prepared, disposition, expect_retain, expected_files in cases:
        directory = tmp_path / label
        directory.mkdir()
        holds = HoldCLI(directory / "archive") if disposition == "held" else None
        call = {
            "source.location": str(source),
            "routing.model": "openai:gpt-transcribe",
            "regions.mode": "off",
            "custody.retain_source": keep_source,
            "custody.hold_only": hold_only,
            "evidence.retained_audio": retain_prepared,
        }
        if holds:
            call.update({f"custody.{key}": value for key, value in holds.config.items()})
        request = setups.resolve(call=call)
        paths = LocalPaths(data=directory / "data", cache=directory / "cache", config=directory / "config")
        policy = ProviderPolicy(request, as_of="2026-10-05", paths=paths, credentials={"openai": True})
        published_media: list[tuple[str, Sha256]] = []

        class Sink(MemorySink):
            def retain(self, effect):
                if isinstance(effect, File) and effect.role in ("acquired-media", "retained-audio"):
                    published_media.append((effect.role, Sha256.of(effect.path.read_bytes())))
                return super().retain(effect)

        tools = TransportTools(duration=0.25, codec=codec)

        def media_tools(argv, *, _tools=tools, _has_video=has_video):
            result = _tools(argv)
            if _has_video and argv[0] == "ffprobe" and Path(argv[-1]) == source:
                data = json.loads(result.stdout)
                data["streams"].append({"index": 1, "codec_type": "video", "codec_name": "vp9"})
                result.stdout = json_bytes(data)
            return result

        sink = Sink()
        sink.start(request.stored())
        runner = Runner(sink)
        result = runner.run(_pipeline(
            request, policy, sink.job_id, directory / "recovery", media_tools,
            lambda *_: pytest.fail("Unexpected local dispatch"), runner.observations, directory,
            lambda _: HTTPResponse(200, b'{"text":"Matrix witness."}'), None, holds, lambda *_, **__: None,
        ))
        assert result.status.processing is Processing.SUCCEEDED, (label, result.problems)
        all_records = tuple(runner.observations.records.values())
        [custody_rec] = [record for record in all_records if record.kind == "source-custody"]
        [prep_rec] = [record for record in all_records if record.kind == "preparation"]
        assert custody_rec.data["disposition"] == disposition, label
        assert prep_rec.options["retain_source"] is expect_retain, label
        assert tuple(published_media) == expected_files, label
        if holds:
            assert [command for command, _ in holds.calls] == ["resolve", "resolve", "deposit", "verify"], label


def test_everyday_directory_does_not_reuse_bundle_without_retained_audio(context, tmp_path):
    """Enabling evidence.retained_audio starts a fresh job whose bundle actually carries retained-audio, then reuses it."""
    base, policy, store = context
    assets = tmp_path / "assets"
    assets.mkdir()
    install_assets(policy, assets, profile="cpu")
    source = tmp_path / "speech.m4a"
    source.write_bytes(b"synthetic aac input")
    out_dir = tmp_path / "exports"
    base_call = {
        "source.location": str(source),
        "output.dir": str(out_dir),
        "routing.model": "faster-whisper:large-v3",
        "routing.offline": True,
        "regions.mode": "off",
    }

    first = engine.execute(
        setups.resolve(setup="cli", call=base_call),
        store=store,
        policy=policy,
        runner=FakeTools(duration=1, codec="aac"),
        worker=fake_worker,
    )
    assert first.envelope.status.processing is Processing.SUCCEEDED
    first_manifest, _ = _records(first.bundle)
    assert "retained-audio" not in {artifact.role for artifact in first_manifest.files}

    second = engine.execute(
        setups.resolve(setup="cli", call={**base_call, "evidence.retained_audio": True}),
        store=store,
        policy=policy,
        runner=FakeTools(duration=1, codec="aac"),
        worker=fake_worker,
    )
    assert not second.reused
    assert second.bundle != first.bundle
    second_manifest, _ = _records(second.bundle)
    second_roles = {artifact.role for artifact in second_manifest.files}
    assert "retained-audio" in second_roles
    assert "acquired-media" not in second_roles

    third = engine.execute(
        setups.resolve(setup="cli", call={**base_call, "evidence.retained_audio": True}),
        store=store,
        policy=policy,
        runner=FakeTools(duration=1, codec="aac"),
        worker=fake_worker,
    )
    assert third.reused
    assert third.bundle == second.bundle
    assert read_bytes(third.bundle / "manifest.json") == read_bytes(second.bundle / "manifest.json")
