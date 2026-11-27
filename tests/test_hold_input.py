"""Standalone --hold ROOT SUBJECT offline transcription, integrity, and metadata synthesis."""
from __future__ import annotations

import hashlib
import io
import json
import os
import stat
import subprocess
from pathlib import Path

import pytest

from depose import cli, commands, engine, mediahold, setups
from depose.custody import resolve_source
from depose.domain import Processing, ProviderFailure
from depose.evidence import read_bytes, verify_bundle
from depose.evidence_view import view as view_bundle
from depose.everyday import _records
from depose.provider import provide
from depose.request import Request
from support.media_stages import FakeTools
from support.provider_list import install_assets
from support.provider_surface import fake_worker

ARCHIVE_ID = "00000000-0000-0000-0000-0000000000a1"
OTHER_ARCHIVE_ID = "00000000-0000-0000-0000-0000000000b2"
FIXTURE_SCRIPT = {
    "schema": "ai-transcribe-fixture/1",
    "windows": [{"language": "en", "segments": [{"text": "Offline hold transcript.", "start": 0.0, "end": 0.15}]}],
}


def _run_ffmpeg(*args: str) -> None:
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", *args], check=True)


def _make_opus_webm(path: Path) -> Path:
    _run_ffmpeg(
        "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=0.25",
        "-c:a", "libopus", "-b:a", "32k", str(path),
    )
    return path


def _make_muxed_mkv(path: Path, *, audio_codec: str = "libopus", dual_audio: bool = False) -> Path:
    if dual_audio:
        _run_ffmpeg(
            "-f", "lavfi", "-i", "color=c=black:s=16x16:r=5:d=0.25",
            "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=0.25",
            "-f", "lavfi", "-i", "sine=frequency=660:sample_rate=48000:duration=0.25",
            "-map", "0:v:0", "-map", "1:a:0", "-map", "2:a:0",
            "-c:v", "mpeg4", "-c:a", audio_codec, str(path),
        )
    else:
        _run_ffmpeg(
            "-f", "lavfi", "-i", "color=c=black:s=16x16:r=5:d=0.25",
            "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=0.25",
            "-map", "0:v:0", "-map", "1:a:0",
            "-c:v", "mpeg4", "-c:a", audio_codec, str(path),
        )
    return path


def _make_video_only_mkv(path: Path) -> Path:
    _run_ffmpeg(
        "-f", "lavfi", "-i", "color=c=black:s=16x16:r=5:d=0.25",
        "-an", "-c:v", "mpeg4", str(path),
    )
    return path


class _LazyMediaSamples:
    def __init__(self, directory: Path):
        self._dir = directory
        self._cache: dict[str, Path] = {}

    def __getitem__(self, key: str) -> Path:
        if key not in self._cache:
            builders = {
                "opus_webm": lambda p: _make_opus_webm(p),
                "muxed_opus_mkv": lambda p: _make_muxed_mkv(p, audio_codec="libopus"),
                "muxed_aac_mkv": lambda p: _make_muxed_mkv(p, audio_codec="aac"),
                "dual_audio_mkv": lambda p: _make_muxed_mkv(p, audio_codec="libopus", dual_audio=True),
                "video_only_mkv": lambda p: _make_video_only_mkv(p),
            }
            ext = ".webm" if "webm" in key else ".mkv"
            self._cache[key] = builders[key](self._dir / f"{key}{ext}")
        return self._cache[key]


@pytest.fixture(scope="module")
def media_samples(tmp_path_factory):
    return _LazyMediaSamples(tmp_path_factory.mktemp("hold-media"))


def _sha256_file(path: Path) -> tuple[str, int]:
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(65536), b""):
            digest.update(chunk)
            size += len(chunk)
    return digest.hexdigest(), size


class ScratchHold:
    """Self-contained mediahold archive + executable CLI shim for offline tests."""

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
        self.resolve_archive_id_override: str | None = None
        self.force_exit: int | None = None

    def put_file(self, locator: str, data: bytes | Path) -> tuple[str, int]:
        dest = self.root / locator
        dest.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(data, Path):
            dest.write_bytes(data.read_bytes())
        else:
            dest.write_bytes(data)
        return _sha256_file(dest)

    def add_capture(self, subject_text: str, capture: dict) -> None:
        self.subjects.setdefault(subject_text, []).append(capture)

    def artifact(self, *, artifact_id: str, role: str, locator: str, data: bytes | Path,
                 format_id: str | None = None, container: str | None = None,
                 streams: list[dict] | None = None, derived_from: list[str] | None = None) -> dict:
        sha, size = self.put_file(locator, data)
        return {
            "artifact_id": artifact_id,
            "child_id": None,
            "role": role,
            "format_id": format_id,
            "container": container,
            "streams": [] if streams is None else streams,
            "size": size,
            "sha256": sha,
            "holding": {"kind": "managed", "locator": locator, "name": None, "verified_at": "2026-01-02T00:00:00Z"},
            "derived_from": [] if derived_from is None else derived_from,
        }

    def __call__(self, argv, **options):
        verb = argv[1]
        request = json.loads(options["input"])
        self.calls.append((verb, request))
        if self.force_exit is not None:
            return subprocess.CompletedProcess(argv, self.force_exit, b"{}", b"forced failure")
        if verb != "resolve":
            return subprocess.CompletedProcess(argv, 2, b"{}", f"unexpected verb {verb}".encode())
        archive_doc = json.loads((self.root / "archive.json").read_text(encoding="utf-8"))
        if request["expected_archive_id"] != archive_doc["archive_id"]:
            return subprocess.CompletedProcess(argv, 5, b"{}", b"identity_conflict")
        items = []
        for subject_obj in request["subjects"]:
            key = f"{subject_obj['platform']}/{subject_obj['kind']}/{subject_obj['native_id']}"
            captures = self.subjects.get(key, [])
            items.append({
                "subject": subject_obj,
                "found": bool(captures),
                "object": {"schema": "mediahold.object/1", "identity": subject_obj, "canonical_url": None, "aliases": []}
                if captures else None,
                "captures": captures,
            })
        result: dict = {"schema": "mediahold.resolve/1", "items": items}
        if self.resolve_archive_id_override is not None:
            result["archive_id"] = self.resolve_archive_id_override
        body = json.dumps({"schema": "mediahold.result/1", "ok": True, "result": result}).encode("utf-8")
        return subprocess.CompletedProcess(argv, 0, body, b"")

    def install_cli(self, bin_dir: Path, log_path: Path) -> Path:
        """Write an executable `mediahold` script on PATH backed by this archive's captures."""
        state_path = bin_dir / "hold-state.json"
        state_path.write_text(
            json.dumps({
                "root": str(self.root.resolve()),
                "subjects": self.subjects,
                "resolve_archive_id_override": self.resolve_archive_id_override,
            }),
            encoding="utf-8",
        )
        script = bin_dir / "mediahold"
        script.write_text(
            "#!/usr/bin/env python3\n"
            "import json, sys\n"
            "from pathlib import Path\n"
            f"state = json.loads(Path({str(state_path)!r}).read_text('utf-8'))\n"
            f"log = Path({str(log_path)!r})\n"
            "verb = sys.argv[1]\n"
            "root = Path(sys.argv[sys.argv.index('--root') + 1])\n"
            "req = json.loads(sys.stdin.read())\n"
            "with log.open('a', encoding='utf-8') as out:\n"
            "    out.write(json.dumps({'verb': verb, 'root': str(root), 'request': req}) + '\\n')\n"
            "if verb != 'resolve':\n"
            "    sys.stderr.write(f'unexpected verb: {verb}\\n')\n"
            "    sys.exit(2)\n"
            "archive = json.loads((root / 'archive.json').read_text('utf-8'))\n"
            "if req['expected_archive_id'] != archive['archive_id']:\n"
            "    sys.stderr.write('identity_conflict\\n')\n"
            "    sys.exit(5)\n"
            "items = []\n"
            "for subj in req['subjects']:\n"
            "    key = f\"{subj['platform']}/{subj['kind']}/{subj['native_id']}\"\n"
            "    captures = state['subjects'].get(key, [])\n"
            "    items.append({'subject': subj, 'found': bool(captures), 'captures': captures})\n"
            "res = {'schema': 'mediahold.resolve/1', 'items': items}\n"
            "if state['resolve_archive_id_override'] is not None:\n"
            "    res['archive_id'] = state['resolve_archive_id_override']\n"
            "print(json.dumps({'schema': 'mediahold.result/1', 'ok': True, 'result': res}))\n",
            encoding="utf-8",
        )
        script.chmod(script.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
        return script


def _selection_document(video_id: str, *, formats: list[dict], selected_formats: list[dict],
                        title: str = "Example Title", channel: str = "Example Channel",
                        uploader: str = "Example Uploader", upload_date: str = "20260102",
                        duration: float = 1.0, language: str | None = None) -> bytes:
    extractor = {
        "id": video_id,
        "extractor": "youtube",
        "extractor_key": "Youtube",
        "title": title,
        "uploader": uploader,
        "channel": channel,
        "upload_date": upload_date,
        "duration": duration,
        "vcodec": "vp9",
        "acodec": "none",
        "width": 1920,
        "height": 1080,
        "format_id": "313",
        "formats": formats,
    }
    if language is not None:
        extractor["language"] = language
    return json.dumps({
        "schema": "mediahold.selection/1",
        "producer": {"name": "yt-dlp", "version": "2026.01.01"},
        "access_attempts": [],
        "selected_formats": selected_formats,
        "extractor_output": extractor,
    }).encode("utf-8")


def _capture(subject_text: str, acquisition_id: str, artifacts: list[dict], *,
             captured_at: str = "2026-01-02T12:00:00Z",
             canonical_url: str | None = "https://www.youtube.com/watch?v=example0001") -> dict:
    platform, kind, native_id = subject_text.split("/", 2)
    subject_obj = {"platform": platform, "kind": kind, "native_id": native_id}
    return {
        "schema": "mediahold.capture/1",
        "acquisition_id": acquisition_id,
        "operation_id": "op-example-1",
        "object": subject_obj,
        "captured_at": captured_at,
        "time_authority": "fetched",
        "producer": {"name": "mediahold", "version": "0.1.0", "downloader": {"name": "yt-dlp", "version": "2026.01.01"}},
        "profile_digest": None,
        "bounds": {},
        "outcome": {
            "subject": subject_obj,
            "status": "satisfied",
            "coverage": {"fulfilled": ["media", "metadata"], "missing": [], "unknown": []},
            "failures": [],
        },
        "artifacts": artifacts,
        "transformations": [],
        "origin": "web",
        "canonical_url": canonical_url,
    }


def _fixture_env(tmp_path: Path, monkeypatch, bin_dir: Path | None = None) -> Path:
    script = tmp_path / "fixture.json"
    script.write_text(json.dumps(FIXTURE_SCRIPT), encoding="utf-8")
    monkeypatch.setenv("DEPOSE_FIXTURE", str(script))
    if bin_dir is not None:
        monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    return script


def test_hold_audio_only_opus_offline_cites_and_synthesizes_metadata(
        isolated_process, tmp_path, media_samples, monkeypatch, capsys):
    hold = ScratchHold(tmp_path / "hold")
    subject = "youtube/videos/example0001"
    # Video final-info.json placed FIRST (index 0) to verify we never assume index 0 or video metadata.
    wrong_video_info = json.dumps({
        "id": "example0001",
        "title": "WRONG VIDEO INDEX ZERO TITLE",
        "format_id": "313",
        "vcodec": "vp9",
        "acodec": "none",
        "width": 1920,
        "height": 1080,
    }).encode("utf-8")
    formats = [
        {"format_id": "313", "vcodec": "vp9", "acodec": "none", "width": 1920, "height": 1080, "ext": "webm"},
        {"format_id": "251", "vcodec": "none", "acodec": "opus", "ext": "webm", "abr": 128, "asr": 48000,
         "language": "en", "language_preference": 10, "format_note": "medium, original"},
        {"format_id": "251-es", "vcodec": "none", "acodec": "opus", "ext": "webm", "abr": 128,
         "language": "es", "language_preference": -1, "format_note": "medium, dubbed"},
    ]
    selection_bytes = _selection_document(
        "example0001",
        formats=formats,
        selected_formats=[
            {"format_id": "313", "vcodec": "vp9", "acodec": "none", "ext": "webm"},
            {"format_id": "251", "vcodec": "none", "acodec": "opus", "ext": "webm", "language": "en"},
        ],
    )
    video_art = hold.artifact(
        artifact_id="art-video", role="media", format_id="313", container="webm",
        locator="youtube/videos/example0001/renditions/self/313/video.mkv",
        data=b"synthetic-video-only-bytes",
        streams=[{"index": 0, "kind": "video", "codec": "mpeg4", "language": None, "width": 64, "height": 64, "duration": 1.0}],
    )
    audio_art = hold.artifact(
        artifact_id="art-audio", role="media", format_id="251", container="webm",
        locator="youtube/videos/example0001/renditions/self/251/audio.webm",
        data=media_samples["opus_webm"],
        streams=[{"index": 0, "kind": "audio", "codec": "opus", "language": "en", "width": None, "height": None, "duration": 1.0}],
    )
    muxed_art = hold.artifact(
        artifact_id="art-muxed", role="derivative", format_id="assembled", container="mkv",
        locator="youtube/videos/example0001/renditions/self/assembled/muxed.mkv",
        data=b"synthetic-muxed-video-bytes",
        streams=[
            {"index": 0, "kind": "video", "codec": "mpeg4", "language": None, "width": 64, "height": 64, "duration": 1.0},
            {"index": 1, "kind": "audio", "codec": "opus", "language": "en", "width": None, "height": None, "duration": 1.0},
        ],
        derived_from=[video_art["sha256"], audio_art["sha256"]],
    )
    # Place video final-info.json at index 0, and give selection sidecar a non-default filename.
    artifacts = [
        hold.artifact(artifact_id="art-final-info", role="extractor_output", container="json",
                      locator="youtube/videos/example0001/captures/acq_1/final-info.json", data=wrong_video_info),
        hold.artifact(artifact_id="art-sub", role="subtitle", container="vtt",
                      locator="youtube/videos/example0001/captures/acq_1/en.vtt", data=b"WEBVTT\n\n00:00.000 --> 00:01.000\nHi\n"),
        hold.artifact(artifact_id="art-thumb", role="thumbnail", container="jpg",
                      locator="youtube/videos/example0001/captures/acq_1/thumb.jpg", data=b"\xff\xd8\xff\xd9"),
        hold.artifact(artifact_id="art-selection", role="extractor_output", container="json",
                      locator="youtube/videos/example0001/captures/acq_1/not-named-selection.json", data=selection_bytes),
        video_art,
        muxed_art,
        audio_art,
    ]
    hold.add_capture(subject, _capture(subject, "acq_opus_1", artifacts))

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    log_path = tmp_path / "mediahold-calls.jsonl"
    hold.install_cli(bin_dir, log_path)
    _fixture_env(tmp_path, monkeypatch, bin_dir=bin_dir)

    out_dir = tmp_path / "transcripts"
    assert cli.main([
        "--hold", str(hold.root), subject,
        "--backend", "fixture", "--offline", "--regions", "off",
        "--output-dir", str(out_dir), "--json",
    ]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "succeeded"
    assert result["text"] == "Offline hold transcript."
    assert result["reused"] is False

    # Only read-only `resolve` was invoked on mediahold — zero deposits!
    logged = [json.loads(line) for line in log_path.read_text("utf-8").splitlines() if line.strip()]
    assert logged and {entry["verb"] for entry in logged} == {"resolve"}

    bundle_dir = Path(result["bundle"]["path"])
    assert verify_bundle(bundle_dir) == ()
    manifest, records = _records(bundle_dir)
    roles = {item.role for item in manifest.files}
    assert "acquired-media" not in roles
    assert "retained-audio" not in roles
    assert "supplier-info-json" in roles

    acquisition = next(r for r in records if r.kind == "acquisition")
    assert acquisition.options["source_type"] == "hold"
    assert acquisition.data["hold_source"]["archive_id"] == ARCHIVE_ID
    assert acquisition.data["hold_source"]["subject"] == {"platform": "youtube", "kind": "videos", "native_id": "example0001"}
    assert acquisition.data["hold_source"]["acquisition_id"] == "acq_opus_1"
    assert acquisition.data["hold_source"]["artifact_id"] == "art-audio"
    assert acquisition.data["hold_source"]["sha256"] == audio_art["sha256"]
    assert acquisition.data["hold_source"]["size"] == audio_art["size"]
    assert acquisition.data["hold_source"]["locator"] == audio_art["holding"]["locator"]

    custody = next(r for r in records if r.kind == "source-custody")
    assert custody.data["disposition"] == "cited"
    assert custody.data["custodian"] == "mediahold"
    assert custody.data["archive_id"] == ARCHIVE_ID
    assert custody.data["hold_acquisition_id"] == "acq_opus_1"
    assert custody.data["artifact_id"] == "art-audio"
    assert custody.data["holding"]["locator"] == audio_art["holding"]["locator"]

    # Verified supplier metadata reflects audio format 251 from selection.json, NOT video final-info.json!
    info_member = next(item for item in manifest.files if item.role == "supplier-info-json")
    info_doc = json.loads(read_bytes(bundle_dir / info_member.path))
    assert info_doc["id"] == "example0001"
    assert info_doc["title"] == "Example Title"
    assert info_doc["channel"] == "Example Channel"
    assert info_doc["upload_date"] == "20260102"
    assert info_doc["format_id"] == "251"
    assert info_doc["vcodec"] == "none"
    assert info_doc["acodec"] == "opus"
    assert info_doc["language"] == "en"
    assert "width" not in info_doc and "height" not in info_doc
    assert "WRONG VIDEO" not in json.dumps(info_doc)

    # Exported meta.json & directory structure use synthesized metadata.
    export_path = Path(result["export_path"])
    assert export_path.is_file() and "[example0001]" in export_path.parent.name
    meta_doc = json.loads((export_path.parent / "meta.json").read_text("utf-8"))
    assert meta_doc == info_doc

    # `evidence view` verifies the bundle and exposes source, bound supplier info JSON, and hold coordinates.
    viewed = view_bundle(bundle_dir)
    assert viewed["source"]["video_id"] == "example0001"
    assert viewed["source"]["title"] == "Example Title"
    assert viewed["source"]["supplier_asserted"] is True
    assert viewed["acquisition"]["format_id"] == "251"
    assert viewed["acquisition"]["info_json"]["member"]["path"] == info_member.path
    assert viewed["acquisition"]["media"]["member"] is None
    assert viewed["acquisition"]["media"]["sha256"] == audio_art["sha256"]
    assert viewed["acquisition"]["hold"]["custodian"] == "mediahold"
    assert viewed["acquisition"]["hold"]["archive_id"] == ARCHIVE_ID
    assert viewed["acquisition"]["hold"]["subject"] == {"platform": "youtube", "kind": "videos", "native_id": "example0001"}
    assert viewed["acquisition"]["hold"]["acquisition_id"] == "acq_opus_1"
    assert viewed["acquisition"]["hold"]["artifact_id"] == "art-audio"
    assert viewed["acquisition"]["hold"]["disposition"] == "cited"

    # Cited held file is directly resolvable offline via custody.resolve_source.
    work = tmp_path / "resolve-work"
    work.mkdir()
    resolved_path = resolve_source(
        bundle_dir, manifest, acquisition, work, custody={},
        custodian_runner=lambda *a, **k: pytest.fail("cited holding should resolve directly without CLI"),
    )
    assert resolved_path == (hold.root / audio_art["holding"]["locator"]).resolve()

    # Re-running the same --hold subject reuses the finished job cleanly.
    assert cli.main([
        "run", "--hold", str(hold.root), subject,
        "--backend", "fixture", "--offline", "--regions", "off",
        "--output-dir", str(out_dir), "--json",
    ]) == 0
    reused = json.loads(capsys.readouterr().out)
    assert reused["status"] == "succeeded" and reused["reused"] is True
    assert reused["bundle"]["job_id"] == result["bundle"]["job_id"]


@pytest.mark.parametrize("sample_key,role,audio_codec,expected_policy", [
    ("muxed_opus_mkv", "derivative", "opus", "opus-remux"),
    ("muxed_aac_mkv", "media", "aac", "opus-transcode"),
])
def test_hold_muxed_mkv_fallback_extracts_audio_offline_without_duplicating_video(
        isolated_process, tmp_path, media_samples, monkeypatch, capsys,
        sample_key, role, audio_codec, expected_policy):
    hold = ScratchHold(tmp_path / "hold")
    subject = "youtube/videos/example0002"
    formats = [
        {"format_id": "313", "vcodec": "vp9", "acodec": "none", "ext": "webm"},
        {"format_id": "251", "vcodec": "none", "acodec": audio_codec, "ext": "webm",
         "language": "en", "language_preference": 10, "format_note": "original"},
    ]
    selection_bytes = _selection_document(
        "example0002",
        formats=formats,
        selected_formats=[
            {"format_id": "313", "vcodec": "vp9", "acodec": "none", "ext": "webm"},
            {"format_id": "251", "vcodec": "none", "acodec": audio_codec, "ext": "webm", "language": "en"},
        ],
        title="Muxed Video Example",
    )
    mkv_art = hold.artifact(
        artifact_id="art-mkv",
        role=role,
        format_id="assembled" if role == "derivative" else "313+251",
        container="mkv",
        locator=f"youtube/videos/example0002/renditions/self/muxed/{sample_key}.mkv",
        data=media_samples[sample_key],
        streams=[
            {"index": 0, "kind": "video", "codec": "mpeg4", "language": None, "width": 64, "height": 64, "duration": 1.0},
            {"index": 1, "kind": "audio", "codec": audio_codec, "language": "en", "width": None, "height": None, "duration": 1.0},
        ],
    )
    artifacts = [
        hold.artifact(artifact_id="art-sub", role="subtitle", container="vtt",
                      locator="youtube/videos/example0002/captures/acq_2/en.vtt", data=b"WEBVTT\n"),
        hold.artifact(artifact_id="art-sel", role="extractor_output", container="json",
                      locator="youtube/videos/example0002/captures/acq_2/meta.json", data=selection_bytes),
        mkv_art,
    ]
    hold.add_capture(subject, _capture(subject, "acq_mkv_1", artifacts,
                                       canonical_url="https://www.youtube.com/watch?v=example0002"))

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    log_path = tmp_path / "calls.jsonl"
    hold.install_cli(bin_dir, log_path)
    _fixture_env(tmp_path, monkeypatch, bin_dir=bin_dir)

    bundle_dir = tmp_path / "bundle"
    assert cli.main([
        "run", "--hold", str(hold.root), subject,
        "--bundle-dir", str(bundle_dir),
        "--backend", "fixture", "--offline", "--regions", "off", "--json",
    ]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "succeeded"
    assert result["text"] == "Offline hold transcript."
    assert verify_bundle(bundle_dir) == ()

    manifest, records = _records(bundle_dir)
    roles = {item.role for item in manifest.files}
    assert "acquired-media" not in roles
    assert "retained-audio" not in roles

    acquisition = next(r for r in records if r.kind == "acquisition")
    assert acquisition.data["hold_source"]["artifact_id"] == "art-mkv"
    assert acquisition.data["hold_source"]["sha256"] == mkv_art["sha256"]
    assert acquisition.data["hold_source"]["size"] == mkv_art["size"]

    retained = next(r for r in records if r.kind == "retained-audio")
    assert retained.options["policy"] == expected_policy
    assert retained.data["derived"] is True
    assert retained.data["input"]["sha256"] == mkv_art["sha256"]

    custody = next(r for r in records if r.kind == "source-custody")
    assert custody.data["disposition"] == "cited"
    assert custody.data["holding"]["locator"] == mkv_art["holding"]["locator"]

    viewed = view_bundle(bundle_dir)
    assert viewed["source"]["title"] == "Muxed Video Example"
    assert viewed["acquisition"]["media"]["member"] is None
    assert viewed["retained_audio"]["derived_from_sha256"] == mkv_art["sha256"]
    assert viewed["retained_audio"]["member"] is None


def test_hold_dubbed_audio_disambiguation_and_dub_only_rejection(tmp_path):
    formats = [
        {"format_id": "251", "vcodec": "none", "acodec": "opus", "ext": "webm",
         "language": "en", "language_preference": 10, "format_note": "original"},
        {"format_id": "251-es", "vcodec": "none", "acodec": "opus", "ext": "webm",
         "language": "es", "language_preference": -1, "format_note": "dubbed"},
    ]
    selection = _selection_document("example0003", formats=formats, selected_formats=[formats[0], formats[1]])

    # Both original and dubbed held -> picks unambiguous original `251`.
    hold_both = ScratchHold(tmp_path / "hold-both")
    subject = "youtube/videos/example0003"
    dub_art = hold_both.artifact(
        artifact_id="art-dub", role="media", format_id="251-es", container="webm",
        locator="youtube/videos/example0003/renditions/self/251-es/dub.webm",
        data=b"dubbed-audio-bytes",
        streams=[{"index": 0, "kind": "audio", "codec": "opus", "language": "es", "width": None, "height": None, "duration": 1.0}],
    )
    orig_art = hold_both.artifact(
        artifact_id="art-orig", role="media", format_id="251", container="webm",
        locator="youtube/videos/example0003/renditions/self/251/orig.webm",
        data=b"original-audio-bytes",
        streams=[{"index": 0, "kind": "audio", "codec": "opus", "language": "en", "width": None, "height": None, "duration": 1.0}],
    )
    sel_art = hold_both.artifact(
        artifact_id="art-sel", role="extractor_output", container="json",
        locator="youtube/videos/example0003/captures/acq_1/sel.json", data=selection,
    )
    hold_both.add_capture(subject, _capture(subject, "acq_both", [dub_art, orig_art, sel_art]))
    resolved = mediahold.resolve_hold_subject(hold_both.root, subject, invoke=hold_both)
    assert resolved.artifact_id == "art-orig"
    assert resolved.format_id == "251"
    assert resolved.supplier_metadata["language"] == "en"

    # Dubbed-only held when original is English -> refuses closed rather than misattributing dub.
    hold_dub_only = ScratchHold(tmp_path / "hold-dub-only")
    dub_only = hold_dub_only.artifact(
        artifact_id="art-dub", role="media", format_id="251-es", container="webm",
        locator="youtube/videos/example0003/renditions/self/251-es/dub.webm",
        data=b"dubbed-audio-bytes",
        streams=[{"index": 0, "kind": "audio", "codec": "opus", "language": "es", "width": None, "height": None, "duration": 1.0}],
    )
    sel_only = hold_dub_only.artifact(
        artifact_id="art-sel", role="extractor_output", container="json",
        locator="youtube/videos/example0003/captures/acq_1/sel.json", data=selection,
    )
    hold_dub_only.add_capture(subject, _capture(subject, "acq_dub", [dub_only, sel_only]))
    with pytest.raises(ProviderFailure) as caught:
        mediahold.resolve_hold_subject(hold_dub_only.root, subject, invoke=hold_dub_only)
    assert caught.value.problem.field == "source.hold"
    assert "dubbed" in caught.value.problem.message


@pytest.mark.parametrize("case", [
    "tampered-sha256",
    "size-mismatch",
    "archive-uuid-mismatch-expected",
    "archive-uuid-mismatch-resolve",
    "symlink-escape-file",
    "symlink-escape-dir",
    "missing-subject",
    "non-media-only",
    "video-only-no-audio",
    "ambiguous-two-audio-renditions",
    "ambiguous-two-languages-no-original",
    "ambiguous-dual-audio-mkv",
    "tampered-selection-json",
])
def test_hold_integrity_and_boundary_failures_fail_closed(tmp_path, case):
    hold = ScratchHold(tmp_path / "hold")
    subject = "youtube/videos/example0004"
    expected_archive_id = None

    if case == "missing-subject":
        pass
    elif case == "non-media-only":
        artifacts = [
            hold.artifact(artifact_id="art-sub", role="subtitle", container="vtt",
                          locator="youtube/videos/example0004/captures/acq/en.vtt", data=b"WEBVTT\n"),
            hold.artifact(artifact_id="art-sidecar", role="sidecar", container="json",
                          locator="youtube/videos/example0004/captures/acq/notes.json", data=b'{"schema":"other/1"}'),
            hold.artifact(artifact_id="art-thumb", role="thumbnail", container="jpg",
                          locator="youtube/videos/example0004/captures/acq/thumb.jpg", data=b"\xff\xd8"),
        ]
        hold.add_capture(subject, _capture(subject, "acq_nonmedia", artifacts))
    elif case == "video-only-no-audio":
        vid = hold.artifact(
            artifact_id="art-vid", role="media", format_id="313", container="mkv",
            locator="youtube/videos/example0004/renditions/self/313/vid.mkv",
            data=b"video-only-bytes",
            streams=[{"index": 0, "kind": "video", "codec": "mpeg4", "language": None, "width": 64, "height": 64, "duration": 1.0}],
        )
        hold.add_capture(subject, _capture(subject, "acq_vidonly", [vid]))
    elif case == "ambiguous-two-audio-renditions":
        a1 = hold.artifact(
            artifact_id="art-a1", role="media", format_id="a1", container="webm",
            locator="youtube/videos/example0004/renditions/self/a1/a1.webm",
            data=b"audio track one bytes",
            streams=[{"index": 0, "kind": "audio", "codec": "opus", "language": None, "width": None, "height": None, "duration": 1.0}],
        )
        a2 = hold.artifact(
            artifact_id="art-a2", role="media", format_id="a2", container="webm",
            locator="youtube/videos/example0004/renditions/self/a2/a2.webm",
            data=b"audio track two bytes different",
            streams=[{"index": 0, "kind": "audio", "codec": "opus", "language": None, "width": None, "height": None, "duration": 1.0}],
        )
        hold.add_capture(subject, _capture(subject, "acq_ambig", [a1, a2]))
    elif case == "ambiguous-two-languages-no-original":
        formats = [
            {"format_id": "251-en", "vcodec": "none", "acodec": "opus", "language": "en"},
            {"format_id": "251-es", "vcodec": "none", "acodec": "opus", "language": "es"},
        ]
        sel = hold.artifact(
            artifact_id="art-sel", role="extractor_output", container="json",
            locator="youtube/videos/example0004/captures/acq/sel.json",
            data=_selection_document("example0004", formats=formats, selected_formats=formats),
        )
        a1 = hold.artifact(
            artifact_id="art-en", role="media", format_id="251-en", container="webm",
            locator="youtube/videos/example0004/renditions/self/251-en/en.webm",
            data=b"english bytes",
            streams=[{"index": 0, "kind": "audio", "codec": "opus", "language": "en", "width": None, "height": None, "duration": 1.0}],
        )
        hold.add_capture(subject, _capture(subject, "acq_langs", [a1, sel]))
    elif case == "ambiguous-dual-audio-mkv":
        dual = hold.artifact(
            artifact_id="art-dual", role="derivative", format_id="assembled", container="mkv",
            locator="youtube/videos/example0004/renditions/self/assembled/dual.mkv",
            data=b"dual-audio-mkv-bytes",
            streams=[
                {"index": 0, "kind": "video", "codec": "mpeg4", "language": None, "width": 64, "height": 64, "duration": 1.0},
                {"index": 1, "kind": "audio", "codec": "opus", "language": "en", "width": None, "height": None, "duration": 1.0},
                {"index": 2, "kind": "audio", "codec": "opus", "language": "es", "width": None, "height": None, "duration": 1.0},
            ],
        )
        hold.add_capture(subject, _capture(subject, "acq_dual", [dual]))
    else:
        art = hold.artifact(
            artifact_id="art-audio", role="media", format_id="251", container="webm",
            locator="youtube/videos/example0004/renditions/self/251/audio.webm",
            data=b"exact held bytes 1234",
            streams=[{"index": 0, "kind": "audio", "codec": "opus", "language": "en", "width": None, "height": None, "duration": 1.0}],
        )
        artifacts = [art]
        if case == "tampered-selection-json":
            sel = hold.artifact(
                artifact_id="art-sel", role="extractor_output", container="json",
                locator="youtube/videos/example0004/captures/acq/sel.json",
                data=_selection_document("example0004", formats=[], selected_formats=[]),
            )
            artifacts.append(sel)
            (hold.root / sel["holding"]["locator"]).write_bytes(b'{"tampered": true}')
        hold.add_capture(subject, _capture(subject, "acq_1", artifacts))

        held_file = hold.root / art["holding"]["locator"]
        if case == "tampered-sha256":
            held_file.write_bytes(b"EXACT held bytes 1234")  # same byte length, different SHA-256
        elif case == "size-mismatch":
            held_file.write_bytes(b"exact held bytes 1234 extra")
        elif case == "archive-uuid-mismatch-expected":
            expected_archive_id = OTHER_ARCHIVE_ID
        elif case == "archive-uuid-mismatch-resolve":
            hold.resolve_archive_id_override = OTHER_ARCHIVE_ID
        elif case == "symlink-escape-file":
            outside = tmp_path / "outside.webm"
            outside.write_bytes(b"exact held bytes 1234")
            held_file.unlink()
            held_file.symlink_to(outside)
        elif case == "symlink-escape-dir":
            outside_dir = tmp_path / "outside-dir"
            outside_dir.mkdir()
            (outside_dir / "audio.webm").write_bytes(b"exact held bytes 1234")
            parent = held_file.parent
            held_file.unlink()
            parent.rmdir()
            parent.symlink_to(outside_dir, target_is_directory=True)

    with pytest.raises(ProviderFailure) as caught:
        mediahold.resolve_hold_subject(hold.root, subject, expected_archive_id=expected_archive_id, invoke=hold)
    assert caught.value.problem.field == "source.hold"


def test_hold_plan_offline_policy_sha256_agrees_with_setup_policy_and_path_strictness(
        tmp_path, policy, capsys):
    hold = ScratchHold(tmp_path / "real-hold")
    subject = "youtube/videos/example0005"
    art = hold.artifact(
        artifact_id="art-audio", role="media", format_id="251", container="webm",
        locator="youtube/videos/example0005/renditions/self/251/audio.webm",
        data=b"synthetic-opus-bytes",
        streams=[{"index": 0, "kind": "audio", "codec": "opus", "language": "en", "width": None, "height": None, "duration": 1.0}],
    )
    hold.add_capture(subject, _capture(subject, "acq_plan", [art]))

    assets_dir = tmp_path / "assets"
    assets_dir.mkdir()
    install_assets(policy, assets_dir, profile="cpu")

    # Baseline policy digest from `depose setup policy`.
    assert commands.setup_command(["policy", "--offline", "--regions", "off", "--json"]) == 0
    expected_policy = json.loads(capsys.readouterr().out)["policy_sha256"]

    # `depose plan --hold ROOT SUBJECT --offline --json` matches exact policy_sha256 offline.
    code = commands.plan_command(
        ["--hold", str(hold.root), subject, "--offline", "--regions", "off", "--json"],
        policy=policy, runner=FakeTools(duration=1), custodian_runner=hold,
    )
    planned = json.loads(capsys.readouterr().out)
    assert code == 0 and planned["status"] == "planned"
    assert planned["policy_sha256"] == expected_policy
    assert planned["route"].startswith("local:")

    # Broken symlink + `..` in `--hold` root path fails strictly AND still reports exact policy_sha256!
    broken = tmp_path / "broken-link"
    broken.symlink_to(tmp_path / "does-not-exist")
    broken_root = f"{broken}/../real-hold"
    code = commands.plan_command(
        ["--hold", broken_root, subject, "--offline", "--regions", "off", "--json"],
        policy=policy, runner=FakeTools(duration=1), custodian_runner=hold,
    )
    refused = json.loads(capsys.readouterr().out)
    assert code == 2 and refused["status"] == "refused"
    assert refused["problems"][0]["field"] == "source.hold"
    assert refused["policy_sha256"] == expected_policy

    # Non-directory file + `..` also fails strictly.
    plain_file = tmp_path / "not-a-dir"
    plain_file.write_text("file", encoding="utf-8")
    code = commands.run_command(["--hold", f"{plain_file}/../real-hold", subject, "--offline", "--json"])
    refused_run = json.loads(capsys.readouterr().out)
    assert code == 2 and refused_run["problems"][0]["field"] == "source.hold"


def test_hold_cli_conflicts_and_request_document_round_trip(tmp_path, capsys):
    # Positional source + --hold refuses clearly.
    assert commands.run_command([str(tmp_path / "clip.wav"), "--hold", str(tmp_path), "youtube/videos/example0001", "--json"]) == 2
    problem, = json.loads(capsys.readouterr().out)["problems"]
    assert problem["field"] == "source.hold" and "cannot be combined" in problem["message"]

    # URL + --hold refuses clearly.
    assert commands.run_command(["https://example.invalid/watch", "--hold", str(tmp_path), "youtube/videos/example0001", "--json"]) == 2
    problem, = json.loads(capsys.readouterr().out)["problems"]
    assert problem["field"] == "source.hold"

    # --hold + --info-json refuses clearly.
    assert commands.run_command(["--hold", str(tmp_path), "youtube/videos/example0001", "--info-json", str(tmp_path / "a.json"), "--json"]) == 2
    problem, = json.loads(capsys.readouterr().out)["problems"]
    assert problem["field"] == "source.info_json"

    # Invalid subject syntax refuses clearly.
    for bad_subject in ("youtube/videos", "/videos/id", "youtube//id", "youtube/videos/", "youtube/../id"):
        assert commands.run_command(["--hold", str(tmp_path), bad_subject, "--json"]) == 2
        problem, = json.loads(capsys.readouterr().out)["problems"]
        assert problem["field"] == "source.hold"

    # Structured JSON --request round-trips cleanly and matches CLI flag form.
    doc = {"source": {"hold": {"root": str(tmp_path), "subject": "youtube/videos/example0001", "archive_id": ARCHIVE_ID}}}
    req_json = commands.parse_run_request(["--request", "-"], stdin=io.StringIO(json.dumps(doc)))
    assert req_json["source.hold"] == (str(tmp_path), "youtube/videos/example0001", ARCHIVE_ID)
    assert Request.from_stored(req_json.stored()) == req_json
    assert req_json.document()["source"]["hold"] == doc["source"]["hold"]


def test_hold_keep_source_same_archive_skips_redeposit_and_local_keep_honors_flag(
        context, tmp_path):
    base, policy, store = context
    assets = tmp_path / "assets"
    assets.mkdir()
    install_assets(policy, assets, profile="cpu")
    hold = ScratchHold(tmp_path / "hold")
    subject = "youtube/videos/example0006"
    art = hold.artifact(
        artifact_id="art-mkv", role="derivative", format_id="assembled", container="mkv",
        locator="youtube/videos/example0006/renditions/self/assembled/video.mkv",
        data=b"synthetic-muxed-aac-mkv-bytes",
        streams=[
            {"index": 0, "kind": "video", "codec": "mpeg4", "language": None, "width": 64, "height": 64, "duration": 1.0},
            {"index": 1, "kind": "audio", "codec": "aac", "language": "en", "width": None, "height": None, "duration": 1.0},
        ],
    )
    hold.add_capture(subject, _capture(subject, "acq_keep", [art]))

    # Case 1: --keep-source with [custody] pointing to the SAME archive UUID -> zero deposit, no raw video copy!
    same_bundle = tmp_path / "bundle-same-archive"
    req_same = setups.resolve(call={
        "source.hold": (str(hold.root), subject),
        "output.bundle_dir": str(same_bundle),
        "regions.mode": "off",
        "routing.offline": True,
        "custody.retain_source": True,
        "custody.custodian": "mediahold",
        "custody.root": str(hold.root),
        "custody.archive_id": ARCHIVE_ID,
    })
    env_same = provide(req_same, store=store, policy=policy, runner=FakeTools(duration=1, codec="aac"),
                       worker=fake_worker, custodian_runner=hold)
    assert env_same.status.processing is Processing.SUCCEEDED
    assert verify_bundle(same_bundle) == ()
    assert [verb for verb, _ in hold.calls] == ["resolve", "resolve"]  # availability + subject read; ZERO deposit!
    manifest_same, records_same = _records(same_bundle)
    roles_same = {item.role for item in manifest_same.files}
    assert "acquired-media" not in roles_same
    assert "retained-audio" in roles_same  # derived Opus retained for non-Opus/muxed video when retain_source=True
    custody_same = next(r for r in records_same if r.kind == "source-custody")
    assert custody_same.data["disposition"] == "held"
    assert custody_same.data["archive_id"] == ARCHIVE_ID

    # Case 2: explicit --keep-source with NO [custody] configured -> retains locally in bundle.
    local_bundle = tmp_path / "bundle-local-keep"
    req_local = setups.resolve(call={
        "source.hold": (str(hold.root), subject),
        "output.bundle_dir": str(local_bundle),
        "regions.mode": "off",
        "routing.offline": True,
        "custody.retain_source": True,
    })
    env_local = provide(req_local, store=store, policy=policy, runner=FakeTools(duration=1, codec="aac"),
                        worker=fake_worker, custodian_runner=hold)
    assert env_local.status.processing is Processing.SUCCEEDED
    assert verify_bundle(local_bundle) == ()
    manifest_local, records_local = _records(local_bundle)
    assert "acquired-media" in {item.role for item in manifest_local.files}
    custody_local = next(r for r in records_local if r.kind == "source-custody")
    assert custody_local.data["disposition"] == "retained-locally"


def test_hold_streaming_hash_never_uses_whole_file_read_bytes(tmp_path, monkeypatch):
    hold = ScratchHold(tmp_path / "hold")
    subject = "youtube/videos/example0007"
    art = hold.artifact(
        artifact_id="art-big", role="media", format_id="251", container="webm",
        locator="youtube/videos/example0007/renditions/self/251/big.webm",
        data=b"0123456789abcdef" * 1024,
        streams=[{"index": 0, "kind": "audio", "codec": "opus", "language": "en", "width": None, "height": None, "duration": 1.0}],
    )
    hold.add_capture(subject, _capture(subject, "acq_stream", [art]))
    held_path = (hold.root / art["holding"]["locator"]).resolve()

    orig_read_bytes = Path.read_bytes

    def guarded_read_bytes(self):
        if self.resolve(strict=False) == held_path:
            pytest.fail("held media must be streamed, never read_bytes() into RAM")
        return orig_read_bytes(self)

    monkeypatch.setattr(Path, "read_bytes", guarded_read_bytes)
    resolved = mediahold.resolve_hold_subject(hold.root, subject, invoke=hold)
    assert str(resolved.content.sha256) == art["sha256"]
    assert resolved.content.bytes == art["size"]


def test_hold_private_retention_mode_works_offline(tmp_path, policy):
    hold = ScratchHold(tmp_path / "hold")
    subject = "youtube/videos/example0008"
    art = hold.artifact(
        artifact_id="art-audio", role="media", format_id="251", container="webm",
        locator="youtube/videos/example0008/renditions/self/251/audio.webm",
        data=b"synthetic-opus-bytes",
        streams=[{"index": 0, "kind": "audio", "codec": "opus", "language": "en", "width": None, "height": None, "duration": 1.0}],
    )
    hold.add_capture(subject, _capture(subject, "acq_priv", [art]))
    assets = tmp_path / "assets"
    assets.mkdir()
    install_assets(policy, assets, profile="cpu")
    req = setups.resolve(call={
        "source.hold": (str(hold.root), subject),
        "output.retention": "none",
        "regions.mode": "off",
        "routing.offline": True,
    })
    outcome = engine.execute(req, policy=policy, runner=FakeTools(duration=1), worker=fake_worker, custodian_runner=hold)
    res = engine.result("run", outcome)
    assert res.status == "succeeded" and res.text == "Example" and res.bundle is None


def test_hold_unprobed_deposited_media_and_probed_dual_audio_refusal(
        isolated_process, tmp_path, media_samples, monkeypatch, capsys):
    """CLI-deposited mediahold artifacts with `streams: []` work and still enforce ffprobe single-audio checks."""
    hold = ScratchHold(tmp_path / "hold")
    good_subject = "example/recordings/unprobed0001"
    good_art = hold.artifact(
        artifact_id="file-1", role="media", format_id=None, container="webm",
        locator="example/recordings/unprobed0001/renditions/self/media/audio.webm",
        data=media_samples["opus_webm"],
        streams=[],
    )
    hold.add_capture(good_subject, _capture(good_subject, "acq_unprobed_1", [good_art], canonical_url=None))

    dual_subject = "example/recordings/unprobed_dual"
    dual_art = hold.artifact(
        artifact_id="file-1", role="media", format_id=None, container="mkv",
        locator="example/recordings/unprobed_dual/renditions/self/media/dual.mkv",
        data=media_samples["dual_audio_mkv"],
        streams=[],
    )
    hold.add_capture(dual_subject, _capture(dual_subject, "acq_unprobed_2", [dual_art], canonical_url=None))

    _fixture_env(tmp_path, monkeypatch)

    bundle_ok = tmp_path / "bundle-ok"
    assert commands.run_command([
        "--hold", str(hold.root), good_subject,
        "--bundle-dir", str(bundle_ok), "--backend", "fixture", "--offline", "--regions", "off", "--json",
    ], custodian_runner=hold) == 0
    ok_res = json.loads(capsys.readouterr().out)
    assert ok_res["status"] == "succeeded" and ok_res["text"] == "Offline hold transcript."
    assert verify_bundle(bundle_ok) == ()

    bundle_dual = tmp_path / "bundle-dual"
    assert commands.run_command([
        "--hold", str(hold.root), dual_subject,
        "--bundle-dir", str(bundle_dual), "--backend", "fixture", "--offline", "--regions", "off", "--json",
    ], custodian_runner=hold) == 2
    dual_res = json.loads(capsys.readouterr().out)
    assert dual_res["status"] == "refused" and dual_res["problems"][0]["field"] == "source.hold"
    assert "audio streams" in dual_res["problems"][0]["message"]


def test_hold_child_processes_consume_private_verified_snapshot_with_local_protocol_boundary(
        tmp_path, policy):
    """Child ffprobe/ffmpeg calls receive a privately verified read-only snapshot and `-protocol_whitelist file`."""
    hold = ScratchHold(tmp_path / "hold")
    subject = "youtube/videos/example0009"
    art = hold.artifact(
        artifact_id="art-audio", role="media", format_id="251", container="webm",
        locator="youtube/videos/example0009/renditions/self/251/audio.webm",
        data=b"verified-opus-payload-0123",
        streams=[{"index": 0, "kind": "audio", "codec": "opus", "language": "en", "width": None, "height": None, "duration": 1.0}],
    )
    hold.add_capture(subject, _capture(subject, "acq_snap", [art]))
    original_held = (hold.root / art["holding"]["locator"]).resolve()

    assets = tmp_path / "assets"
    assets.mkdir()
    install_assets(policy, assets, profile="cpu")

    seen_probe_paths: list[Path] = []
    seen_whitelists: list[tuple[str, str]] = []
    base_tools = FakeTools(duration=1)

    def inspecting_runner(argv):
        if argv[0] in ("ffprobe", "ffmpeg") and argv[1] != "-version":
            assert "-protocol_whitelist" in argv
            wl = argv[argv.index("-protocol_whitelist") + 1]
            seen_whitelists.append((argv[0], wl))
            assert wl == "file"
            media_arg = Path(argv[argv.index("-i") + 1] if argv[0] == "ffmpeg" else argv[-1])
            if argv[0] == "ffprobe" and "-show_streams" in argv:
                seen_probe_paths.append(media_arg)
                assert media_arg.resolve() != original_held
                assert (media_arg.stat().st_mode & 0o777) == 0o400
                # Even if the original file inside the archive is mutated now, the private snapshot is untouched.
                original_held.write_bytes(b"MUTATED-IN-ARCHIVE-XXXXXXX")
                assert media_arg.read_bytes() == b"verified-opus-payload-0123"
        return base_tools(argv)

    req = setups.resolve(call={
        "source.hold": (str(hold.root), subject),
        "regions.mode": "off",
        "routing.offline": True,
    })
    planned = engine.plan(req, policy=policy, runner=inspecting_runner, custodian_runner=hold)
    assert planned.status == "planned"
    assert seen_probe_paths and seen_whitelists
    # Private staging directory is removed immediately after plan completes.
    assert all(not path.exists() for path in seen_probe_paths)

    # Restore file and verify internal symlinks inside the hold root are also refused by O_NOFOLLOW walk.
    original_held.write_bytes(b"verified-opus-payload-0123")
    real_sub = hold.root / "youtube/videos/example0009/renditions/self/real"
    real_sub.mkdir(parents=True)
    (real_sub / "audio.webm").write_bytes(b"verified-opus-payload-0123")
    link_sub = hold.root / "youtube/videos/example0009/renditions/self/link"
    link_sub.symlink_to(real_sub, target_is_directory=True)
    internal_link_art = {
        **art,
        "artifact_id": "art-link",
        "holding": {**art["holding"], "locator": "youtube/videos/example0009/renditions/self/link/audio.webm"},
    }
    hold.subjects[subject] = [_capture(subject, "acq_link", [internal_link_art])]
    with pytest.raises(ProviderFailure) as caught:
        mediahold.resolve_hold_subject(hold.root, subject, invoke=hold)
    assert caught.value.problem.field == "source.hold"
    assert "escapes" in caught.value.problem.message

    # Crafted HLS playlist pointing to an HTTP URL fails closed under `-protocol_whitelist file`.
    playlist = b"#EXTM3U\n#EXT-X-VERSION:3\n#EXT-X-TARGETDURATION:1\n#EXTINF:1.0,\nhttp://127.0.0.1:9/seg.ts\n#EXT-X-ENDLIST\n"
    hold_m3u8 = ScratchHold(tmp_path / "hold-m3u8")
    m3u8_subj = "example/recordings/playlist0001"
    m3u8_art = hold_m3u8.artifact(
        artifact_id="art-m3u8", role="media", format_id=None, container="m3u8",
        locator="example/recordings/playlist0001/renditions/self/media/list.m3u8",
        data=playlist, streams=[],
    )
    hold_m3u8.add_capture(m3u8_subj, _capture(m3u8_subj, "acq_m3u8", [m3u8_art], canonical_url=None))
    with pytest.raises(ProviderFailure):
        mediahold.resolve_hold_subject(hold_m3u8.root, m3u8_subj, invoke=hold_m3u8)


def test_hold_unprobed_artifacts_and_captures_rank_actual_audio_eligibility(tmp_path, media_samples):
    """Unprobed video-only artifacts/captures are probed and discarded rather than causing ambiguity or masking audio."""
    hold = ScratchHold(tmp_path / "hold")
    subject = "example/recordings/unprobed_rank"

    # Case 1: Single capture with unprobed Opus + unprobed video-only MKV -> selects Opus unambiguously.
    vid_art = hold.artifact(
        artifact_id="art-vid", role="media", format_id=None, container="mkv",
        locator="example/recordings/unprobed_rank/renditions/self/media/video.mkv",
        data=media_samples["video_only_mkv"], streams=[],
    )
    opus_art = hold.artifact(
        artifact_id="art-opus", role="media", format_id=None, container="webm",
        locator="example/recordings/unprobed_rank/renditions/self/media/audio.webm",
        data=media_samples["opus_webm"], streams=[],
    )
    hold.add_capture(subject, _capture(subject, "acq_older", [vid_art, opus_art],
                                       captured_at="2026-01-01T10:00:00Z", canonical_url=None))
    resolved = mediahold.resolve_hold_subject(hold.root, subject, invoke=hold)
    assert resolved.acquisition_id == "acq_older"
    assert resolved.artifact_id == "art-opus"
    assert resolved.is_audio_only is True

    # Case 2: Adding a newer unprobed video-only capture does NOT mask the older Opus capture.
    newer_vid = hold.artifact(
        artifact_id="art-vid-new", role="media", format_id=None, container="mkv",
        locator="example/recordings/unprobed_rank/renditions/self/media/video_new.mkv",
        data=media_samples["video_only_mkv"], streams=[],
    )
    hold.add_capture(subject, _capture(subject, "acq_newer_vidonly", [newer_vid],
                                       captured_at="2026-01-02T10:00:00Z", canonical_url=None))
    resolved_still = mediahold.resolve_hold_subject(hold.root, subject, invoke=hold)
    assert resolved_still.acquisition_id == "acq_older"
    assert resolved_still.artifact_id == "art-opus"

    # Case 3: Tampered unprobed video-only capture still fails closed with integrity refusal.
    (hold.root / newer_vid["holding"]["locator"]).write_bytes(b"tampered" + b"0" * (newer_vid["size"] - 8))
    with pytest.raises(ProviderFailure) as tampered:
        mediahold.resolve_hold_subject(hold.root, subject, invoke=hold)
    assert tampered.value.problem.field == "source.hold"
    assert "SHA-256" in tampered.value.problem.message

    # Case 4: Two distinct unprobed Opus files in one capture STILL refuse as ambiguous.
    hold_ambig = ScratchHold(tmp_path / "hold-ambig")
    ambig_subj = "example/recordings/unprobed_ambig"
    o1 = hold_ambig.artifact(
        artifact_id="art-o1", role="media", format_id=None, container="webm",
        locator="example/recordings/unprobed_ambig/renditions/self/media/a1.webm",
        data=media_samples["opus_webm"], streams=[],
    )
    o2 = hold_ambig.artifact(
        artifact_id="art-o2", role="media", format_id=None, container="mkv",
        locator="example/recordings/unprobed_ambig/renditions/self/media/a2.mkv",
        data=media_samples["muxed_opus_mkv"], streams=[],
    )
    # Two audio-only distinct unprobed Opus files: generate a second distinct opus via fake probe.
    o2_audio = hold_ambig.artifact(
        artifact_id="art-o2-audio", role="media", format_id=None, container="webm",
        locator="example/recordings/unprobed_ambig/renditions/self/media/a2.webm",
        data=media_samples["opus_webm"].read_bytes() + b"\x00", streams=[],
    )
    hold_ambig.add_capture(ambig_subj, _capture(ambig_subj, "acq_two_audio", [o1, o2_audio], canonical_url=None))
    with pytest.raises(ProviderFailure) as ambig_err:
        mediahold.resolve_hold_subject(hold_ambig.root, ambig_subj, invoke=hold_ambig, runner=FakeTools(duration=1))
    assert ambig_err.value.problem.field == "source.hold"
    assert "ambiguous" in ambig_err.value.problem.message
    _ = o2


def test_hold_rejects_contradictory_selected_and_probed_stream_evidence_and_normalizes_equivalents(
        tmp_path, policy):
    """Contradictory selected_formats rows or ffprobe stream metadata refuse; equivalent tags/codecs pass."""
    subject = "youtube/videos/example0010"
    inv_en = {"format_id": "251", "vcodec": "none", "acodec": "opus", "ext": "webm",
              "language": "en", "language_preference": 10, "format_note": "original"}

    # 1. Contradictory selected_formats rows (dubbed, wrong language, wrong codec, DRM) must refuse.
    for label, bad_selected in (
        ("dubbed", {"format_id": "251", "vcodec": "none", "acodec": "opus", "format_note": "dubbed"}),
        ("language", {"format_id": "251", "vcodec": "none", "acodec": "opus", "language": "es"}),
        ("codec", {"format_id": "251", "vcodec": "none", "acodec": "aac", "language": "en"}),
        ("drm", {"format_id": "251", "vcodec": "none", "acodec": "opus", "has_drm": True}),
    ):
        hold = ScratchHold(tmp_path / f"hold-sel-{label}")
        sel = hold.artifact(
            artifact_id="art-sel", role="extractor_output", container="json",
            locator="youtube/videos/example0010/captures/acq/sel.json",
            data=_selection_document("example0010", formats=[inv_en], selected_formats=[bad_selected]),
        )
        art = hold.artifact(
            artifact_id="art-audio", role="media", format_id="251", container="webm",
            locator="youtube/videos/example0010/renditions/self/251/audio.webm",
            data=b"opus-bytes",
            streams=[{"index": 0, "kind": "audio", "codec": "opus", "language": "en", "width": None, "height": None, "duration": 1.0}],
        )
        hold.add_capture(subject, _capture(subject, "acq_bad_sel", [sel, art]))
        with pytest.raises(ProviderFailure) as caught:
            mediahold.resolve_hold_subject(hold.root, subject, invoke=hold)
        assert caught.value.problem.field == "source.hold", label

    # 2. Agreeing English selection rows + Spanish-tagged ffprobe stream refuses BEFORE metadata/inference.
    hold_es = ScratchHold(tmp_path / "hold-probe-es")
    sel_ok = hold_es.artifact(
        artifact_id="art-sel", role="extractor_output", container="json",
        locator="youtube/videos/example0010/captures/acq/sel.json",
        data=_selection_document("example0010", formats=[inv_en],
                                 selected_formats=[{"format_id": "251", "vcodec": "none", "acodec": "opus", "language": "en"}]),
    )
    art_untagged = hold_es.artifact(
        artifact_id="art-audio", role="media", format_id="251", container="webm",
        locator="youtube/videos/example0010/renditions/self/251/audio.webm",
        data=b"opus-bytes",
        streams=[{"index": 0, "kind": "audio", "codec": "opus", "language": None, "width": None, "height": None, "duration": 1.0}],
    )
    hold_es.add_capture(subject, _capture(subject, "acq_probe_es", [sel_ok, art_untagged]))

    def probe_runner_with(codec_name="opus", lang="spa", disposition=None):
        base = FakeTools(duration=1, codec=codec_name)
        def run_fn(argv):
            if argv[0] == "ffprobe" and "-show_streams" in argv:
                stream = {"index": 0, "codec_type": "audio", "codec_name": codec_name,
                          "sample_rate": "48000", "channels": 2, "time_base": "1/1000",
                          "tags": {"language": lang} if lang else {},
                          "disposition": disposition or {}}
                body = json.dumps({"format": {"format_name": "matroska,webm", "duration": "1.0"}, "streams": [stream]}).encode()
                return subprocess.CompletedProcess(argv, 0, body, b"")
            return base(argv)
        return run_fn

    assets = tmp_path / "assets"
    assets.mkdir()
    install_assets(policy, assets, profile="cpu")
    req_es = setups.resolve(call={"source.hold": (str(hold_es.root), subject), "regions.mode": "off", "routing.offline": True})
    for bad_runner in (
        probe_runner_with(codec_name="opus", lang="spa"),
        probe_runner_with(codec_name="aac", lang="eng"),
        probe_runner_with(codec_name="opus", lang="eng", disposition={"dub": 1}),
    ):
        with pytest.raises(ProviderFailure) as caught:
            engine.plan(req_es, policy=policy, runner=bad_runner, custodian_runner=hold_es)
        assert caught.value.problem.field == "source.hold"

    # 3. Equivalent normalized spellings (`mp4a.40.2` == `aac`, `en-US` == `en` == `eng`) succeed cleanly.
    hold_eq = ScratchHold(tmp_path / "hold-equiv")
    inv_aac = {"format_id": "140", "vcodec": "none", "acodec": "mp4a.40.2", "ext": "m4a",
               "language": "en-US", "language_preference": 10, "format_note": "original"}
    sel_aac = hold_eq.artifact(
        artifact_id="art-sel", role="extractor_output", container="json",
        locator="youtube/videos/example0010/captures/acq/sel.json",
        data=_selection_document("example0010", formats=[inv_aac],
                                 selected_formats=[{"format_id": "140", "vcodec": "none", "acodec": "aac", "language": "en"}]),
    )
    art_aac = hold_eq.artifact(
        artifact_id="art-aac", role="media", format_id="140", container="m4a",
        locator="youtube/videos/example0010/renditions/self/140/audio.m4a",
        data=b"aac-bytes",
        streams=[{"index": 0, "kind": "audio", "codec": "aac", "language": "eng", "width": None, "height": None, "duration": 1.0}],
    )
    hold_eq.add_capture(subject, _capture(subject, "acq_equiv", [sel_aac, art_aac]))
    req_eq = setups.resolve(call={"source.hold": (str(hold_eq.root), subject), "regions.mode": "off", "routing.offline": True})
    planned_eq = engine.plan(req_eq, policy=policy, runner=probe_runner_with(codec_name="aac", lang="eng"), custodian_runner=hold_eq)
    assert planned_eq.status == "planned"


def test_hold_bounds_selection_and_resolve_document_allocations(tmp_path, monkeypatch):
    """Selection scan stops at the 2nd distinct match, enforces aggregate budget, and resolve bounds stdout."""
    hold = ScratchHold(tmp_path / "hold-bounds")
    subject = "youtube/videos/example0011"
    art = hold.artifact(
        artifact_id="art-audio", role="media", format_id="251", container="webm",
        locator="youtube/videos/example0011/renditions/self/251/audio.webm",
        data=b"opus-bytes",
        streams=[{"index": 0, "kind": "audio", "codec": "opus", "language": "en", "width": None, "height": None, "duration": 1.0}],
    )
    # 1. Put 2 valid distinct selection docs followed by a missing 3rd sidecar: stopping at #2 never opens #3!
    s1 = hold.artifact(
        artifact_id="art-s1", role="extractor_output", container="json",
        locator="youtube/videos/example0011/captures/acq/s1.json",
        data=_selection_document("example0011", formats=[], selected_formats=[], title="First"),
    )
    s2 = hold.artifact(
        artifact_id="art-s2", role="extractor_output", container="json",
        locator="youtube/videos/example0011/captures/acq/s2.json",
        data=_selection_document("example0011", formats=[], selected_formats=[], title="Second"),
    )
    s3_unopened = {
        "artifact_id": "art-s3", "child_id": None, "role": "extractor_output", "format_id": None,
        "container": "json", "streams": [], "size": 100, "sha256": "0" * 64,
        "holding": {"kind": "managed", "locator": "youtube/videos/example0011/captures/acq/does-not-exist.json",
                    "name": None, "verified_at": "2026-01-02T00:00:00Z"},
        "derived_from": [],
    }
    hold.add_capture(subject, _capture(subject, "acq_dup", [s1, s2, s3_unopened, art]))
    with pytest.raises(ProviderFailure) as dup_err:
        mediahold.resolve_hold_subject(hold.root, subject, invoke=hold)
    assert "multiple distinct" in dup_err.value.problem.message

    # 2. Aggregate sidecar byte budget is enforced across multiple small non-selection JSON sidecars.
    hold_budget = ScratchHold(tmp_path / "hold-budget")
    small_json = b'{"schema": "other/1", "pad": "' + (b"x" * 600) + b'"}'
    sidecars = [
        hold_budget.artifact(
            artifact_id=f"art-sc-{i}", role="sidecar", container="json",
            locator=f"youtube/videos/example0011/captures/acq/sc-{i}.json", data=small_json,
        )
        for i in range(3)
    ]
    art_b = hold_budget.artifact(
        artifact_id="art-audio", role="media", format_id="251", container="webm",
        locator="youtube/videos/example0011/renditions/self/251/audio.webm",
        data=b"opus-bytes",
        streams=[{"index": 0, "kind": "audio", "codec": "opus", "language": "en", "width": None, "height": None, "duration": 1.0}],
    )
    hold_budget.add_capture(subject, _capture(subject, "acq_budget", [*sidecars, art_b]))
    monkeypatch.setattr(mediahold, "_SELECTION_TOTAL_MAX_BYTES", 1500)
    with pytest.raises(ProviderFailure) as budget_err:
        mediahold.resolve_hold_subject(hold_budget.root, subject, invoke=hold_budget)
    assert "aggregate size budget" in budget_err.value.problem.message

    # 3. Real subprocess resolve output exceeding `_RESOLVE_MAX_BYTES` kills child and refuses closed.
    bin_dir = tmp_path / "big-bin"
    bin_dir.mkdir()
    script = bin_dir / "mediahold"
    script.write_text(
        "#!/usr/bin/env python3\n"
        "import sys\n"
        "sys.stdin.read()\n"
        "sys.stdout.write(' ' * 16384)\n"
        "sys.stdout.flush()\n",
        encoding="utf-8",
    )
    script.chmod(script.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setattr(mediahold, "_RESOLVE_MAX_BYTES", 4096)
    with pytest.raises(ProviderFailure) as stdout_err:
        mediahold.resolve_hold_subject(hold_budget.root, subject)
    assert "maximum size" in stdout_err.value.problem.message


def test_hold_same_archive_custody_reuse_on_repeated_everyday_and_explicit_deposit(
        isolated_process, tmp_path, policy):
    """Repeated everyday --keep-source and explicit custody deposit skip redeposit for the same archive."""
    from depose import custody as custody_mod, everyday

    assets = tmp_path / "assets"
    assets.mkdir()
    install_assets(policy, assets, profile="cpu")
    hold = ScratchHold(tmp_path / "hold")
    subject = "youtube/videos/example0012"
    art = hold.artifact(
        artifact_id="art-audio", role="media", format_id="251", container="webm",
        locator="youtube/videos/example0012/renditions/self/251/audio.webm",
        data=b"same-archive-opus-bytes",
        streams=[{"index": 0, "kind": "audio", "codec": "opus", "language": "en", "width": None, "height": None, "duration": 1.0}],
    )
    hold.add_capture(subject, _capture(subject, "acq_reuse", [art]))

    out_dir = tmp_path / "transcripts"
    jobs_dir = tmp_path / "jobs"
    req_keep = setups.resolve(call={
        "source.hold": (str(hold.root), subject),
        "output.dir": str(out_dir),
        "state.jobs_dir": str(jobs_dir),
        "regions.mode": "off",
        "routing.offline": True,
        "custody.retain_source": True,
        "custody.custodian": "mediahold",
        "custody.root": str(hold.root),
        "custody.archive_id": ARCHIVE_ID,
    })
    first = everyday.transcribe(req_keep, policy=policy, runner=FakeTools(duration=1),
                                worker=fake_worker, custodian_runner=hold)
    assert first.envelope.status.processing is Processing.SUCCEEDED and first.reused is False
    assert all(verb == "resolve" for verb, _ in hold.calls)

    # Evidence view exposes held disposition for same-archive kept run.
    viewed_first = view_bundle(first.bundle)
    assert viewed_first["acquisition"]["hold"]["disposition"] == "held"
    assert viewed_first["acquisition"]["hold"]["archive_id"] == ARCHIVE_ID

    # Second identical everyday --keep-source run reuses job and in-bundle holding with ZERO deposit/verify!
    hold.calls.clear()
    second = everyday.transcribe(req_keep, policy=policy, runner=FakeTools(duration=1),
                                 worker=fake_worker, custodian_runner=hold)
    assert second.envelope.status.processing is Processing.SUCCEEDED and second.reused is True
    assert all(verb == "resolve" for verb, _ in hold.calls)

    # Explicit deposit_bundle on a cited (non-keep-source) bundle targeting the SAME archive issues ZERO deposit!
    cited_bundle = tmp_path / "cited-bundle"
    req_cited = setups.resolve(call={
        "source.hold": (str(hold.root), subject),
        "output.bundle_dir": str(cited_bundle),
        "state.jobs_dir": str(jobs_dir),
        "regions.mode": "off",
        "routing.offline": True,
    })
    env_cited = provide(req_cited, policy=policy, runner=FakeTools(duration=1),
                        worker=fake_worker, custodian_runner=hold)
    assert env_cited.status.processing is Processing.SUCCEEDED
    hold.calls.clear()
    same_cfg = {"custodian": "mediahold", "root": str(hold.root), "archive_id": ARCHIVE_ID}
    dep1 = custody_mod.deposit_bundle(cited_bundle, custody=same_cfg, runner=FakeTools(duration=1),
                                      custodian_runner=hold, jobs_dir=jobs_dir, only_hold=True, keep_source=True)
    assert dep1.status.processing is Processing.SUCCEEDED
    assert dep1.data["source_custody"]["disposition"] == "held"
    assert all(verb == "resolve" for verb, _ in hold.calls)

    # Repeating explicit deposit_bundle reuses the registered same-archive attachment with ZERO deposit/verify.
    hold.calls.clear()
    dep2 = custody_mod.deposit_bundle(cited_bundle, custody=same_cfg, runner=FakeTools(duration=1),
                                      custodian_runner=hold, jobs_dir=jobs_dir, only_hold=True, keep_source=True)
    assert dep2.status.processing is Processing.SUCCEEDED and dep2.data["reused"] is True
    assert all(verb == "resolve" for verb, _ in hold.calls)


def test_hold_resolve_source_pins_cited_archive_uuid(tmp_path, policy):
    """Replacing archive.json UUID refuses direct recovery even when managed file bytes are unchanged."""
    assets = tmp_path / "assets"
    assets.mkdir()
    install_assets(policy, assets, profile="cpu")
    hold = ScratchHold(tmp_path / "hold")
    subject = "youtube/videos/example0013"
    art = hold.artifact(
        artifact_id="art-audio", role="media", format_id="251", container="webm",
        locator="youtube/videos/example0013/renditions/self/251/audio.webm",
        data=b"uuid-pinned-opus-bytes",
        streams=[{"index": 0, "kind": "audio", "codec": "opus", "language": "en", "width": None, "height": None, "duration": 1.0}],
    )
    hold.add_capture(subject, _capture(subject, "acq_uuid", [art]))
    bundle_dir = tmp_path / "bundle"
    req = setups.resolve(call={
        "source.hold": (str(hold.root), subject),
        "output.bundle_dir": str(bundle_dir),
        "state.jobs_dir": str(tmp_path / "jobs"),
        "regions.mode": "off",
        "routing.offline": True,
    })
    env = provide(req, policy=policy, runner=FakeTools(duration=1), worker=fake_worker, custodian_runner=hold)
    assert env.status.processing is Processing.SUCCEEDED
    manifest, records = _records(bundle_dir)
    acquisition = next(r for r in records if r.kind == "acquisition")

    # Replace archive.json with a different UUID while keeping exact managed bytes intact.
    (hold.root / "archive.json").write_text(json.dumps({
        "schema": "mediahold.archive/2",
        "archive_id": OTHER_ARCHIVE_ID,
        "case_sensitive": True,
        "created_at": "2026-01-01T00:00:00Z",
    }), encoding="utf-8")
    work = tmp_path / "work"
    work.mkdir()
    with pytest.raises(ProviderFailure) as caught:
        resolve_source(bundle_dir, manifest, acquisition, work, custody={})
    assert caught.value.problem.field == "source"
    payload = json.loads(caught.value.problem.message.removeprefix("Source resolution refused: "))
    origins = {item["origin"]: item["error"] for item in payload["tried"]}
    assert "UUID mismatch" in origins["custody-evidence"]
    assert "UUID mismatch" in origins["hold-source"]


def test_hold_everyday_pins_single_artifact_identity_across_mid_run_capture(
        isolated_process, tmp_path, policy):
    """A new capture committed between everyday discovery and job execution cannot split current.json from the bundle."""
    from depose import everyday

    assets = tmp_path / "assets"
    assets.mkdir()
    install_assets(policy, assets, profile="cpu")
    hold = ScratchHold(tmp_path / "hold")
    subject = "youtube/videos/example0014"
    art_v1 = hold.artifact(
        artifact_id="art-v1", role="media", format_id="251", container="webm",
        locator="youtube/videos/example0014/renditions/self/251/v1.webm",
        data=b"first-capture-opus-bytes",
        streams=[{"index": 0, "kind": "audio", "codec": "opus", "language": "en", "width": None, "height": None, "duration": 1.0}],
    )
    hold.add_capture(subject, _capture(subject, "acq_v1", [art_v1], captured_at="2026-01-01T10:00:00Z"))
    art_v2 = hold.artifact(
        artifact_id="art-v2", role="derivative", format_id="assembled", container="mkv",
        locator="youtube/videos/example0014/renditions/self/assembled/v2.mkv",
        data=b"second-capture-mkv-bytes-newer",
        streams=[
            {"index": 0, "kind": "video", "codec": "mpeg4", "language": None, "width": 16, "height": 16, "duration": 1.0},
            {"index": 1, "kind": "audio", "codec": "opus", "language": "en", "width": None, "height": None, "duration": 1.0},
        ],
    )

    resolve_count = 0

    def racing_hold(argv, **options):
        nonlocal resolve_count
        resolve_count += 1
        if resolve_count == 2:
            # Legitimate newer capture commits between everyday's first resolve and run_job's resolve.
            hold.add_capture(subject, _capture(subject, "acq_v2", [art_v2], captured_at="2026-01-02T10:00:00Z"))
        return hold(argv, **options)

    out_dir = tmp_path / "transcripts"
    jobs_dir = tmp_path / "jobs"
    req = setups.resolve(call={
        "source.hold": (str(hold.root), subject),
        "output.dir": str(out_dir),
        "state.jobs_dir": str(jobs_dir),
        "regions.mode": "off",
        "routing.offline": True,
    })
    first = everyday.transcribe(req, policy=policy, runner=FakeTools(duration=1),
                                worker=fake_worker, custodian_runner=racing_hold)
    assert first.envelope.status.processing is Processing.SUCCEEDED and resolve_count >= 2
    _, records1 = _records(first.bundle)
    acq1 = next(r for r in records1 if r.kind == "acquisition")
    # Executed bundle MUST match the pinned first capture (`acq_v1` / `art-v1`) that signed current.json!
    assert acq1.data["hold_source"]["acquisition_id"] == "acq_v1"
    assert acq1.data["hold_source"]["artifact_id"] == "art-v1"
    assert acq1.data["hold_source"]["sha256"] == art_v1["sha256"]

    # Next everyday call sees `acq_v2` with a distinct signature and transcribes `acq_v2` cleanly.
    second = everyday.transcribe(req, policy=policy, runner=FakeTools(duration=1),
                                 worker=fake_worker, custodian_runner=hold)
    assert second.envelope.status.processing is Processing.SUCCEEDED and second.reused is False
    _, records2 = _records(second.bundle)
    acq2 = next(r for r in records2 if r.kind == "acquisition")
    assert acq2.data["hold_source"]["acquisition_id"] == "acq_v2"
    assert acq2.data["hold_source"]["artifact_id"] == "art-v2"


def test_hold_plan_source_syntax_refusals_preserve_policy_sha256_and_admission_rules(
        isolated_process, tmp_path, policy, monkeypatch, capsys):
    """Source-only parse/syntax refusals preserve exact policy_sha256 with one dictionary read; admission rejects arrays and >149B."""
    from depose import dictionary

    assert commands.setup_command(["policy", "evidence", "--offline", "--regions", "off", "--json"]) == 0
    expected_policy = json.loads(capsys.readouterr().out)["policy_sha256"]

    for argv, stdin_text in (
        (["--setup", "evidence", "--set", "source.hold=bad", "--offline", "--regions", "off", "--json"], None),
        (["--setup", "evidence", "--set", 'source.hold=["/r","youtube/videos/a"]', "--offline", "--regions", "off", "--json"], None),
        (["--setup", "evidence", "--hold", str(tmp_path), "--offline", "--regions", "off", "--json"], None),
        (["--setup", "evidence", "--hold", "--offline", "--regions", "off", "--json"], None),
        (["--setup", "evidence", "--hold", str(tmp_path), "bad-subject", "--offline", "--regions", "off", "--json"], None),
        (["--setup", "evidence", "--hold", str(tmp_path), f"youtube/videos/{'a' * 150}", "--offline", "--regions", "off", "--json"], None),
        (["--setup", "evidence", "--request", "-", "--json"],
         json.dumps({"source": {"hold": [str(tmp_path), "youtube/videos/a"]},
                     "routing": {"offline": True}, "regions": {"mode": "off"}})),
    ):
        real_read = dictionary.read
        reads = 0

        def counting_read():
            nonlocal reads
            reads += 1
            return real_read()

        monkeypatch.setattr(dictionary, "read", counting_read)
        code = commands.plan_command(argv, policy=policy, runner=FakeTools(duration=1),
                                     stdin=io.StringIO(stdin_text) if stdin_text is not None else None)
        monkeypatch.setattr(dictionary, "read", real_read)
        payload = json.loads(capsys.readouterr().out)
        assert code == 2 and payload["status"] == "refused", argv
        assert payload["policy_sha256"] == expected_policy, argv
        assert reads == 1, argv

    # Invalid policy or unknown flag alongside source syntax error must NOT emit policy_sha256.
    for bad_argv in (
        ["--hold", str(tmp_path), "--speakers", "require", "--timestamps", "word", "--json"],
        ["--hold", str(tmp_path), "--unknown-flag", "--json"],
        ["--set", "source.hold=bad", "--set", "features.speakers=bogus", "--json"],
    ):
        assert commands.plan_command(bad_argv, policy=policy, runner=FakeTools(duration=1)) == 2
        payload = json.loads(capsys.readouterr().out)
        assert "policy_sha256" not in payload, bad_argv

    # Admission enforces 149-byte UTF-8 bound while preserving mediahold's supported identity characters.
    ok_149 = f"example/videos/{'a' * 149}"
    ok_chars = "example/videos/a.b é@1:2~x"
    for valid_subj in (ok_149, ok_chars):
        req = commands.parse_run_request(["--hold", str(tmp_path), valid_subj])
        assert req["source.hold"] == (str(tmp_path), valid_subj, None)
        assert mediahold.parse_subject(valid_subj)["native_id"] == valid_subj.split("/", 2)[2]
    # 75 two-byte UTF-8 characters = 150 bytes -> refused before invoking mediahold!
    over_utf8 = f"example/videos/{'é' * 75}"
    with pytest.raises(ProviderFailure) as caught:
        commands.parse_run_request(["--hold", str(tmp_path), over_utf8])
    assert caught.value.problem.field == "source.hold" and "149" in caught.value.problem.message
