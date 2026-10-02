from __future__ import annotations

import json
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from threading import Event

import pytest

import ai_transcribe.media as media_module
from ai_transcribe.media import (
    MediaError,
    _canonical_chunks,
    adapt_chunk_to_policy,
    chunk_codec_args,
    download_audio,
    effective_chunk_seconds,
    make_chunks,
    media_cache_lock,
    output_directory,
    resolve_local_source,
)
from ai_transcribe.presets import OPENAI_MEDIA_POLICY, OPENROUTER_MEDIA_POLICY, OPENROUTER_WAV_MEDIA_POLICY


def test_output_directory_matches_archiver_identity_shape(tmp_path) -> None:
    output = output_directory(
        tmp_path,
        {
            "webpage_url_domain": "youtube.com",
            "uploader": "Example Channel",
            "upload_date": "20260705",
            "title": "Title: with / unsafe * chars?",
            "id": "abc123",
        },
    )

    assert output == tmp_path / "youtube.com" / "Example Channel __ 2026-07-05 __ Title with unsafe chars [abc123]"


def test_resolve_local_source_uses_yt_dlp_info_sidecar(tmp_path) -> None:
    media = tmp_path / "Example Channel __ 2026-07-05 __ Local Video [abc123].m4a"
    media.write_bytes(b"not really audio")
    info = media.with_suffix(".info.json")
    info.write_text(
        json.dumps(
            {
                "id": "abc123",
                "title": "Local Video",
                "webpage_url": "https://www.youtube.com/watch?v=abc123",
                "webpage_url_domain": "youtube.com",
                "uploader": "Example Channel",
                "upload_date": "20260705",
                "duration": 321.0,
            }
        ),
        encoding="utf-8",
    )

    media_path, metadata = resolve_local_source(str(media))

    assert media_path == media
    assert metadata["id"] == "abc123"
    assert metadata["title"] == "Local Video"
    assert metadata["duration"] == 321.0
    assert metadata["source_type"] == "local"
    assert metadata["local_media_path"] == str(media)
    assert metadata["info_json_path"] == str(info)


def test_canonical_chunks_include_and_numerically_order_five_digit_indexes(tmp_path) -> None:
    for index in (10_000, 9_999, 2):
        (tmp_path / f"chunk_{index:04d}.ogg").write_bytes(b"audio")
    (tmp_path / "chunk_0002.adapted-aac.m4a").write_bytes(b"adaptation")

    assert [path.name for path in _canonical_chunks(tmp_path)] == [
        "chunk_0002.ogg",
        "chunk_9999.ogg",
        "chunk_10000.ogg",
    ]


def test_download_audio_reuses_complete_retry_cache(monkeypatch, tmp_path) -> None:
    cached = tmp_path / "source.webm"
    cached.write_bytes(b"complete audio")
    (tmp_path / "source.webm.part").write_bytes(b"partial audio")
    monkeypatch.setattr("ai_transcribe.media._run", lambda cmd: pytest.fail("yt-dlp should not run"))

    assert download_audio("https://example.test/video", tmp_path) == cached


def test_download_audio_rejects_part_file_after_exit_zero(monkeypatch, tmp_path) -> None:
    partial = tmp_path / "source.webm.part"
    partial.write_bytes(b"partial audio")
    monkeypatch.setattr("ai_transcribe.media.shutil.which", lambda command: f"/usr/bin/{command}")
    monkeypatch.setattr(
        "ai_transcribe.media._run",
        lambda cmd: subprocess.CompletedProcess(cmd, 0, stdout=f"{partial}\n", stderr=""),
    )

    with pytest.raises(MediaError, match="no complete audio file"):
        download_audio("https://example.test/video", tmp_path)


def test_media_cache_lock_strips_work_dir_leading_dot(tmp_path) -> None:
    work_dir = tmp_path / ".retry-media"

    with media_cache_lock(work_dir, purpose="run"):
        assert [path.name for path in tmp_path.iterdir()] == [".retry-media.run.lock"]


def test_resolve_info_json_source_finds_sibling_media(tmp_path) -> None:
    media = tmp_path / "Video [id].webm"
    media.write_bytes(b"not really audio")
    info = tmp_path / "Video [id].info.json"
    info.write_text(json.dumps({"id": "id", "title": "Video"}), encoding="utf-8")

    media_path, metadata = resolve_local_source(str(info))

    assert media_path == media
    assert metadata["id"] == "id"
    assert metadata["title"] == "Video"


_HAS_FFMPEG = shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None


def _make_tone(tmp_path, name: str, codec_args: list[str]):
    path = tmp_path / name
    subprocess.run(
        [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
            "-f", "lavfi", "-i", "sine=frequency=440:duration=3",
            *codec_args, str(path),
        ],
        check=True,
    )
    return path


@pytest.mark.skipif(not _HAS_FFMPEG, reason="ffmpeg/ffprobe not available")
def test_chunk_codec_args_copies_provider_accepted_codecs(tmp_path) -> None:
    opus = _make_tone(tmp_path, "src.opus", ["-c:a", "libopus", "-b:a", "32k"])
    aac = _make_tone(tmp_path, "src.m4a", ["-c:a", "aac", "-b:a", "64k"])
    wav = _make_tone(tmp_path, "src.wav", ["-c:a", "pcm_s16le"])

    assert chunk_codec_args(opus, OPENROUTER_MEDIA_POLICY) == ("ogg", "ogg", ["-c:a", "copy"])
    assert chunk_codec_args(aac, OPENAI_MEDIA_POLICY) == ("m4a", "mp4", ["-c:a", "copy"])
    # MAI, Voxtral, and Qwen Flash reject M4A through OpenRouter, so AAC is re-encoded.
    for source in (aac, wav):
        extension, segment_format, codec_args = chunk_codec_args(source, OPENROUTER_MEDIA_POLICY)
        assert (extension, segment_format) == ("ogg", "ogg")
        assert "copy" not in codec_args


@pytest.mark.skipif(not _HAS_FFMPEG, reason="ffmpeg/ffprobe not available")
@pytest.mark.parametrize(
    ("name", "codec_args", "chunk_suffix"),
    [
        ("src.opus", ["-c:a", "libopus", "-b:a", "32k"], ".ogg"),
        ("src.mp3", ["-c:a", "libmp3lame", "-b:a", "64k"], ".mp3"),
        ("src.m4a", ["-c:a", "aac", "-b:a", "64k"], ".ogg"),
        ("src.wav", ["-c:a", "pcm_s16le"], ".ogg"),
    ],
)
def test_make_chunks_segments_without_reencoding_when_possible(
    tmp_path, name: str, codec_args: list[str], chunk_suffix: str
) -> None:
    source = _make_tone(tmp_path, name, codec_args)

    chunks, effective_seconds = make_chunks(
        source, tmp_path / "chunks", chunk_seconds=1, policy=OPENROUTER_MEDIA_POLICY
    )

    assert len(chunks) >= 2
    assert effective_seconds >= 1
    assert all(chunk.suffix == chunk_suffix for chunk in chunks)
    assert all(chunk.stat().st_size > 0 for chunk in chunks)
    # cached on second call
    cached, _ = make_chunks(
        source, tmp_path / "chunks", chunk_seconds=1, policy=OPENROUTER_MEDIA_POLICY
    )
    assert cached == chunks


@pytest.mark.skipif(not _HAS_FFMPEG, reason="ffmpeg/ffprobe not available")
def test_chunk_manifest_rebuilds_missing_and_truncated_chunks(tmp_path) -> None:
    source = _make_tone(tmp_path, "src.opus", ["-c:a", "libopus", "-b:a", "32k"])
    chunks_dir = tmp_path / "chunks"
    chunks, _ = make_chunks(
        source, chunks_dir, chunk_seconds=1, policy=OPENROUTER_MEDIA_POLICY
    )
    expected_names = [chunk.name for chunk in chunks]
    expected_sizes = {chunk.name: chunk.stat().st_size for chunk in chunks}

    chunks[-1].unlink()
    rebuilt, _ = make_chunks(
        source, chunks_dir, chunk_seconds=1, policy=OPENROUTER_MEDIA_POLICY
    )
    assert [chunk.name for chunk in rebuilt] == expected_names

    rebuilt[0].write_bytes(rebuilt[0].read_bytes()[:100])
    rebuilt_again, _ = make_chunks(
        source, chunks_dir, chunk_seconds=1, policy=OPENROUTER_MEDIA_POLICY
    )
    assert {chunk.name: chunk.stat().st_size for chunk in rebuilt_again} == expected_sizes


@pytest.mark.skipif(not _HAS_FFMPEG, reason="ffmpeg/ffprobe not available")
def test_ogg_chunks_start_at_zero(tmp_path) -> None:
    source = _make_tone(tmp_path, "src.opus", ["-c:a", "libopus", "-b:a", "32k"])

    chunks, _ = make_chunks(source, tmp_path / "chunks", chunk_seconds=1, policy=OPENROUTER_MEDIA_POLICY)

    for chunk in chunks:
        start = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=start_time", "-of", "csv=p=0", str(chunk)],
            check=True, capture_output=True, text=True,
        ).stdout.strip()
        assert float(start) == 0.0, chunk.name


@pytest.mark.skipif(not _HAS_FFMPEG, reason="ffmpeg/ffprobe not available")
def test_make_chunks_accepts_percent_in_the_output_path(tmp_path) -> None:
    source = _make_tone(tmp_path, "src.opus", ["-c:a", "libopus", "-b:a", "32k"])

    chunks, _ = make_chunks(
        source, tmp_path / "Off Limits 100%" / "chunks", chunk_seconds=1, policy=OPENROUTER_MEDIA_POLICY
    )

    assert len(chunks) >= 2


@pytest.mark.skipif(not _HAS_FFMPEG, reason="ffmpeg/ffprobe not available")
def test_make_chunks_serializes_concurrent_builds(monkeypatch, tmp_path) -> None:
    source = _make_tone(tmp_path, "src.opus", ["-c:a", "libopus", "-b:a", "32k"])
    chunks_dir = tmp_path / "chunks"
    build_started = Event()
    allow_finish = Event()
    builds = 0

    def delayed_build(cmd):
        nonlocal builds
        if "segment" not in cmd:
            # The per-chunk Ogg remux; fake chunks pass through unchanged.
            shutil.copyfile(cmd[cmd.index("-i") + 1], cmd[-1])
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        builds += 1
        pattern = cmd[-1]
        Path(pattern.replace("%04d", "0000")).write_bytes(b"first chunk")
        build_started.set()
        assert allow_finish.wait(timeout=5)
        Path(pattern.replace("%04d", "0001")).write_bytes(b"second chunk")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(media_module, "_run", delayed_build)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(
            make_chunks, source, chunks_dir, 1, OPENROUTER_MEDIA_POLICY
        )
        assert build_started.wait(timeout=5)
        second = pool.submit(
            make_chunks, source, chunks_dir, 1, OPENROUTER_MEDIA_POLICY
        )
        allow_finish.set()
        first_chunks, _ = first.result(timeout=5)
        second_chunks, _ = second.result(timeout=5)

    assert builds == 1
    assert [chunk.name for chunk in first_chunks] == ["chunk_0000.ogg", "chunk_0001.ogg"]
    assert [chunk.name for chunk in second_chunks] == ["chunk_0000.ogg", "chunk_0001.ogg"]


@pytest.mark.skipif(not _HAS_FFMPEG, reason="ffmpeg/ffprobe not available")
def test_chunk_manifest_rebuilds_when_media_policy_changes(tmp_path) -> None:
    source = _make_tone(tmp_path, "src.opus", ["-c:a", "libopus", "-b:a", "32k"])
    chunks_dir = tmp_path / "chunks"

    openrouter_chunks, _ = make_chunks(
        source, chunks_dir, chunk_seconds=1, policy=OPENROUTER_MEDIA_POLICY
    )
    openai_chunks, _ = make_chunks(
        source, chunks_dir, chunk_seconds=1, policy=OPENAI_MEDIA_POLICY
    )

    assert all(chunk.suffix == ".ogg" for chunk in openrouter_chunks)
    assert all(chunk.suffix == ".m4a" for chunk in openai_chunks)
    assert not any(chunk.exists() for chunk in openrouter_chunks)


def test_effective_chunk_seconds_caps_by_size_budget() -> None:
    # 150 kbps source: the OpenRouter 10 MiB budget allows ~559 seconds per chunk.
    size = 30 * 60 * (150_000 // 8)
    assert effective_chunk_seconds(size, 30 * 60, 1200, OPENROUTER_MEDIA_POLICY.max_chunk_bytes) == 559
    # The documented OpenAI 25 MiB budget preserves the requested 20-minute chunk.
    assert effective_chunk_seconds(size, 30 * 60, 1200, OPENAI_MEDIA_POLICY.max_chunk_bytes) == 1200
    # Unknown duration falls back to the requested length.
    assert effective_chunk_seconds(size, None, 1200, OPENROUTER_MEDIA_POLICY.max_chunk_bytes) == 1200
    # The calculation never goes below the minimum chunk length.
    assert effective_chunk_seconds(10**12, 3600, 1200, OPENROUTER_MEDIA_POLICY.max_chunk_bytes) == 60


@pytest.mark.skipif(not _HAS_FFMPEG, reason="ffmpeg/ffprobe not available")
def test_copy_chunk_budget_ignores_the_video_stream(tmp_path) -> None:
    source = tmp_path / "clip.mp4"
    subprocess.run(
        [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
            "-f", "lavfi", "-i", "testsrc2=duration=3:size=1280x720",
            "-f", "lavfi", "-i", "sine=frequency=440:duration=3",
            "-c:v", "libx264", "-b:v", "4M", "-c:a", "aac", "-b:a", "64k", str(source),
        ],
        check=True,
    )
    # 1 MiB holds ~130 s of the 64 kbps audio but under 3 s of the whole file.
    policy = replace(OPENROUTER_MEDIA_POLICY, max_chunk_bytes=1024 * 1024)

    _, effective_seconds = make_chunks(source, tmp_path / "chunks", chunk_seconds=120, policy=policy)

    assert effective_seconds == 120


@pytest.mark.skipif(not _HAS_FFMPEG, reason="ffmpeg/ffprobe not available")
def test_wav_route_chunks_are_sized_by_the_uncompressed_rate(tmp_path) -> None:
    source = _make_tone(tmp_path, "src.opus", ["-c:a", "libopus", "-b:a", "32k"])
    # 64 KiB of 16 kHz mono PCM is two seconds, so the 60-second floor applies.
    policy = replace(OPENROUTER_WAV_MEDIA_POLICY, max_chunk_bytes=64 * 1024)

    chunks, effective_seconds = make_chunks(source, tmp_path / "chunks", chunk_seconds=1200, policy=policy)

    assert effective_seconds == 60
    assert all(chunk.suffix == ".wav" for chunk in chunks)


@pytest.mark.skipif(not _HAS_FFMPEG, reason="ffmpeg/ffprobe not available")
def test_copyable_source_too_dense_for_the_cap_is_re_encoded(tmp_path) -> None:
    # 48 kHz stereo PCM is 192,000 B/s: a 60-second chunk would be 11.5 MB.
    source = _make_tone(tmp_path, "src.wav", ["-ac", "2", "-ar", "48000", "-c:a", "pcm_s16le"])
    policy = replace(OPENROUTER_WAV_MEDIA_POLICY, max_chunk_bytes=64 * 1024)

    chunks, _ = make_chunks(source, tmp_path / "chunks", chunk_seconds=1200, policy=policy)

    stream = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries",
         "stream=sample_rate,channels", "-of", "csv=p=0", str(chunks[0])],
        check=True, capture_output=True, text=True,
    ).stdout.strip()
    assert stream == "16000,1"


@pytest.mark.skipif(not _HAS_FFMPEG, reason="ffmpeg/ffprobe not available")
def test_chunk_over_a_routes_cap_is_adapted_even_when_its_codec_is_accepted(tmp_path) -> None:
    chunk = _make_tone(tmp_path, "chunk_0000.mp3", ["-c:a", "libmp3lame", "-b:a", "64k"])
    policy = replace(OPENROUTER_MEDIA_POLICY, max_chunk_bytes=1000)

    adapted = adapt_chunk_to_policy(chunk, policy)

    assert adapted.name == "chunk_0000.adapted-opus.ogg"


def test_failed_url_opus_uses_multiple_openrouter_chunks() -> None:
    duration = 983
    source_size = int(duration * (137_556 / 8))

    effective = effective_chunk_seconds(
        source_size,
        duration,
        1200,
        OPENROUTER_MEDIA_POLICY.max_chunk_bytes,
    )

    assert effective < duration


@pytest.mark.skipif(not _HAS_FFMPEG, reason="ffmpeg/ffprobe not available")
def test_openai_fallback_replaces_truncated_cached_adaptation(tmp_path) -> None:
    chunk = _make_tone(tmp_path, "chunk_0000.ogg", ["-c:a", "libopus", "-b:a", "32k"])
    expected = tmp_path / "chunk_0000.adapted-aac.m4a"
    subprocess.run(
        [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
            "-i", str(chunk), "-t", "2", "-ac", "1", "-ar", "16000",
            "-c:a", "aac", "-b:a", "48k", str(expected),
        ],
        check=True,
    )
    truncated_size = expected.stat().st_size

    adapted = adapt_chunk_to_policy(chunk, OPENAI_MEDIA_POLICY)
    reused = adapt_chunk_to_policy(chunk, OPENAI_MEDIA_POLICY)

    assert adapted.suffix == ".m4a"
    assert adapted.name == "chunk_0000.adapted-aac.m4a"
    assert adapted.stat().st_size > truncated_size
    assert reused == adapted
    assert chunk.exists()
