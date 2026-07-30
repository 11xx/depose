from __future__ import annotations

import json

from ai_transcribe.media import output_directory, resolve_local_source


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


def test_resolve_info_json_source_finds_sibling_media(tmp_path) -> None:
    media = tmp_path / "Video [id].webm"
    media.write_bytes(b"not really audio")
    info = tmp_path / "Video [id].info.json"
    info.write_text(json.dumps({"id": "id", "title": "Video"}), encoding="utf-8")

    media_path, metadata = resolve_local_source(str(info))

    assert media_path == media
    assert metadata["id"] == "id"
    assert metadata["title"] == "Video"


import shutil
import subprocess

import pytest

from ai_transcribe.media import common_media_policy, chunk_codec_args, effective_copy_chunk_seconds, make_chunks
from ai_transcribe.presets import OPENAI_MEDIA_POLICY, OPENROUTER_MEDIA_POLICY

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
    extension, segment_format, codec_args = chunk_codec_args(wav, OPENROUTER_MEDIA_POLICY)
    assert (extension, segment_format) == ("ogg", "ogg")
    assert "copy" not in codec_args


@pytest.mark.skipif(not _HAS_FFMPEG, reason="ffmpeg/ffprobe not available")
@pytest.mark.parametrize(
    ("name", "codec_args", "chunk_suffix"),
    [
        ("src.opus", ["-c:a", "libopus", "-b:a", "32k"], ".ogg"),
        ("src.m4a", ["-c:a", "aac", "-b:a", "64k"], ".m4a"),
        ("src.wav", ["-c:a", "pcm_s16le"], ".ogg"),
    ],
)
def test_make_chunks_segments_without_reencoding_when_possible(
    tmp_path, name: str, codec_args: list[str], chunk_suffix: str
) -> None:
    source = _make_tone(tmp_path, name, codec_args)

    chunks, effective_seconds = make_chunks(
        source, tmp_path / "chunks", chunk_seconds=1, force=False, policy=OPENROUTER_MEDIA_POLICY
    )

    assert len(chunks) >= 2
    assert effective_seconds >= 1
    assert all(chunk.suffix == chunk_suffix for chunk in chunks)
    assert all(chunk.stat().st_size > 0 for chunk in chunks)
    # cached on second call
    cached, _ = make_chunks(
        source, tmp_path / "chunks", chunk_seconds=1, force=False, policy=OPENROUTER_MEDIA_POLICY
    )
    assert cached == chunks


def test_effective_copy_chunk_seconds_caps_by_size_budget() -> None:
    # 150 kbps source: the OpenRouter 10 MiB budget allows ~559 seconds per chunk.
    size = 30 * 60 * (150_000 // 8)
    assert effective_copy_chunk_seconds(size, 30 * 60, 1200, OPENROUTER_MEDIA_POLICY.max_copy_chunk_bytes) == 559
    # The documented OpenAI 25 MiB budget preserves the requested 20-minute chunk.
    assert effective_copy_chunk_seconds(size, 30 * 60, 1200, OPENAI_MEDIA_POLICY.max_copy_chunk_bytes) == 1200
    # Unknown duration falls back to the requested length.
    assert effective_copy_chunk_seconds(size, None, 1200, OPENROUTER_MEDIA_POLICY.max_copy_chunk_bytes) == 1200
    # The calculation never goes below the minimum chunk length.
    assert effective_copy_chunk_seconds(10**12, 3600, 1200, OPENROUTER_MEDIA_POLICY.max_copy_chunk_bytes) == 60


def test_common_media_policy_uses_aac_for_openai_fallbacks() -> None:
    policy = common_media_policy((OPENROUTER_MEDIA_POLICY, OPENAI_MEDIA_POLICY))

    assert policy.copy_codecs == frozenset({"aac", "mp3"})
    assert policy.max_copy_chunk_bytes == OPENROUTER_MEDIA_POLICY.max_copy_chunk_bytes
    assert policy.safe_extension == "m4a"
