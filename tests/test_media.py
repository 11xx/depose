from __future__ import annotations

import json

from yt_transcribe.media import output_directory, resolve_local_source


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
