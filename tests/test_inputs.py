import json
from pathlib import Path

import pytest

from ai_transcribe.domain import ProviderFailure
from ai_transcribe.inputs import inspect_source, output_directory


def forbidden(*args):
    pytest.fail("local discovery invoked a tool")


def test_output_identity_preserves_domain_uploader_date_title_and_id(tmp_path):
    metadata = {"webpage_url":"https://www.example.invalid/watch/VIDEO_ID", "uploader":"Example uploader",
                "upload_date":"20260102", "title":"Example: recording / name", "id":"VIDEO_ID"}
    path = output_directory(tmp_path, metadata)
    assert path == tmp_path / "example.invalid" / "Example uploader __ 2026-01-02 __ Example recording name [VIDEO_ID]"


@pytest.mark.parametrize("domain", [".", "..", "../../outside", "/absolute"])
def test_metadata_cannot_escape_output_root(tmp_path, domain):
    assert output_directory(tmp_path, {"domain":domain, "id":"..", "title":"../outside"}).resolve().is_relative_to(tmp_path)


def test_info_sidecar_and_local_source_share_identity_without_probe(tmp_path):
    media = tmp_path / "recording.webm"
    media.write_bytes(b"example")
    info = media.with_suffix(".info.json")
    info.write_text('{"id":"VIDEO_ID","title":"Example recording"}')
    first = inspect_source(str(media), None, forbidden)
    assert first == inspect_source(str(info), None, forbidden)
    assert first[0] == str(media) and first[1] == str(info)
    assert first == inspect_source(media.as_uri(), None, forbidden)


def test_explicit_sidecar_is_used_verbatim(tmp_path):
    media = tmp_path / "recording.webm"
    media.write_bytes(b"example")
    info = tmp_path / "source.info.json"
    info.write_text('{"title":"Supplied", "id":"VIDEO_ID"}')
    source, sidecar, metadata = inspect_source(str(media), info, forbidden)
    assert sidecar == str(info) and metadata["title"] == "Supplied"


def test_info_sidecar_requires_media_beside_it(tmp_path):
    path = tmp_path / "recording.info.json"
    path.write_text('{}')
    with pytest.raises(ProviderFailure):
        inspect_source(str(path), None, forbidden)


def test_local_source_identity_is_stable_without_metadata(tmp_path):
    media = tmp_path / "Example [VIDEO_ID].m4a"
    media.write_bytes(b"example")
    source, sidecar, metadata = inspect_source(str(media), None, forbidden)
    assert source == str(media) and sidecar is None
    assert metadata["title"] == "Example" and metadata["extractor"] == "local"
    assert len(metadata["id"]) == 12


def test_explicit_info_json_selects_its_own_media_for_sidecar_input(tmp_path):
    supplied = tmp_path / "first.info.json"
    supplied.write_text('{}')
    (tmp_path / "first.webm").write_bytes(b"first")
    selected = tmp_path / "second.info.json"
    selected.write_text('{"id":"SECOND"}')
    media = tmp_path / "second.webm"
    media.write_bytes(b"second")
    source, info, metadata = inspect_source(str(supplied), selected, forbidden)
    assert source == str(media) and info == str(selected) and metadata["id"] == "SECOND"


@pytest.mark.parametrize("url", [
    "https://www.youtube.com/watch?v=VIDEO_ID&t=12",
    "https://youtu.be/VIDEO_ID?si=EXAMPLE",
    "https://m.youtube.com/watch?v=VIDEO_ID",
    "https://www.youtube.com/shorts/VIDEO_ID",
    "https://www.youtube.com/live/VIDEO_ID",
    "https://www.youtube.com/embed/VIDEO_ID",
])
def test_youtube_source_id_requires_no_downloader(url):
    from ai_transcribe.inputs import offline_source_id
    assert offline_source_id(url) == "VIDEO_ID"


def test_unknown_url_identity_uses_retained_observations():
    from ai_transcribe.inputs import offline_source_id
    assert offline_source_id("https://example.invalid/player?clip=EXAMPLE") is None


def test_local_source_id_survives_deleted_media(tmp_path):
    from ai_transcribe.inputs import offline_source_id
    media = tmp_path / "recording.webm"
    media.write_bytes(b"example")
    info = media.with_suffix(".info.json")
    info.write_text('{"id":"VIDEO_ID"}')
    media.unlink()
    assert offline_source_id(str(media)) == offline_source_id(str(info)) == "VIDEO_ID"
    info.unlink()
    identifier = offline_source_id(str(media))
    assert len(identifier) == 12 and identifier == offline_source_id(media.as_uri())
