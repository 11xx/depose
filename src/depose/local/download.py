"""Resumable downloads for public, revision-pinned model recipes."""
from __future__ import annotations

import http.client
import os
import shutil
import urllib.error
import urllib.parse
import urllib.request

from .assets import HEX_DIGEST, contained, exclusive_lock, file_digest
from .models import HubFetcher


class PublicFetcher(HubFetcher):
    def __init__(self, paths, progress):
        self.cache = paths.models / ".downloads"
        self.progress = progress
        self.done = 0

    def files(self, repo, revision):
        try:
            files = super().files(repo, revision)
        except (OSError, http.client.HTTPException) as exc:
            raise ValueError(f"Could not read the pinned Hub inventory for {repo} ({type(exc).__name__})") from None
        self.total = sum(file.size for file in files)
        self.count = len(files)
        self.index = 0
        return sorted(files, key=lambda item: item.size)

    def download(self, repo, revision, file, target):
        self.index += 1
        url = f"https://huggingface.co/{repo}/resolve/{revision}/{urllib.parse.quote(file.path)}"
        if file.sha256 is None:
            if not file.git_blob:
                raise ValueError(f"No content identity for {file.path}")
            self._stream(url, file, target)
        else:
            if not HEX_DIGEST.fullmatch(file.sha256):
                raise ValueError(f"Invalid content identity for {file.path}")
            self.cache.mkdir(mode=0o700, parents=True, exist_ok=True)
            part = contained(self.cache, file.sha256 + ".part")
            with exclusive_lock(contained(self.cache, file.sha256 + ".lock")):
                self._stream(url, file, part)
                if file_digest(part) != file.sha256:
                    part.unlink()
                    raise ValueError(f"Checksum mismatch for {file.path}. Retry to download a fresh copy.")
                os.replace(part, target)
        self.done += file.size

    def _stream(self, url, file, path):
        offset = path.stat().st_size if path.exists() else 0
        if offset > file.size:
            path.unlink()
            offset = 0
        if offset == file.size and path.exists():
            return
        needed = file.size - offset
        if shutil.disk_usage(path.parent).free < needed:
            raise ValueError(f"Not enough free space for {file.path} ({needed:,} bytes remaining)")
        headers = {"Range": f"bytes={offset}-"} if offset else {}
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60) as response:
                if response.status == 200:
                    offset = 0
                elif response.status != 206 or response.headers.get("Content-Range") != (
                        f"bytes {offset}-{file.size - 1}/{file.size}"):
                    raise ValueError(f"Unexpected download range for {file.path}")
                with path.open("ab" if offset else "wb") as stream:
                    while block := response.read(1024 * 1024):
                        offset += len(block)
                        if offset > file.size:
                            raise ValueError(f"Download exceeds expected size for {file.path}")
                        stream.write(block)
                        if self.progress:
                            self.progress("file", index=self.index, total=self.count, item=file.path,
                                          bytes_done=self.done + offset, bytes_total=self.total)
        except (OSError, http.client.HTTPException) as exc:
            reason = f"HTTP {exc.code}" if isinstance(exc, urllib.error.HTTPError) else type(exc).__name__
            raise ValueError(f"Download interrupted for {file.path} ({reason}). Run again to resume.") from None
        if offset != file.size:
            raise ValueError(f"Incomplete download of {file.path}. Run again to resume.")
