"""Private native dictation takes, independent of evidence jobs and the HTTP spool."""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from . import _durability, xdg
from .intake_route import RouteSnapshot
from .private_state import private_directory as _directory


TAKE_ID = re.compile(r"[0-9]{8}T[0-9]{12}Z-[a-f0-9]{12}")
STATES = {"recording", "queued", "processing", "interrupted", "failed",
          "ready", "pasting", "dispatched"}


@dataclass(frozen=True)
class Take:
    path: Path
    state: str
    keep: bool
    exposed: bool = False
    issue: str = ""
    paste_on_text: bool = False
    routing: RouteSnapshot | None = None

    @property
    def id(self):
        return self.path.name

    @property
    def audio(self):
        return self.path / "audio.opus"

    def record(self):
        data = {"state": self.state, "keep": self.keep, "exposed": self.exposed,
                "issue": self.issue, "paste_on_text": self.paste_on_text}
        if self.routing is not None:
            data["routing"] = self.routing.wire()
        return json.dumps(data).encode()

    def update(self, **changes):
        take = replace(self, **changes)
        with _directory(self.path) as fd:
            _durability.replace_bytes_at(fd, "state.json", take.record())
        return take

    def stage_capture(self, **changes):
        """Publish recording metadata atomically. History.checkpoint owns the durability barrier."""
        if self.state != "recording" or self.exposed:
            raise ValueError("Only a new recording can be staged")
        take = replace(self, **changes)
        with _directory(self.path) as fd:
            stream = os.open(".initial", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600, dir_fd=fd)
            try:
                with os.fdopen(stream, "wb") as out:
                    out.write(take.record())
                os.replace(".initial", "state.json", src_dir_fd=fd, dst_dir_fd=fd)
            except BaseException:
                os.unlink(".initial", dir_fd=fd)
                raise
        return take

    def save_text(self, text):
        if not isinstance(text, str) or not text.strip():
            raise ValueError("empty transcript")
        with _directory(self.path) as fd:
            _durability.replace_bytes_at(fd, "transcript.txt", text.encode("utf-8"))

    def text(self):
        with _directory(self.path) as fd:
            try:
                return _durability.read_regular(fd, "transcript.txt").decode("utf-8")
            except FileNotFoundError:
                return None

    def describe(self):
        return {"id": self.id, "state": self.state, "possible_charge": self.exposed,
                "issue": self.issue, "directory": str(self.path)}

    def delivered(self):
        done = self.update(state="dispatched", issue="")
        if not done.keep:
            self.discard_delivered()

    def discard_delivered(self):
        with _directory(self.path.parent) as root:
            with _directory(self.path) as fd:
                for name in ("audio.opus", "audio.opus.recovered.ogg", "transcript.txt", "state.json"):
                    try:
                        os.unlink(name, dir_fd=fd)
                    except FileNotFoundError:
                        pass
            os.rmdir(self.id, dir_fd=root)
            os.fsync(root)


class History:
    def __init__(self, path=None):
        self.path = Path(path) if path else xdg.root("STATE") / "dictation"

    def new(self, keep):
        identifier = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + "-" + uuid4().hex[:12]
        take = Take(self.path / identifier, "recording", keep, paste_on_text=True)
        with _directory(self.path, create=True) as fd:
            os.mkdir(identifier, 0o700, dir_fd=fd)
        return take.stage_capture()

    def checkpoint(self, take, stopped, ready=None):
        # Capture runs while its first directory entry and manifest reach disk.
        with _directory(take.path) as fd:
            with os.fdopen(_durability.open_regular(fd, "state.json"), "rb") as stream:
                os.fsync(stream.fileno())
            os.fsync(fd)
        with _directory(self.path) as fd:
            os.fsync(fd)
        with _directory(take.path) as fd:
            with os.fdopen(_durability.open_regular(fd, "audio.opus"), "rb") as audio:
                if ready is not None:
                    os.fdatasync(audio.fileno())
                    os.fsync(fd)
                    ready.set_result(None)
                size = 0
                while not stopped.wait(1):
                    written = os.fstat(audio.fileno()).st_size
                    if written != size:
                        os.fdatasync(audio.fileno())
                        size = written

    def read(self, identifier):
        if not isinstance(identifier, str) or not TAKE_ID.fullmatch(identifier):
            raise ValueError("invalid take ID")
        path = self.path / identifier
        with _directory(path) as fd:
            data = json.loads(_durability.read_regular(fd, "state.json"))
        if (data["state"] not in STATES or type(data["keep"]) is not bool or type(data["exposed"]) is not bool
                or type(data.get("paste_on_text", False)) is not bool or not isinstance(data["issue"], str)):
            raise ValueError("invalid take state")
        if "routing" in data:
            data["routing"] = RouteSnapshot.parse(data["routing"])
        return Take(path, **data)

    def ids(self):
        try:
            with _directory(self.path) as fd:
                return sorted((name for name in os.listdir(fd) if TAKE_ID.fullmatch(name)), reverse=True)
        except FileNotFoundError:
            return []

    def latest_text_take(self, after=""):
        """Find the newest take with text above the original ID held in memory."""
        for identifier in self.ids():
            if identifier <= after:
                break
            try:
                take = self.read(identifier)
                if (text := take.text()) and text.strip():
                    return take
            except FileNotFoundError:
                continue
        return None

    def recover(self):
        """Classify abandoned work without submitting audio or dispatching a paste."""
        for identifier in self.ids():
            try:
                take = self.read(identifier)
                if take.state in ("recording", "queued", "processing"):
                    if take.paste_on_text and take.text():
                        take.update(state="pasting", issue="paste-unconfirmed")
                    else:
                        take.update(state="ready" if take.text() else "interrupted", issue="service-interrupted")
                elif take.state == "pasting":
                    take.update(issue="paste-unconfirmed")
                elif take.state == "dispatched" and not take.keep:
                    take.discard_delivered()
            except FileNotFoundError:
                path = self.path / identifier
                if (path / "audio.opus").is_file():
                    Take(path, "interrupted", True, True, "metadata-unavailable").update()
            except (OSError, KeyError, ValueError, TypeError):
                # A take with unreadable metadata remains available for manual inspection.
                continue
