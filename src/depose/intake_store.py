"""Private native dictation takes, independent of evidence jobs and the HTTP spool."""
from __future__ import annotations

import json
import os
import re
import stat
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import uuid4

from . import _durability, xdg
from .intake_route import RouteSnapshot
from .private_state import private_directory as _directory
from .settings import Retention


TAKE_ID = re.compile(r"[0-9]{8}T[0-9]{12}Z-[a-f0-9]{12}")
STATES = {"recording", "queued", "processing", "interrupted", "failed",
          "ready", "pasting", "dispatched"}
ACTIVE = ("recording", "queued", "processing")
AUDIO_FILES = ("audio.opus", "audio.opus.recovered.ogg")


@dataclass(frozen=True)
class Take:
    path: Path
    state: str
    retention: Retention
    exposed: bool = False
    issue: str = ""
    paste_on_text: bool = False
    routing: RouteSnapshot | None = None
    delivered_at: str = ""
    output: str = "text"

    def __post_init__(self):
        # A take carries the audio and transcript values of the policy in force when it was recorded.
        object.__setattr__(self, "retention", Retention.of(self.retention).for_take())

    @property
    def id(self):
        return self.path.name

    @property
    def keep(self):
        """Whether the transcript outlives delivery."""
        return self.retention.keeps_transcript

    @property
    def audio(self):
        return self.path / "audio.opus"

    def record(self):
        data = {"state": self.state, "exposed": self.exposed, "issue": self.issue,
                "paste_on_text": self.paste_on_text,
                "retention": {"audio": self.retention.audio, "transcript": self.retention.transcript}}
        if self.routing is not None:
            data["routing"] = self.routing.wire()
        if self.delivered_at:
            data["delivered_at"] = self.delivered_at
        if self.output != "text":
            data["output"] = self.output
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
        described = {"id": self.id, "state": self.state, "possible_charge": self.exposed,
                     "issue": self.issue, "directory": str(self.path)}
        if self.output != "text":
            described["output"] = self.output
        return described

    def delivered(self):
        done = self.update(state="dispatched", issue="", delivered_at=datetime.now(timezone.utc).isoformat())
        done.after_paste()

    def after_paste(self):
        """Remove each kind whose policy is after_paste."""
        self.expire(audio=self.retention.audio == "after_paste",
                    transcript=self.retention.transcript == "after_paste")

    def expire(self, *, audio, transcript):
        """Remove a delivered take's audio, transcript or both; with both removed the take goes too."""
        if audio and transcript:
            return self.discard_delivered()
        names = (AUDIO_FILES if audio else ()) + (("transcript.txt",) if transcript else ())
        if names:
            with _directory(self.path) as fd:
                for name in names:
                    try:
                        os.unlink(name, dir_fd=fd)
                    except FileNotFoundError:
                        pass
                os.fsync(fd)

    def remove(self):
        """Remove the take directory and every file in it."""
        with _directory(self.path.parent) as root:
            with _directory(self.path) as fd:
                for name in os.listdir(fd):
                    if not stat.S_ISDIR(os.stat(name, dir_fd=fd, follow_symlinks=False).st_mode):
                        os.unlink(name, dir_fd=fd)
            os.rmdir(self.id, dir_fd=root)
            os.fsync(root)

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
    def __init__(self, path=None, voice_notes=None):
        self.path = Path(path) if path else xdg.root("STATE") / "dictation"
        self.voice_notes = Path(voice_notes) if voice_notes else self.path.parent / "voice-notes"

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
        data["retention"] = _stamped_retention(data)
        if (data["state"] not in STATES or type(data["exposed"]) is not bool
                or type(data.get("paste_on_text", False)) is not bool or not isinstance(data["issue"], str)
                or not isinstance(data.get("delivered_at", ""), str)
                or data.get("output", "text") not in ("text", "audio")):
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
                elif take.state == "dispatched":
                    take.after_paste()
            except FileNotFoundError:
                path = self.path / identifier
                if (path / "audio.opus").is_file():
                    Take(path, "interrupted", True, True, "metadata-unavailable").update()
            except (OSError, KeyError, ValueError, TypeError):
                # A take with unreadable metadata remains available for manual inspection.
                continue

    def sweep(self, policy, now):
        """Apply the policy's day windows; `now` is an aware datetime.

        A delivered take loses its audio or transcript once its delivery time is older than that kind's
        window. A take in any other state, without a delivery time, or with unreadable metadata is left
        as it is. A voice note goes once its modification time is older than the voice_notes window.
        """
        policy = Retention.of(policy)
        audio, transcript, notes = (Retention.days(value)
                                    for value in (policy.audio, policy.transcript, policy.voice_notes))
        if audio is not None or transcript is not None:
            for identifier in self.ids():
                try:
                    take = self.read(identifier)
                    if take.state != "dispatched" or not take.delivered_at:
                        continue
                    age = now - datetime.fromisoformat(take.delivered_at)
                    due_audio = audio is not None and age > timedelta(days=audio)
                    due_text = transcript is not None and age > timedelta(days=transcript)
                    if due_audio or due_text:
                        take.expire(audio=due_audio or take.retention.audio == "after_paste",
                                    transcript=due_text or take.retention.transcript == "after_paste")
                except (OSError, KeyError, ValueError, TypeError):
                    continue
        if notes is not None:
            self._expire_voice_notes(now.timestamp() - notes * 86400)

    def _expire_voice_notes(self, cutoff):
        try:
            entries = list(os.scandir(self.voice_notes))
        except (FileNotFoundError, NotADirectoryError):
            return
        for entry in entries:
            try:
                if (entry.name.endswith(".ogg") and entry.is_file(follow_symlinks=False)
                        and entry.stat(follow_symlinks=False).st_mtime < cutoff):
                    os.unlink(entry.path)
            except FileNotFoundError:
                continue

    def delete(self, identifier):
        """Remove one take and its files, refusing a take that is still being recorded or transcribed."""
        take = self.read(identifier)
        if take.state in ACTIVE:
            raise ValueError(f"Take {take.id} is {take.state}; wait for it to finish before deleting it")
        take.remove()
        return take

    def usage(self):
        """Bytes held by the take directories and by the exported voice notes."""
        return {"dictation_bytes": _tree_bytes(self.path), "voice_notes_bytes": _tree_bytes(self.voice_notes)}


def _stamped_retention(data):
    """A take's stamped policy, reading the legacy keep flag of takes recorded before policies were stamped."""
    if "retention" in data:
        stamp = data["retention"]
        if ("keep" in data or not isinstance(stamp, dict) or stamp.keys() != {"audio", "transcript"}
                or not all(Retention.valid(kind, value) for kind, value in stamp.items())):
            raise ValueError("invalid take retention")
        return Retention(stamp["audio"], stamp["transcript"])
    keep = data.pop("keep")
    if type(keep) is not bool:
        raise ValueError("invalid take retention")
    return Retention.of(keep)


def _tree_bytes(path):
    total = 0
    for root, _, files in os.walk(path):
        for name in files:
            try:
                info = os.lstat(os.path.join(root, name))
            except FileNotFoundError:
                continue
            if stat.S_ISREG(info.st_mode):
                total += info.st_size
    return total
