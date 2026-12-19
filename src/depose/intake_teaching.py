"""Text-only dictation sources and explicit, focus-preserving edit collection."""
from __future__ import annotations

import hashlib
import os
import select
import socket
import struct
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone

from . import _durability
from .private_state import check_private, private_directory
from .settings import Retention


_BURST = 120
_FRESH = 15
_TRANSFER = 1
_LIMIT = 128 * 1024
_FALLBACK = "Select edited dictation again or open Dictionary"


def _now():
    return time.clock_gettime(time.CLOCK_BOOTTIME)


def _digest(text):
    return hashlib.sha256(text.encode()).digest()


@dataclass(frozen=True)
class _Delivery:
    id: str
    target: object
    when: float
    digest: bytes
    edits: list


class Sources:
    """Keep only delivery references and the trace for each available source."""

    def __init__(self, controller):
        self.controller = controller
        self.lock = controller.lock
        self.group = []
        self.candidates = []
        self.worker = ThreadPoolExecutor(1, thread_name_prefix="dictation-collection")
        self.sender = None
        self.request = None

    def warm(self):
        # History recovery precedes the socket loop. Prepare a single lookup
        # off the recorder thread, independently of the first editable frame.
        self.worker.submit(self._prepare)

    def _prepare(self):
        if self._keep():
            identifiers = self._ids()
            for index, identifier in enumerate(identifiers):
                if self._row(identifier):
                    self.available(*identifiers[index:index + 4])
                    return

    def available(self, *identifiers):
        with self.lock:
            self.candidates = sorted(set(self.candidates).union(identifiers), reverse=True)[:4]

    def _keep(self):
        try:
            return Retention.of(self.controller.keep()).keeps_transcript
        except Exception:
            return False

    def _ids(self):
        try:
            return self.controller.history.ids()
        except OSError:
            return []

    def _row(self, identifier, *, delivery=None, retired=None):
        try:
            if retired and identifier == retired.id:
                text = retired.text
            else:
                take = self.controller.history.read(identifier)
                if not take.keep or delivery and (take.state != "dispatched" or take.issue):
                    return None
                with private_directory(take.path) as directory:
                    with os.fdopen(_durability.open_regular(directory, "transcript.txt"), "rb") as stream:
                        check_private(stream.fileno())
                        text = stream.read(_LIMIT + 1).decode("utf-8")
            if not text.strip() or "\0" in text or len(text.encode()) > _LIMIT:
                return None
            when = datetime.strptime(identifier[:21], "%Y%m%dT%H%M%S%f").replace(tzinfo=timezone.utc)
            row = {"id": identifier, "text": text, "label": when.astimezone().strftime("%Y-%m-%d %H:%M:%S")}
            if delivery:
                if delivery.digest != _digest(text):
                    return None
                if delivery.edits:
                    row["edits"] = delivery.edits
            return row
        except (OSError, ValueError, KeyError, TypeError, OverflowError):
            return None

    def latest(self):
        keep = self._keep()
        with self.lock:
            retired = self.controller.retired_transcript
            identifiers = set(self.candidates) if keep else set()
            if retired:
                identifiers.add(retired.id)
            deliveries = {item.id: item for item in self.group}
        for identifier in sorted(identifiers, reverse=True):
            if row := self._row(identifier, retired=retired, delivery=deliveries.get(identifier)):
                return [row]
        return []

    def recent(self):
        keep = self._keep()
        with self.lock:
            group = self.group
            retired = self.controller.retired_transcript
        rows = []
        for delivery in reversed(group):
            if _now() - delivery.when > _BURST or not keep and (not retired or delivery.id != retired.id):
                break
            row = self._row(delivery.id, delivery=delivery, retired=retired)
            if not row:
                break
            rows.append(row)
        return rows[::-1]

    def search(self, query):
        if not self._keep():
            return []
        words = query.casefold().split()
        with self.lock:
            deliveries = {item.id: item for item in self.group}
        rows = []
        for identifier in self._ids():
            if row := self._row(identifier, delivery=deliveries.get(identifier)):
                index = " ".join((identifier, row["label"], row["text"])).casefold()
                if all(word in index for word in words):
                    rows.append(row)
                    if len(rows) == 20:
                        break
        return rows

    def _disconnect(self):
        if self.sender:
            self.sender.close()
        self.sender = self.request = None

    def invalidate(self):
        with self.lock:
            self._disconnect()
            self.group = []

    def delivered(self, identifier, target, text, paste_ns, *, retained, edits=None):
        """Arm a fresh selection witness only after confirmed dispatch."""
        try:
            now = _now() - (time.monotonic_ns() - paste_ns) / 1e9
            with self.lock:
                self._disconnect()
                retired = self.controller.retired_transcript
                if retained:
                    self.available(identifier)
                elif not retired or retired.id != identifier:
                    # Retrying an older unarchived take cannot extend its lifetime.
                    self.group = []
                    return
                if not target or not self.group or self.group[-1].target != target or not retained:
                    self.group = []
                # An insertion keeps its original identity. A trace may only
                # come from inference of these exact words.
                digest = _digest(text)
                group = [d for d in self.group if d.id != identifier and now - d.when <= _BURST]
                self.group = group[-2:] + [_Delivery(identifier, target, now, digest, edits or [])]
                if target and os.environ.get("WAYLAND_DISPLAY"):
                    self.sender, receiver = socket.socketpair()
                    self.worker.submit(self._watch, self.group, receiver)
        except Exception:
            self.invalidate()

    def _flash(self, count=0):
        if not self.controller.active and not self.controller.jobs:
            if count:
                text = f"{count} edit{'s' if count != 1 else ''} queued for review"
                self.controller._show("delivered", text=text)
            else:
                self.controller._show("failed", text=_FALLBACK)

    def collect(self):
        with self.lock:
            if self.controller.active or self.controller.jobs:
                from .intake_client import IntakeError
                raise IntakeError("Wait for dictation to finish before collecting edits")
            if self.request is not None:
                return
            if self.sender:
                self.request = _now()
                try:
                    self.sender.sendall(b"C")
                    return
                except OSError:
                    self._disconnect()
            self._flash()

    def _watch(self, group, receiver):
        delivery = group[-1]
        try:
            with receiver, socket.socket(socket.AF_UNIX) as channel:
                primary = _Primary(channel)
                while (remaining := delivery.when + _BURST - _now()) > 0:
                    ready, _, _ = select.select([receiver, channel], [], [], remaining)
                    if receiver in ready:
                        if not receiver.recv(1):
                            return
                        with self.lock:
                            if group is not self.group:
                                return
                            requested = self.request
                        count = self._collect(primary, group, requested)
                        with self.lock:
                            if group is self.group:
                                self.request = None
                                self._flash(count)
                    elif channel in ready:
                        primary.event()
                        if primary.offer and not primary.selected:
                            when = _now()
                            if self.controller.focus() == delivery.target:
                                primary.selected = when
                            else:
                                primary.selected = -1
        except Exception:
            # Never expose selection content, subprocess diagnostics or source
            # words in the control response or the service journal.
            pass
        finally:
            with self.lock:
                if self.group is group:
                    if self.request is not None:
                        self._flash()
                    self._disconnect()

    def _collect(self, primary, group, requested):
        from .teaching_edits import align, stage

        delivery = group[-1]
        controller = self.controller
        deadline = min(requested + _TRANSFER, delivery.when + _BURST)
        if (primary.selected <= 0 or not 0 <= requested - primary.selected <= _FRESH
                or controller.focus() != delivery.target or _now() >= deadline):
            primary.selected = -1
            return 0
        selection = primary.read(deadline)
        if not selection:
            return 0
        matches = []
        rows = self.recent()
        if len(rows) != len(group):
            return 0
        for row in rows:
            if selection in row["text"]:
                return 0
            try:
                changes = align(row["text"], selection)
            except ValueError:
                continue
            if not changes:
                return 0
            matches.append((row["id"], changes))
        if not matches and len(rows) > 1:
            # Accept a burst only when the selection contains both outer
            # boundaries. Partial bursts can be paired in the focused editor.
            passage = "\n".join(row["text"] for row in rows)
            if (selection.split()[:1] != passage.split()[:1]
                    or selection.split()[-1:] != passage.split()[-1:]):
                return 0
            try:
                changes = align(passage, selection)
            except ValueError:
                return 0
            if not changes:
                return 0
            matches.append(("+".join(row["id"] for row in rows), changes))
        if len(matches) != 1 or controller.focus() != delivery.target or _now() >= deadline:
            return 0
        with self.lock:
            if self.group is not group or controller.active or controller.jobs:
                return 0
            return stage(*matches[0])

    def close(self):
        self.invalidate()
        self.worker.shutdown(wait=True, cancel_futures=True)


def _string(data):
    data += b"\0"
    return struct.pack("=I", len(data)) + data + bytes(-len(data) % 4)


def _remaining(deadline):
    remaining = deadline - _now()
    if remaining <= 0:
        raise TimeoutError
    return remaining


class _Primary:
    """One seat, one delivery. Observe offers, requesting bytes only via read().

    ext-data-control-v1 and wlr-data-control-v2 share these wire opcodes.
    Client IDs are allocated in order. The first registry sync uses ID 3.
    The compositor allocates offer IDs. Round trips use distinct callbacks.
    """

    def __init__(self, channel):
        self.channel = channel
        self.callback = 2
        self.globals = {}
        self.offer = self.selected = self.generation = 0
        self.mime = self.pending = None
        self.deadline = _now() + _TRANSFER
        channel.settimeout(_TRANSFER)
        channel.connect(os.path.join(os.environ["XDG_RUNTIME_DIR"], os.environ["WAYLAND_DISPLAY"]))
        self._send(1, 1, struct.pack("=I", 2))  # wl_display.get_registry
        self._sync()
        self._bind(b"wl_seat", 1, 4)
        if b"ext_data_control_manager_v1" in self.globals:
            self._bind(b"ext_data_control_manager_v1", 1, 5)
        else:
            self._bind(b"zwlr_data_control_manager_v1", 2, 5)
        self._send(5, 1, struct.pack("=II", 6, 4))  # get_data_device
        self.callback = 6
        self._sync()
        # The initial primary selection can predate dispatch by any amount.
        self.selected = -1
        self.deadline = None

    def _bind(self, name, version, obj):
        number, offered = self.globals[name]
        if offered < version:
            raise ValueError
        self._send(2, 0, struct.pack("=I", number) + _string(name) + struct.pack("=II", version, obj))

    def _send(self, obj, opcode, payload=b"", fd=None):
        data = struct.pack("=II", obj, (len(payload) + 8) << 16 | opcode) + payload
        ancillary = [] if fd is None else [(socket.SOL_SOCKET, socket.SCM_RIGHTS, struct.pack("i", fd))]
        self.channel.settimeout(_remaining(self.deadline) if self.deadline else _TRANSFER)
        if self.channel.sendmsg([data], ancillary) != len(data):
            raise OSError

    def _receive(self, length, deadline):
        data = bytearray()
        while len(data) < length:
            self.channel.settimeout(_remaining(deadline))
            block = self.channel.recv(length - len(data))
            if not block:
                raise EOFError
            data.extend(block)
        return data

    def _sync(self):
        self.callback += 1
        self._send(1, 0, struct.pack("=I", self.callback))
        while self.event() != self.callback:
            pass

    def event(self):
        deadline = self.deadline or _now() + _TRANSFER
        obj, header = struct.unpack("=II", self._receive(8, deadline))
        opcode, size = header & 0xffff, header >> 16
        if size < 8 or size % 4:
            raise ValueError
        data = self._receive(size - 8, deadline)
        if (obj, opcode) in ((1, 0), (6, 2)):
            raise OSError
        if obj == 2:
            if opcode == 1:
                if any(number == struct.unpack("=I", data)[0] for number, _ in self.globals.values()):
                    raise OSError
            else:
                number, length = struct.unpack_from("=II", data)
                name = bytes(data[8:8 + length - 1])
                if name == b"wl_seat" and name in self.globals:
                    raise ValueError
                if name in (b"wl_seat", b"ext_data_control_manager_v1", b"zwlr_data_control_manager_v1"):
                    self.globals[name] = (number, struct.unpack_from("=I", data, len(data) - 4)[0])
        elif obj == 6:
            value, = struct.unpack("=I", data)
            if opcode == 0:
                if value < 0xff000000 or self.pending is not None:
                    raise ValueError
                self.pending, self.pending_mime = value, None
            elif opcode in (1, 3):
                if value and self.pending != value:
                    raise ValueError
                if opcode == 1:  # Discard regular clipboard offers unread.
                    if value:
                        self._send(value, 1)
                else:
                    if self.offer:
                        self._send(self.offer, 1)
                    self.generation += 1
                    self.offer, self.mime = value, self.pending_mime if value else None
                    self.selected = 0
                self.pending = None
        elif obj == self.pending and opcode == 0:
            length, = struct.unpack_from("=I", data)
            mime = bytes(data[4:4 + length - 1])
            if mime.lower() in (b"text/plain;charset=utf-8", b"utf8_string") or (
                    mime == b"text/plain" and self.pending_mime is None):
                self.pending_mime = mime
        elif obj == self.callback and opcode == 0:
            return obj
        return None

    def read(self, deadline):
        """Claim one specific primary offer, rejecting churn and partial data."""
        self.selected = -1
        self.deadline = deadline
        generation = self.generation
        try:
            self._sync()
            if self.generation != generation or not self.offer or not self.mime:
                return None
            reader, writer = os.pipe()
            with os.fdopen(reader, "rb", buffering=0) as source:
                try:
                    self._send(self.offer, 0, _string(self.mime), writer)
                finally:
                    os.close(writer)
                data = bytearray()
                while select.select([source], [], [], _remaining(deadline))[0]:
                    block = source.read(min(8192, _LIMIT + 1 - len(data)))
                    if not block:
                        self._sync()
                        if generation == self.generation and b"\0" not in data:
                            return data.decode("utf-8")
                        break
                    data.extend(block)
                    if len(data) > _LIMIT:
                        break
            return None
        finally:
            self.deadline = None
