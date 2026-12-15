"""Desktop credential notifications and explicit user-triggered store unlock."""
from __future__ import annotations

import ctypes as c
import socket
import threading
from collections import deque

from . import keys

_DEST = b"org.freedesktop.Notifications"
_PATH = b"/org/freedesktop/Notifications"
_IFACE = b"org.freedesktop.Notifications"
_POINTER = c.c_void_p
_CALLBACK = c.CFUNCTYPE(c.c_int, _POINTER, _POINTER, _POINTER)
_CALL_TIMEOUT_USEC = 500_000

_PROVIDERS = {
    "openai": "OpenAI",
    "openrouter": "OpenRouter",
    "elevenlabs": "ElevenLabs",
}


def _bind(lib, name, result, *arguments):
    function = getattr(lib, name)
    function.restype = result
    function.argtypes = arguments
    return function


def _provider_name(backend: str | None) -> str:
    return _PROVIDERS.get(backend or "", backend or "Provider")


def _unlock_command(backend: str | None) -> str:
    return f"depose key unlock {backend}" if backend else "depose key unlock"


def format_credential_notice(issue: str, detail: dict | None, *, retry_after_cancel: bool = False) -> tuple[str, str, str, list[tuple[str, str]]]:
    """Return (icon, summary, body, actions) using only sanitized, secret-free metadata."""
    info = detail if isinstance(detail, dict) else {}
    backend = info.get("backend") if info.get("backend") in keys.BACKENDS else None
    provider = _provider_name(backend)
    store_kind = info.get("store_kind")
    store_label = info.get("store_label")
    where = f" ({store_label})" if store_label else ""
    reason = info.get("reason")
    cmd = _unlock_command(backend)

    if issue == "credential-store-locked":
        live = info.get("live")
        if reason == "store-timeout":
            summary = "Key store timed out"
            cause = f"The key store for {provider}{where} did not respond in time."
        elif store_kind == "pass":
            summary = "GPG key locked"
            cause = f"pass needs your GPG passphrase to read the saved {provider} key{where}."
        elif store_kind == "secret-service":
            summary = "Keyring locked"
            cause = f"Your desktop keyring is locked. Unlock it to read the {provider} key{where}."
        else:
            summary = "Key store locked"
            cause = f"Unlock the key store for {provider}{where}."
        if retry_after_cancel:
            summary = "Key store still locked" if reason == "store-locked" else "Unlock incomplete"
            cause = f"Unlock did not complete for {provider}{where}."
        if live:
            label = {"pass": "Unlock GPG", "secret-service": "Unlock keyring"}.get(store_kind, "Unlock store")
            actions = [("unlock", label)]
            saved = "Audio saved locally. To unlock for your next recording, run"
        else:
            actions = [("unlock-retry", "Unlock & retry"), ("unlock", "Unlock only")]
            saved = "Audio saved locally. To unlock, run"
        return "dialog-password", f"Depose: {summary}", f"{cause} {saved} {cmd}", actions

    if issue == "credential-rejected":
        status = info.get("http_status")
        suffix = f" (HTTP {status})" if status in (401, 403) else ""
        return (
            "dialog-error",
            "Depose: Provider rejected key",
            f"{provider} rejected the configured key{suffix}. Audio was saved. Run: depose key list --check",
            [],
        )

    if reason == "absent":
        set_cmd = f"depose key set {backend}" if backend else "depose key list"
        return (
            "dialog-warning",
            "Depose: Provider key missing",
            f"No key is configured for {provider}. Audio was saved. Run: {set_cmd}",
            [],
        )
    if reason == "store-empty":
        set_cmd = f"depose key set {backend}" if backend else "depose key list"
        return (
            "dialog-warning",
            "Depose: Provider key missing",
            f"No key was found for {provider}{where}. Audio was saved. Run: {set_cmd}",
            [],
        )
    if reason == "store-missing":
        return (
            "dialog-warning",
            "Depose: Key store unavailable",
            f"The key store command for {provider}{where} is not installed. Audio was saved. Run: depose key list",
            [],
        )
    return (
        "dialog-warning",
        "Depose: Provider key unavailable",
        f"Could not read the {provider} key{where}. Audio was saved. Run: depose key list --check",
        [],
    )


class NotificationBus:
    """Zero-dependency Freedesktop Notifications client over libsystemd's sd-bus."""

    def __init__(self, on_action, on_closed):
        self._on_action = on_action
        self._on_closed = on_closed
        self._bus = _POINTER()
        self.supports_actions = False
        self._action_cb = None
        self._closed_cb = None
        try:
            lib = c.CDLL("libsystemd.so.0")
            self._unref = _bind(lib, "sd_bus_unref", _POINTER, _POINTER)
            self._msg_unref = _bind(lib, "sd_bus_message_unref", _POINTER, _POINTER)
            self._get_fd = _bind(lib, "sd_bus_get_fd", c.c_int, _POINTER)
            self._process = _bind(lib, "sd_bus_process", c.c_int, _POINTER, _POINTER)
            self._new_call = _bind(lib, "sd_bus_message_new_method_call", c.c_int,
                                   _POINTER, c.POINTER(_POINTER), c.c_char_p, c.c_char_p, c.c_char_p, c.c_char_p)
            self._append_basic = _bind(lib, "sd_bus_message_append_basic", c.c_int, _POINTER, c.c_char, c.c_void_p)
            self._open = _bind(lib, "sd_bus_message_open_container", c.c_int, _POINTER, c.c_char, c.c_char_p)
            self._close_c = _bind(lib, "sd_bus_message_close_container", c.c_int, _POINTER)
            self._enter = _bind(lib, "sd_bus_message_enter_container", c.c_int, _POINTER, c.c_char, c.c_char_p)
            self._exit_c = _bind(lib, "sd_bus_message_exit_container", c.c_int, _POINTER)
            self._read_basic = _bind(lib, "sd_bus_message_read_basic", c.c_int, _POINTER, c.c_char, c.c_void_p)
            self._call = _bind(lib, "sd_bus_call", c.c_int, _POINTER, _POINTER, c.c_uint64, _POINTER, c.POINTER(_POINTER))
            open_bus = _bind(lib, "sd_bus_open_user", c.c_int, c.POINTER(_POINTER))
            set_timeout = _bind(lib, "sd_bus_set_method_call_timeout", c.c_int, _POINTER, c.c_uint64)
            add_match = _bind(lib, "sd_bus_add_match", c.c_int, _POINTER, _POINTER, c.c_char_p, _CALLBACK, _POINTER)
            if open_bus(c.byref(self._bus)) < 0:
                return
            if set_timeout(self._bus, _CALL_TIMEOUT_USEC) < 0:
                self.close()
                return
            self._action_cb = _CALLBACK(self._handle_action)
            self._closed_cb = _CALLBACK(self._handle_closed)
            action_rule = (b"type='signal',interface='" + _IFACE + b"',path='" + _PATH + b"',member='ActionInvoked'")
            closed_rule = (b"type='signal',interface='" + _IFACE + b"',path='" + _PATH + b"',member='NotificationClosed'")
            if (add_match(self._bus, None, action_rule, self._action_cb, None) < 0
                    or add_match(self._bus, None, closed_rule, self._closed_cb, None) < 0):
                self.close()
                return
            self.supports_actions = self._query_actions_support()
        except (OSError, AttributeError):
            self.close()

    def _query_actions_support(self) -> bool:
        if not self._bus:
            return False
        msg, reply = _POINTER(), _POINTER()
        try:
            if self._new_call(self._bus, c.byref(msg), _DEST, _PATH, _IFACE, b"GetCapabilities") < 0:
                return False
            if self._call(self._bus, msg, _CALL_TIMEOUT_USEC, None, c.byref(reply)) < 0:
                return False
            if self._enter(reply, b"a", b"s") <= 0:
                return False
            cap = c.c_char_p()
            while self._read_basic(reply, b"s", c.byref(cap)) > 0:
                if cap.value == b"actions":
                    return True
            return False
        finally:
            if reply:
                self._msg_unref(reply)
            if msg:
                self._msg_unref(msg)

    def _handle_action(self, message, _userdata, _error):
        nid = c.c_uint32()
        action = c.c_char_p()
        if (self._read_basic(message, b"u", c.byref(nid)) > 0
                and self._read_basic(message, b"s", c.byref(action)) > 0
                and action.value is not None):
            self._on_action(int(nid.value), action.value.decode("utf-8", "replace"))
        return 0

    def _handle_closed(self, message, _userdata, _error):
        nid = c.c_uint32()
        reason = c.c_uint32()
        if (self._read_basic(message, b"u", c.byref(nid)) > 0
                and self._read_basic(message, b"u", c.byref(reason)) > 0):
            self._on_closed(int(nid.value), int(reason.value))
        return 0

    def notify(self, *, replaces_id: int, icon: str, summary: str, body: str,
               actions: list[tuple[str, str]], urgency: int = 1, expire_ms: int = -1) -> int:
        if not self._bus:
            return 0
        msg, reply = _POINTER(), _POINTER()
        try:
            if self._new_call(self._bus, c.byref(msg), _DEST, _PATH, _IFACE, b"Notify") < 0:
                return 0
            rep = c.c_uint32(max(0, replaces_id))
            urg = c.c_uint8(urgency)
            exp = c.c_int32(expire_ms)
            ok = (
                self._append_basic(msg, b"s", b"Depose") >= 0
                and self._append_basic(msg, b"u", c.byref(rep)) >= 0
                and self._append_basic(msg, b"s", icon.encode("utf-8")) >= 0
                and self._append_basic(msg, b"s", summary.encode("utf-8")) >= 0
                and self._append_basic(msg, b"s", body.encode("utf-8")) >= 0
                and self._open(msg, b"a", b"s") >= 0
            )
            if ok and self.supports_actions:
                for key, label in actions:
                    if (self._append_basic(msg, b"s", key.encode("utf-8")) < 0
                            or self._append_basic(msg, b"s", label.encode("utf-8")) < 0):
                        ok = False
                        break
            ok = ok and self._close_c(msg) >= 0 and self._open(msg, b"a", b"{sv}") >= 0
            if ok:
                ok = (
                    self._open(msg, b"e", b"sv") >= 0
                    and self._append_basic(msg, b"s", b"urgency") >= 0
                    and self._open(msg, b"v", b"y") >= 0
                    and self._append_basic(msg, b"y", c.byref(urg)) >= 0
                    and self._close_c(msg) >= 0
                    and self._close_c(msg) >= 0
                    and self._open(msg, b"e", b"sv") >= 0
                    and self._append_basic(msg, b"s", b"desktop-entry") >= 0
                    and self._open(msg, b"v", b"s") >= 0
                    and self._append_basic(msg, b"s", b"depose") >= 0
                    and self._close_c(msg) >= 0
                    and self._close_c(msg) >= 0
                )
            ok = ok and self._close_c(msg) >= 0 and self._append_basic(msg, b"i", c.byref(exp)) >= 0
            if not ok:
                return 0
            if self._call(self._bus, msg, _CALL_TIMEOUT_USEC, None, c.byref(reply)) < 0:
                return 0
            nid = c.c_uint32()
            return int(nid.value) if self._read_basic(reply, b"u", c.byref(nid)) > 0 else 0
        finally:
            if reply:
                self._msg_unref(reply)
            if msg:
                self._msg_unref(msg)

    def close_notification(self, notification_id: int) -> None:
        if not self._bus or notification_id <= 0:
            return
        msg, reply = _POINTER(), _POINTER()
        try:
            if self._new_call(self._bus, c.byref(msg), _DEST, _PATH, _IFACE, b"CloseNotification") < 0:
                return
            nid = c.c_uint32(notification_id)
            if self._append_basic(msg, b"u", c.byref(nid)) < 0:
                return
            self._call(self._bus, msg, _CALL_TIMEOUT_USEC, None, c.byref(reply))
        finally:
            if reply:
                self._msg_unref(reply)
            if msg:
                self._msg_unref(msg)

    @property
    def available(self) -> bool:
        return bool(self._bus)

    def fileno(self) -> int:
        return self._get_fd(self._bus) if self._bus else -1

    def process(self) -> None:
        if not self._bus:
            return
        while (result := self._process(self._bus, None)) > 0:
            pass
        if result < 0:
            self.close()

    def close(self) -> None:
        if self._bus:
            self._unref(self._bus)
            self._bus = _POINTER()
            self._action_cb = None
            self._closed_cb = None


class CredentialNotifier:
    """Thread-safe coordinator bridging controller failures, desktop notifications, and explicit unlocks."""

    def __init__(self, *, on_unlock_retry=None, unlock_backend=None, bus_factory=NotificationBus):
        self.on_unlock_retry = on_unlock_retry
        self._unlock_backend = unlock_backend or keys.unlock
        self._lock = threading.Lock()
        self._queue: deque[tuple] = deque()
        self._active_id = 0
        self._contexts: dict[int, tuple[str, dict | None]] = {}
        self._unlocking = False
        self._closed = False
        self._wake_read, self._wake_write = socket.socketpair()
        self._wake_read.setblocking(False)
        self._wake_write.setblocking(False)
        self._bus = bus_factory(self._handle_action, self._handle_closed)

    def fileno(self) -> int:
        return self._bus.fileno() if self._bus else -1

    def wake_fileno(self) -> int:
        return self._wake_read.fileno() if not self._closed else -1

    def _enqueue(self, item: tuple) -> None:
        with self._lock:
            if self._closed:
                return
            self._queue.append(item)
        try:
            self._wake_write.send(b"w")
        except OSError:
            pass

    def credential_failed(self, take_id: str, issue: str, detail: dict | None = None) -> None:
        self._enqueue(("credential", take_id, issue, dict(detail) if isinstance(detail, dict) else None))

    def clear_credential(self) -> None:
        self._enqueue(("clear",))

    def unlocked_saved_for_paste(self) -> None:
        self._enqueue(("saved-for-paste",))

    def _drain_wake(self) -> None:
        try:
            while self._wake_read.recv(256):
                pass
        except OSError:
            pass

    def process(self) -> None:
        self._drain_wake()
        while True:
            with self._lock:
                if not self._queue:
                    break
                item = self._queue.popleft()
            self._dispatch(item)
        if self._bus:
            self._bus.process()

    def _dispatch(self, item: tuple) -> None:
        if not self._bus or not getattr(self._bus, "available", self._bus.fileno() >= 0):
            return
        kind = item[0]
        if kind == "clear":
            if self._active_id:
                self._bus.close_notification(self._active_id)
                self._active_id = 0
            return
        if kind == "clear-id":
            target_id = item[1]
            if self._active_id == target_id and target_id:
                self._bus.close_notification(target_id)
                self._active_id = 0
            return
        if kind == "credential":
            _, take_id, issue, detail = item
            icon, summary, body, actions = format_credential_notice(issue, detail)
            nid = self._bus.notify(replaces_id=self._active_id, icon=icon, summary=summary, body=body,
                                   actions=actions, urgency=1, expire_ms=-1)
            if nid:
                self._active_id = nid
                if issue == "credential-store-locked":
                    self._remember_context(nid, take_id, detail)
            return
        if kind == "unlocked":
            _, detail = item
            info = detail if isinstance(detail, dict) else {}
            provider = _provider_name(info.get("backend"))
            where = f" ({info['store_label']})" if info.get("store_label") else ""
            body = f"{provider} key{where} is unlocked. Dictation is ready."
            if info.get("live"):
                body = f"{provider} is ready for your next recording. Previous audio is saved locally."
            nid = self._bus.notify(replaces_id=self._active_id, icon="dialog-information",
                                   summary="Depose: Key store unlocked", body=body,
                                   actions=[], urgency=1, expire_ms=4000)
            self._active_id = nid
            return
        if kind == "unlock-failed":
            _, take_id, detail = item
            icon, summary, body, actions = format_credential_notice(
                "credential-store-locked", detail, retry_after_cancel=True)
            nid = self._bus.notify(replaces_id=self._active_id, icon=icon, summary=summary, body=body,
                                   actions=actions, urgency=1, expire_ms=-1)
            if nid:
                self._active_id = nid
                self._remember_context(nid, take_id, detail)
            return
        if kind == "saved-for-paste":
            nid = self._bus.notify(
                replaces_id=self._active_id, icon="dialog-information",
                summary="Depose: Transcript ready to paste",
                body="Key store unlocked and audio transcribed, but focus changed. "
                     "Focus your window and use your paste shortcut (depose dictation paste).",
                actions=[], urgency=1, expire_ms=8000,
            )
            self._active_id = nid

    def _remember_context(self, nid: int, take_id: str, detail: dict | None) -> None:
        self._contexts[nid] = (take_id, detail)
        while len(self._contexts) > 8:
            oldest = next(iter(self._contexts))
            del self._contexts[oldest]

    def _handle_closed(self, nid: int, _reason: int) -> None:
        if nid == self._active_id:
            self._active_id = 0

    def _handle_action(self, nid: int, action_key: str) -> None:
        if action_key not in ("unlock-retry", "unlock"):
            return
        context = self._contexts.get(nid)
        if context is None:
            return
        take_id, detail = context
        if action_key == "unlock-retry" and detail and detail.get("live"):
            return
        with self._lock:
            if self._unlocking or self._closed:
                return
            self._unlocking = True
        thread = threading.Thread(target=self._run_unlock, args=(nid, take_id, detail, action_key == "unlock-retry"),
                                  name="dictation-key-unlock", daemon=True)
        thread.start()

    def _run_unlock(self, nid: int, take_id: str, detail: dict | None, retry: bool) -> None:
        info = detail if isinstance(detail, dict) else {}
        backend = info.get("backend") if info.get("backend") in keys.BACKENDS else None
        try:
            targets = [backend] if backend else [
                name for name in keys.BACKENDS if keys.source(name) is not None
            ]
            if not targets:
                raise keys.KeyUnavailable("openrouter", "absent", "No key is configured")
            for name in targets:
                self._unlock_backend(name)
        except (keys.KeyUnavailable, ValueError, OSError):
            result = ("unlock-failed", take_id, detail)
        else:
            retrying = False
            if retry and callable(self.on_unlock_retry):
                try:
                    retrying = bool(self.on_unlock_retry(take_id))
                except Exception:
                    retrying = False
            result = ("clear-id", nid) if retrying else ("unlocked", detail)
        finally:
            with self._lock:
                self._unlocking = False
        self._enqueue(result)

    def close(self) -> None:
        with self._lock:
            self._closed = True
            self._queue.clear()
        if self._bus:
            self._bus.close()
        for sock in (self._wake_read, self._wake_write):
            try:
                sock.close()
            except OSError:
                pass
