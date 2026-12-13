"""File and desktop appearance events for the dictation selector."""

import ctypes as c
import os
import struct
import time

_DBUS = b"org.freedesktop.DBus"
_DBUS_PATH = b"/org/freedesktop/DBus"
_PORTAL = b"org.freedesktop.portal.Desktop"
_PATH = b"/org/freedesktop/portal/desktop"
_SETTINGS = b"org.freedesktop.portal.Settings"
_APPEARANCE = b"org.freedesktop.appearance"
_COLOR = b"color-scheme"
_SCHEMES = {0: None, 1: "dark", 2: "light"}
_RETRY_DELAYS = (1.0, 2.0, 4.0, 8.0, 15.0, 30.0)
_POINTER = c.c_void_p
_CALLBACK = c.CFUNCTYPE(c.c_int, _POINTER, _POINTER, _POINTER)


def _bind(lib, name, result, *arguments):
    function = getattr(lib, name)
    function.restype = result
    function.argtypes = arguments
    return function


class PortalWatcher:
    def __init__(self):
        self.scheme = None
        self.retry_at = None
        self._retry_index = 0
        self._requery = False
        self._bus = _POINTER()
        self._callback = None
        self._owner_callback = None
        try:
            lib = c.CDLL("libsystemd.so.0")
            self._unref = _bind(lib, "sd_bus_unref", _POINTER, _POINTER)
            self._message_unref = _bind(lib, "sd_bus_message_unref", _POINTER, _POINTER)
            self._get_fd = _bind(lib, "sd_bus_get_fd", c.c_int, _POINTER)
            self._process = _bind(lib, "sd_bus_process", c.c_int, _POINTER, _POINTER)
            self._enter = _bind(lib, "sd_bus_message_enter_container", c.c_int, _POINTER,
                                c.c_char, c.c_char_p)
            self._read_basic = _bind(lib, "sd_bus_message_read_basic", c.c_int, _POINTER, c.c_char, _POINTER)
            self._call = _bind(lib, "sd_bus_call_method", c.c_int, _POINTER, c.c_char_p, c.c_char_p,
                               c.c_char_p, c.c_char_p, _POINTER, _POINTER, c.c_char_p)
            open_bus = _bind(lib, "sd_bus_open_user", c.c_int, _POINTER)
            timeout = _bind(lib, "sd_bus_set_method_call_timeout", c.c_int, _POINTER, c.c_uint64)
            add_match = _bind(lib, "sd_bus_add_match", c.c_int, _POINTER, _POINTER, c.c_char_p,
                              _CALLBACK, _POINTER)
            if open_bus(c.byref(self._bus)) < 0:
                return
            if timeout(self._bus, 250_000) < 0:
                self.close()
                return
            self._callback = _CALLBACK(self._signal)
            rule = (b"type='signal',sender='" + _PORTAL + b"',path='" + _PATH +
                    b"',interface='" + _SETTINGS + b"',member='SettingChanged',arg0='" +
                    _APPEARANCE + b"',arg1='" + _COLOR + b"'")
            if add_match(self._bus, None, rule, self._callback, None) < 0:
                self.close()
                return
            self._owner_callback = _CALLBACK(self._owner_changed)
            owner_rule = (b"type='signal',sender='" + _DBUS + b"',path='" + _DBUS_PATH +
                          b"',interface='" + _DBUS + b"',member='NameOwnerChanged',arg0='" +
                          _PORTAL + b"'")
            add_match(self._bus, None, owner_rule, self._owner_callback, None)
            self._read_scheme()
            if self.scheme is None:
                self._schedule_retry(reset=True)
        except (OSError, AttributeError):
            self.close()

    def _schedule_retry(self, *, reset=False):
        if not self._bus:
            self.retry_at = None
            return
        if reset:
            self._retry_index = 0
        if self._retry_index < len(_RETRY_DELAYS):
            self.retry_at = time.monotonic() + _RETRY_DELAYS[self._retry_index]
        else:
            self.retry_at = None

    def _read_scheme(self):
        if not self._bus:
            return False
        reply = _POINTER()
        for method in (b"ReadOne", b"Read"):
            try:
                if self._call(self._bus, _PORTAL, _PATH, _SETTINGS, method, None, c.byref(reply),
                              b"ss", c.c_char_p(_APPEARANCE), c.c_char_p(_COLOR)) >= 0:
                    self._apply(reply, nested=method == b"Read")
                    return True
            finally:
                self._message_unref(reply)
                reply = _POINTER()
        return False

    def _apply(self, message, *, nested=False):
        if nested and self._enter(message, b"v", b"v") <= 0:
            return
        value = c.c_uint32()
        if (self._enter(message, b"v", b"u") > 0
                and self._read_basic(message, b"u", c.byref(value)) > 0
                and value.value in _SCHEMES):
            self.scheme = _SCHEMES[value.value]
            if self.scheme is not None:
                self.retry_at = None

    def _signal(self, message, _userdata, _error):
        namespace, key = c.c_char_p(), c.c_char_p()
        if (self._read_basic(message, b"s", c.byref(namespace)) > 0
                and self._read_basic(message, b"s", c.byref(key)) > 0
                and namespace.value == _APPEARANCE and key.value == _COLOR):
            self._apply(message)
        return 0

    def _owner_changed(self, message, _userdata, _error):
        name, old_owner, new_owner = c.c_char_p(), c.c_char_p(), c.c_char_p()
        if (self._read_basic(message, b"s", c.byref(name)) > 0
                and self._read_basic(message, b"s", c.byref(old_owner)) > 0
                and self._read_basic(message, b"s", c.byref(new_owner)) > 0
                and name.value == _PORTAL and new_owner.value):
            self._requery = True
        return 0

    def fileno(self):
        return self._get_fd(self._bus) if self._bus else -1

    def retry(self):
        if not self._bus:
            self.retry_at = None
            return False
        before = self.scheme
        self._read_scheme()
        if self.scheme is not None:
            self.retry_at = None
        else:
            self._retry_index += 1
            self._schedule_retry()
        return before != self.scheme

    def process(self):
        before = self.scheme
        if self._bus:
            while (result := self._process(self._bus, None)) > 0:
                pass
            if result < 0:
                self.close()
                self.scheme = None
            elif self._requery:
                self._requery = False
                self._read_scheme()
                if self.scheme is None:
                    self._schedule_retry(reset=True)
        return before != self.scheme

    def close(self):
        self.retry_at = None
        if self._bus:
            self._unref(self._bus)
            self._bus = _POINTER()
            self._callback = None
            self._owner_callback = None


_CLOSE_WRITE = 0x0008
_MOVED_FROM = 0x0040
_MOVED_TO = 0x0080
_CREATE = 0x0100
_DELETE = 0x0200
_DELETE_SELF = 0x0400
_MOVE_SELF = 0x0800
_OVERFLOW = 0x4000
_IGNORED = 0x8000
_DIRECTORY = 0x01000000
_CHANGED = _CLOSE_WRITE | _MOVED_FROM | _MOVED_TO | _CREATE | _DELETE
_REWATCH = _DELETE_SELF | _MOVE_SELF
_EVENT = struct.Struct("iIII")


class ConfigWatcher:
    def __init__(self, path):
        self.path = path.absolute()
        libc = c.CDLL(None, use_errno=True)
        initialize = _bind(libc, "inotify_init1", c.c_int, c.c_int)
        self._add = _bind(libc, "inotify_add_watch", c.c_int, c.c_int, c.c_char_p, c.c_uint32)
        self._remove = _bind(libc, "inotify_rm_watch", c.c_int, c.c_int, c.c_int)
        self._fd = initialize(os.O_NONBLOCK | os.O_CLOEXEC)
        self._watch = -1
        if self._fd < 0:
            raise OSError(c.get_errno(), "Cannot initialize indicator file watch")
        try:
            self._rewatch()
        except OSError:
            self.close()
            raise

    def _rewatch(self):
        for directory in self.path.parents:
            watch = self._add(self._fd, os.fsencode(directory), _CHANGED | _REWATCH | _DIRECTORY)
            if watch >= 0:
                if self._watch >= 0 and self._watch != watch:
                    self._remove(self._fd, self._watch)
                self._watch = watch
                self._directory = directory
                return
        raise OSError(c.get_errno(), "Cannot watch indicator config directory")

    def fileno(self):
        return self._fd

    def process(self):
        changed = False
        while True:
            try:
                events = os.read(self._fd, 16384)
            except BlockingIOError:
                return changed
            offset = 0
            while offset < len(events):
                watch, mask, _, length = _EVENT.unpack_from(events, offset)
                offset += _EVENT.size
                name = events[offset:offset + length].split(b"\0", 1)[0]
                offset += length
                if mask & _OVERFLOW:
                    self._rewatch()
                    changed = True
                elif watch == self._watch:
                    target = self.path.relative_to(self._directory).parts[0]
                    if mask & (_REWATCH | _IGNORED):
                        self._rewatch()
                        changed = True
                    elif mask & _CHANGED and name == os.fsencode(target):
                        if self._directory != self.path.parent:
                            self._rewatch()
                        changed = True

    def close(self):
        if self._fd >= 0:
            os.close(self._fd)
            self._fd = -1
