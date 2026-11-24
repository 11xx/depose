"""File and desktop appearance events for the dictation selector."""

import ctypes as c
import os
import struct

_PORTAL = b"org.freedesktop.portal.Desktop"
_PATH = b"/org/freedesktop/portal/desktop"
_SETTINGS = b"org.freedesktop.portal.Settings"
_APPEARANCE = b"org.freedesktop.appearance"
_COLOR = b"color-scheme"
_SCHEMES = {0: None, 1: "dark", 2: "light"}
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
        self._bus = _POINTER()
        try:
            lib = c.CDLL("libsystemd.so.0")
            self._unref = _bind(lib, "sd_bus_unref", _POINTER, _POINTER)
            self._message_unref = _bind(lib, "sd_bus_message_unref", _POINTER, _POINTER)
            self._get_fd = _bind(lib, "sd_bus_get_fd", c.c_int, _POINTER)
            self._process = _bind(lib, "sd_bus_process", c.c_int, _POINTER, _POINTER)
            self._enter = _bind(lib, "sd_bus_message_enter_container", c.c_int, _POINTER,
                                c.c_char, c.c_char_p)
            self._read_basic = _bind(lib, "sd_bus_message_read_basic", c.c_int, _POINTER, c.c_char, _POINTER)
            call = _bind(lib, "sd_bus_call_method", c.c_int, _POINTER, c.c_char_p, c.c_char_p,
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
            reply = _POINTER()
            for method in (b"ReadOne", b"Read"):
                try:
                    if call(self._bus, _PORTAL, _PATH, _SETTINGS, method, None, c.byref(reply),
                            b"ss", c.c_char_p(_APPEARANCE), c.c_char_p(_COLOR)) >= 0:
                        self._apply(reply, nested=method == b"Read")
                        break
                finally:
                    self._message_unref(reply)
                    reply = _POINTER()
            else:
                self.close()
        except (OSError, AttributeError):
            self.close()

    def _apply(self, message, *, nested=False):
        if nested and self._enter(message, b"v", b"v") <= 0:
            return
        value = c.c_uint32()
        if (self._enter(message, b"v", b"u") > 0
                and self._read_basic(message, b"u", c.byref(value)) > 0
                and value.value in _SCHEMES):
            self.scheme = _SCHEMES[value.value]

    def _signal(self, message, _userdata, _error):
        namespace, key = c.c_char_p(), c.c_char_p()
        if (self._read_basic(message, b"s", c.byref(namespace)) > 0
                and self._read_basic(message, b"s", c.byref(key)) > 0
                and namespace.value == _APPEARANCE and key.value == _COLOR):
            self._apply(message)
        return 0

    def fileno(self):
        return self._get_fd(self._bus) if self._bus else -1

    def process(self):
        before = self.scheme
        if self._bus:
            while (result := self._process(self._bus, None)) > 0:
                pass
            if result < 0:
                self.close()
                self.scheme = None
        return before != self.scheme

    def close(self):
        if self._bus:
            self._unref(self._bus)
            self._bus = _POINTER()
            self._callback = None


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
