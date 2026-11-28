"""Render live terminal progress on stderr without mixing it with structured results."""
from __future__ import annotations

import io
import os
import re
import shutil
import threading
import time
import unicodedata

_CONTROL = re.compile(r"[\x00-\x1f\x7f-\x9f]")
_UNICODE_FRAMES = ("◐", "◓", "◑", "◒")
_ASCII_FRAMES = ("-", "\\", "|", "/")
_BAR_WIDTH = 16
_TICK_SECONDS = 0.14
_ETA_MIN_ELAPSED = 2.0
_KIB = 1024.0
_MIB = 1024.0 * 1024.0
_GIB = 1024.0 * 1024.0 * 1024.0
_TIB = 1024.0 * 1024.0 * 1024.0 * 1024.0

_PLAIN = ""
_ACCENT = "\x1b[36m"
_DIM = "\x1b[2m"
_RESET = "\x1b[0m"


def _clean(value) -> str:
    return _CONTROL.sub("?", str(value))


def _use_unicode(stream) -> bool:
    encoding = getattr(stream, "encoding", None) or os.environ.get("PYTHONIOENCODING")
    if encoding:
        return encoding.split(":")[0].lower().replace("-", "") == "utf8"
    for key in ("LC_ALL", "LC_CTYPE", "LANG"):
        value = os.environ.get(key)
        if value:
            return "utf8" in value.lower().replace("-", "")
    return True


def _use_color() -> bool:
    return not os.environ.get("NO_COLOR") and os.environ.get("TERM") != "dumb"


def _is_real_tty(stream) -> bool:
    try:
        fd = stream.fileno()
    except (AttributeError, OSError, ValueError, io.UnsupportedOperation):
        return False
    try:
        return os.isatty(fd)
    except OSError:
        return False


def _terminal_width(stream) -> int:
    columns = os.environ.get("COLUMNS")
    if columns:
        try:
            parsed = int(columns)
            if parsed > 0:
                return max(10, parsed - 1)
        except ValueError:
            pass
    try:
        fd = stream.fileno()
        size = os.get_terminal_size(fd)
        if size.columns > 0:
            return max(10, size.columns - 1)
    except (AttributeError, OSError, ValueError, io.UnsupportedOperation):
        pass
    size = shutil.get_terminal_size((80, 24))
    return max(10, size.columns - 1)


def _char_width(ch: str) -> int:
    if unicodedata.combining(ch):
        return 0
    return 2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1


def _clock(seconds: float) -> str:
    whole = max(0, int(seconds))
    if whole >= 3600:
        return f"{whole // 3600}:{whole // 60 % 60:02d}:{whole % 60:02d}"
    return f"{whole // 60}:{whole % 60:02d}"


def _format_eta(seconds: int) -> str:
    if seconds >= 3600:
        return f"~{seconds // 3600}:{seconds // 60 % 60:02d}:{seconds % 60:02d} left"
    if seconds >= 60:
        return f"~{seconds // 60}:{seconds % 60:02d} left"
    return f"~{seconds}s left"


def _byte_unit(value: int) -> tuple[float, str, int]:
    if value >= _TIB:
        return _TIB, "TiB", 2
    if value >= _GIB:
        return _GIB, "GiB", 1
    if value >= _MIB:
        return _MIB, "MiB", 1
    if value >= _KIB:
        return _KIB, "KiB", 1
    return 1.0, "B", 0


def _format_scaled(value: int, divisor: float, precision: int) -> str:
    if precision == 0:
        return str(value)
    return f"{value / divisor:.{precision}f}"


def _format_byte_pair(done: int, total: int) -> str:
    d_div, d_unit, d_prec = _byte_unit(done)
    t_div, t_unit, t_prec = _byte_unit(total)
    if d_unit == t_unit:
        return f"{_format_scaled(done, t_div, t_prec)} / {_format_scaled(total, t_div, t_prec)} {t_unit}"
    if done == 0:
        return f"0 / {_format_scaled(total, t_div, t_prec)} {t_unit}"
    return f"{_format_scaled(done, d_div, d_prec)} {d_unit} / {_format_scaled(total, t_div, t_prec)} {t_unit}"


def _push_sep(spans: list[tuple[str, str]], unicode_mode: bool) -> None:
    spans.append((" ", _PLAIN))
    spans.append(("·" if unicode_mode else "|", _DIM))
    spans.append((" ", _PLAIN))


def _push_bar(spans: list[tuple[str, str]], fraction: float, unicode_mode: bool, bar_width: int = _BAR_WIDTH) -> None:
    clamped = max(0.0, min(1.0, fraction))
    filled = min(bar_width, round(clamped * bar_width))
    rest = bar_width - filled
    if unicode_mode:
        if filled > 0:
            active = ("━" * (filled - 1) + "╸") if filled < bar_width else ("━" * bar_width)
            spans.append((active, _ACCENT))
        if rest > 0:
            spans.append(("─" * rest, _DIM))
    else:
        spans.append(("[", _DIM))
        if filled > 0:
            active = ("=" * (filled - 1) + ">") if filled < bar_width else ("=" * bar_width)
            spans.append((active, _ACCENT))
        if rest > 0:
            spans.append(("-" * rest, _DIM))
        spans.append(("]", _DIM))


def _format_spans(spans: list[tuple[str, str]], max_cols: int, unicode_mode: bool, color: bool) -> str:
    total_cols = sum(_char_width(ch) for text, _ in spans for ch in text)
    truncated = total_cols > max_cols
    ellipsis = "…" if unicode_mode else "..."
    ellipsis_cols = 1 if unicode_mode else 3
    budget = max(0, max_cols - ellipsis_cols) if truncated else max_cols

    parts: list[str] = []
    used = 0
    active = _PLAIN

    for text, style in spans:
        if used >= budget:
            break
        piece_chars: list[str] = []
        for ch in text:
            w = _char_width(ch)
            if used + w > budget:
                break
            piece_chars.append(ch)
            used += w
        if not piece_chars:
            continue
        if color and style != active:
            if active != _PLAIN:
                parts.append(_RESET)
            parts.append(style)
            active = style
        parts.append("".join(piece_chars))

    if truncated and max_cols >= ellipsis_cols:
        if color and active != _DIM:
            if active != _PLAIN:
                parts.append(_RESET)
            parts.append(_DIM)
            active = _DIM
        parts.append(ellipsis)

    if color and active != _PLAIN:
        parts.append(_RESET)
    return "".join(parts)


class Progress:
    def __init__(self, stream):
        self.stream = stream
        self.tty = bool(stream.isatty())
        self._real_tty = self.tty and _is_real_tty(stream)
        self._unicode = _use_unicode(stream)
        self._color = _use_color()
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._drawn = False
        self._frame_index = 0
        self._started = time.monotonic()
        self._phase_started = self._started
        self._phase: str | None = None
        self._details: tuple[str, ...] = ()
        self._route: str | None = None
        self._chunk: int = 0
        self._chunks: int = 0
        self._file_index: int = 0
        self._file_total: int = 0
        self._bytes_done: int = 0
        self._bytes_total: int = 0
        self._item: str = ""

    def _start_ticker(self) -> None:
        if not self._real_tty or self._thread is not None:
            return
        self._stop.clear()
        thread = threading.Thread(target=self._tick_loop, name="depose-progress", daemon=True)
        self._thread = thread
        thread.start()

    def _stop_ticker(self) -> None:
        thread = self._thread
        if thread is None:
            return
        self._stop.set()
        thread.join(timeout=0.5)
        self._thread = None

    def _tick_loop(self) -> None:
        while not self._stop.wait(_TICK_SECONDS):
            with self._lock:
                if self._phase is None or self._stop.is_set():
                    break
                self._frame_index += 1
                self._draw_locked()

    def _render_locked(self, now: float) -> str:
        frames = _UNICODE_FRAMES if self._unicode else _ASCII_FRAMES
        frame = frames[self._frame_index % len(frames)]
        spans: list[tuple[str, str]] = [(frame, _ACCENT)]
        elapsed = now - self._started
        phase_elapsed = now - self._phase_started
        max_cols = _terminal_width(self.stream)
        bar_width = _BAR_WIDTH if max_cols >= 100 else 12

        if self._phase == "chunk" and self._chunks > 1:
            spans.append((" transcribe  ", _PLAIN))
            completed = max(0, min(self._chunks, self._chunk - 1))
            fraction = completed / self._chunks
            _push_bar(spans, fraction, self._unicode, bar_width)
            pct = int(fraction * 100)
            spans.append((f" {pct:>3}%", _PLAIN))
            _push_sep(spans, self._unicode)
            spans.append((f"{self._chunk}/{self._chunks} chunks", _PLAIN))
            if self._route:
                _push_sep(spans, self._unicode)
                spans.append((self._route, _PLAIN))
            _push_sep(spans, self._unicode)
            spans.append((_clock(elapsed), _PLAIN))
            if completed > 0 and completed < self._chunks and phase_elapsed >= _ETA_MIN_ELAPSED:
                remaining = round(phase_elapsed * (self._chunks - completed) / completed)
                _push_sep(spans, self._unicode)
                spans.append((_format_eta(remaining), _PLAIN))
        elif self._phase == "chunk":
            spans.append((f" transcribe {_clock(elapsed)}", _PLAIN))
            _push_sep(spans, self._unicode)
            spans.append((f"{self._chunk}/{self._chunks} chunks", _PLAIN))
            if self._route:
                _push_sep(spans, self._unicode)
                spans.append((self._route, _PLAIN))
        elif self._phase == "file" and (self._bytes_total > 0 or self._file_total > 1):
            spans.append((" fetch  ", _PLAIN))
            if self._bytes_total > 0:
                fraction = max(0.0, min(1.0, self._bytes_done / self._bytes_total))
            else:
                completed = max(0, min(self._file_total, self._file_index - 1))
                fraction = completed / self._file_total
            _push_bar(spans, fraction, self._unicode, bar_width)
            pct = int(fraction * 100)
            spans.append((f" {pct:>3}%", _PLAIN))
            if self._file_total > 0:
                _push_sep(spans, self._unicode)
                label = f"{self._file_index}/{self._file_total}"
                if self._item:
                    label = f"{label} {self._item}"
                spans.append((label, _PLAIN))
            if self._bytes_total > 0:
                _push_sep(spans, self._unicode)
                spans.append((_format_byte_pair(self._bytes_done, self._bytes_total), _PLAIN))
            _push_sep(spans, self._unicode)
            spans.append((_clock(elapsed), _PLAIN))
        else:
            phase = self._phase or "working"
            spans.append((f" {phase} {_clock(elapsed)}", _PLAIN))
            for value in self._details:
                if value:
                    _push_sep(spans, self._unicode)
                    spans.append((value, _PLAIN))

        return _format_spans(spans, max_cols, self._unicode, self._color)

    def _draw_locked(self) -> None:
        if self._phase is None:
            return
        line = self._render_locked(time.monotonic())
        try:
            self.stream.write(f"\r{line}\x1b[K")
            self.stream.flush()
            self._drawn = True
        except OSError:
            pass

    def _clear_locked(self) -> None:
        if not self._drawn:
            return
        try:
            self.stream.write("\r\x1b[K")
            self.stream.flush()
        except OSError:
            pass
        self._drawn = False

    def finish(self) -> None:
        self._stop_ticker()
        with self._lock:
            self._clear_locked()
            self._phase = None
            self._route = None

    def __call__(self, phase: str, **detail) -> None:
        if phase == "fallback":
            self.finish()
            try:
                print(
                    f"Fallback: {_clean(detail['previous'])} -> {_clean(detail['route'])} ({_clean(detail['reason'])})",
                    file=self.stream,
                    flush=True,
                )
            except OSError:
                pass
            return
        if not self.tty:
            return
        now = time.monotonic()
        with self._lock:
            if phase == "chunk":
                route = _clean(detail["route"])
                if self._phase != "chunk" or self._route != route:
                    self._phase_started = now
                self._phase = "chunk"
                self._route = route
                self._chunk = int(detail["chunk"])
                self._chunks = int(detail["chunks"])
                self._details = ()
            elif phase == "file":
                if self._phase != "file":
                    self._phase_started = now
                self._phase = "file"
                self._file_index = int(detail.get("index", 0))
                self._file_total = int(detail.get("total", 0))
                self._bytes_done = int(detail.get("bytes_done", 0))
                self._bytes_total = int(detail.get("bytes_total", 0))
                self._item = _clean(detail.get("item", ""))
                self._details = ()
            else:
                self._phase = _clean(phase)
                self._phase_started = now
                self._route = None
                self._chunk = 0
                self._chunks = 0
                self._details = tuple(_clean(v) for v in detail.values() if v is not None and str(v))
            self._frame_index += 1
            self._draw_locked()
        self._start_ticker()
