"""Localize dictation edits and retain only explicitly chosen private examples."""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
import secrets
import threading
from copy import deepcopy
from typing import NamedTuple
from unicodedata import category

from . import _durability, private_state, xdg
from .corrections import protected_spans
from .dictionary import Entry

_MAX_TEXT = 32_768
_MAX_TOKENS = 700
_MAX_CHANGES = 64
_MAX_PHRASE = 512
_SHORTER = "Choose a shorter passage with more unchanged words."
_AMBIGUOUS = "Choose a passage with unique unchanged words around the edit."


class _Token(NamedTuple):
    text: str
    start: int
    end: int

    @property
    def word(self):
        return any(c.isalnum() for c in self.text)


def _text(value, limit):
    if (not isinstance(value, str) or len(value) > limit
            or any(category(c) in ("Cc", "Cs") and c not in "\n\r\t" for c in value)):
        raise ValueError(_SHORTER)
    return value


def _unspaced(c):
    return ("\u3040" <= c <= "\u30ff" or "\u3400" <= c <= "\u9fff"
            or "\uf900" <= c <= "\ufaff" or "\U00020000" <= c <= "\U000323af")


def _tokens(text):
    """Keep exact code-point spans, including marks, contractions and joined emoji."""
    result = []
    i = 0
    while i < len(text):
        c = text[i]
        start = i
        i += 1
        if c.isspace():
            continue
        while i < len(text):
            following = text[i]
            if category(following).startswith("M") or "🏻" <= following <= "🏿":
                i += 1
            elif following == "\u200d" and i + 1 < len(text) and not text[i + 1].isspace():
                i += 2
            elif _unspaced(c) or _unspaced(following):
                break
            elif c.isalnum() and following.isalnum():
                i += 1
            elif (c.isalnum() and following in "'’" and i + 1 < len(text)
                  and text[i + 1].isalnum()):
                i += 1
            else:
                break
        result.append(_Token(text[start:i], start, i))
        if len(result) > _MAX_TOKENS:
            raise ValueError(_SHORTER)
    return result


def _matches(left, right):
    """Unique longest common subsequence, preferring words over punctuation."""
    n, m = len(left), len(right)
    if n * m > 250_000:
        raise ValueError(_SHORTER)
    scores = [[0] * (m + 1) for _ in range(n + 1)]
    for i in reversed(range(n)):
        weight = _MAX_TOKENS + 1 if left[i].word else 1
        row, below = scores[i], scores[i + 1]
        for j in reversed(range(m)):
            if left[i].text == right[j].text:
                row[j] = weight + below[j + 1]
            else:
                row[j] = max(below[j], row[j + 1])

    def trace(skip_left):
        # The extreme optimal paths must agree on every matched pair. Skipping
        # the two halves of a replacement in either order is harmless.
        i = j = 0
        pairs = []
        while score := scores[i][j]:
            if skip_left and scores[i + 1][j] == score:
                i += 1
            elif not skip_left and scores[i][j + 1] == score:
                j += 1
            elif left[i].text == right[j].text:
                pairs.append((i, j))
                i += 1
                j += 1
            elif skip_left:
                j += 1
            else:
                i += 1
        return pairs

    pairs = trace(True)
    if pairs != trace(False):
        raise ValueError(_AMBIGUOUS)
    return pairs


def _eligible(before, after):
    if not all(any(c.isalnum() for c in side) for side in (before, after)):
        return False
    try:
        Entry(term=after, unambiguous=(before,))
    except ValueError:
        return False
    return not protected_spans(before, literal=True)


def _change(start, before, after):
    if (type(start) is not int or start < 0 or start + len(before) > _MAX_TEXT
            or before == after or before.strip() != before or after.strip() != after):
        raise ValueError("Invalid edit.")
    counts = [len(_tokens(_text(side, _MAX_PHRASE))) for side in (before, after)]
    if max(counts) > 16:
        raise ValueError(_SHORTER)
    end = start + len(before)
    key = hashlib.sha256(json.dumps([start, end, before, after]).encode()).hexdigest()
    return dict(start=start, end=end, before=before, after=after, key=key,
                rule=max(counts) <= 5 and _eligible(before, after))


def _diff(original, edited, left, right, *, quiet):
    pairs = _matches(left, right)
    anchors = sum(left[i].word for i, _ in pairs)
    words = max(sum(t.word for t in side) for side in (left, right))
    # An explicitly edited short name may have no unchanged words. A quiet
    # selection always needs evidence on both sides and substantial overlap.
    if quiet:
        if anchors < 2 or anchors * 2 < words:
            raise ValueError(_AMBIGUOUS)
    elif words > 3 and anchors * 4 < words and left and right:
        raise ValueError(_SHORTER)

    changes = []
    i = j = 0
    for a, b in [*pairs, (len(left), len(right))]:
        if i < a or j < b:
            if len(changes) >= _MAX_CHANGES or quiet and max(a - i, b - j) > 5:
                raise ValueError(_SHORTER)
            start = left[i].start if i < len(left) else len(original)
            before = original[start:left[a - 1].end] if i < a else ""
            after = edited[right[j].start:right[b - 1].end] if j < b else ""
            changes.append(_change(start, before, after))
        i, j = a + 1, b + 1
    return changes


def compare(original: str, edited: str) -> list[dict]:
    """Compare deliberately supplied text. Offsets are in the original string."""
    left, right = (_tokens(_text(s, _MAX_TEXT)) for s in (original, edited))
    if original == edited:
        return []
    return _diff(original, edited, left, right, quiet=False)


def align(original: str, selection: str) -> list[dict]:
    """Accept a selection only within one unambiguous source interval."""
    left, right = (_tokens(_text(s, _MAX_TEXT)) for s in (original, selection))
    words = [i for i, token in enumerate(right) if token.word]
    if len(words) < 2:
        raise ValueError(_AMBIGUOUS)
    # Include all selected leading and trailing punctuation in the anchors.
    # Neither an unmatched prefix nor an unmatched suffix can become a change.
    prefix = [t.text for t in right[:words[0] + 1]]
    suffix = [t.text for t in right[words[-1]:]]
    source = [t.text for t in left]
    starts = [i for i in range(len(left)) if source[i:i + len(prefix)] == prefix]
    ends = [i for i in range(len(suffix), len(left) + 1) if source[i - len(suffix):i] == suffix]
    width = len(prefix) + len(suffix)
    if (not starts or not ends or ends[-1] - starts[0] < width
            or len(starts) > 1 and ends[-1] - starts[1] >= width
            or len(ends) > 1 and ends[-2] - starts[0] >= width):
        raise ValueError(_AMBIGUOUS)
    return _diff(original, selection, left[starts[0]:ends[-1]], right, quiet=True)


def _part(whole, part):
    tokens = _tokens(whole)
    count = len(_tokens(_text(part, 256)))
    if 1 <= count <= min(5, len(tokens)):
        offsets = [token.start for i, token in enumerate(tokens[:len(tokens) - count + 1])
                   if whole[token.start:tokens[i + count - 1].end] == part]
        if len(offsets) == 1:
            return offsets[0]
    raise ValueError("Keep one short, unique, exact phrase from each side.")


def trim(change: dict, before: str, after: str) -> dict:
    """Return just the chosen contiguous token spans with a fresh identity."""
    change = _checked(change)
    offset = _part(change["before"], before)
    _part(change["after"], after)
    return _change(change["start"] + offset, before, after)


# Unconfirmed edits live only in the intake process. A failed durable save
# leaves the collection available for retry.
_lock = threading.Lock()
_pending: list[dict] = []
_MAX_PENDING = 32
_MAX_EXAMPLES = 256
_MAX_BYTES = 2**20
_FILE = "examples.json"
_INVALID = "Invalid private edit collection."


def _checked(change):
    if not isinstance(change, dict):
        raise ValueError(_INVALID)
    before, after = (_text(change.get(k), _MAX_PHRASE) for k in ("before", "after"))
    clean = _change(change.get("start"), before, after)
    if type(change.get("end")) is not int or clean["end"] != change["end"]:
        raise ValueError(_INVALID)
    if "key" in change and change["key"] != clean["key"]:
        raise ValueError(_INVALID)
    return clean


def _row(take_id, changes, identifier):
    if (not _text(take_id, 512).strip() or not take_id.isprintable()
            or not isinstance(identifier, str) or not re.fullmatch("[a-f0-9]{32}", identifier)
            or not isinstance(changes, list) or not 1 <= len(changes) <= _MAX_CHANGES):
        raise ValueError(_INVALID)
    clean = [_checked(c) for c in changes]
    if len({c["key"] for c in clean}) != len(clean):
        raise ValueError(_INVALID)
    return dict(id=identifier, take=take_id, changes=clean)


def stage(take_id: str, changes: list[dict]) -> int:
    """Queue only the candidate spans. Recollection brings an existing row forward."""
    if changes == []:
        return 0
    row = _row(take_id, changes, secrets.token_hex(16))
    with _lock:
        for i, old in enumerate(_pending):
            if old["take"] == take_id and old["changes"] == row["changes"]:
                row = _pending.pop(i)
                break
        if len(_pending) >= _MAX_PENDING:
            raise ValueError("Review or dismiss pending edits before collecting more.")
        _pending.insert(0, row)
    return len(changes)


def pending() -> list[dict]:
    with _lock:
        return deepcopy(_pending)


def _directory():
    return xdg.root("STATE") / "dictation-edits"


def _read(root):
    try:
        with os.fdopen(_durability.open_regular(root, _FILE), "rb") as stream:
            private_state.check_private(stream.fileno())
            body = stream.read(_MAX_BYTES + 1)
    except FileNotFoundError:
        return []
    if len(body) > _MAX_BYTES:
        raise ValueError(_INVALID)
    try:
        data = json.loads(body)
        rows = data["examples"]
        if (data["schema"] != "depose-examples/1" or not isinstance(rows, list)
                or len(rows) > _MAX_EXAMPLES):
            raise ValueError(_INVALID)
        result = [_row(row["take"], row["changes"], row["id"]) for row in rows]
        if len({row["id"] for row in result}) != len(result):
            raise ValueError(_INVALID)
        return result
    except (KeyError, TypeError, ValueError, RecursionError):
        raise ValueError(_INVALID) from None


def _write(root, rows):
    # Persist no display metadata, decisions, keys or rule eligibility.
    saved = [{"take": row["take"], "id": row["id"],
              "changes": [{k: c[k] for k in ("start", "end", "before", "after")}
                          for c in row["changes"]]} for row in rows]
    body = json.dumps({"schema": "depose-examples/1", "examples": saved},
                      ensure_ascii=False, separators=(",", ":")).encode()
    if len(rows) > _MAX_EXAMPLES or len(body) > _MAX_BYTES:
        raise ValueError("Dismiss saved examples before keeping more.")
    _durability.replace_bytes_at(root, _FILE, body)


def examples() -> list[dict]:
    try:
        with private_state.private_directory(_directory()) as root:
            return _read(root)
    except FileNotFoundError:
        return []


def _belongs(example, change):
    if example == change:
        return True
    if not change["start"] <= example["start"] <= example["end"] <= change["end"]:
        return False
    try:
        return trim(change, example["before"], example["after"]) == example
    except ValueError:
        return False


def _validate_selection(source, take_id, row):
    if source is None or source["take"] != take_id:
        raise ValueError("This collection is no longer available.")
    if row and any(not any(_belongs(c, old) for old in source["changes"])
                   for c in row["changes"]):
        raise ValueError("Choose examples from this collection.")


def finish(pending_id: str | None, take_id: str, examples: list[dict]) -> None:
    """Consume one pending or saved row. A replacement gets a new ID to reject stale saves."""
    row = None if examples == [] else _row(take_id, examples, secrets.token_hex(16))
    with _lock:
        pending_row = next((p for p in _pending if p["id"] == pending_id), None)
        if pending_row:
            _validate_selection(pending_row, take_id, row)
        replacing = pending_id is not None and not pending_row
        if row or replacing:
            with private_state.private_directory(_directory(), create=True) as root:
                fcntl.flock(root, fcntl.LOCK_EX)
                rows = _read(root)
                if replacing:
                    source = next((p for p in rows if p["id"] == pending_id), None)
                    _validate_selection(source, take_id, row)
                    rows.remove(source)
                if row:
                    rows.insert(0, row)
                _write(root, rows)
        if pending_row:
            _pending.remove(pending_row)


def dismiss(id: str) -> None:
    """Discard one pending collection or remove one saved example group."""
    with _lock:
        for i, row in enumerate(_pending):
            if row["id"] == id:
                del _pending[i]
                return
        with private_state.private_directory(_directory()) as root:
            fcntl.flock(root, fcntl.LOCK_EX)
            rows = _read(root)
            remaining = [row for row in rows if row["id"] != id]
            if len(rows) == len(remaining):
                raise ValueError("This example is no longer available.")
            _write(root, remaining)
