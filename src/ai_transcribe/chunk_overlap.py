"""Conservative text ownership over shared chunk input context."""
from __future__ import annotations

import math
import unicodedata

RULE = "normalized-exact-suffix-prefix/1"


def _cjk(char):
    code = ord(char)
    return (0x3400 <= code <= 0x9fff or 0x20000 <= code <= 0x323af
            or 0x3040 <= code <= 0x30ff or 0xac00 <= code <= 0xd7af)


def tokens(text):
    units, start = [], None

    def word(end):
        if start is not None:
            units.append((unicodedata.normalize("NFKC", text[start:end]).casefold(), start, end))

    for index, char in enumerate(text):
        if _cjk(char):
            word(index)
            start = None
            units.append((unicodedata.normalize("NFKC", char).casefold(), index, index + 1))
        elif unicodedata.category(char)[0] in "LNM":
            if start is None:
                start = index
        else:
            word(index)
            start = None
    word(len(text))
    return units


def _plausible(units, seconds):
    word_count = sum(not any(_cjk(char) for char in unit) for unit in units)
    characters = len(units) - word_count
    return (word_count <= 24 and characters <= 48
            and word_count / 6 + characters / 12 <= seconds)


def own_chunk_text(chunks, texts):
    """Return prefix character cuts and a decision for every adjacent core.

    A null text excludes a chunk whose output is missing, incomplete or timed.
    Cuts refer to the supplied strings; those strings remain untouched.
    """
    cuts, decisions = {}, []
    for left, right in zip(chunks, chunks[1:]):
        shared = max(0, min(left.input_end, right.input_end) - max(left.input_start, right.input_start))
        decision = {"left": left.id, "right": right.id, "rule": RULE,
                    "shared_input_seconds": shared, "merged": False}
        decisions.append(decision)
        a, b = texts.get(left.id), texts.get(right.id)
        if left.core_end != right.core_start:
            decision["reason"] = "nonadjacent-cores"
            continue
        if not shared:
            decision["reason"] = "no-shared-input"
            continue
        if a is None or b is None:
            decision["reason"] = "missing-incomplete-or-timed-output"
            continue
        a = a[cuts.get(left.id, 0):]
        tail, head = tokens(a), tokens(b)
        cjk = any(_cjk(char) for unit, _, _ in (*tail[-48:], *head[:48]) for char in unit)
        limit = min(48 if cjk else 24, math.floor(shared * (12 if cjk else 6)))
        decision.update(unit_kind="cjk-character" if cjk else "word", max_units=limit)
        matched = next((size for size in range(min(limit, len(tail), len(head)), 0, -1)
                        if _plausible([t[0] for t in head[:size]], shared)
                        and [t[0] for t in tail[-size:]] == [t[0] for t in head[:size]]), 0)
        phrase = [t[0] for t in head[:matched]]
        decision["matched_units"] = matched
        if (matched < (6 if cjk else 4) or len(set(phrase)) < (4 if cjk else 3)
                or sum(map(len, phrase)) < (6 if cjk else 12)):
            decision["reason"] = "weak-exact-alignment"
            continue
        if matched == len(tail) or matched == len(head):
            decision["reason"] = "no-distinct-surrounding-text"
            continue
        if (phrase == [t[0] for t in tail[-2 * matched:-matched]]
                or phrase == [t[0] for t in head[matched:2 * matched]]):
            decision["reason"] = "repeated-phrase"
            continue
        cut = head[matched][1]
        cuts[right.id] = cut
        decision.update(merged=True, reason="bounded-exact-alignment", owner=left.id,
                        normalized_units=phrase, left_tail=a[tail[-matched][1]:],
                        removed_right_prefix=b[:cut], right_prefix_characters=cut)
    return cuts, decisions
