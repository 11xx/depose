"""Bit-parallel Levenshtein rows with canonical, checkpointed traceback."""
from __future__ import annotations

import sys
from functools import lru_cache

TRACE_BYTES = 1024 * 1024


def _step(positive, negative, matches, mask):
    differences = (((matches & positive) + positive) ^ positive) | matches | negative
    horizontal_positive = ((negative | ~(differences | positive)) << 1) | 1
    horizontal_negative = (differences & positive) << 1
    return ((horizontal_negative | ~(differences | horizontal_positive)) & mask,
            horizontal_positive & differences & mask)


def _cost(row, i, j):
    mask = (1 << j) - 1
    return i + (row[0] & mask).bit_count() - (row[1] & mask).bit_count()


def _reverse_alignment(reference, hypothesis):
    n, m = len(reference), len(hypothesis)
    while n and m and reference[n - 1] == hypothesis[m - 1]:
        n, m = n - 1, m - 1
        yield "match", n, m
    if not n or not m:
        yield from (("deletion", i, None) for i in range(n - 1, -1, -1))
        yield from (("insertion", None, j) for j in range(m - 1, -1, -1))
        return
    positions = {}
    for j in range(m):
        positions.setdefault(hypothesis[j], []).append(j)

    @lru_cache(maxsize=128)
    def matches(token):
        pattern = 0
        for j in positions.get(token, ()):
            pattern |= 1 << j
        return pattern

    def trace(start, end, initial, j):
        if not j:
            yield from (("deletion", i, None) for i in range(end - 1, start - 1, -1))
            return 0
        mask = (1 << j) - 1
        initial = (initial[0] & mask, initial[1] & mask)
        block_rows = max(1, min(128, TRACE_BYTES // (2 * sys.getsizeof(mask))))
        if end - start > block_rows:
            middle = (start + end) // 2
            row = initial
            for i in range(start, middle):
                row = _step(*row, matches(reference[i]) & mask, mask)
            j = yield from trace(middle, end, row, j)
            return (yield from trace(start, middle, initial, j))
        rows = [initial]
        for i in range(start, end):
            rows.append(_step(*rows[-1], matches(reference[i]) & mask, mask))
        i = end
        while i > start:
            if not j:
                i -= 1
                yield "deletion", i, None
                continue
            if reference[i - 1] == hypothesis[j - 1]:
                operation = 0
            else:
                previous = rows[i - start - 1]
                diagonal = _cost(previous, i - 1, j - 1) + 1
                deletion = _cost(previous, i - 1, j) + 1
                insertion = _cost(rows[i - start], i, j - 1) + 1
                operation = 0 if diagonal <= min(deletion, insertion) else 1 if deletion <= insertion else 2
            if operation == 0:
                i, j = i - 1, j - 1
                yield "match" if reference[i] == hypothesis[j] else "substitution", i, j
            elif operation == 1:
                i -= 1
                yield "deletion", i, None
            else:
                j -= 1
                yield "insertion", None, j
        return j

    j = yield from trace(0, n, ((1 << m) - 1, 0), m)
    yield from (("insertion", None, index) for index in range(j - 1, -1, -1))


def align(reference, hypothesis):
    """Levenshtein alignment, ties preferring diagonal, deletion, insertion."""
    return list(reversed(list(_reverse_alignment(reference, hypothesis))))


def error_counts(reference, hypothesis):
    counts = {"reference_units": len(reference), "substitution": 0, "deletion": 0, "insertion": 0}
    for operation, _, _ in _reverse_alignment(reference, hypothesis):
        if operation != "match":
            counts[operation] += 1
    return counts
