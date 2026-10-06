import itertools
import random
import sys
import tracemalloc
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "war"))
import local_edit
from local_scores import align, error_counts


def baseline_align(reference, hypothesis):
    """Levenshtein alignment, ties preferring diagonal, deletion, insertion."""
    previous = list(range(len(hypothesis) + 1))
    trace = [bytearray([2] * (len(hypothesis) + 1))]
    for i, token in enumerate(reference, 1):
        current, row = [i], bytearray(len(hypothesis) + 1)
        row[0] = 1
        for j, other in enumerate(hypothesis, 1):
            candidates = (previous[j - 1] + (token != other), previous[j] + 1, current[j - 1] + 1)
            operation = min(range(3), key=candidates.__getitem__)
            current.append(candidates[operation])
            row[j] = operation
        previous = current
        trace.append(row)
    i, j, result = len(reference), len(hypothesis), []
    while i or j:
        operation = trace[i][j]
        if i and j and operation == 0:
            i, j = i - 1, j - 1
            result.append(("match" if reference[i] == hypothesis[j] else "substitution", i, j))
        elif i and (not j or operation == 1):
            i -= 1
            result.append(("deletion", i, None))
        else:
            j -= 1
            result.append(("insertion", None, j))
    return list(reversed(result))


def baseline_counts(reference, hypothesis):
    previous = [(0, 0, j) for j in range(len(hypothesis) + 1)]
    for i, token in enumerate(reference, 1):
        current = [(0, i, 0)]
        for j, other in enumerate(hypothesis, 1):
            s, d, extra = previous[j - 1]
            diagonal = (s + (token != other), d, extra)
            s, d, extra = previous[j]
            deletion = (s, d + 1, extra)
            s, d, extra = current[j - 1]
            insertion = (s, d, extra + 1)
            current.append(min((diagonal, deletion, insertion), key=sum))
        previous = current
    substitutions, deletions, insertions = previous[-1]
    return {"reference_units": len(reference), "substitution": substitutions,
            "deletion": deletions, "insertion": insertions}



def assert_same(reference, hypothesis):
    assert align(reference, hypothesis) == baseline_align(reference, hypothesis)
    assert error_counts(reference, hypothesis) == baseline_counts(reference, hypothesis)


def test_exhaustive_repeated_character_ties():
    sequences = [list(text) for size in range(5) for text in itertools.product("a中", repeat=size)]
    for reference in sequences:
        for hypothesis in sequences:
            assert_same(reference, hypothesis)


@pytest.mark.parametrize("alphabet", [("one", "two", "three", "four"), tuple("aé中傳简🙂")])
def test_randomized_counts_and_complete_alignment_match_cell_dp(alphabet):
    rng = random.Random(49261)
    for _ in range(500):
        reference = [rng.choice(alphabet) for _ in range(rng.randrange(80))]
        hypothesis = [rng.choice(alphabet) for _ in range(rng.randrange(80))]
        assert_same(reference, hypothesis)


def test_checkpoint_recursion_and_tie_priority_match_cell_dp(monkeypatch):
    monkeypatch.setattr(local_edit, "TRACE_BYTES", 1)
    rng = random.Random(717)
    for _ in range(40):
        reference = [rng.choice("abc中文") for _ in range(rng.randrange(180, 250))]
        hypothesis = [rng.choice("abc中文") for _ in range(rng.randrange(180, 250))]
        assert_same(reference, hypothesis)


def test_common_prefix_is_not_removed_from_canonical_alignment():
    assert align(["one"], ["one", "one"]) == [("insertion", None, 0), ("match", 0, 1)]
    assert_same(list("abba中"), list("ab中ba中"))
    assert_same(list("ab中ba"), list("ba中ab"))


def test_long_cjk_counts_and_alignment_use_bounded_trace_memory():
    reference = list("中文測試字符" * 2500)
    hypothesis = reference.copy()
    for i in range(0, len(hypothesis), 10):
        hypothesis[i] = "变"
    tracemalloc.start()
    try:
        counts = error_counts(reference, hypothesis)
        alignment = align(reference, hypothesis)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert counts == {"reference_units": 15000, "substitution": 1500, "deletion": 0, "insertion": 0}
    assert len(alignment) == 15000
    assert sum(kind == "substitution" for kind, _, _ in alignment) == 1500
    assert peak < 8 * 1024 * 1024
