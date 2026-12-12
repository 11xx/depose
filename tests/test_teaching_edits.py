"""Selective review of synthetic dictation text, with no dictionary mutations."""
from concurrent.futures import ThreadPoolExecutor

import pytest

from depose import teaching_edits as edits, xdg


@pytest.fixture(autouse=True)
def empty_queue(monkeypatch):
    monkeypatch.setattr(edits, "_pending", [])


def _pairs(changes):
    return [(c["before"], c["after"]) for c in changes]


def _store():
    return edits._directory() / edits._FILE


def test_review_identity_tracks_exact_source_span_and_pair_across_nearby_edits():
    original = "In river ten, remember the last song."
    first = edits.compare(original, "In river ten, remember the first song.")
    changes = edits.compare(original, "In Riverton, remember the first song after lunch.")
    assert _pairs(changes) == [("river ten", "Riverton"), ("last", "first"), ("", "after lunch")]
    assert [c["rule"] for c in changes] == [True, True, False]
    assert first == [changes[1]]
    assert changes[2]["start"] == changes[2]["end"] == original.index(".")
    for c in changes:
        assert original[c["start"]:c["end"]] == c["before"]
        assert set(c) == {"before", "after", "start", "end", "key", "rule"}
        assert not any(word in c["key"] for word in ("last", "first", "lunch"))
    different = edits.compare(original, "In river ten, remember the second song.")
    assert first[0]["key"] != different[0]["key"]
    repeated = edits.compare("old and old", "new and new")
    assert repeated[0]["key"] != repeated[1]["key"]


@pytest.mark.parametrize("before,after,rule", [
    ("old", "new", True), ("Straße", "STRASSE", False), ("l’été", "l’hiver", True),
    ("cafe\u0301", "café", True), ("👩🏽‍🔬", "👩🏽‍🚀", False), ("one\ntwo", "three", False),
    ("file_2", "word", False), ("", "missed", False), ("spurious", "", False), (".", "?", False),
])
def test_exact_unicode_pairs_and_dictionary_eligibility(before, after, rule):
    original = f"🎶 Já {before} now"
    change, = edits.compare(original, f"🎶 Já {after} now")
    assert _pairs([change]) == [(before, after)]
    assert original[change["start"]:change["end"]] == before
    assert change["rule"] is rule


def test_trim_only_contiguous_phrases_at_unambiguous_token_boundaries():
    original = "Try old river ten tonight"
    change, = edits.compare(original, "Try my Riverton tonight")
    trimmed = edits.trim(change, "river ten", "Riverton")
    assert _pairs([trimmed]) == [("river ten", "Riverton")]
    assert trimmed["key"] != change["key"] and trimmed["rule"]
    assert trimmed["start"] == original.index("river")
    assert trimmed["end"] == change["end"]
    for pair in [("", "Riverton"), ("river", ""), ("river", "River"), ("old ten", "Riverton"),
                 ("old river ten plus", "Riverton"), ("river  ten", "my"), ("river", "my added")]:
        with pytest.raises(ValueError):
            edits.trim(change, *pair)
    repeated, = edits.compare("red red", "blue")
    with pytest.raises(ValueError):
        edits.trim(repeated, "red", "blue")


def test_unique_selection_resolves_subset_offsets_without_outside_context():
    original = "Préface. Try river ten now. Other details."
    selection = "Try Riverton now."
    change, = edits.align(original, selection)
    assert change == edits.compare(original, original.replace("river ten", "Riverton"))[0]
    assert _pairs([change]) == [("river ten", "Riverton")]
    assert _pairs(edits.align("東京の表記です", "東京の標記です")) == [("表", "標")]
    assert edits.align(original, original) == []


@pytest.mark.parametrize("original,selection", [
    ("Try river ten now", "Riverton"),
    ("Try river ten now", "Try Riverton"),
    ("Try river ten now", "Riverton now"),
    ("Try river ten now", "private prefix Try Riverton now"),
    ("Try river ten now", "Try Riverton now private suffix"),
    ("Try river ten now", "Try Riverton now!"),
    ("Try river ten now", "Try unrelated customer secret details now"),
    ("Try river ten now and Try river ten now", "Try Riverton now"),
    ("Try red red now", "Try red now"),
    ("Try blue now", "Try blue blue now"),
    ("Try blue red now", "Try red blue now"),
])
def test_quiet_capture_fails_closed(original, selection):
    with pytest.raises(ValueError):
        edits.align(original, selection)
    assert not edits.pending() and not _store().exists()


def test_compare_rejects_unreliable_or_oversized_input_without_a_field_fallback():
    assert edits.compare(" unchanged\nwords ", "unchanged words") == []
    for a, b in [("word word", "word"), ("word", "word word"), ("word", "x" * 33_000),
                 ("a " * 701, "b"), ("a " * 501, "b " * 501), ("a", "b\x00"),
                 ("word", "\ud800"), ("one two three four", "someone else's unrelated text")]:
        with pytest.raises(ValueError):
            edits.compare(a, b)


def test_collect_trim_finish_and_dismiss_retain_only_selected_text():
    changes = edits.align("Please try river ten and skip this now", "Please try my Riverton and redact this now")
    assert edits.stage("take", [dict(c, reason="personal") for c in changes]) == 2
    pending, = edits.pending()
    assert edits.examples() == [] and not _store().exists()
    assert pending["changes"] == changes
    pending["changes"].clear()
    assert edits.pending()[0]["changes"] == changes
    selected = edits.trim(changes[0], "river ten", "Riverton")
    edits.finish(pending["id"], "take", [dict(selected, action="apply", reason="private")])
    assert not edits.pending()
    saved, = edits.examples()
    assert saved["take"] == "take" and saved["changes"] == [selected]
    assert saved["id"] != pending["id"]
    assert _store().stat().st_mode & 0o777 == 0o600
    assert _store().parent.stat().st_mode & 0o777 == 0o700
    body = _store().read_text()
    for excluded in ("Please", "my ", "skip", "redact", "reason", "private", "action", "apply",
                     "key", "rule", "personal", "now"):
        assert excluded not in body
    assert not xdg.root("CONFIG").exists()
    edits.dismiss(saved["id"])
    assert edits.examples() == [] and "Riverton" not in _store().read_text()


def test_collection_order_duplicate_dismiss_and_skip_all(monkeypatch):
    sample = edits.compare("one", "two")
    assert edits.stage("empty", []) == 0
    monkeypatch.setattr(edits, "_MAX_PENDING", 2)
    for take in ("a", "b", "a"):
        assert edits.stage(take, sample) == 1
    a, b = edits.pending()
    assert [a["take"], b["take"]] == ["a", "b"]
    with pytest.raises(ValueError):
        edits.stage("c", sample)
    edits.dismiss(b["id"])
    edits.finish(a["id"], "a", [])
    assert edits.examples() == edits.pending() == []
    assert not _store().exists()
    with pytest.raises(ValueError):
        edits.finish(a["id"], "a", sample)


@pytest.mark.parametrize("pending", [False, True])
def test_wrong_take_outside_pairs_and_failed_publish_leave_original_intact(monkeypatch, pending):
    changes = edits.compare("try red then left", "try blue then right")
    if pending:
        edits.stage("take", changes)
        rows = edits.pending
    else:
        edits.finish(None, "take", changes)
        rows = edits.examples
    original, = rows()
    for take, proposed in [("other", changes), ("take", edits.compare("try red", "try green")),
                           ("take", [dict(changes[0], key="private")])]:
        with pytest.raises(ValueError):
            edits.finish(original["id"], take, proposed)
        assert rows() == [original]

    def fail(*args):
        raise OSError("failed publish")

    monkeypatch.setattr(edits._durability, "replace_bytes_at", fail)
    with pytest.raises(OSError, match="failed publish"):
        edits.finish(original["id"], "take", changes[:1])
    assert rows() == [original]
    if pending:
        assert edits.examples() == []


def test_revisit_saved_examples_replace_selected_subset_then_remove_all():
    changes = edits.compare("try river ten and left", "try my Riverton and right")
    edits.finish(None, "other", changes[1:])
    edits.finish(None, "take", changes)
    old, other = edits.examples()
    selected = edits.trim(changes[0], "river ten", "Riverton")
    edits.finish(old["id"], "take", [selected])
    replacement, remaining = edits.examples()
    assert remaining == other and replacement["changes"] == [selected]
    assert replacement["id"] != old["id"]
    with pytest.raises(ValueError):
        edits.finish(old["id"], "take", [])
    edits.finish(replacement["id"], "take", [])
    assert edits.examples() == [other]


def test_concurrent_saves_and_capacity_failure_preserve_examples(monkeypatch):
    changes = edits.compare("café", "咖啡")
    monkeypatch.setattr(edits, "_MAX_EXAMPLES", 4)
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda i: edits.finish(None, str(i), changes), range(4)))
    assert {r["take"] for r in edits.examples()} == set("0123")
    previous = _store().read_bytes()
    with pytest.raises(ValueError):
        edits.finish(None, "full", changes)
    assert previous == _store().read_bytes()


def test_unsafe_or_corrupt_example_store_refuses_reads_and_writes():
    edits.finish(None, "take", edits.compare("one", "two"))
    path = _store()
    path.chmod(0o644)
    with pytest.raises(OSError):
        edits.examples()
    path.chmod(0o600)
    path.write_text("malformed")
    with pytest.raises(ValueError):
        edits.finish(None, "take", edits.compare("three", "four"))
    assert path.read_text() == "malformed"
