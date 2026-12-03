from types import SimpleNamespace

import pytest

from depose.chunk_overlap import own_chunk_text, tokens


def chunks(shared=2):
    return [SimpleNamespace(id="a", core_start=0, core_end=60, input_start=0, input_end=60 + shared / 2),
            SimpleNamespace(id="b", core_start=60, core_end=120, input_start=60 - shared / 2, input_end=120)]


@pytest.mark.parametrize("left,right,expected", [
    ("Example: telling you what it thinks", "TELLING you, what it thinks! The digit is three.", "The digit is three."),
    ("An example ０ and １０ telling you what it thinks", "0 and 10 telling you what it thinks the digit is", "the digit is"),
    ("这是一个例子我们一起研究神经网络", "我们一起研究神经网络然后看例子", "然后看例子"),
    ("Example we’re discussing this particular result", "WE'RE discussing this particular result. Next example.", "Next example."),
])
def test_exact_normalized_boundary_keeps_original_owner(left, right, expected):
    texts = {"a": left, "b": right}
    cuts, (decision,) = own_chunk_text(chunks(), texts)
    assert texts == {"a": left, "b": right}
    assert right[cuts["b"]:] == expected
    assert decision["merged"] and decision["owner"] == "a"
    assert decision["removed_right_prefix"] == right[:cuts["b"]]
    assert decision["reason"] == "bounded-local-alignment"


@pytest.mark.parametrize("left,right,reason", [
    ("Example thank you", "thank you for the example", "weak-local-alignment"),
    ("Example go go go go", "go go go go then continue", "weak-local-alignment"),
    ("Example telling you what it thinks", "telling us what it thinks then continue", "weak-local-alignment"),
    ("Example telling you what it thinks", "telling you what it thinks", "no-distinct-surrounding-text"),
    ("Example telling you what it thinks telling you what it thinks",
     "telling you what it thinks then continue", "repeated-phrase"),
    ("Example telling you what it thinks", "telling you what it thinks telling you what it thinks then continue", "repeated-phrase"),
    ("Example " + " ".join(f"word{i}" for i in range(17)),
     " ".join(f"word{i}" for i in range(17)) + " Next example", "alignment-exceeds-window"),
])
def test_weak_ambiguous_or_implausible_matches_keep_both_copies(left, right, reason):
    cuts, (decision,) = own_chunk_text(chunks(), {"a": left, "b": right})
    assert cuts == {} and not decision["merged"]
    assert decision["reason"] == reason


def test_input_overlap_and_complete_untimed_text_are_required():
    a, b = chunks()
    texts = {"a": "Example telling you what it thinks", "b": "telling you what it thinks next example"}
    for pair, values, reason in [
        (chunks(0), texts, "no-shared-input"),
        ([a, SimpleNamespace(**{**vars(b), "core_start": 61})], texts, "nonadjacent-cores"),
        ([a, b], {**texts, "b": None}, "missing-incomplete-or-timed-output"),
    ]:
        cuts, (decision,) = own_chunk_text(pair, values)
        assert cuts == {} and decision["reason"] == reason
    assert own_chunk_text(chunks(.5), texts)[0] == {}


def test_normalized_token_spans_retain_unicode_source_offsets():
    text = "Ｅxample，中文 cafe\u0301!"
    result = tokens(text)
    assert [r[0] for r in result] == ["example", "中", "文", "café"]
    assert [text[start:end] for _, start, end in result] == ["Ｅxample", "中", "文", "cafe\u0301"]


def test_tokenization_keeps_cjk_boundary_scalars_as_individual_source_spans():
    from unicodedata import category, normalize

    for first, last in (
        (0x3400, 0x9FFF), (0x20000, 0x323AF), (0xF900, 0xFAFF),
        (0x3040, 0x30FF), (0xFF66, 0xFF9D), (0xAC00, 0xD7AF),
    ):
        for scalar in (first, last):
            char = chr(scalar)
            assert tokens(f"a{char}z") == [
                ("a", 0, 1), (normalize("NFKC", char).casefold(), 1, 2), ("z", 2, 3),
            ], f"U+{scalar:04X}"
        for scalar in (first - 1, last + 1):
            char = chr(scalar)
            source = f"a{char}z"
            expected = (
                [(normalize("NFKC", source).casefold(), 0, 3)]
                if category(char)[0] in "LNM" else [("a", 0, 1), ("z", 2, 3)]
            )
            assert tokens(source) == expected, f"U+{scalar:04X}"


@pytest.mark.parametrize("language,left,right,expected", [
    ("en", "An example produces a single number between zero and ten, telling you what it thinks",
     "0 and 10, telling you what it thinks the digit is?", "the digit is?"),
    ("pt-BR", "Uma interação que aquelas duas pessoas vão ler, mas é...",
     "vão ler, mas é uma interação permanente", "uma interação permanente"),
    ("en", "Example telling you what it thinks", "A restatement: telling you what it thinks next example", "next example"),
    ("en", "Example telling you what it thinks sometimes", "telling you what it thinks next example", "next example"),
    ("pt", "Um exemplo cinquenta pessoas numa sala", "50 pessoas numa sala de aula", "de aula"),
    ("en", "An example where you can learn more and where you can download the code that",
     "and where you can download the code that does this", "does this"),
])
def test_local_alignment_recovers_restatements_and_short_portuguese(language, left, right, expected):
    cuts, (decision,) = own_chunk_text(chunks(), {"a": left, "b": right}, language=language)
    assert right[cuts["b"]:] == expected
    assert decision["merged"]
    assert decision["matched_units"] >= decision["required_units"]


@pytest.mark.parametrize("left,right", [
    ("Example telling you what it thinks far from this edge", "telling you what it thinks next example"),
    ("Example telling you what it thinks", "Four unrelated words precede telling you what it thinks next example"),
    ("Example what it thinks", "what it thinks next example"),
    ("Example alpha beta gamma delta", "alpha beta gamma delta alpha beta gamma delta next example"),
])
def test_interior_runs_common_phrases_and_genuine_repetition_are_preserved(left, right):
    assert own_chunk_text(chunks(), {"a": left, "b": right})[0] == {}


def test_expected_overlap_threshold_scales_with_observed_density():
    pair = chunks()
    left = " ".join(["example"] * 500) + " alpha beta gamma delta"
    right = "alpha beta gamma delta " + " ".join(["example"] * 500)
    cuts, (decision,) = own_chunk_text(pair, {"a": left, "b": right})
    assert decision["required_units"] > 4
    assert not cuts


def test_number_equivalence_is_language_specific_and_preserves_offsets():
    assert [t[0] for t in tokens("zero ten ０ １０", "en")] == ["0", "10", "0", "10"]
    assert [t[0] for t in tokens("um uma dois duas dez cinquenta", "pt-BR")] == ["1", "1", "2", "2", "10", "50"]
    assert tokens("one", "pt")[0][0] == "one"


@pytest.mark.parametrize("left,right", [
    ("Example tell the same story tell the same story tell the same story",
     "same story tell the same story next example"),
    ("Example alpha beta gamma delta alpha beta epsilon",
     "gamma delta alpha beta zeta alpha beta omega next example"),
    ("一个例子一起讲同样的故事一起讲同样的故事一起讲同样的故事",
     "故事一起讲同样的故事然后继续下去"),
])
def test_shifted_repetition_and_recurring_motifs_keep_both_copies(left, right):
    cuts, (decision,) = own_chunk_text(chunks(), {"a": left, "b": right})
    assert not cuts
    assert decision["reason"] == "repetitive-context"


@pytest.mark.parametrize("empty", ["", " \t"])
@pytest.mark.parametrize("side", ["a", "b"])
def test_empty_completed_text_has_its_own_boundary_reason(empty, side):
    texts = {"a": "An example telling you what it thinks", "b": "telling you what it thinks next example", side: empty}
    cuts, (decision,) = own_chunk_text(chunks(), texts)
    assert not cuts and not decision["merged"]
    assert decision["reason"] == "empty-output"


def test_middle_chunk_uses_only_text_retained_after_previous_boundary():
    a, b = chunks()
    b.input_end = 121
    c = SimpleNamespace(id="c", core_start=120, core_end=180, input_start=119, input_end=180)
    texts = {"a": "Example alpha beta gamma delta",
             "b": "alpha beta gamma delta epsilon zeta eta theta",
             "c": "epsilon zeta eta theta next example"}
    cuts, (first, second) = own_chunk_text([a, b, c], texts)
    assert first["merged"] and texts["b"][cuts["b"]:] == "epsilon zeta eta theta"
    assert second["left_window"] == "epsilon zeta eta theta"
    assert not second["merged"] and second["reason"] == "no-distinct-surrounding-text"
    assert "c" not in cuts


def test_text_ownership_only_strips_leading_zeros_from_ascii_numbers():
    assert tokens("0007 00abc 00١", "en") == [("7", 0, 4), ("00abc", 5, 10), ("00١", 11, 14)]
    try:
        ordinary = tokens("zero", None)
    except (AttributeError, TypeError, ValueError) as error:
        pytest.fail(f"Unspecified language could not tokenize literal text: {error}")
    assert ordinary == [("zero", 0, 4)]


def test_overlap_keeps_independent_repetition_and_trims_only_qualified_context():
    from depose.chunk_overlap import own_chunk_text

    cases = (
        ("a a gamma 1 a a gamma 1 a a gamma 1 delta a a gamma 1 echo 1 a",
         "delta a a gamma 1 echo 1 a a a gamma 1 a a gamma 1 a a gamma 1", "delta a a gamma 1 echo 1 a"),
        ("north beta 1 north beta 1 beta", "north beta 1 beta next", None),
        ("hill hill hill delta north a hill hill", "delta north a hill hill hill", "delta north a hill hill"),
        ("echo echo a echo echo 1 echo", "a echo echo 1 echo finish echo echo echo", None),
        ("戊戊甲的戊", "戊甲的戊止", "戊甲的戊"),
        ("起戊的乙乙戊", "戊的乙乙戊的乙乙戊", None),
        ("prior echo delta 1", "echo delta 1 echo delta", "echo delta 1"),
        ("alpha a the is it a beta intervening alpha a the is it a beta", "alpha a the is it a beta ending",
         "alpha a the is it a beta"),
        ("a the of 1 前 a the of 1 甲乙丙", "a the of 1 甲乙丙丁", None),
    )
    for left, right, removed in cases:
        cuts, (decision,) = own_chunk_text(chunks(), {"a": left, "b": right})
        if removed is None:
            assert cuts == {} and decision["reason"] == "repetitive-context"
        else:
            cut = cuts.get("b", 0)
            assert decision["reason"] == "bounded-local-alignment"
            assert right[:cut].rstrip() == removed


@pytest.mark.parametrize("shared,left,right,reason,counts,removed", [
    (2, None, None, "missing-incomplete-or-timed-output", None, None),
    (2, "Start uncommon repeating token", None, "missing-incomplete-or-timed-output", None, None),
    (2, None, "Uncommon repeating token end", "missing-incomplete-or-timed-output", None, None),
    (.25, "term0 term1", "term0 term1", "weak-local-alignment", (2, 0, 0), None),
    (.25, "term0 term1", "common term0 term1", "alignment-exceeds-window", (1, 1, 1), None),
    (.25, "term0 term1 common", "term0 term1", "alignment-exceeds-window", (1, 1, 1), None),
    (.25, "term0 term1", "term0 term1 end", "weak-local-alignment", (2, 0, 0), None),
    (.25, "一二 common", "一二", "weak-local-alignment", (2, 1, 0), None),
    (.25, "一二三", "common 一二三", "alignment-exceeds-window", (3, 0, 1), None),
    (.25, "一二三 common", "一二三", "alignment-exceeds-window", (3, 1, 0), None),
    (.25, "start 一二三四", "一二三四", "no-distinct-surrounding-text", (4, 0, 0), None),
    (.25, "一二三四", "一二三四 end", "no-distinct-surrounding-text", (4, 0, 0), None),
    (.375, "start 一二三四", "common 一二三四 end", "weak-local-alignment", (4, 0, 1), None),
    (2, "tail alpha beta gamma", "alpha beta gamma tail", "bounded-local-alignment", (3, 0, 0), "alpha beta gamma "),
    (.25, "start 一二三四", "一二三四 end", "bounded-local-alignment", (4, 0, 0), "一二三四 "),
    (.375, "一二三四 common", "一二三四", "weak-local-alignment", (4, 1, 0), None),
    (.5, "begin a the of 一", "a the of 一 end", "bounded-local-alignment", (4, 0, 0), "a the of 一 "),
    (1.125, "echo go the the 2 1 go delta go delta the",
     "3 hill 2 1 go delta go delta the 2 1 go delta go delta the 3 you", "repeated-phrase", (7, 0, 2), None),
    (1.25, "the 3 finish hill you 1 go go go the the", "go go go the the the 3 hill", "weak-local-alignment", (5, 0, 0), None),
    (1.5, "delta 1 delta hill delta the 1 a a you the a the", "delta the 1 a a you the a echo the",
     "common-short-phrase", (8, 1, 0), None),
    (3, "the the 1 2 2 echo hill delta 1 you 3 2 2 echo hill delta 1 you 3 1",
     "2 2 echo hill delta 1 you 3 a finish a", "repeated-phrase", (8, 1, 0), None),
    (3, "the a 1", "go 2 1 the a the a you", "weak-local-alignment", (2, 1, 3), None),
    (3, "the delta you finish", "delta you finish delta you finish", "ambiguous-local-alignment", (3, 0, 0), None),
])
def test_overlap_evidence_retains_the_exact_boundary_and_reason(shared, left, right, reason, counts, removed):
    from depose.chunk_overlap import own_chunk_text

    text = {"a": left, "b": right}
    try:
        cuts, (decision,) = own_chunk_text(chunks(shared), text)
    except (AttributeError, IndexError, TypeError, ValueError) as error:
        pytest.fail(f"An eligible overlap did not return its boundary decision: {error}")
    assert decision["reason"] == reason and decision["shared_input_seconds"] == shared
    assert text == {"a": left, "b": right}
    if counts is not None:
        keys = ("matched_units", "left_trailing_units", "right_leading_units")
        assert tuple(decision[key] for key in keys) == counts
    if removed is None:
        assert not cuts and not decision["merged"]
    else:
        assert cuts == {"b": len(removed)}
        assert decision["removed_right_prefix"] == removed
        assert decision["owner"] == "a" and decision["merged"]
        assert decision["left_tail"] == removed.rstrip()


def test_own_chunk_text_replays_recorded_cuts_and_validates_scope():
    a, b = chunks()
    b.input_end = 121
    c = SimpleNamespace(id="c", core_start=120, core_end=180, input_start=119, input_end=180)
    t_a = "7 examples seven eight trees"
    t_b = "seven eight trees middle alpha beta gamma delta"
    t_c = "alpha beta gamma delta final words"
    orig_cuts, orig_decisions = own_chunk_text([a, b, c], {"a": t_a, "b": t_b, "c": t_c}, language=None)
    assert orig_cuts == {"b": len("seven eight trees "), "c": len("alpha beta gamma delta ")}
    prior_map = {(d["left"], d["right"]): d for d in orig_decisions}

    # Replaying under language="en" preserves the original language=None cut that English number normalization rejects.
    fresh_cuts, fresh_decisions = own_chunk_text([a, b, c], {"a": t_a, "b": t_b, "c": t_c}, language="en")
    assert "b" not in fresh_cuts and fresh_decisions[0]["reason"] == "common-short-phrase"
    replayed_cuts, replayed_decisions = own_chunk_text(
        [a, b, c], {"a": t_a, "b": t_b, "c": t_c}, language="en", prior_boundaries=prior_map,
    )
    assert replayed_cuts == orig_cuts
    assert replayed_decisions == orig_decisions

    # Compatible suffix truncation on b still replays (a, b) and refreshes right_window to the current text.
    short_b = "seven eight trees middle alpha"
    short_cuts, short_decisions = own_chunk_text(
        [a, b], {"a": t_a, "b": short_b}, language="en", prior_boundaries=prior_map,
    )
    assert short_cuts == {"b": len("seven eight trees ")}
    assert short_decisions[0]["language"] is None and short_decisions[0]["right_window"] == short_b

    # Replay refuses punctuation-only remainders, stripped surrounding left context, mismatched tails, and partial records.
    punct_cuts, punct_decisions = own_chunk_text(
        [a, b], {"a": t_a, "b": "seven eight trees ..."}, language="en", prior_boundaries=prior_map,
    )
    assert punct_cuts == {} and not punct_decisions[0]["merged"]
    no_left_context, _ = own_chunk_text(
        [a, b], {"a": "seven eight trees", "b": t_b}, language="en", prior_boundaries=prior_map,
    )
    assert no_left_context == {}
    partial_prior = {**orig_decisions[0], "retained_left_units": 2}
    partial_cuts, partial_decisions = own_chunk_text(
        [a, b], {"a": t_a, "b": t_b}, language="en", prior_boundaries={("a", "b"): partial_prior},
    )
    assert partial_cuts == {} and partial_decisions[0]["reason"] == "common-short-phrase"

    # Headerless (no prior_boundaries) discovers first cuts normally.
    head_cuts, head_decisions = own_chunk_text(
        [a, b], {"a": "Example telling you what it thinks", "b": "telling you what it thinks next example"},
        language="en", prior_boundaries={},
    )
    assert head_cuts == {"b": len("telling you what it thinks ")} and head_decisions[0]["merged"]


@pytest.mark.parametrize("width", [32, 33])
def test_recorded_cut_survives_a_neighbor_changing_the_search_scope(width):
    pair = chunks(shared=6)
    phrase = " ".join(f"word{n}" for n in range(width))
    texts = {"a": f"Yesterday {phrase}", "b": f"{phrase} meanwhile"}
    cut, (original,) = own_chunk_text(pair, {**texts, "b": texts["b"] + " 春夏秋冬"})
    assert cut == {"b": len(phrase) + 1} and original["max_units"] == 64
    fresh, _ = own_chunk_text(pair, texts)
    assert bool(fresh) == (width == 32)

    prior = original
    for _ in range(2):
        cuts, (prior,) = own_chunk_text(pair, texts, prior_boundaries={("a", "b"): prior})
        assert cuts == cut and texts["b"][cuts["b"]:] == "meanwhile"
        assert prior["max_units"] == 32 and prior["matched_units"] == width
        assert prior["right_window"] == " ".join(texts["b"].split()[:32])
    if width > 32:
        for invalid_limit in (32, 65):
            invalid = {**original, "max_units": invalid_limit}
            cuts, _ = own_chunk_text(pair, texts, prior_boundaries={("a", "b"): invalid})
            assert not cuts
