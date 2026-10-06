from types import SimpleNamespace

import pytest

from ai_transcribe.chunk_overlap import own_chunk_text, tokens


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
    assert decision["reason"] == "bounded-exact-alignment"


@pytest.mark.parametrize("left,right,reason", [
    ("Example thank you", "thank you for the example", "weak-exact-alignment"),
    ("Example go go go go", "go go go go then continue", "weak-exact-alignment"),
    ("Example telling you what it thinks", "telling us what it thinks then continue", "weak-exact-alignment"),
    ("Example telling you what it thinks", "telling you what it thinks", "no-distinct-surrounding-text"),
    ("Example telling you what it thinks telling you what it thinks",
     "telling you what it thinks then continue", "repeated-phrase"),
    ("Example telling you what it thinks", "telling you what it thinks telling you what it thinks then continue", "repeated-phrase"),
    ("Example " + " ".join(f"word{i}" for i in range(13)),
     " ".join(f"word{i}" for i in range(13)) + " Next example", "weak-exact-alignment"),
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
