from dataclasses import replace

import pytest

from ai_transcribe.corrections import (
    LITERAL_TOKENIZER, LITERAL_UNICODE_POLICY, CorrectionRule, CorrectionRules, correct_text,
)
from ai_transcribe.domain import Sha256

SOURCE = str(Sha256.of(b'projection'))


def rule(match='whispr', replacement='Whisper', **kwargs):
    return CorrectionRule(kwargs.pop('id', match), (), match, 'ascii-insensitive', replacement,
                          'literal spelling', 'apply', **kwargs)


def apply(text, rules, **kwargs):
    return correct_text(text, CorrectionRules(tuple(rules)), projection_sha256=SOURCE,
                        utterance_id='utterance-1', **kwargs)


def test_edits_use_original_codepoint_spans_and_replay():
    value = apply('whispr then whispr', [rule()])
    assert value['text'] == 'Whisper then Whisper'
    assert [e['span'] for e in value['edits']] == [[0, 6], [12, 18]]
    assert [e['output_span'] for e in value['edits']] == [[0, 7], [13, 20]]
    assert all(e['projection_sha256'] == SOURCE for e in value['edits'])
    replay = CorrectionRules.from_dict(value['rule_snapshot'])
    assert correct_text(value['text'], replay, projection_sha256=SOURCE, utterance_id='utterance-1')['edits'] == []
    assert apply('whispr then whispr', [rule()]) == value


@pytest.mark.parametrize('text', ['https://example.org/whispr', '/var/whispr', './whispr', 'C:\\whispr',
    'whispr.py', 'whispr_name', '$whispr', '--whispr', 'whispr()', 'whispr::', 'whispr-like', 'aWhispr', 'whispr2', 'whispr@example.org', '`whispr`',
    '```\nwhispr\n```', '~~~\nwhispr\n~~~', '`whispr', 'éwhispr', 'whispré'])
def test_protected_text_remains_byte_identical(text):
    result = apply(text, [rule()])
    assert result['text'] == text and not result['edits']


def test_language_context_and_candidates_are_explicit():
    scoped = replace(rule(), languages=('en',), left=('the',), right=('model',))
    assert apply('the whispr model', [scoped], language='en')['text'] == 'the Whisper model'
    for language in (None, 'pt', 'en-US'):
        result = apply('the whispr model', [scoped], language=language)
        assert result['text'] == 'the whispr model' and len(result['candidates']) == 1
    assert apply('the\nwhispr model', [scoped], language='en')['edits'] == []
    assert apply('the whispr model', [replace(scoped, action='candidate')], language='en')['edits'] == []
    assert apply('whispr', [])['text'] == 'whispr'


def test_ambiguous_overlaps_cascades_and_cycles_refuse():
    with pytest.raises(ValueError, match='overlapping'):
        apply('whispr', [rule(), rule(replacement='Whispr', id='other')])
    with pytest.raises(ValueError, match='idempotent'):
        apply('foo', [rule('foo', 'bar'), rule('bar', 'baz')])
    with pytest.raises(ValueError, match='idempotent'):
        apply('foo', [rule('foo', 'bar'), rule('bar', 'foo')])


def test_schema_rejects_callbacks_regex_and_split_rewrites():
    for kwargs in ({'match': 'foo.*'}, {'replacement': 'two words'}, {'left': ('a',)*4}):
        with pytest.raises(ValueError):
            rule(**kwargs)
    with pytest.raises(ValueError):
        CorrectionRules((rule(), rule()))
    value = CorrectionRules((rule(),)).to_dict()
    value['regex'] = True
    with pytest.raises(ValueError):
        CorrectionRules.from_dict(value)



def test_unicode_literal_folding_does_not_split_codepoints_or_create_new_edits():
    """An expanded case fold still yields source offsets, and text that would cascade remains unchanged."""
    def amend(text, *pairs):
        rules = CorrectionRules(tuple(
            CorrectionRule(f"test-{index}", (), before, "unicode-insensitive", after, "spelling", "apply")
            for index, (before, after) in enumerate(pairs)
        ), tokenizer=LITERAL_TOKENIZER, unicode_policy=LITERAL_UNICODE_POLICY)
        return correct_text(text, rules, projection_sha256=SOURCE, utterance_id="utterance-1")

    folded = amend("🍃 Straße; STRASSE", ("strasse", "Weg"), ("s", "X"))
    assert folded["text"] == "🍃 Weg; Weg"
    assert [item["span"] for item in folded["edits"]] == [[2, 8], [10, 17]]
    assert amend("ß", ("s", "X"))["text"] == "ß"
    overlap = amend("red blue green", ("red blue", "Crimson"), ("blue green", "Teal"))
    assert overlap["text"] == "red blue green"
    assert [item["candidate_reason"] for item in overlap["candidates"]] == ["overlapping-literals"] * 2
    cascade = amend("old road", ("old", "New"), ("new road", "Lane"))
    assert cascade["text"] == "old road"
    assert cascade["candidates"][0]["candidate_reason"] == "non-idempotent-literals"
