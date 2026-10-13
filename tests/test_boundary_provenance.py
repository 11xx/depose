from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'war'))
from local_boundaries import validate_reference
from local_scores import score
from local_slices import clip_annotations
import pytest


def fixture(confidence='provisional'):
    ref = {'confidence': confidence, 'producer': {'engine': 'qwen3-align', 'model': 'Qwen', 'revision': 'pinned-revision'},
           'text_source': {'sha256': 'a'*64, 'kind': 'creator-subtitles', 'divergent': False}}
    if confidence == 'hand-checked':
        ref['checked_by'] = 'listener'
    clip = {'language': 'en', 'reference_segments': [{'start': 0, 'end': 1, 'text': 'hello'}],
            'word_boundaries': [{'start': 0, 'end': 1, 'reference': ref,
                                 'words': [{'start': .1, 'end': .9, 'text': 'hello'}]}]}
    words = [{'start': .2, 'end': .8, 'text': 'hello', 'timing': 'word'}]
    return clip, words


def test_qwen_provisional_is_agreement_and_never_self_accuracy():
    clip, words = fixture()
    timing = score(clip, words, timing_producer='mai-transcribe-2')['timestamps']
    assert timing['basis'] == 'provisional-agreement-with-qwen3-align'
    assert timing['p50_seconds'] == pytest.approx(.1)
    for producer, reason in (('qwen3-align', 'self-reference-excluded'), (None, 'producer-unattributed-excluded')):
        timing = score(clip, words, timing_producer=producer)['timestamps']
        assert timing['p50_seconds'] is None and timing['reference_units'] == 0
        assert timing['excluded_reference_units'] == {reason: 1}


def test_checked_labels_allow_accuracy_and_slices_keep_provenance():
    clip, words = fixture('hand-checked')
    assert score(clip, words, timing_producer='qwen3-align')['timestamps']['basis'] == 'hand-checked-boundary-error'
    clipped = clip_annotations(clip, 0, 1)
    assert clipped['word_boundaries'][0]['reference'] == clip['word_boundaries'][0]['reference']


def test_divergent_or_unattributed_provisional_references_refuse():
    clip, words = fixture()
    reference = clip['word_boundaries'][0]['reference']
    for broken in ({**reference, 'text_source': {**reference['text_source'], 'divergent': True}},
                   {**reference, 'producer': {}}, {**reference, 'confidence': 'hand-checked'}):
        with pytest.raises(ValueError):
            validate_reference(broken)


def test_mixed_labels_keep_alignment_anchors_and_denominators():
    clip, words = fixture()
    original = clip['word_boundaries'][0]
    original['words'] = [
        {'text': 'hello', 'start': .1, 'end': .3},
        {'text': 'hello', 'start': .6, 'end': .9, 'reference': fixture('hand-checked')[0]['word_boundaries'][0]['reference']}]
    words = [{'text': 'hello', 'start': .1, 'end': .3, 'timing': 'word'},
             {'text': 'hello', 'start': .7, 'end': 1, 'timing': 'word'}]
    timing = score(clip, words, timing_producer='qwen3-align')['timestamps']
    assert timing['excluded_reference_units'] == {'self-reference-excluded': 1}
    assert timing['reference_units'] == timing['matched_units'] == 1
    assert timing['p50_seconds'] == pytest.approx(.1)
