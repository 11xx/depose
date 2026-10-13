"""Boundary reference provenance and the limit of each comparison claim."""
from __future__ import annotations

from ai_transcribe.domain import Sha256


def validate_reference(reference):
    if reference is None:
        return
    if not isinstance(reference, dict) or set(reference) - {'confidence', 'producer', 'text_source', 'checked_by'}:
        raise ValueError('boundary reference provenance has unknown fields')
    if reference.get('confidence') not in ('provisional', 'hand-checked'):
        raise ValueError('boundary reference confidence must be provisional or hand-checked')
    producer, text = reference.get('producer'), reference.get('text_source')
    if (not isinstance(producer, dict) or set(producer) != {'engine', 'model', 'revision'}
            or any(not isinstance(v, str) or not v.strip() for v in producer.values())):
        raise ValueError('boundary references need the exact producing engine, model and revision')
    if (not isinstance(text, dict) or set(text) != {'sha256', 'kind', 'divergent'}
            or not isinstance(text['kind'], str) or not text['kind']
            or type(text['divergent']) is not bool or text['divergent']):
        raise ValueError('boundary text must be attributable and not known to diverge from the recording')
    Sha256.parse(text['sha256'])
    if reference['confidence'] == 'hand-checked' and (
            not isinstance(reference.get('checked_by'), str) or not reference['checked_by'].strip()):
        raise ValueError('hand-checked boundaries need a listening-check attribution')


def comparison_basis(word, span, timing_producer):
    reference = word.get('reference', span.get('reference'))
    validate_reference(reference)
    if reference is None:
        return 'unverified-reference-difference'
    if reference['confidence'] == 'hand-checked':
        return 'hand-checked-boundary-error'
    if timing_producer in (None, "retained-cloud"):
        return 'producer-unattributed-excluded'
    if timing_producer == reference['producer']['engine']:
        return 'self-reference-excluded'
    return 'provisional-agreement-with-' + reference['producer']['engine']
