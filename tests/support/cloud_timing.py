import json
from dataclasses import replace


from ai_transcribe.evidence import read_bytes
from ai_transcribe.catalog.presets import StructuredTimingQualification
from support.catalog import OPENROUTER_MAI_2
from ai_transcribe.domain import Sha256
import support


FIXTURES = support.FIXTURES / 'cloud'


def response(name):
    return json.loads(read_bytes(FIXTURES / f'{name}.json'))


def qualified(granularities=('segment', 'word')):
    name = 'word-timing' if 'word' in granularities else 'segments-only'
    qualification = StructuredTimingQualification(
        OPENROUTER_MAI_2.model, 'azure', 'verbose_json', granularities,
        OPENROUTER_MAI_2.model, 'Azure', '2026-10-05', f'tests/fixtures/cloud/{name}.json',
        str(Sha256.of(read_bytes(FIXTURES / f'{name}.json'))), {'azure': {'diarization': {'enabled': True}}})
    return replace(OPENROUTER_MAI_2, structured_timing=qualification)
