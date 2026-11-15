from ai_transcribe.domain import EvidenceRecord
from ai_transcribe.evidence import read_bytes


def records(output):
    return [EvidenceRecord.from_bytes(read_bytes(output.directory / item.path)) for item in output.manifest.records]
