from depose.domain import EvidenceRecord
from depose.evidence import read_bytes


def records(output):
    return [EvidenceRecord.from_bytes(read_bytes(output.directory / item.path)) for item in output.manifest.records]
