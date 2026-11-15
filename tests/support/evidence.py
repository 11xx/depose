

from ai_transcribe.domain import (
    EvidenceRecord, IdKind, OpaqueId, Producer,
    Status, TimingOrigin, TranscriptHeader, Utterance,
)
from ai_transcribe.evidence import EvidenceWriter


PRODUCER = Producer("example-producer", "1")


def writer(directory):
    return EvidenceWriter(directory, job_id=OpaqueId.mint(IdKind.JOB), producer=PRODUCER)


def record(*references, kind=IdKind.RECORD):
    return EvidenceRecord(OpaqueId.mint(kind), "example-stage", PRODUCER, {}, Status(), references)


def bundle(directory):
    with writer(directory) as output:
        audio = output.add_bytes(b' audio\x00\xff\n', extension="wav", role="source")
        stage = output.add_record(record(audio))
        segmentation = record(audio, kind=IdKind.SEGMENTATION)
        plan = record(audio, kind=IdKind.PLAN)
        output.add_record(segmentation)
        output.add_record(plan)
        header = TranscriptHeader(OpaqueId.mint(IdKind.PROJECTION), output.manifest.job_id,
                                  PRODUCER, (stage,), segmentation.id, plan.id, {})
        utterance = Utterance(OpaqueId.mint(IdKind.RECORD), "Example speech", 0, 1,
                              TimingOrigin.ENGINE, (stage,), ())
        output.add_projection(header, (utterance,))
        return output.finish()
