"""Single-utterance planning on the original media clock."""
import math

from ..adapters.cloud import cloud_adapter
from ..domain import EngineLimits, SampleClock
from ..prepare import PreparedAudio
from ..request import RETENTION
from ..segment import FixedSegmenter, PLANNER, plan_chunks_stage, segment_audio_stage


def eligible(request, policy, facts):
    return (request[RETENTION] != "evidence"
            and facts.duration <= min(30, request["audio.chunk_seconds"])
            and len(facts.streams) == 1
            and not request["routing.also"]
            and policy.timing == "any" and not policy.diarization and not policy.features)


def source_format(facts, selected, view):
    route = selected.route
    if route.backend == "local" or (selected.region_policy or {}).get("mode") != "off":
        return None
    adapter = cloud_adapter(route.backend)
    candidate = view.candidate(route.backend, route.model)
    if facts.content.bytes > adapter.media(candidate).max_chunk_bytes:
        return None
    return adapter.source_format(candidate, facts)


def plan_original(acquired):
    # An upper bound on the observed duration keeps per-attempt admission conservative.
    rate = 1000
    samples = math.ceil(acquired.facts.duration * rate)
    ref = PreparedAudio(acquired.path, acquired.facts.content, samples, rate, SampleClock(0, 1 / rate),
                        acquired.record, None, None, acquired.record, acquired.facts.content)
    segmentation = yield from segment_audio_stage(ref, segmenter=FixedSegmenter())
    plan = yield from plan_chunks_stage(ref, segmentation, limits=EngineLimits(PLANNER), padding_seconds=0)
    return ref, segmentation, plan
