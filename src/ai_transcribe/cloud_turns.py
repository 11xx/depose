"""Chunk-local speaker regrouping for cloud text."""
from __future__ import annotations

import unicodedata

from .chunk_overlap import _cjk
from .cloud_text import text_segments
from .settings import read_settings, validate

RULE = "chunk-local-alternating-fragments/1"
DEFAULTS = {"mai_diarization": True, "regroup_max_gap_seconds": 2.0,
            "regroup_max_fragment_seconds": .8}
TERMINALS = ".!?。！？"


def policy(value=None, *, frozen=False):
    if value is not None and (not isinstance(value, dict) or set(value) - DEFAULTS.keys()):
        raise ValueError("cloud_text: unknown option or invalid table")
    configured = {} if frozen or value is not None and DEFAULTS.keys() <= value.keys() else read_settings()
    result = {key: configured.get(key, default) for key, default in DEFAULTS.items()}
    result.update(value or {})
    for key, item in result.items():
        validate(key, item)
    return result


def add_arguments(parser):
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--mai-diarization", action="store_true", default=None,
                       help="Request chunk-local MAI speakers for text regrouping")
    group.add_argument("--no-mai-diarization", dest="mai_diarization", action="store_false",
                       help="Preserve MAI provider fragments without requesting speakers")


def arguments(args):
    value = getattr(args, "mai_diarization", None)
    return {"cloud_text": {**policy(), "mai_diarization": value}} if value is not None else {}


def _join(fragments):
    text = fragments[0]
    for fragment in fragments[1:]:
        if text and fragment and not text[-1].isspace() and not fragment[0].isspace():
            if not (_cjk(fragment[0]) and (_cjk(text[-1]) or unicodedata.category(text[-1]).startswith("P")) or
                    unicodedata.category(fragment[0]).startswith("P")):
                text += " "
        text += fragment
    return text


def regroup(raw, chunk, options):
    """Merge only short alternating fragments whose two speakers both recur."""
    segments = text_segments(raw)
    duration = chunk.input_end - chunk.input_start

    def usable(segment):
        return (type(segment.get("speaker")) in (int, str) and str(segment["speaker"]).strip()
                and type(segment.get("start")) in (int, float) and type(segment.get("end")) in (int, float)
                and 0 <= segment["start"] <= segment["end"] <= duration)

    output, groups, index = [], [], 0
    while index < len(segments):
        first = segments[index]
        stop, speakers, counts, last = index + 1, [], {}, {}
        if usable(first):
            speakers.append(first["speaker"])
            counts[first["speaker"]] = 1
            last[first["speaker"]] = first
            while stop < len(segments):
                item, previous = segments[stop], segments[stop - 1]
                if not usable(item):
                    break
                speaker = item["speaker"]
                prior = last.get(speaker)
                if (speaker == previous["speaker"] or len(speakers) == 2 and speaker not in speakers
                        or item["start"] < previous["start"]
                        or item["start"] - previous["end"] > options["regroup_max_gap_seconds"]
                        or item["end"] - item["start"] > options["regroup_max_fragment_seconds"]
                        or prior and (item["start"] - prior["end"] > options["regroup_max_gap_seconds"]
                                      or prior["text"].rstrip().endswith(tuple(TERMINALS)))):
                    break
                if speaker not in speakers:
                    speakers.append(speaker)
                counts[speaker] = counts.get(speaker, 0) + 1
                last[speaker] = item
                stop += 1
        if len(speakers) == 2 and all(counts[s] >= 2 for s in speakers):
            group = []
            for speaker in speakers:
                indices = [i for i in range(index, stop) if segments[i]["speaker"] == speaker]
                items = [segments[i] for i in indices]
                merged = {"text": _join([s["text"] for s in items]), "speaker": speaker,
                          "start": items[0]["start"], "end": max(s["end"] for s in items),
                          "fragment_indices": [segments[i]["_source_index"] for i in indices]}
                group.append(merged)
            group.sort(key=lambda s: s["start"])
            output.extend(group)
            groups.append({"source_indices": [s["_source_index"] for s in segments[index:stop]], "turns": group})
            index = stop
        else:
            output.append({**first, "fragment_indices": [first["_source_index"]]})
            index += 1
    evidence = {"rule": RULE, "speaker_scope": "chunk-local", "options": options,
                "groups": groups, "input_segments": len(segments), "output_turns": len(output)}
    return output, evidence


def assemble(raw, chunk, native, timing, options, *, diarization=False):
    from .domain import TimingOrigin

    if timing.basis is TimingOrigin.CHUNK_ONLY:
        turns, evidence = regroup(raw, chunk, options)
        native = []
        for turn in turns:
            item = {"text": turn["text"], "words": [], "word_joiner": " ",
                    "fragment_indices": turn["fragment_indices"]}
            if len(turn["fragment_indices"]) > 1:
                item.update(start=turn["start"], end=turn["end"], segment_timing_origin="chunk-only",
                            provider_span_input_seconds={"start": turn["start"], "end": turn["end"]},
                            text_timing_basis="unqualified-provider-regrouping-span")
            if diarization and type(turn.get("speaker")) in (int, str):
                item.update(speaker=f"chunk {chunk.id} speaker {turn['speaker']}",
                            speaker_scope="chunk-local", speaker_id=turn["speaker"])
            native.append(item)
    else:
        evidence = {"rule": RULE, "speaker_scope": "chunk-local", "options": options,
                    "groups": [], "reason": "qualified-timing-keeps-provider-segments"}
        for item, segment in zip(native, text_segments(raw)):
            if diarization and type(segment.get("speaker")) in (int, str):
                item.update(speaker=f"chunk {chunk.id} speaker {segment['speaker']}",
                            speaker_scope="chunk-local", speaker_id=segment["speaker"])
    return native, evidence
