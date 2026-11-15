"""Chunk-local speaker regrouping for cloud text."""
from __future__ import annotations

import unicodedata

from .chunk_overlap import _cjk
from .cloud_text import text_segments

RULE = "chunk-local-alternating-fragments/1"
# The request's `cloud.` fields that shape cloud text, by the names the regrouping reads them under.
OPTIONS = ("mai_diarization", "regroup_max_gap_seconds", "regroup_max_fragment_seconds")
TERMINALS = ".!?。！？"


def default_options() -> dict:
    """The text options of a request that sets none of them."""
    from .request import TABLE
    return {name: TABLE[f"cloud.{name}"].default for name in OPTIONS}


def _join(fragments):
    text = fragments[0]
    for fragment in fragments[1:]:
        if text and fragment and not text[-1].isspace() and not fragment[0].isspace():
            if not (_cjk(fragment[0]) and (_cjk(text[-1]) or unicodedata.category(text[-1]).startswith("P")) or
                    unicodedata.category(fragment[0]).startswith("P")):
                text += " "
        text += fragment
    return text


def speaker_label(item, speaker, chunk, *, enabled):
    item.pop("speaker", None)
    if enabled and type(speaker) in (int, str) and str(speaker).strip():
        item.update(speaker=f"chunk {chunk.id} speaker {speaker}",
                    speaker_scope="chunk-local", speaker_id=speaker)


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
                    "fragment_indices": turn["fragment_indices"], "text_timing_basis": "chunk-core"}
            if len(turn["fragment_indices"]) > 1:
                item["provider_span_input_seconds"] = {"start": turn["start"], "end": turn["end"]}
            speaker_label(item, turn.get("speaker"), chunk, enabled=diarization)
            native.append(item)
    else:
        evidence = {"rule": RULE, "speaker_scope": "chunk-local", "options": options,
                    "groups": [], "reason": "qualified-timing-keeps-provider-segments"}
        segments = {s["_source_index"]: s for s in text_segments(raw)}
        for item in native:
            segment = segments.get(item.get("_source_index"), {})
            speaker_label(item, segment.get("speaker"), chunk, enabled=diarization)
    return native, evidence
