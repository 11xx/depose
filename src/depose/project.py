"""Source-time projections over retained native worker evidence."""
from __future__ import annotations

import math
import re
from bisect import bisect_left, bisect_right
from dataclasses import dataclass, replace

from .adapters.local import read_worker_output as read_worker_output
from .chunk_overlap import RULE, own_chunk_text, tokens as overlap_tokens
from .attribution import label_key
from .domain import (ChunkPlan, Classification, Coverage, CoverageState, IdKind,
                     OpaqueId, Producer, Reference, ReviewFlag, Selection, SpeechMap, SpeechRegion, RegionLabel,
                     TimingOrigin, TranscriptHeader, TranscriptWord, Utterance, Wire)
from .stage_tools import invalid
from .word_observations import native_confidence

PRODUCER = Producer("ai-transcribe.projector", "3")


@dataclass(frozen=True)
class ReviewPolicy(Wire):
    marker_phrases: tuple[str, ...] = ("thank you for watching", "thanks for watching", "please subscribe")
    no_speech_threshold: float = 0.6
    low_logprob_threshold: float = -1.0
    repetition_min_repeats: int = 3
    repetition_max_words: int = 8
    region_conflict_min_seconds: float = 1.0
    omission_min_seconds: float = 0.5

    def __post_init__(self):
        if (not math.isfinite(self.no_speech_threshold) or not 0 <= self.no_speech_threshold <= 1
                or not math.isfinite(self.low_logprob_threshold)
                or type(self.repetition_min_repeats) is not int or self.repetition_min_repeats < 2
                or type(self.repetition_max_words) is not int or self.repetition_max_words < 1
                or not math.isfinite(self.region_conflict_min_seconds) or self.region_conflict_min_seconds <= 0
                or not math.isfinite(self.omission_min_seconds) or self.omission_min_seconds <= 0
                or any(not _tokens(phrase) for phrase in self.marker_phrases)):
            raise ValueError("invalid review thresholds")


@dataclass(frozen=True)
class Projection:
    header: TranscriptHeader
    utterances: tuple[Utterance, ...]
    coverage: tuple[Coverage, ...]
    flags: tuple[ReviewFlag, ...]
    completed_windows: tuple[str, ...] = ()
    repeated_windows: tuple[str, ...] = ()
    empty_windows: tuple[str, ...] = ()
    label_catalogue: tuple[RegionLabel, ...] = ()
    vocal_intervals: tuple[tuple[float, float], ...] | None = None
    omission_min_source_seconds: float | None = None
    conflict_intervals: tuple[tuple[str, tuple[tuple[float, float], ...]], ...] | None = None
    # (utterance ID, word index, window, native field, native value) for each word whose
    # producer timed it and supplied a native confidence; see word_observations.
    word_confidence: tuple[tuple[str, int, str, str, float], ...] = ()
    segment_positions: tuple[tuple[str, int], ...] = ()
    structured_windows: tuple[str, ...] = ()
    window_ownership: tuple[tuple[str, tuple[tuple[tuple[tuple[str, bool], ...], str], ...]], ...] = ()

    @property
    def records(self):
        return (*self.utterances, *self.coverage, *self.flags)


class _Intervals:
    def __init__(self, intervals):
        self.spans = []
        for start, end in sorted((a, b) for a, b in intervals if a is not None and b > a):
            if self.spans and start <= self.spans[-1][1]:
                self.spans[-1] = (self.spans[-1][0], max(end, self.spans[-1][1]))
            else:
                self.spans.append((start, end))
        self.ends = [end for _, end in self.spans]

    def intersections(self, start, end):
        index = bisect_right(self.ends, start)
        while index < len(self.spans) and self.spans[index][0] < end:
            left, right = self.spans[index]
            yield max(start, left), min(end, right)
            index += 1

    def gaps(self, start, end):
        for left, right in self.intersections(start, end):
            if left > start:
                yield start, left
            start = right
        if end > start:
            yield start, end


def _retained_intervals(utterances):
    return _Intervals(interval for u in utterances
                      for interval in ((u.start, u.end), *((w.start, w.end) for w in u.words)))


def _omission_intervals(coverage, vocals, minimum):
    empty = _Intervals((c.start, c.end) for c in coverage if c.state is CoverageState.TRANSCRIBED_EMPTY)
    return _Intervals((left, right) for start, end in empty.spans
                      for left, right in vocals.intersections(start, end) if right - left >= minimum)


def _conflict_reason(kind, label):
    return f"region-conflict: {kind} for {label}; attributed detector observations disagree"


def _trim_empty_coverage(coverage, flags, utterances, minimum, vocal_intervals, conflict_intervals):
    retained, result, replacements = _retained_intervals(utterances), [], {}
    for item in coverage:
        spans = ((item.start, item.end),)
        if item.state is CoverageState.TRANSCRIBED_EMPTY:
            spans = tuple(retained.gaps(item.start, item.end))
        fragments = tuple(item if (start, end) == (item.start, item.end) else
                          replace(item, id=OpaqueId.mint(IdKind.RECORD), start=start, end=end) for start, end in spans)
        result.extend(fragments)
        replacements[item.id] = fragments
    if vocal_intervals is not None:
        eligible = _omission_intervals(result, _Intervals(vocal_intervals), minimum)
    else:
        empty = _Intervals((c.start, c.end) for c in result if c.state is CoverageState.TRANSCRIBED_EMPTY)
        eligible = _Intervals((start, end) for start, end in empty.spans if end - start >= minimum)
    conflicts = None if conflict_intervals is None else {reason: _Intervals(spans) for reason, spans in conflict_intervals}
    rebound = []
    for flag in flags:
        if flag.coverage_id is None:
            rebound.append(flag)
            continue
        for fragment in replacements.get(flag.coverage_id, ()):
            if (flag.reason.startswith("empty-output-in-vocal-region:")
                    and not any(eligible.intersections(fragment.start, fragment.end))):
                continue
            if (conflicts is not None and flag.reason.startswith("region-conflict:")
                    and not any(conflicts.get(flag.reason, _Intervals(())).intersections(fragment.start, fragment.end))):
                continue
            rebound.append(flag if flag.coverage_id == fragment.id else
                           replace(flag, id=OpaqueId.mint(IdKind.RECORD), coverage_id=fragment.id))
    return tuple(result), tuple(rebound)


def _text_units(text):
    return "".join(char.casefold() for char in text if char.isalnum())


def partition_text_units(texts, items, item_text):
    if _text_units("".join(texts)) != _text_units("".join(item_text(item) for item in items)):
        return None
    cursor, total, groups = 0, len(items), []
    for text in texts:
        target, width, group = len(_text_units(text)), 0, []
        while cursor < total and width < target:
            item = items[cursor]
            cursor += 1
            width += len(_text_units(item_text(item)))
            group.append(item)
        if width != target:
            return None
        groups.append(group)
    return groups if cursor == total else None


def _speaker_units(originals, aligned):
    groups = partition_text_units([u.text for u in originals], aligned.words, lambda w: w.text)
    if groups is None:
        return None
    results = []
    for original, words in zip(originals, groups):
        timed = [w for w in words if w.start is not None]
        if not timed:
            results.append(original)
        else:
            results.append(replace(original, id=OpaqueId.mint(IdKind.RECORD),
                start=min(w.start for w in timed), end=max(w.end for w in timed), words=tuple(words),
                timing_origin=TimingOrigin.ALIGNED, references=tuple(dict.fromkeys((*original.references, *aligned.references)))))
    return results


def _dedupe_flags(flags):
    unique = {}
    for flag in flags:
        key = (flag.utterance_id, flag.coverage_id, flag.producer, flag.reason)
        if key in unique:
            previous = unique[key]
            unique[key] = replace(previous, references=tuple(dict.fromkeys((*previous.references, *flag.references))))
        else:
            unique[key] = flag
    return tuple(unique.values())


def _source_positions(originals, raw_originals, window_candidates, source_pos, raw_pos, cand_pos):
    """Map each original utterance in a structured window to its 0-based source segment position."""
    if all(str(u.id) in source_pos for u in originals):
        return {source_pos[str(u.id)]: u for u in originals}
    if not originals:
        return {}
    if raw_originals and all(str(r.id) in raw_pos for r in raw_originals):
        if len(originals) == len(raw_originals) and all(
            (u.text, u.speaker) == (r.text, r.speaker) for u, r in zip(originals, raw_originals)
        ):
            return {raw_pos[str(r.id)]: u for u, r in zip(originals, raw_originals)}
        if len(originals) <= len(raw_originals):
            tail = raw_originals[len(raw_originals) - len(originals):]
            if (originals[0].speaker == tail[0].speaker and tail[0].text.endswith(originals[0].text)
                    and all((u.text, u.speaker) == (r.text, r.speaker)
                            for u, r in zip(originals[1:], tail[1:]))):
                return {raw_pos[str(r.id)]: u for u, r in zip(originals, tail)}
    if (len(originals) == len(window_candidates) and all(str(c.id) in cand_pos for c in window_candidates)
            and all((u.text, u.speaker) == (c.text, c.speaker) for u, c in zip(originals, window_candidates))):
        return {cand_pos[str(c.id)]: u for u, c in zip(originals, window_candidates)}
    return None


def _apply_structured_alignment(original, aligned, original_unit, candidate_unit):
    identifier = aligned.id if aligned.id != original.id else OpaqueId.mint(IdKind.RECORD)
    updated = replace(
        aligned,
        id=identifier,
        speaker=original.speaker,
        references=tuple(dict.fromkeys((*original.references, *aligned.references))),
    )
    unit = {
        **candidate_unit,
        **{key: original_unit[key] for key in (
            "fragment_indices", "provider_span_input_seconds", "text_timing_basis",
            "verbatim_fragments", "segment_index",
        ) if key in original_unit and candidate_unit.get(key) is None},
        **{key: original_unit[key] for key in ("speaker_scope", "speaker_id") if key in original_unit},
        "source_utterance_id": str(original.id),
    }
    return updated, unit


def _original_overlap(boundary):
    if not isinstance(boundary, dict):
        return None
    prior = boundary.get("source_overlap")
    if isinstance(prior, dict) and prior.get("normalized_units"):
        return dict(prior)
    if boundary.get("merged") and boundary.get("normalized_units"):
        return {
            key: list(boundary[key]) if key == "normalized_units" else boundary[key]
            for key in (
                "owner", "language", "normalized_units", "left_trailing_units",
                "right_leading_units", "left_tail", "removed_right_prefix",
                "right_prefix_characters",
            )
            if key in boundary
        }
    return None


def _window_lineage_tokens(entries, *, verbatim, language):
    sep = "" if verbatim else " "
    parts, spans, cursor = [], [], 0
    for seg_index, (pieces, joiner) in enumerate(entries):
        if seg_index and sep:
            parts.append(sep)
            cursor += len(sep)
        for piece_index, (piece, kept) in enumerate(pieces):
            if piece_index and joiner:
                parts.append(joiner)
                cursor += len(joiner)
            start = cursor
            parts.append(piece)
            cursor += len(piece)
            spans.append((start, cursor, kept))
    text = "".join(parts)
    result, span_index = [], 0
    for unit, tok_start, tok_end in overlap_tokens(text, language):
        while span_index < len(spans) and spans[span_index][1] <= tok_start:
            span_index += 1
        kept = True
        idx = span_index
        while idx < len(spans) and spans[idx][0] < tok_end:
            if not spans[idx][2]:
                kept = False
                break
            idx += 1
        result.append((unit, kept))
    return result


def _tail_matches_phrase(tokens, phrase, trailing):
    end = len(tokens) - trailing
    start = end - len(phrase)
    if start < 0 or tokens[start:end] != phrase:
        return None
    return start, end


def _unique_subsequence_at(haystack, needle, index):
    width = len(needle)
    if width == 0 or index < 0 or index + width > len(haystack) or haystack[index:index + width] != needle:
        return False
    return not any(
        pos != index and haystack[pos:pos + width] == needle
        for pos in range(len(haystack) - width + 1)
    )


def _source_left_retained_units(origin, prior, *, source_tokens, raw_tokens, ref_start, ref_end, phrase, trailing):
    size = len(phrase)
    recorded = prior.get("retained_left_units") if isinstance(prior, dict) else None
    if type(recorded) is int and 0 <= recorded <= size:
        return recorded
    if not source_tokens:
        return 0
    if source_tokens == raw_tokens:
        return size
    for count in range(size, -1, -1):
        if source_tokens == raw_tokens[:ref_start + count]:
            return count
    if (isinstance(prior, dict) and prior.get("merged")
            and prior.get("owner") == origin.get("owner")
            and prior.get("normalized_units") == phrase
            and _tail_matches_phrase(source_tokens, phrase, trailing) is not None
            and len(source_tokens) <= len(raw_tokens)
            and raw_tokens[len(raw_tokens) - len(source_tokens):] == source_tokens):
        return size
    if len(source_tokens) >= size + trailing:
        if _unique_subsequence_at(raw_tokens, source_tokens, len(raw_tokens) - len(source_tokens)):
            return size
    if trailing and len(source_tokens) >= size:
        if _unique_subsequence_at(raw_tokens, source_tokens, ref_end - len(source_tokens)):
            return size
    return None


def _source_right_retained_left_units(prior, *, source_tokens, raw_tokens, leading, phrase):
    size = len(phrase)
    recorded = prior.get("retained_left_units") if isinstance(prior, dict) else None
    if type(recorded) is int and 0 <= recorded <= size:
        return recorded
    if not source_tokens:
        return size
    for count in range(size, -1, -1):
        if source_tokens == raw_tokens[leading + count:]:
            return count
    if source_tokens == raw_tokens:
        return 0
    for count in range(size, -1, -1):
        if _unique_subsequence_at(raw_tokens, source_tokens, leading + count):
            return count
    if leading and _unique_subsequence_at(raw_tokens, source_tokens, 0):
        return 0
    return None


def _left_retained_units(origin, prior, *, left_source, left_raw, left_merged, in_windows,
                         preserved_source_texts, candidate_entries, verbatim, language):
    phrase = origin.get("normalized_units")
    if not phrase:
        return None
    size = len(phrase)
    trailing = origin.get("left_trailing_units", 0)
    if type(trailing) is not int or trailing < 0:
        return None
    boundary_language = origin.get("language") if "language" in origin else language
    sep = "" if verbatim else " "
    raw_tokens = [unit for unit, _, _ in overlap_tokens(sep.join(u.text for u in left_raw), boundary_language)]
    ref_span = _tail_matches_phrase(raw_tokens, phrase, trailing)
    if ref_span is None:
        return None
    ref_start, ref_end = ref_span
    source_tokens = [unit for unit, _, _ in overlap_tokens(sep.join(u.text for u in left_source), boundary_language)]
    if not in_windows or preserved_source_texts:
        return _source_left_retained_units(
            origin, prior, source_tokens=source_tokens, raw_tokens=raw_tokens,
            ref_start=ref_start, ref_end=ref_end, phrase=phrase, trailing=trailing,
        )
    if candidate_entries:
        lineage = _window_lineage_tokens(candidate_entries, verbatim=verbatim, language=boundary_language)
        cand_tokens = [unit for unit, _ in lineage]
        cand_kept = [kept for _, kept in lineage]
        cand_span = _tail_matches_phrase(cand_tokens, phrase, trailing)
        if cand_span is None:
            return None
        cand_start, cand_end = cand_span
        cand_prefix = "".join(cand_tokens[:cand_start])
        cand_suffix = "".join(cand_tokens[cand_end:])
        references = [(raw_tokens, ref_span)]
        recorded = prior.get("retained_left_units") if isinstance(prior, dict) else None
        if (not (type(recorded) is int and recorded < size)
                and (src_span := _tail_matches_phrase(source_tokens, phrase, trailing)) is not None
                and _unique_subsequence_at(raw_tokens, source_tokens, len(raw_tokens) - len(source_tokens))):
            references.append((source_tokens, src_span))
        if not any(
            cand_prefix == "".join(toks[:s]) and cand_suffix == "".join(toks[e:])
            for toks, (s, e) in references
        ):
            return None
        kept_vec = cand_kept[cand_start:cand_end]
        retained = 0
        while retained < size and kept_vec[retained]:
            retained += 1
        if any(kept_vec[retained:]):
            return "unsafe"
        if retained < size and any(cand_kept[cand_end:]):
            return "unsafe"
        return retained
    merged_tokens = [unit for unit, _, _ in overlap_tokens(sep.join(u.text for u in left_merged), boundary_language)]
    if not merged_tokens:
        return 0
    merged_span = _tail_matches_phrase(merged_tokens, phrase, trailing)
    if merged_span is not None:
        ms, me = merged_span
        if ("".join(merged_tokens[:ms]) == "".join(raw_tokens[:ref_start])
                and "".join(merged_tokens[me:]) == "".join(raw_tokens[ref_end:])):
            return size
    for count in range(size, -1, -1):
        if merged_tokens == raw_tokens[:ref_start + count]:
            return count
    return "unsafe"


def _right_retained_left_units(origin, prior, *, right_source, right_raw, right_merged, in_windows,
                               preserved_source_texts, candidate_entries, verbatim, language):
    phrase = origin.get("normalized_units")
    if not phrase:
        return None
    size = len(phrase)
    leading = origin.get("right_leading_units", 0)
    if type(leading) is not int or leading < 0:
        return None
    boundary_language = origin.get("language") if "language" in origin else language
    sep = "" if verbatim else " "
    raw_tokens = [unit for unit, _, _ in overlap_tokens(sep.join(u.text for u in right_raw), boundary_language)]
    if len(raw_tokens) < leading + size or raw_tokens[leading:leading + size] != phrase:
        return None
    source_tokens = [unit for unit, _, _ in overlap_tokens(sep.join(u.text for u in right_source), boundary_language)]
    if not in_windows or preserved_source_texts:
        return _source_right_retained_left_units(
            prior, source_tokens=source_tokens, raw_tokens=raw_tokens,
            leading=leading, phrase=phrase,
        )
    if candidate_entries:
        lineage = _window_lineage_tokens(candidate_entries, verbatim=verbatim, language=boundary_language)
        cand_tokens = [unit for unit, _ in lineage]
        cand_kept = [kept for _, kept in lineage]
        if len(cand_tokens) < leading + size or cand_tokens[leading:leading + size] != phrase:
            return None
        if ("".join(cand_tokens[:leading]) != "".join(raw_tokens[:leading])
                or "".join(cand_tokens[leading + size:]) != "".join(raw_tokens[leading + size:])):
            return None
        kept_vec = cand_kept[leading:leading + size]
        dropped = 0
        while dropped < size and not kept_vec[dropped]:
            dropped += 1
        if not all(kept_vec[dropped:]):
            return "unsafe"
        if dropped > 0 and any(cand_kept[:leading]):
            return "unsafe"
        return dropped
    merged_tokens = [unit for unit, _, _ in overlap_tokens(sep.join(u.text for u in right_merged), boundary_language)]
    if not merged_tokens:
        return size
    for count in range(size, -1, -1):
        if merged_tokens == raw_tokens[leading + count:]:
            return count
    if merged_tokens == raw_tokens:
        return 0
    return "unsafe"


def _slice_window_utterances(utterances, *, prefix_cut, suffix_cut, verbatim):
    sep_len = 0 if verbatim else 1
    start = prefix_cut or 0
    end = None if suffix_cut is None else suffix_cut
    result, pos = [], 0
    for index, utterance in enumerate(utterances):
        u_start = pos
        u_end = u_start + len(utterance.text)
        pos = u_end + (sep_len if index + 1 < len(utterances) else 0)
        if not utterance.text.strip():
            # A prefix consumes leading separators too. A zero-width
            # trailing observation still owns its empty-output review.
            if (u_end > start or u_start >= start) and (
                    end is None or u_start < end or not utterance.text):
                result.append(utterance)
            continue
        clip_start = max(start, u_start) - u_start
        clip_end = (u_end if end is None else min(end, u_end)) - u_start
        if clip_start >= clip_end:
            continue
        text = utterance.text[clip_start:clip_end]
        if not verbatim and end is not None and end <= u_end:
            text = text.rstrip()
        if not text.strip():
            continue
        result.append(utterance if text == utterance.text else replace(utterance, text=text))
    return tuple(result)


def _utterance_signature(utterances):
    return tuple((u.text, u.speaker, u.start, u.end, u.timing_origin, u.words) for u in utterances)


def _slice_prefix_owned(utterances, *, prefix_cut, verbatim):
    cut = prefix_cut or 0
    if not cut:
        return tuple(utterances)
    owned = []
    for utterance in utterances:
        if cut:
            next_cut = max(0, cut - len(utterance.text) - (not verbatim))
            text = utterance.text[min(cut, len(utterance.text)):]
            cut = next_cut
            if not text.strip():
                continue
            utterance = utterance if text == utterance.text else replace(utterance, text=text)
        owned.append(utterance)
    return tuple(owned)


def _prior_window_cuts(raw_utts, *, left_prior, right_prior, verbatim, language):
    raw_text = ("" if verbatim else " ").join(u.text for u in raw_utts)
    prior_prefix = 0
    if isinstance(left_prior, dict) and left_prior.get("merged") and left_prior.get("owner") == left_prior["left"]:
        chars = left_prior.get("right_prefix_characters")
        removed = left_prior.get("removed_right_prefix")
        if type(chars) is int and 0 <= chars <= len(raw_text):
            prior_prefix = chars
        elif isinstance(removed, str) and raw_text.startswith(removed):
            prior_prefix = len(removed)
        else:
            phrase = left_prior.get("normalized_units")
            leading = left_prior.get("right_leading_units", 0)
            boundary_language = left_prior.get("language") if "language" in left_prior else language
            if isinstance(phrase, list) and phrase and type(leading) is int and leading >= 0:
                head = overlap_tokens(raw_text, boundary_language)
                if (len(head) >= leading + len(phrase)
                        and [t[0] for t in head[leading:leading + len(phrase)]] == phrase):
                    prior_prefix = head[leading + len(phrase)][1] if len(head) > leading + len(phrase) else len(raw_text)
                else:
                    return None
            else:
                return None
    prior_suffix = None
    if isinstance(right_prior, dict) and right_prior.get("merged") and right_prior.get("owner") == right_prior["right"]:
        chars = right_prior.get("left_suffix_characters")
        removed = right_prior.get("removed_left_suffix")
        if type(chars) is int and 0 <= chars <= len(raw_text):
            prior_suffix = len(raw_text) - chars
        elif isinstance(removed, str) and raw_text.endswith(removed):
            prior_suffix = len(raw_text) - len(removed)
        else:
            phrase = right_prior.get("normalized_units")
            trailing = right_prior.get("left_trailing_units", 0)
            boundary_language = right_prior.get("language") if "language" in right_prior else language
            if isinstance(phrase, list) and phrase and type(trailing) is int and trailing >= 0:
                tail = overlap_tokens(raw_text, boundary_language)
                span = _tail_matches_phrase([t[0] for t in tail], phrase, trailing)
                if span is not None:
                    prior_suffix = tail[span[0]][1]
                else:
                    return None
            else:
                return None
    return prior_prefix, prior_suffix


def _unit_metadata_agrees(orig_unit, raw_unit):
    o_seg, r_seg = orig_unit.get("segment_index"), raw_unit.get("segment_index")
    if type(o_seg) is int and type(r_seg) is int and o_seg != r_seg:
        return False
    o_frags, r_frags = orig_unit.get("fragment_indices"), raw_unit.get("fragment_indices")
    if o_frags and r_frags and list(o_frags) != list(r_frags):
        return False
    return True


def _slice_compatible(originals, raw_utts, raw_indices, *, allow_prefix_trim=True, allow_suffix_trim=True):
    if not originals:
        return True
    if raw_indices != sorted(set(raw_indices)):
        return False
    selected = set(raw_indices)
    for idx in range(raw_indices[0] + 1, raw_indices[-1]):
        if idx not in selected and raw_utts[idx].text.strip():
            return False
    nonblank = [idx for idx, orig in enumerate(originals) if orig.text.strip()]
    first_nonblank = nonblank[0] if nonblank else None
    last_nonblank = nonblank[-1] if nonblank else None
    for j, (orig, raw_idx) in enumerate(zip(originals, raw_indices)):
        raw = raw_utts[raw_idx]
        if (orig.speaker, orig.start, orig.end, orig.timing_origin, orig.words) != (
            raw.speaker, raw.start, raw.end, raw.timing_origin, raw.words
        ):
            return False
        if orig.text == raw.text:
            continue
        if j == first_nonblank == last_nonblank:
            if not orig.text.strip():
                return False
            if allow_prefix_trim and allow_suffix_trim:
                if orig.text not in raw.text:
                    return False
            elif allow_prefix_trim:
                if not raw.text.endswith(orig.text):
                    return False
            elif allow_suffix_trim:
                if not raw.text.startswith(orig.text):
                    return False
            else:
                return False
        elif j == first_nonblank:
            if not (allow_prefix_trim and orig.text.strip() and raw.text.endswith(orig.text)):
                return False
        elif j == last_nonblank:
            if not (allow_suffix_trim and orig.text.strip() and raw.text.startswith(orig.text)):
                return False
        else:
            return False
    return True


def _match_source_rows(originals, raw_utts, raw_index_by_id, *,
                       original_units, raw_units, source_pos, raw_pos,
                       left_prior, right_prior, language):
    if not raw_utts or len(raw_index_by_id) != len(raw_utts):
        return None
    if not originals:
        return {}
    allow_prefix_trim = (
        left_prior is None or not isinstance(left_prior, dict)
        or (bool(left_prior.get("merged")) and left_prior.get("owner") == left_prior["left"])
    )
    allow_suffix_trim = (
        right_prior is None or not isinstance(right_prior, dict)
        or (bool(right_prior.get("merged")) and right_prior.get("owner") == right_prior["right"])
    )
    if all(orig.id in raw_index_by_id for orig in originals):
        indices = [raw_index_by_id[orig.id] for orig in originals]
        if _slice_compatible(originals, raw_utts, indices,
                             allow_prefix_trim=allow_prefix_trim, allow_suffix_trim=allow_suffix_trim):
            return {idx: orig for idx, orig in zip(indices, originals)}
    verbatim = any(
        raw_units.get(str(u.id), {}).get("verbatim_fragments") for u in raw_utts
    ) or any(
        original_units.get(str(u.id), {}).get("verbatim_fragments") for u in originals
    )
    cuts = _prior_window_cuts(
        raw_utts, left_prior=left_prior, right_prior=right_prior,
        verbatim=verbatim, language=language,
    )
    if cuts is not None:
        prior_prefix, prior_suffix = cuts
        replayed_slice = _slice_window_utterances(
            raw_utts, prefix_cut=prior_prefix, suffix_cut=prior_suffix, verbatim=verbatim,
        )
        candidates = [replayed_slice]
        if prior_prefix:
            suffix_only = (
                _slice_window_utterances(raw_utts, prefix_cut=0, suffix_cut=prior_suffix, verbatim=verbatim)
                if prior_suffix is not None else raw_utts
            )
            replayed_owned = _slice_prefix_owned(suffix_only, prefix_cut=prior_prefix, verbatim=verbatim)
            if replayed_owned != replayed_slice:
                candidates.append(replayed_owned)
        for replayed in candidates:
            if _utterance_signature(replayed) == _utterance_signature(originals):
                indices = [raw_index_by_id[item.id] for item in replayed]
                if all(_unit_metadata_agrees(original_units.get(str(orig.id), {}),
                                             raw_units.get(str(raw_utts[idx].id), {}))
                       for orig, idx in zip(originals, indices)):
                    return {idx: orig for idx, orig in zip(indices, originals)}

    def _frag_key(unit):
        frags = unit.get("fragment_indices")
        if isinstance(frags, (list, tuple)) and frags and all(type(x) is int for x in frags):
            return tuple(frags)
        return None

    def _seg_key(unit):
        value = unit.get("segment_index")
        return value if type(value) is int else None

    key_extractors = (
        (lambda u: source_pos.get(str(u.id)), lambda r: raw_pos.get(str(r.id))),
        (lambda u: _seg_key(original_units.get(str(u.id), {})), lambda r: _seg_key(raw_units.get(str(r.id), {}))),
        (lambda u: _frag_key(original_units.get(str(u.id), {})), lambda r: _frag_key(raw_units.get(str(r.id), {}))),
    )
    for orig_key, raw_key in key_extractors:
        raw_keys = [raw_key(r) for r in raw_utts]
        orig_keys = [orig_key(u) for u in originals]
        if any(k is None for k in raw_keys) or any(k is None for k in orig_keys):
            continue
        if len(set(raw_keys)) != len(raw_keys) or len(set(orig_keys)) != len(orig_keys):
            continue
        raw_key_to_idx = {key: idx for idx, key in enumerate(raw_keys)}
        if not all(key in raw_key_to_idx for key in orig_keys):
            continue
        indices = [raw_key_to_idx[key] for key in orig_keys]
        if (_slice_compatible(originals, raw_utts, indices,
                              allow_prefix_trim=allow_prefix_trim, allow_suffix_trim=allow_suffix_trim)
                and all(_unit_metadata_agrees(original_units.get(str(orig.id), {}),
                                              raw_units.get(str(raw_utts[idx].id), {}))
                        for orig, idx in zip(originals, indices))):
            return {idx: orig for idx, orig in zip(indices, originals)}
    return None


def _reconcile_overlap_boundaries(plan, *, prior_boundaries, windows, chunk_only_windows,
                                  source_by_window, raw_by_window, contributed_by_window,
                                  original_units, raw_units, preserved_source_windows,
                                  candidate_ownership, language):
    prior_by_pair = {
        (b["left"], b["right"]): b
        for b in prior_boundaries
        if isinstance(b, dict) and "left" in b and "right" in b
    }
    prefix_cuts, suffix_cuts, reconciled, origins, unsafe_windows = {}, {}, {}, {}, set()
    preserved_chunk_only, preserved_boundaries, cut_owners = set(), {}, {}

    def _raw_text(window_id):
        raw_utts = raw_by_window.get(window_id, ())
        verbatim = any(
            raw_units.get(str(u.id), {}).get("verbatim_fragments") for u in raw_utts
        ) or any(
            original_units.get(str(u.id), {}).get("verbatim_fragments") for u in source_by_window.get(window_id, ())
        )
        return raw_utts, verbatim, ("" if verbatim else " ").join(u.text for u in raw_utts)

    def _handle_unproven(timed_id, chunk_only_id, pair, prior, origin):
        if timed_id in windows:
            unsafe_windows.add(timed_id)
        else:
            preserved_chunk_only.add(chunk_only_id)
            preserved_boundaries[pair] = (
                prior if "source_overlap" in prior else {**prior, "source_overlap": origin}
            )

    def _reject_or_preserve(window_id):
        owners = cut_owners.get(window_id)
        if owners:
            unsafe_windows.update(owners)
        else:
            preserved_chunk_only.add(window_id)

    for left, right in zip(plan.chunks, plan.chunks[1:]):
        pair = (left.id, right.id)
        prior = prior_by_pair.get(pair)
        origin = _original_overlap(prior)
        if origin is None:
            continue
        origins[pair] = origin
        left_chunk_only = left.id in chunk_only_windows
        right_chunk_only = right.id in chunk_only_windows
        if left_chunk_only and right_chunk_only:
            continue
        shared = max(0, min(left.input_end, right.input_end) - max(left.input_start, right.input_start))
        if not left_chunk_only and not right_chunk_only:
            continue
        phrase = origin["normalized_units"]
        size = len(phrase)
        trailing = origin.get("left_trailing_units", 0)
        leading = origin.get("right_leading_units", 0)
        boundary_language = origin.get("language") if "language" in origin else language
        left_raw, left_verbatim, left_raw_text = _raw_text(left.id)
        right_raw, right_verbatim, right_raw_text = _raw_text(right.id)
        if not left_chunk_only and right_chunk_only:
            left_merged = contributed_by_window.get(left.id, ()) if left.id in windows else source_by_window.get(left.id, ())
            retained = _left_retained_units(
                origin, prior,
                left_source=source_by_window.get(left.id, ()),
                left_raw=left_raw,
                left_merged=left_merged,
                in_windows=left.id in windows,
                preserved_source_texts=left.id in preserved_source_windows,
                candidate_entries=candidate_ownership.get(left.id, ()),
                verbatim=left_verbatim,
                language=language,
            )
            if retained == "unsafe" or retained is None:
                _handle_unproven(left.id, right.id, pair, prior, origin)
                continue
            head = overlap_tokens(right_raw_text, boundary_language)
            if len(head) < leading + size or [t[0] for t in head[leading:leading + size]] != phrase:
                _handle_unproven(left.id, right.id, pair, prior, origin)
                continue
            if retained == 0:
                reconciled[pair] = {
                    "left": left.id, "right": right.id, "rule": RULE,
                    "shared_input_seconds": shared, "merged": False,
                    "reason": "missing-incomplete-or-timed-output",
                    "retained_left_units": 0, "source_overlap": origin,
                }
            else:
                if len(head) <= leading + retained:
                    _handle_unproven(left.id, right.id, pair, prior, origin)
                    continue
                cut = head[leading + retained][1]
                if not right_raw_text[cut:].strip():
                    _handle_unproven(left.id, right.id, pair, prior, origin)
                    continue
                prefix_cuts[right.id] = cut
                if left.id in windows:
                    cut_owners.setdefault(right.id, set()).add(left.id)
                reconciled[pair] = {
                    "left": left.id, "right": right.id, "rule": RULE,
                    "shared_input_seconds": shared, "merged": True,
                    "reason": "bounded-local-alignment" if retained == size else "partial-timed-overlap",
                    "owner": left.id, "language": boundary_language,
                    "matched_units": retained,
                    "left_trailing_units": trailing if retained == size else 0,
                    "right_leading_units": leading,
                    "normalized_units": list(phrase[:retained]),
                    "removed_right_prefix": right_raw_text[:cut],
                    "right_prefix_characters": cut,
                    "retained_left_units": retained,
                    "source_overlap": origin,
                }
        elif left_chunk_only and not right_chunk_only:
            right_merged = contributed_by_window.get(right.id, ()) if right.id in windows else source_by_window.get(right.id, ())
            retained_left = _right_retained_left_units(
                origin, prior,
                right_source=source_by_window.get(right.id, ()),
                right_raw=right_raw,
                right_merged=right_merged,
                in_windows=right.id in windows,
                preserved_source_texts=right.id in preserved_source_windows,
                candidate_entries=candidate_ownership.get(right.id, ()),
                verbatim=right_verbatim,
                language=language,
            )
            if retained_left == "unsafe" or retained_left is None:
                _handle_unproven(right.id, left.id, pair, prior, origin)
                continue
            tail = overlap_tokens(left_raw_text, boundary_language)
            tail_units = [t[0] for t in tail]
            span = _tail_matches_phrase(tail_units, phrase, trailing)
            if span is None:
                _handle_unproven(right.id, left.id, pair, prior, origin)
                continue
            left_start, _ = span
            if retained_left == size:
                reconciled[pair] = {
                    "left": left.id, "right": right.id, "rule": RULE,
                    "shared_input_seconds": shared, "merged": False,
                    "reason": "missing-incomplete-or-timed-output",
                    "retained_left_units": size, "source_overlap": origin,
                }
            else:
                cut_end = tail[left_start + retained_left][1]
                if not left_raw_text[:cut_end].strip():
                    _handle_unproven(right.id, left.id, pair, prior, origin)
                    continue
                suffix_cuts[left.id] = cut_end
                if right.id in windows:
                    cut_owners.setdefault(left.id, set()).add(right.id)
                reconciled[pair] = {
                    "left": left.id, "right": right.id, "rule": RULE,
                    "shared_input_seconds": shared, "merged": True,
                    "reason": "partial-timed-overlap",
                    "owner": right.id, "language": boundary_language,
                    "matched_units": size - retained_left,
                    "left_trailing_units": trailing,
                    "right_leading_units": leading if retained_left == 0 else 0,
                    "normalized_units": list(phrase[retained_left:]),
                    "removed_left_suffix": left_raw_text[cut_end:],
                    "left_suffix_characters": len(left_raw_text) - cut_end,
                    "retained_left_units": retained_left,
                    "source_overlap": origin,
                }
    # Ensure simultaneous prefix + suffix cuts on the same chunk-only window leave nonempty text.
    for window in set(prefix_cuts) & set(suffix_cuts):
        _, _, raw_text = _raw_text(window)
        if prefix_cuts[window] >= suffix_cuts[window] or not raw_text[prefix_cuts[window]:suffix_cuts[window]].strip():
            _reject_or_preserve(window)
    # Ensure a mixed-boundary cut does not collide with an adjacent coarse chunk-only cut.
    for left, right in zip(plan.chunks, plan.chunks[1:]):
        pair = (left.id, right.id)
        origin = origins.get(pair)
        if origin is None or left.id not in chunk_only_windows or right.id not in chunk_only_windows:
            continue
        if right.id in suffix_cuts:
            prior_prefix = origin.get("right_prefix_characters")
            if type(prior_prefix) is int:
                _, _, right_text = _raw_text(right.id)
                boundary_language = origin.get("language") if "language" in origin else language
                remaining = right_text[prior_prefix:suffix_cuts[right.id]]
                if (prior_prefix >= suffix_cuts[right.id] or not remaining.strip()
                        or not overlap_tokens(remaining, boundary_language)):
                    _reject_or_preserve(right.id)
        if left.id in prefix_cuts:
            _, _, left_text = _raw_text(left.id)
            boundary_language = origin.get("language") if "language" in origin else language
            rem_tokens = [t[0] for t in overlap_tokens(left_text[prefix_cuts[left.id]:], boundary_language)]
            span = _tail_matches_phrase(rem_tokens, origin["normalized_units"], origin.get("left_trailing_units", 0))
            if span is None or span[0] == 0:
                _reject_or_preserve(left.id)
    if preserved_chunk_only:
        changed = True
        while changed:
            changed = False
            for left, right in zip(plan.chunks, plan.chunks[1:]):
                pair = (left.id, right.id)
                if pair not in origins:
                    continue
                if left.id in chunk_only_windows and right.id in chunk_only_windows:
                    if left.id in preserved_chunk_only and right.id not in preserved_chunk_only:
                        preserved_chunk_only.add(right.id)
                        changed = True
                    elif right.id in preserved_chunk_only and left.id not in preserved_chunk_only:
                        preserved_chunk_only.add(left.id)
                        changed = True
        for left, right in zip(plan.chunks, plan.chunks[1:]):
            pair = (left.id, right.id)
            if pair in origins:
                if left.id in preserved_chunk_only and right.id in windows:
                    unsafe_windows.add(right.id)
                if right.id in preserved_chunk_only and left.id in windows:
                    unsafe_windows.add(left.id)
            if left.id in preserved_chunk_only or right.id in preserved_chunk_only:
                prior = prior_by_pair.get(pair)
                if prior is not None and (
                    pair in origins or (
                        left.id in chunk_only_windows and right.id in chunk_only_windows
                        and left.id not in prefix_cuts and right.id not in suffix_cuts
                    )
                ):
                    preserved_boundaries[pair] = (
                        prior if (pair not in origins or "source_overlap" in prior)
                        else {**prior, "source_overlap": origins[pair]}
                    )
                reconciled.pop(pair, None)
                if left.id in preserved_chunk_only:
                    prefix_cuts.pop(left.id, None)
                    suffix_cuts.pop(left.id, None)
                if right.id in preserved_chunk_only:
                    prefix_cuts.pop(right.id, None)
                    suffix_cuts.pop(right.id, None)
    return prefix_cuts, suffix_cuts, reconciled, origins, unsafe_windows, preserved_chunk_only, preserved_boundaries


def _corrected_windows(options, corrected_ids):
    """Keep selected text and its connected cuts when raw offsets cannot be reapplied."""
    units = options.get("source_units", {})
    protected = {units[uid]["window"] for uid in corrected_ids if uid in units}
    if not protected:
        return protected
    neighbors = {}
    for edge in (options.get("chunk_text_overlap") or {}).get("boundaries") or ():
        if not isinstance(edge, dict) or not edge.get("merged"):
            continue
        left, right = edge.get("left"), edge.get("right")
        if isinstance(left, str) and isinstance(right, str):
            neighbors.setdefault(left, []).append(right)
            neighbors.setdefault(right, []).append(left)
    pending = list(protected)
    while pending:
        for adjacent in neighbors.get(pending.pop(), ()):
            if adjacent not in protected:
                protected.add(adjacent)
                pending.append(adjacent)
    return protected


def merge_timing(source: Projection, candidate: Projection, *, aligned_windows=(), corrected_ids=(),
                 raw_source: Projection | None = None, plan: ChunkPlan | None = None,
                 language: str | None = None) -> Projection:
    original_units = source.header.options.get("source_units", {})
    candidate_units = candidate.header.options.get("source_units", {})
    raw_units = dict(raw_source.header.options.get("source_units", {})) if raw_source else {}
    windows = set(aligned_windows) | {candidate_units[str(u.id)]["window"] for u in candidate.utterances
               if u.timing_origin is TimingOrigin.ALIGNED and str(u.id) in candidate_units}
    protected = _corrected_windows(source.header.options, corrected_ids)
    windows -= protected
    structured = set(candidate.structured_windows)
    source_pos = dict(source.segment_positions)
    raw_pos = dict(raw_source.segment_positions) if raw_source else {}
    cand_pos = dict(candidate.segment_positions)
    by_window = {}
    for aligned in candidate.utterances:
        window = candidate_units.get(str(aligned.id), {}).get("window")
        if window in windows:
            by_window.setdefault(window, []).append(aligned)
    for window in list(windows):
        if window in structured and window not in by_window:
            windows.discard(window)
    contributed, remap, flags, source_units, preserved_source_windows = [], {}, [], dict(candidate_units), set()
    for window, window_candidates in by_window.items():
        originals = [u for u in source.utterances if original_units.get(str(u.id), {}).get("window") == window]
        if window in structured and all(str(c.id) in cand_pos for c in window_candidates):
            raw_originals = ([u for u in raw_source.utterances if raw_units.get(str(u.id), {}).get("window") == window]
                             if raw_source else ())
            originals_by_pos = _source_positions(
                originals, raw_originals, window_candidates, source_pos, raw_pos, cand_pos,
            )
            if originals_by_pos is None:
                windows.discard(window)
                refs = tuple(dict.fromkeys(ref for c in window_candidates for ref in c.references))
                flags.extend(ReviewFlag(OpaqueId.mint(IdKind.RECORD), u.id, PRODUCER,
                    "alignment-text-mapping-unavailable: aligned units cannot establish source row correspondence",
                    refs) for u in originals)
                continue
            candidates_by_pos = {cand_pos[str(c.id)]: c for c in window_candidates}
            window_updates, window_contributed = False, []
            for pos in sorted(originals_by_pos):
                old = originals_by_pos[pos]
                aligned = candidates_by_pos.get(pos)
                if (aligned is not None and aligned.timing_origin is TimingOrigin.ALIGNED
                        and aligned.text == old.text):
                    updated, unit = _apply_structured_alignment(
                        old, aligned, original_units[str(old.id)], candidate_units[str(aligned.id)],
                    )
                    window_contributed.append(updated)
                    remap[old.id] = [updated.id]
                    remap[aligned.id] = [updated.id]
                    source_units[str(updated.id)] = unit
                    window_updates = True
                else:
                    window_contributed.append(old)
                    source_units[str(old.id)] = original_units[str(old.id)]
            if window_updates:
                contributed.extend(window_contributed)
                preserved_source_windows.add(window)
            else:
                windows.discard(window)
            continue
        speakers = {u.speaker for u in originals}
        for aligned in window_candidates:
            if window not in windows:
                break
            if len(speakers) > 1:
                groups = _speaker_units(originals, aligned)
                if groups is None:
                    windows.discard(window)
                    flags.extend(ReviewFlag(OpaqueId.mint(IdKind.RECORD), u.id, PRODUCER,
                        "alignment-text-mapping-unavailable: aligned units cannot establish speaker text ownership",
                        aligned.references) for u in originals)
                    continue
                contributed.extend(groups)
                if len(window_candidates) == 1:
                    preserved_source_windows.add(window)
                remap[aligned.id] = [u.id for u in groups]
                for old, new in zip(originals, groups):
                    remap[old.id] = [new.id]
                    source_units[str(new.id)] = {**candidate_units[str(aligned.id)],
                        **{key: original_units[str(old.id)][key] for key in ("speaker_scope", "speaker_id")
                           if key in original_units[str(old.id)]}, "source_utterance_id": str(old.id)}
            else:
                speaker = next(iter(speakers), aligned.speaker)
                contributed.append(replace(aligned, speaker=speaker))
                scope = next((original_units[str(u.id)] for u in originals
                              if original_units[str(u.id)].get("speaker_scope") == "chunk-local"), {})
                source_units[str(aligned.id)] = {**candidate_units[str(aligned.id)],
                    **{key: scope[key] for key in ("speaker_scope", "speaker_id") if key in scope},
                    "source_utterance_ids": [str(u.id) for u in originals]}
    if not windows:
        return replace(source, flags=_dedupe_flags((*source.flags, *flags)),
                       header=replace(candidate.header, options=source.header.options))
    contributed = tuple(u for u in contributed
                        if source_units.get(str(u.id), raw_units.get(str(u.id), {})).get("window") in windows)
    source_by_window, raw_by_window = {}, {}
    for item in source.utterances:
        source_by_window.setdefault(original_units.get(str(item.id), {}).get("window"), []).append(item)
    if raw_source is not None:
        for item in raw_source.utterances:
            raw_by_window.setdefault(raw_units.get(str(item.id), {}).get("window"), []).append(item)
    source_chunk_only = {
        original_units[str(u.id)]["window"] for u in source.utterances
        if u.timing_origin is TimingOrigin.CHUNK_ONLY
    } - {
        original_units[str(u.id)]["window"] for u in source.utterances
        if u.timing_origin is not TimingOrigin.CHUNK_ONLY
    }
    prior_boundaries = (source.header.options.get("chunk_text_overlap") or {}).get("boundaries") or ()
    prior_by_pair = {
        (b["left"], b["right"]): b
        for b in prior_boundaries
        if isinstance(b, dict) and "left" in b and "right" in b
    }
    prefix_cuts, suffix_cuts, reconciled_boundaries, boundary_origins = {}, {}, {}, {}
    preserved_chunk_only, preserved_boundaries = set(), {}
    if raw_source is not None and plan is not None and prior_boundaries:
        candidate_ownership = dict(candidate.window_ownership)
        completed = set(raw_source.completed_windows)
        while True:
            contributed_by_window = {}
            for item in contributed:
                window = source_units.get(str(item.id), raw_units.get(str(item.id), {})).get("window")
                contributed_by_window.setdefault(window, []).append(item)
            chunk_only_windows = {
                w for w in (source_chunk_only - windows)
                if w in completed and raw_by_window.get(w)
                and all(u.timing_origin is TimingOrigin.CHUNK_ONLY and not u.words for u in raw_by_window[w])
            }
            (prefix_cuts, suffix_cuts, reconciled_boundaries, boundary_origins,
             unsafe_windows, preserved_chunk_only, preserved_boundaries) = (
                _reconcile_overlap_boundaries(
                    plan,
                    prior_boundaries=prior_boundaries,
                    windows=windows,
                    chunk_only_windows=chunk_only_windows,
                    source_by_window=source_by_window,
                    raw_by_window=raw_by_window,
                    contributed_by_window=contributed_by_window,
                    original_units=original_units,
                    raw_units=raw_units,
                    preserved_source_windows=preserved_source_windows,
                    candidate_ownership=candidate_ownership,
                    language=language,
                )
            )
            if not unsafe_windows:
                break
            windows -= unsafe_windows
            preserved_source_windows -= unsafe_windows
            contributed = tuple(u for u in contributed
                                if source_units.get(str(u.id), raw_units.get(str(u.id), {})).get("window") in windows)
            if not windows:
                return replace(source, flags=_dedupe_flags((*source.flags, *flags)),
                               header=replace(candidate.header, options=source.header.options))
    # Keep the exact source row IDs and layer references. A new cut would
    # require attributing text from two different suppliers to one row.
    preserved_chunk_only.update(protected)
    preserved_boundaries.update({pair: edge for pair, edge in prior_by_pair.items()
                                 if edge.get("merged") and protected.intersection(pair)})
    restored_windows = (source_chunk_only - windows - preserved_chunk_only) if raw_source is not None else set()
    restored_list = []
    if raw_source is not None:
        for window in dict.fromkeys(raw_units[str(u.id)]["window"] for u in raw_source.utterances):
            if window not in restored_windows:
                continue
            raw_utts = raw_by_window.get(window, ())
            if window in prefix_cuts or window in suffix_cuts:
                verbatim = any(raw_units.get(str(u.id), {}).get("verbatim_fragments") for u in raw_utts)
                sliced = _slice_window_utterances(
                    raw_utts,
                    prefix_cut=prefix_cuts.get(window),
                    suffix_cut=suffix_cuts.get(window),
                    verbatim=verbatim,
                )
            else:
                sliced = tuple(raw_utts)
            restored_list.extend(sliced)
    restored = tuple(restored_list)
    original = tuple(u for u in source.utterances
                     if original_units.get(str(u.id), {}).get("window") not in restored_windows
                     if original_units.get(str(u.id), {}).get("window") not in windows)
    combined = (*original, *restored, *contributed)
    units = {str(u.id): original_units.get(str(u.id), raw_units.get(str(u.id), source_units.get(str(u.id))))
             for u in combined}
    ordered_windows = (
        set(structured)
        | set(source.structured_windows)
        | (set(raw_source.structured_windows) if raw_source else set())
        | {unit["window"] for unit in units.values()
           if unit and unit.get("verbatim_fragments") and unit.get("window")}
    )
    window_anchor, window_rank = {}, {}
    if ordered_windows:
        if plan is not None:
            for index, chunk in enumerate(plan.chunks):
                if chunk.id in ordered_windows:
                    window_anchor[chunk.id] = (
                        plan.clock.offset + chunk.core_start * plan.sample_rate * plan.clock.rate
                    )
                    window_rank[chunk.id] = index
        else:
            for collection, mapping in (
                (source.utterances, original_units),
                (raw_source.utterances if raw_source else (), raw_units),
                (candidate.utterances, candidate_units),
            ):
                for item in collection:
                    window = mapping.get(str(item.id), {}).get("window")
                    if window in ordered_windows and window not in window_rank:
                        window_rank[window] = len(window_rank)
        planned_anchors = set(window_anchor)
        for item in combined:
            window = (units.get(str(item.id)) or {}).get("window")
            if window in ordered_windows and window not in planned_anchors and item.start is not None:
                previous = window_anchor.get(window)
                if previous is None or item.start < previous:
                    window_anchor[window] = item.start

    def _order_key(item):
        if item.start is None:
            return (True, 0, 0)
        window = (units.get(str(item.id)) or {}).get("window")
        if window in ordered_windows:
            return (False, window_anchor.get(window, item.start), window_rank.get(window, 0))
        return (False, item.start, 0)

    utterances = tuple(sorted(combined, key=_order_key))
    boundaries = source.header.options.get("chunk_text_overlap")
    if raw_source is not None and plan is not None:
        utterances, units, boundaries = _owned_text(utterances, units, plan, raw_source.completed_windows, language,
                                                   empty_windows=set(raw_source.empty_windows) - windows,
                                                   excluded_windows=preserved_chunk_only,
                                                   prior_boundaries=prior_by_pair)
        if reconciled_boundaries or boundary_origins or preserved_boundaries:
            merged_boundaries = []
            for item in boundaries["boundaries"]:
                pair = (item["left"], item["right"])
                if pair in preserved_boundaries:
                    merged_boundaries.append(preserved_boundaries[pair])
                elif pair in reconciled_boundaries:
                    merged_boundaries.append(reconciled_boundaries[pair])
                elif (pair in boundary_origins and "source_overlap" not in item
                        and _original_overlap(item) != boundary_origins[pair]):
                    merged_boundaries.append({**item, "source_overlap": boundary_origins[pair]})
                else:
                    merged_boundaries.append(item)
            boundaries = {**boundaries, "boundaries": merged_boundaries}
    b0_windows = {w for pair in boundary_origins for w in pair}
    preserved_ids = set()
    if restored_windows:
        left_boundary, right_boundary = {}, {}
        if plan is not None and prior_by_pair:
            for left, right in zip(plan.chunks, plan.chunks[1:]):
                boundary = prior_by_pair.get((left.id, right.id))
                if boundary is not None:
                    left_boundary[right.id] = right_boundary[left.id] = boundary
        by_final_window = {}
        for item in utterances:
            by_final_window.setdefault(units[str(item.id)]["window"], []).append(item)
        swaps = {}
        for window in list(restored_windows):
            originals = source_by_window.get(window, ())
            replacements = by_final_window.get(window, ())
            raw_utts = raw_by_window.get(window, ())
            raw_index_by_id = {u.id: idx for idx, u in enumerate(raw_utts)}
            orig_by_raw_index = (
                _match_source_rows(
                    originals, raw_utts, raw_index_by_id,
                    original_units=original_units, raw_units=raw_units,
                    source_pos=source_pos, raw_pos=raw_pos,
                    left_prior=left_boundary.get(window), right_prior=right_boundary.get(window), language=language,
                )
                if all(rep.id in raw_index_by_id for rep in replacements)
                else None
            )
            orig_by_id = {u.id: u for u in originals}
            if orig_by_raw_index is not None:
                final_rows, new_window_units, matched_orig_ids = [], {}, set()
                for replacement in replacements:
                    raw_idx = raw_index_by_id[replacement.id]
                    prev_orig = orig_by_raw_index.get(raw_idx)
                    if (window in b0_windows and prev_orig is not None
                            and _utterance_signature((replacement,)) == _utterance_signature((prev_orig,))):
                        final_rows.append(prev_orig)
                        new_window_units[str(prev_orig.id)] = original_units[str(prev_orig.id)]
                        preserved_ids.add(prev_orig.id)
                        matched_orig_ids.add(prev_orig.id)
                    else:
                        unit = units[str(replacement.id)]
                        colliding = orig_by_id.get(replacement.id)
                        if colliding is not None and (
                            colliding is not prev_orig
                            or _utterance_signature((replacement,)) != _utterance_signature((colliding,))
                        ):
                            minted = replace(replacement, id=OpaqueId.mint(IdKind.RECORD))
                            remap[replacement.id] = [minted.id]
                            replacement = minted
                        final_rows.append(replacement)
                        if prev_orig is not None:
                            new_window_units[str(replacement.id)] = {
                                **unit,
                                "source_utterance_ids": [str(prev_orig.id)],
                            }
                            remap[prev_orig.id] = [replacement.id]
                            matched_orig_ids.add(prev_orig.id)
                        else:
                            new_window_units[str(replacement.id)] = {
                                **unit,
                                "source_utterance_ids": [],
                            }
                for orig_item in originals:
                    if orig_item.id not in matched_orig_ids:
                        remap[orig_item.id] = []
                for old_item in replacements:
                    units.pop(str(old_item.id), None)
                units.update(new_window_units)
                if (window in b0_windows and originals and len(final_rows) == len(originals)
                        and all(u.id in preserved_ids for u in final_rows)):
                    restored_windows.discard(window)
                if final_rows != list(replacements):
                    swaps[window] = tuple(final_rows)
            elif (window in b0_windows and originals and replacements
                    and _utterance_signature(replacements) == _utterance_signature(originals)):
                swaps[window] = tuple(originals)
                restored_windows.discard(window)
                for old_item in replacements:
                    units.pop(str(old_item.id), None)
                for src_item in originals:
                    units[str(src_item.id)] = original_units[str(src_item.id)]
                    preserved_ids.add(src_item.id)
            else:
                fresh = []
                for replacement in replacements:
                    prev = orig_by_id.get(replacement.id)
                    if prev is not None and _utterance_signature((replacement,)) != _utterance_signature((prev,)):
                        minted = replace(replacement, id=OpaqueId.mint(IdKind.RECORD))
                        units[str(minted.id)] = units.pop(str(replacement.id))
                        remap[replacement.id] = [minted.id]
                        replacement = minted
                    fresh.append(replacement)
                if fresh != replacements:
                    swaps[window] = tuple(fresh)
                    replacements = fresh
                for orig_item in originals:
                    remap[orig_item.id] = [u.id for u in replacements]
                for replacement in replacements:
                    units[str(replacement.id)] = {
                        **units[str(replacement.id)],
                        "source_utterance_ids": [str(u.id) for u in originals],
                    }
        if swaps:
            rebuilt, emitted_swaps = [], set()
            for item in utterances:
                window = units.get(str(item.id), raw_units.get(str(item.id), {})).get("window")
                if window in swaps:
                    if window not in emitted_swaps:
                        rebuilt.extend(swaps[window])
                        emitted_swaps.add(window)
                else:
                    rebuilt.append(item)
            utterances = tuple(rebuilt)
    ids = {u.id for u in utterances}
    coverage_ids = {c.id for c in source.coverage}
    prior_flags, flags = flags, []
    def retained_flags(items, mapping):
        return tuple(f for f in items
                     if mapping.get(str(f.utterance_id), {}).get("window") not in restored_windows
                     or f.utterance_id in preserved_ids
                     or f.reason.startswith("alignment-text-mapping-unavailable:"))

    for flag in (*prior_flags, *retained_flags(source.flags, original_units),
                 *retained_flags(candidate.flags, candidate_units), *(raw_source.flags if raw_source else ())):
        if flag.reason.startswith(("marker-phrase:", "repetition-loop:")):
            continue
        if flag.utterance_id in ids or flag.coverage_id in coverage_ids:
            flags.append(flag)
        else:
            flags.extend(replace(flag, id=OpaqueId.mint(IdKind.RECORD), utterance_id=identifier)
                         for identifier in remap.get(flag.utterance_id, ()) if identifier in ids)
    flags.extend(_text_reviews(utterances, units, ReviewPolicy.from_dict(candidate.header.options["review"]),
                               raw_source.repeated_windows if raw_source else ()))
    options = {key: value for key, value in candidate.header.options.items()
               if key not in ("speaker_scope", "verbatim_fragments")}
    options["source_units"] = units
    if any(u.get("verbatim_fragments") for u in units.values()):
        options["verbatim_fragments"] = True
    if any(u.get("speaker_scope") == "chunk-local" for u in units.values()):
        options["speaker_scope"] = "chunk-local"
    if boundaries is not None:
        options["chunk_text_overlap"] = boundaries
    policy = ReviewPolicy.from_dict(candidate.header.options["review"])
    minimum = candidate.omission_min_source_seconds or 0
    if plan is not None:
        minimum = policy.omission_min_seconds * plan.sample_rate * plan.clock.rate
    coverage, flags = _trim_empty_coverage(source.coverage, _dedupe_flags(flags), utterances,
                                           minimum, candidate.vocal_intervals, candidate.conflict_intervals)
    return replace(candidate, utterances=utterances, coverage=coverage, flags=flags,
                   header=replace(candidate.header, options=options))


def _tokens(text):
    return re.findall(r"\w+", text.casefold())


def _number(value):
    if isinstance(value, dict) and value.get("native_type") == "float":
        return float(value["value"])
    return float(value)


def _loop(tokens, policy):
    for width in range(1, policy.repetition_max_words + 1):
        length = width * policy.repetition_min_repeats
        for start in range(len(tokens) - length + 1):
            if tokens[start:start + length] == tokens[start:start + width] * policy.repetition_min_repeats:
                return True
    return False


def _text_reviews(utterances, units, policy, repeated_windows=()):
    flags = []
    for utterance in utterances:
        tokens = _tokens(utterance.text)
        reasons = []
        if tokens in [_tokens(phrase) for phrase in policy.marker_phrases]:
            reasons.append("marker-phrase: whole utterance matches a configured marker")
        if units[str(utterance.id)]["window"] in repeated_windows or _loop(tokens, policy):
            reasons.append("repetition-loop: contiguous token sequence meets configured thresholds")
        flags.extend(ReviewFlag(OpaqueId.mint(IdKind.RECORD), utterance.id, PRODUCER, reason, utterance.references)
                     for reason in reasons)
    return flags


def _owned_text(utterances, units, plan, completed, language, *, empty_windows=(), excluded_windows=(),
                prior_boundaries=None):
    by_chunk = {chunk.id: [] for chunk in plan.chunks}
    for utterance in utterances:
        by_chunk[units[str(utterance.id)]["window"]].append(utterance)
    verbatim = {unit["window"] for unit in units.values() if unit.get("verbatim_fragments")}
    texts = {identifier: ("" if identifier in verbatim else " ").join(u.text for u in items)
             if (items or identifier in empty_windows) and identifier in completed
             and identifier not in excluded_windows
             and all(u.timing_origin is TimingOrigin.CHUNK_ONLY and not u.words for u in items)
             else None for identifier, items in by_chunk.items()}
    cuts, boundaries = own_chunk_text(plan.chunks, texts, language=language, prior_boundaries=prior_boundaries)
    owned = []
    for utterance in utterances:
        identifier = units[str(utterance.id)]["window"]
        cut = cuts.get(identifier, 0)
        if cut:
            cuts[identifier] = max(0, cut - len(utterance.text) - (identifier not in verbatim))
            utterance = replace(utterance, text=utterance.text[min(cut, len(utterance.text)):])
            if not utterance.text.strip():
                continue
        owned.append(utterance)
    units = {str(u.id): units[str(u.id)] for u in owned}
    return tuple(owned), units, {"rule": RULE, "boundaries": boundaries}


def project(rows: tuple[dict, ...], plan: ChunkPlan, speech_map: SpeechMap, *,
            job_id: OpaqueId, references: tuple[Reference, ...],
            review: ReviewPolicy | None = None, language: str | None = None,
            text_ownership: bool = True) -> Projection:
    review = review or ReviewPolicy()
    if plan.segmentation_id != speech_map.id or speech_map.duration != plan.samples / plan.sample_rate:
        raise invalid("projection", "Plan and map lineage or duration disagree")
    chunks = {chunk.id: chunk for chunk in plan.chunks}
    regions_by_id = {region.id: region for region in speech_map.regions}
    label_regions = tuple(SpeechRegion.from_dict(r) for r in speech_map.options.get("label_regions", [])) or speech_map.regions
    active_labels = speech_map.options.get("active_labels", {})
    label_starts = [plan.clock.offset + r.start * plan.sample_rate * plan.clock.rate for r in label_regions]
    for chunk in plan.chunks:
        region = regions_by_id.get(chunk.region_id)
        if (region is None or region.selection is not Selection.SELECTED
                or chunk.core_start < region.start or chunk.core_end > region.end):
            raise invalid("projection", "Executable cores must belong to selected map regions")
    starts, ends = {}, {}
    sample_rate = None
    utterances, flags, source_units, confidence = [], [], {}, []
    segment_counts, segment_positions, structured_windows, window_ownership = {}, [], set(), {}
    by_chunk = {key: [] for key in chunks}
    attribution_cache = {}
    repeated_windows = {r["chunk"]["id"] for r in rows if r["record"] == "repetition-loop"}
    conflicts = {}
    for conflict in speech_map.options.get("disagreements", []):
        duration = (conflict["span"]["end"] - conflict["span"]["start"]) / plan.sample_rate
        if conflict["kind"] == "silence-vs-learned" and duration < review.region_conflict_min_seconds:
            continue
        conflict_starts, conflict_ends = conflicts.setdefault((conflict["kind"], conflict["label"]), ([], []))
        conflict_starts.append(plan.clock.source_time(conflict["span"]["start"]))
        conflict_ends.append(plan.clock.source_time(conflict["span"]["end"]))

    def source(seconds):
        return plan.clock.offset + seconds * plan.sample_rate * plan.clock.rate

    vocals = _Intervals((source(r.start), source(r.end)) for r in label_regions
                        if r.classification is Classification.SPEECH or
                        set(active_labels.get(str(r.id), ())) & {"speech", "singing"})
    omission_minimum = review.omission_min_seconds * plan.sample_rate * plan.clock.rate

    def flag(utterance, reason):
        flags.append(ReviewFlag(OpaqueId.mint(IdKind.RECORD), utterance.id, PRODUCER, reason, references))

    def conflict_reviews(subject, start, end):
        for (kind, label), (starts, ends) in sorted(conflicts.items()):
            index = max(0, bisect_right(starts, start) - 1)
            if ends[index] <= start:
                index += 1
            if index < len(starts) and (starts[index] <= start if start == end else starts[index] < end):
                flags.append(ReviewFlag(OpaqueId.mint(IdKind.RECORD), subject.id if isinstance(subject, Utterance) else None,
                                       PRODUCER, _conflict_reason(kind, label), references,
                                       coverage_id=subject.id if isinstance(subject, Coverage) else None))

    for row in rows:
        kind = row["record"]
        if kind == "audio":
            sample_rate = row["sample_rate"]
            if type(sample_rate) is not int or sample_rate <= 0:
                raise invalid("worker_output", "Worker sampling rate must be positive")
        if kind not in ("chunk-start", "chunk-end", "segment"):
            continue
        identifier = row["chunk"]["id"]
        if identifier not in chunks:
            raise invalid("worker_output", "Worker chunk is absent from the plan")
        chunk = chunks[identifier]
        if kind == "chunk-start":
            if (sample_rate is None or identifier in starts or row["bounds"] != chunk.worker_chunk()
                    or row["sample_start"] != round(chunk.input_start * sample_rate)
                    or row["sample_end"] != round(chunk.input_end * sample_rate)):
                raise invalid("worker_output", "Worker bounds must agree with recorded plan and sample clock")
            starts[identifier] = row["sample_start"] / sample_rate
            continue
        if identifier not in starts or identifier in ends:
            raise invalid("worker_output", "Worker records require an active chunk")
        if kind == "chunk-end":
            ends[identifier] = row
            continue
        position = segment_counts.get(identifier, 0)
        segment_counts[identifier] = position + 1
        native = row["native"]
        if row.get("_source_partitioned") or native.get("audio_event"):
            structured_windows.add(identifier)
        offset = starts[identifier]
        native_words = native.get("words") or []
        words, observed, dropped = [], [], set()
        fragments = [] if native.get("verbatim_fragments") else None
        word_origin = TimingOrigin(native.get("word_timing_origin",
            "aligned" if native.get("timing_origin") == "aligned" else "engine"))
        for idx, word in enumerate(native_words):
            if word.get("start") is None or word.get("end") is None:
                words.append(TranscriptWord(word["word"], None, None, TimingOrigin.UNTIMED))
                if fragments is not None:
                    fragments.append(word["text_fragment"])
                continue
            start, end = offset + word["start"], offset + word["end"]
            if chunk.owns_word(start, end):
                value = native_confidence(word, word_origin)
                if value:
                    observed.append((len(words), *value))
                words.append(TranscriptWord(word["word"], source(start), source(end), word_origin))
                if fragments is not None:
                    fragments.append(word["text_fragment"])
            else:
                dropped.add(idx)
        if native_words:
            if not dropped:
                window_ownership.setdefault(identifier, []).append((((native["text"], True),), ""))
            else:
                joiner = "" if fragments is not None else native.get("word_joiner", "")
                if not joiner and fragments is None and len(native_words) > 1:
                    raw_joined = "".join(w["word"] for w in native_words)
                    if overlap_tokens(raw_joined) != overlap_tokens(native["text"]):
                        spaced = " ".join(w["word"] for w in native_words)
                        if overlap_tokens(spaced) == overlap_tokens(native["text"]):
                            joiner = " "
                runs, cur_kept, cur_pieces = [], None, []
                for idx, word in enumerate(native_words):
                    piece = word["text_fragment"] if fragments is not None else word["word"]
                    kept = idx not in dropped
                    if kept is cur_kept:
                        cur_pieces.append(piece)
                    else:
                        if cur_pieces:
                            runs.append((joiner.join(cur_pieces), cur_kept))
                        cur_kept, cur_pieces = kept, [piece]
                if cur_pieces:
                    runs.append((joiner.join(cur_pieces), cur_kept))
                window_ownership.setdefault(identifier, []).append((tuple(runs), joiner))
        else:
            event_dropped = (
                bool(native.get("audio_event"))
                and native.get("start") is not None
                and native.get("end") is not None
                and not chunk.owns_word(offset + native["start"], offset + native["end"])
            )
            window_ownership.setdefault(identifier, []).append((((native["text"], not event_dropped),), ""))
        if native_words and not words:
            continue
        text = native["text"]
        if fragments is not None and len(words) != len(native_words):
            text = "".join(fragments)
        timed_words = [word for word in words if word.start is not None]
        if timed_words:
            start, end = min(w.start for w in timed_words), max(w.end for w in timed_words)
            origin = TimingOrigin.CLOUD_WORD_DERIVED if word_origin is TimingOrigin.CLOUD_WORD else word_origin
            if fragments is None and len(words) != len(native_words):
                text = native.get("word_joiner", "").join(w.text for w in words)
        elif native.get("start") is not None and native.get("end") is not None:
            input_start, input_end = offset + native["start"], offset + native["end"]
            if native.get("audio_event") and not chunk.owns_word(input_start, input_end):
                continue
            start, end = source(input_start), source(input_end)
            origin = TimingOrigin(native.get("segment_timing_origin", "engine"))
        else:
            start, end = source(chunk.core_start), source(chunk.core_end)
            origin = TimingOrigin.CHUNK_ONLY
        if (start, end) not in attribution_cache:
            regions = tuple(region for region in speech_map.regions
                            if (source(region.start) <= start < source(region.end) if start == end
                                else source(region.start) < end and source(region.end) > start))
            label_end = bisect_right(label_starts, end) if start == end else bisect_left(label_starts, end)
            labelled = tuple(r for r in label_regions[max(0, bisect_right(label_starts, start) - 1):label_end]
                             if (source(r.start) <= start < source(r.end) if start == end
                                 else source(r.start) < end and source(r.end) > start))
            labels = tuple(dict.fromkeys(label for region in labelled for label in region.labels
                if str(region.id) not in active_labels or label.label not in {"speech", "singing", "music", "silence", "other"}
                or label.label in active_labels[str(region.id)]))
            attribution_cache[start, end] = regions, labelled, labels, label_key(labels) if labels else None
        regions, labelled, labels, label_set = attribution_cache[start, end]
        utterance = Utterance(OpaqueId.mint(IdKind.RECORD), text, start, end, origin,
                              references, tuple(r.id for r in regions), tuple(words), labels, speaker=native.get("speaker"), label_set=label_set)
        utterances.append(utterance)
        segment_positions.append((str(utterance.id), position))
        confidence.extend((str(utterance.id), index, identifier, *value) for index, *value in observed)
        source_units[str(utterance.id)] = {"window": identifier,
            "segment_index": row.get("segment_index", native.get("_source_index")),
            **{key: native[key] for key in ("fragment_indices", "provider_span_input_seconds", "text_timing_basis",
                                           "speaker_scope", "speaker_id", "verbatim_fragments") if key in native}}

        by_chunk[identifier].append(utterance)
        conflict_reviews(utterance, start, end)
        if text.strip() and labelled and all(r.classification is Classification.NON_SPEECH for r in labelled):
            flag(utterance, "text-in-non-vocal-region: evaluated speech and singing are absent")
        if not text.strip() and any(right - left >= omission_minimum
                                   for left, right in vocals.intersections(start, end)):
            flag(utterance, "empty-output-in-vocal-region: observed vocals have no supplied text")
        if any(word.timing_origin is TimingOrigin.UNTIMED for word in words):
            flag(utterance, "alignment-unmatched-unit: null intervals retain supplied text without inferred timing")
        if not native_words and not native.get("audio_event") and (start < source(chunk.core_start) or end > source(chunk.core_end)):
            flag(utterance, "unresolved-overlap: segment-only timing cannot establish word ownership")
        if (native.get("no_speech_prob") is not None and native.get("avg_logprob") is not None
                and _number(native["no_speech_prob"]) > review.no_speech_threshold
                and _number(native["avg_logprob"]) < review.low_logprob_threshold):
            flag(utterance, "no-speech-low-logprob: both configured thresholds exceeded")
    language = language or next((r.get("language") for r in rows if r.get("language")), None)
    completed = tuple(identifier for identifier, outcome in ends.items() if outcome["status"] == "complete")
    segment_windows = {row["chunk"]["id"] for row in rows if row["record"] == "segment"}
    empty_windows = tuple(identifier for identifier in completed if identifier not in segment_windows)
    ownership = None
    if text_ownership:
        utterances, source_units, ownership = _owned_text(utterances, source_units, plan, completed, language,
                                                        empty_windows=empty_windows)
        by_chunk = {key: [] for key in chunks}
        for utterance in utterances:
            by_chunk[source_units[str(utterance.id)]["window"]].append(utterance)
        ids = {u.id for u in utterances}
        flags = [f for f in flags if f.utterance_id in ids]
    flags.extend(_text_reviews(utterances, source_units, review, repeated_windows))

    coverage = []
    retained = _retained_intervals(utterances)

    def cover(start, end, state, reason, decision=None):
        spans = retained.gaps(start, end) if state is CoverageState.TRANSCRIBED_EMPTY else ((start, end),)
        for left, right in spans:
            if right <= left:
                continue
            item = Coverage(OpaqueId.mint(IdKind.RECORD), left, right, state, references, reason, decision=decision)
            coverage.append(item)
            conflict_reviews(item, left, right)

    for region in speech_map.regions:
        if region.selection is not Selection.SELECTED:
            if region.classification is Classification.UNKNOWN:
                state = CoverageState.CLASSIFICATION_UNKNOWN
            elif region.selection is Selection.NOT_SELECTED and region.classification is Classification.NON_SPEECH:
                state = CoverageState.NOT_SELECTED
            else:
                state = CoverageState.NOT_ATTEMPTED
            decision = speech_map.options.get("selection_decisions", {}).get(str(region.id))
            if decision is not None:
                context = [{"window": c.id, "start": source(max(region.start, c.input_start)),
                            "end": source(min(region.end, c.input_end))} for c in plan.chunks
                           if c.input_start < region.end and c.input_end > region.start]
                decision = {**decision, "context_only": context}
            cover(source(region.start), source(region.end), state, region.selection_reason, decision)
            continue
        failed_detector = region.classification is Classification.UNKNOWN and "region_policy" in speech_map.options
        if failed_detector:
            for failed in label_regions:
                if failed.classification is Classification.UNKNOWN:
                    cover(source(max(region.start, failed.start)), source(min(region.end, failed.end)),
                          CoverageState.CLASSIFICATION_UNKNOWN,
                          "detector could not classify this region; audio remains selected")
        region_chunks = [chunk for chunk in plan.chunks if chunk.region_id == region.id]
        cursor = region.start
        for chunk in region_chunks:
            if chunk.core_start != cursor or chunk.core_end > region.end:
                raise invalid("projection", "Selected chunk cores must partition their map region")
            cursor = chunk.core_end
            start, end = source(chunk.core_start), source(chunk.core_end)
            outcome = ends.get(chunk.id)
            if chunk.id not in starts:
                state, reason = CoverageState.NOT_ATTEMPTED, "worker did not start this core"
            elif not outcome or outcome["status"] != "complete":
                state, reason = CoverageState.FAILED, "core inference incomplete; yielded text retained"
            elif not by_chunk[chunk.id]:
                state, reason = CoverageState.TRANSCRIBED_EMPTY, "completed core has no owned text"
            elif region.classification is Classification.UNKNOWN and not failed_detector:
                state, reason = CoverageState.CLASSIFICATION_UNKNOWN, "text retained; detector could not classify this region"
            elif (region.classification is Classification.UNCLASSIFIED or failed_detector) and not any(
                    r.classification in (Classification.SPEECH, Classification.NON_SPEECH)
                    and source(r.start) < end and source(r.end) > start for r in label_regions):
                continue
            else:
                position = start
                for utterance in sorted(by_chunk[chunk.id], key=lambda u: u.start):
                    cover(position, min(end, utterance.start), CoverageState.TRANSCRIBED_EMPTY,
                          "completed core emitted no text in this interval")
                    position = max(position, min(end, utterance.end))
                cover(position, end, CoverageState.TRANSCRIBED_EMPTY, "completed core emitted no text in this interval")
                continue
            cover(start, end, state, reason)
        if cursor != region.end:
            raise invalid("projection", "Selected region is missing executable cores")
    omissions = _omission_intervals(coverage, vocals, omission_minimum)
    flags.extend(ReviewFlag(OpaqueId.mint(IdKind.RECORD), None, PRODUCER,
        "empty-output-in-vocal-region: completed recognition has no text over observed vocals",
        references, coverage_id=item.id) for item in coverage
        if item.state is CoverageState.TRANSCRIBED_EMPTY and any(omissions.intersections(item.start, item.end)))
    header = TranscriptHeader(OpaqueId.mint(IdKind.PROJECTION), job_id, PRODUCER, references,
                              speech_map.id, plan.id,
                              {"review": review.to_dict(), "overlap_ownership": "word-midpoint-in-half-open-core",
                               **({"chunk_text_overlap": ownership} if ownership is not None else {}),
                               "timing": "native-seconds-plus-worker-sample-offset-through-reference-clock",
                               "source_units": source_units,
                               **({"verbatim_fragments": True} if any(
                                   u.get("verbatim_fragments") for u in source_units.values()) else {}),
                               **({"speaker_scope": "chunk-local"} if any(
                                   u.get("speaker_scope") == "chunk-local" for u in source_units.values()) else {})},
                              schema="ai-transcribe-transcript/2")
    owned_ids = {str(u.id) for u in utterances}
    return Projection(header, tuple(utterances), tuple(coverage), tuple(flags), completed,
                      tuple(sorted(repeated_windows)), empty_windows,
                      tuple(dict.fromkeys(label for region in label_regions for label in region.labels)),
                      tuple(vocals.spans), omission_minimum,
                      tuple((_conflict_reason(kind, label), tuple(zip(starts, ends)))
                            for (kind, label), (starts, ends) in sorted(conflicts.items())),
                      tuple(item for item in confidence if item[0] in owned_ids),
                      tuple(item for item in segment_positions if item[0] in owned_ids),
                      tuple(sorted(structured_windows)),
                      tuple((window, tuple(entries)) for window, entries in window_ownership.items()))
