from __future__ import annotations

import difflib
import re
from dataclasses import asdict, dataclass
from typing import Any

from .render import TranscriptSegment


TOKEN_RE = re.compile(r"\w+(?:['’]\w+)?|[^\w\s]", re.UNICODE)
NO_SPACE_BEFORE = {".", ",", "!", "?", ":", ";", "%", ")", "]", "}", "’", "'", '"'}
NO_SPACE_AFTER = {"(", "[", "{", "“", '"'}


@dataclass(frozen=True)
class Token:
    text: str
    normalized: str
    is_word: bool
    word_index: int | None


@dataclass(frozen=True)
class TimedWord:
    text: str
    normalized: str
    start: float | None
    end: float | None
    segment_index: int
    source_index: int


@dataclass(frozen=True)
class AlignmentResult:
    segments: list[TranscriptSegment]
    words: list[dict[str, Any]]
    stats: dict[str, Any]

    def track(self, accuracy_pass_id: str, timestamp_pass_id: str, mode: str) -> dict[str, Any]:
        return {
            "algorithm": "sequence-matcher-token-v1",
            "mode": mode,
            "source_pass_ids": {
                "accuracy": accuracy_pass_id,
                "timestamps": timestamp_pass_id,
            },
            "stats": self.stats,
            "segments": [asdict(segment) for segment in self.segments],
            "words": self.words,
        }


def align_accuracy_to_timestamps(
    accuracy_segments: list[TranscriptSegment],
    timestamp_track: dict[str, Any],
) -> AlignmentResult:
    tokens = _tokenize(" ".join(segment.text for segment in accuracy_segments))
    timed_words = _timed_words(timestamp_track)
    timestamp_segments = timestamp_track.get("segments") or []
    accuracy_word_tokens = [token for token in tokens if token.normalized]

    if not tokens or not timed_words or not timestamp_segments:
        return AlignmentResult(
            segments=[
                TranscriptSegment(
                    start=segment.start,
                    end=segment.end,
                    text=segment.text,
                    chunk_index=segment.chunk_index,
                    speaker=segment.speaker,
                    source="aligned",
                )
                for segment in accuracy_segments
            ],
            words=[],
            stats={
                "accuracy_word_count": len(accuracy_word_tokens),
                "timestamp_word_count": len(timed_words),
                "matched_word_count": 0,
                "match_ratio": 0.0,
            },
        )

    matches = _match_words(
        [token.normalized for token in accuracy_word_tokens],
        [word.normalized for word in timed_words],
    )
    token_segments = _assign_token_segments(tokens, accuracy_word_tokens, timed_words, matches)
    aligned_segments = _segments_from_token_groups(tokens, token_segments, timestamp_segments)
    aligned_words = _aligned_words(accuracy_word_tokens, timed_words, matches, token_segments)
    matched_count = len(matches)
    return AlignmentResult(
        segments=aligned_segments,
        words=aligned_words,
        stats={
            "accuracy_word_count": len(accuracy_word_tokens),
            "timestamp_word_count": len(timed_words),
            "matched_word_count": matched_count,
            "match_ratio": round(matched_count / max(1, len(accuracy_word_tokens)), 4),
        },
    )


def _tokenize(text: str) -> list[Token]:
    tokens: list[Token] = []
    word_index = 0
    for match in TOKEN_RE.finditer(text):
        raw = match.group(0)
        normalized = _normalize(raw)
        is_word = bool(normalized)
        tokens.append(
            Token(
                text=raw,
                normalized=normalized,
                is_word=is_word,
                word_index=word_index if is_word else None,
            )
        )
        if is_word:
            word_index += 1
    return tokens


def _timed_words(timestamp_track: dict[str, Any]) -> list[TimedWord]:
    explicit_words = timestamp_track.get("words") or []
    if explicit_words:
        return [
            TimedWord(
                text=str(word.get("text") or ""),
                normalized=_normalize(str(word.get("text") or "")),
                start=_float_or_none(word.get("start")),
                end=_float_or_none(word.get("end")),
                segment_index=_segment_index_for_word(word, timestamp_track.get("segments") or []),
                source_index=index,
            )
            for index, word in enumerate(explicit_words)
            if _normalize(str(word.get("text") or ""))
        ]

    timed_words: list[TimedWord] = []
    for segment_index, segment in enumerate(timestamp_track.get("segments") or []):
        words = [token for token in _tokenize(str(segment.get("text") or "")) if token.normalized]
        if not words:
            continue
        start = _float_or_none(segment.get("start")) or 0.0
        end = _float_or_none(segment.get("end"))
        if end is None or end <= start:
            end = start + len(words)
        step = (end - start) / len(words)
        for index, token in enumerate(words):
            timed_words.append(
                TimedWord(
                    text=token.text,
                    normalized=token.normalized,
                    start=start + step * index,
                    end=start + step * (index + 1),
                    segment_index=segment_index,
                    source_index=len(timed_words),
                )
            )
    return timed_words


def _match_words(accuracy_words: list[str], timestamp_words: list[str]) -> dict[int, int]:
    matches: dict[int, int] = {}
    matcher = difflib.SequenceMatcher(None, accuracy_words, timestamp_words, autojunk=False)
    for tag, accuracy_start, accuracy_end, timestamp_start, _timestamp_end in matcher.get_opcodes():
        if tag != "equal":
            continue
        for offset, accuracy_index in enumerate(range(accuracy_start, accuracy_end)):
            matches[accuracy_index] = timestamp_start + offset
    return matches


def _assign_token_segments(
    tokens: list[Token],
    accuracy_word_tokens: list[Token],
    timed_words: list[TimedWord],
    matches: dict[int, int],
) -> list[int]:
    word_segments: list[int | None] = []
    for word_index, _token in enumerate(accuracy_word_tokens):
        match = matches.get(word_index)
        word_segments.append(timed_words[match].segment_index if match is not None else None)

    for index, segment_index in enumerate(word_segments):
        if segment_index is not None:
            continue
        previous = next((value for value in reversed(word_segments[:index]) if value is not None), None)
        following = next((value for value in word_segments[index + 1 :] if value is not None), None)
        word_segments[index] = previous if previous is not None else following if following is not None else 0

    token_segments: list[int] = []
    last_word_segment = 0
    next_word_segments = iter([segment or 0 for segment in word_segments])
    for token in tokens:
        if token.word_index is not None:
            last_word_segment = next(next_word_segments)
            token_segments.append(last_word_segment)
        else:
            token_segments.append(last_word_segment)
    return token_segments


def _segments_from_token_groups(
    tokens: list[Token],
    token_segments: list[int],
    timestamp_segments: list[dict[str, Any]],
) -> list[TranscriptSegment]:
    aligned: list[TranscriptSegment] = []
    current_tokens: list[Token] = []
    current_segment = token_segments[0] if token_segments else 0

    for token, segment_index in zip(tokens, token_segments, strict=True):
        if current_tokens and segment_index != current_segment:
            aligned.append(_segment_from_tokens(current_tokens, current_segment, timestamp_segments))
            current_tokens = []
            current_segment = segment_index
        current_tokens.append(token)

    if current_tokens:
        aligned.append(_segment_from_tokens(current_tokens, current_segment, timestamp_segments))
    return [segment for segment in aligned if segment.text.strip()]


def _segment_from_tokens(
    tokens: list[Token],
    segment_index: int,
    timestamp_segments: list[dict[str, Any]],
) -> TranscriptSegment:
    timing = timestamp_segments[min(segment_index, len(timestamp_segments) - 1)]
    return TranscriptSegment(
        start=_float_or_none(timing.get("start")) or 0.0,
        end=_float_or_none(timing.get("end")),
        text=_join_tokens([token.text for token in tokens]),
        chunk_index=int(timing.get("chunk_index") or segment_index),
        source="aligned",
    )


def _aligned_words(
    accuracy_word_tokens: list[Token],
    timed_words: list[TimedWord],
    matches: dict[int, int],
    token_segments: list[int],
) -> list[dict[str, Any]]:
    words: list[dict[str, Any]] = []
    word_segment_index = 0
    for word_index, token in enumerate(accuracy_word_tokens):
        match = matches.get(word_index)
        timing = timed_words[match] if match is not None else None
        while word_segment_index < len(token_segments) and token_segments[word_segment_index] is None:
            word_segment_index += 1
        words.append(
            {
                "text": token.text,
                "start": timing.start if timing else None,
                "end": timing.end if timing else None,
                "segment_index": timing.segment_index if timing else None,
                "matched": timing is not None,
            }
        )
    return words


def _segment_index_for_word(word: dict[str, Any], timestamp_segments: list[dict[str, Any]]) -> int:
    start = _float_or_none(word.get("start"))
    end = _float_or_none(word.get("end"))
    midpoint = start if end is None or start is None else (start + end) / 2
    if midpoint is None:
        return int(word.get("chunk_index") or 0)
    for index, segment in enumerate(timestamp_segments):
        segment_start = _float_or_none(segment.get("start")) or 0.0
        segment_end = _float_or_none(segment.get("end"))
        if segment_end is not None and segment_start <= midpoint <= segment_end:
            return index
    return int(word.get("chunk_index") or 0)


def _join_tokens(tokens: list[str]) -> str:
    output = ""
    previous = ""
    for token in tokens:
        if not output:
            output = token
        elif token in NO_SPACE_BEFORE or previous in NO_SPACE_AFTER:
            output += token
        else:
            output += f" {token}"
        previous = token
    return output.strip()


def _normalize(token: str) -> str:
    return "".join(character.lower() for character in token if character.isalnum())


def _float_or_none(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None
