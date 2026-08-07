from __future__ import annotations

import difflib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .alignment import _tokenize
from .render import TranscriptSegment, format_timestamp


CONTEXT_WORDS = 4


@dataclass(frozen=True)
class Divergence:
    start: float | None
    before: str
    after: str
    canonical: str
    other: str


@dataclass(frozen=True)
class Comparison:
    label: str
    backend: str
    model: str
    word_count: int
    agreed_word_count: int
    divergences: list[Divergence]

    @property
    def agreement(self) -> float | None:
        if not self.word_count:
            return None
        return self.agreed_word_count / self.word_count


@dataclass(frozen=True)
class _TimedToken:
    normalized: str
    text: str
    start: float | None


def compare_segments(
    canonical: list[TranscriptSegment],
    other: list[TranscriptSegment],
    *,
    label: str,
    backend: str,
    model: str,
) -> Comparison:
    """Locate where two models heard the same audio differently.

    Comparison is on normalized words, so casing and punctuation never register
    as disagreement; the rendered text keeps its original form.
    """
    left = _timed_tokens(canonical)
    right = _timed_tokens(other)
    matcher = difflib.SequenceMatcher(
        a=[token.normalized for token in left],
        b=[token.normalized for token in right],
        autojunk=False,
    )

    divergences: list[Divergence] = []
    agreed = 0
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            agreed += i2 - i1
            continue
        divergences.append(
            Divergence(
                start=_span_start(left, i1),
                before=_join(left[max(0, i1 - CONTEXT_WORDS) : i1]),
                after=_join(left[i2 : i2 + CONTEXT_WORDS]),
                canonical=_join(left[i1:i2]),
                other=_join(right[j1:j2]),
            )
        )
    return Comparison(
        label=label,
        backend=backend,
        model=model,
        word_count=len(left),
        agreed_word_count=agreed,
        divergences=divergences,
    )


def write_transcript_diff(
    output_dir: Path,
    metadata: dict[str, Any],
    canonical_model: str,
    comparisons: list[Comparison],
    file_name: str = "transcript.diff.md",
) -> Path:
    path = output_dir / file_name
    title = metadata.get("title") or metadata.get("id") or "Transcript"

    with path.open("w", encoding="utf-8") as handle:
        handle.write(f"# Transcript divergence: {title}\n\n")
        handle.write(f"- Reference model: {canonical_model}\n")
        for comparison in comparisons:
            agreement = comparison.agreement
            rate = "n/a" if agreement is None else f"{agreement * 100:.1f}%"
            handle.write(
                f"- {comparison.model}: {rate} word agreement, "
                f"{len(comparison.divergences)} divergent span(s)\n"
            )
        handle.write(
            "\nOnly divergent spans are listed. Agreement is measured on normalized "
            "words, so casing and punctuation never count as disagreement. Spans where "
            "the models disagree are where names, jargon, and numbers are most likely "
            "to be wrong in one of them.\n"
        )

        for comparison in comparisons:
            handle.write(f"\n## {canonical_model} vs {comparison.model}\n\n")
            if not comparison.divergences:
                handle.write("No divergence.\n")
                continue
            for divergence in comparison.divergences:
                stamp = (
                    format_timestamp(divergence.start) if divergence.start is not None else "--:--"
                )
                handle.write(f"### [{stamp}]\n\n")
                if divergence.before or divergence.after:
                    handle.write(f"Context: …{divergence.before} ⟦…⟧ {divergence.after}…\n\n")
                handle.write(f"- {canonical_model}: {_shown(divergence.canonical)}\n")
                handle.write(f"- {comparison.model}: {_shown(divergence.other)}\n\n")

    return path


def _timed_tokens(segments: list[TranscriptSegment]) -> list[_TimedToken]:
    tokens: list[_TimedToken] = []
    for segment in segments:
        for token in _tokenize(segment.text):
            if token.normalized:
                tokens.append(_TimedToken(token.normalized, token.text, segment.start))
    return tokens


def _span_start(tokens: list[_TimedToken], index: int) -> float | None:
    if not tokens:
        return None
    if index < len(tokens):
        return tokens[index].start
    return tokens[-1].start


def _join(tokens: list[_TimedToken]) -> str:
    return " ".join(token.text for token in tokens)


def _shown(text: str) -> str:
    return f"`{text}`" if text else "*(nothing)*"
