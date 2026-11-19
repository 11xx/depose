"""Typed repetition observations over retained ASR hypotheses."""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Literal

CJK_RUN = re.compile(r"[\u3400-\u9fff\u3040-\u30ff\uac00-\ud7af]+")


@dataclass(frozen=True)
class RepetitionObservation:
    unit: Literal["word", "character"]
    start: int
    width: int
    repeats: int
    phrase: str
    code: Literal["repetition-loop"] = "repetition-loop"

    def __post_init__(self):
        if (self.unit not in ("word", "character") or self.code != "repetition-loop"
                or any(type(value) is not int for value in (self.start, self.width, self.repeats))
                or self.start < 0 or self.width < 1 or self.repeats < 3 or not self.phrase):
            raise ValueError("invalid repetition observation")

    def to_dict(self):
        return asdict(self)


def _repetition(units, unit, maximum, *, offset=0, minimum=1):
    for width in range(minimum, min(maximum, len(units) // 3) + 1):
        for start in range(len(units) - width * 3 + 1):
            phrase = units[start:start + width]
            if units[start:start + width * 3] != phrase * 3:
                continue
            repeats = 3
            while units[start + width * repeats:start + width * (repeats + 1)] == phrase:
                repeats += 1
            return RepetitionObservation(unit, offset + start, width, repeats,
                                         (" " if unit == "word" else "").join(phrase))
    return None


def repetition_observation(text):
    folded = text.casefold()
    words = re.findall(r"\w+", folded)
    observed = _repetition(words, "word", 8)
    if observed:
        return observed
    for run in CJK_RUN.finditer(folded):
        observed = _repetition(list(run.group()), "character", 32, offset=run.start(), minimum=2)
        if observed:
            return observed
    return None
