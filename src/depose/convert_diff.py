"""Attributed disagreement spans over comparable transcript projections."""
from __future__ import annotations

import difflib
import re
from dataclasses import dataclass

from .convert import (ConversionDescriptor, Converter, OutputMapping, _Output,
                      _load, _md_stamp, _md_text, _request_error)
from .domain import Artifact, Sha256, Utterance


@dataclass(frozen=True)
class Token:
    text: str
    normalized: str
    utterance: Utterance


def _tokens(rows):
    return [Token(match[0], "".join(c.lower() for c in match[0] if c.isalnum()), row)
            for row in rows if isinstance(row, Utterance)
            for match in re.finditer(r"\w+(?:['’]\w+)?", row.text)
            if any(c.isalnum() for c in match[0])]


def _label(header):
    route = header.options.get("route")
    return _md_text(route if isinstance(route, str) and route else str(header.id))


def _lineage(header):
    return header.job_id, header.segmentation_id, header.options.get("source_plan_id", str(header.plan_id))


def render(bundle, source, header, rows, comparisons, name):
    loaded = [_load(bundle, identifier) for identifier in comparisons]
    if not loaded or len({item[0].projection_id for item in loaded}) != len(loaded):
        raise _request_error("comparisons", "Name distinct comparison projections")
    for other_source, other_header, _ in loaded:
        if source.projection_id == other_source.projection_id or _lineage(header) != _lineage(other_header):
            raise _request_error("comparisons", "Disagreement requires distinct projections over the same segmentation and source plan")
        if source.manifest_sha256 != other_source.manifest_sha256:
            raise _request_error("comparisons", "Bundle changed during comparison")
    output = _Output((*rows, *(row for _, _, records in loaded for row in records)))
    left = _tokens(rows)
    reference = _label(header)
    output.add(f"# Transcript divergence\n\n- Reference route: {reference}\n")

    def attributed(value, tokens):
        start = len(output.body)
        output.add(value)
        subjects = tuple(dict.fromkeys(token.utterance.id for token in tokens))
        if subjects:
            output.mappings.append(OutputMapping(start, len(output.body), subjects, subjects,
                {str(identifier): output.origins[str(identifier)] for identifier in subjects}))

    pairs = []
    for other_source, other_header, other_rows in loaded:
        right = _tokens(other_rows)
        matcher = difflib.SequenceMatcher(a=[t.normalized for t in left], b=[t.normalized for t in right], autojunk=False)
        opcodes = matcher.get_opcodes()
        agreed = sum(i2 - i1 for tag, i1, i2, _, _ in opcodes if tag == "equal")
        spans = [code for code in opcodes if code[0] != "equal"]
        rate = f"{agreed / len(left) * 100:.1f}%" if left else "n/a"
        label = _label(other_header)
        attributed(f"- {label}: {rate} word agreement ({agreed}/{len(left)} reference words), {len(spans)} divergent span(s)\n",
                   (*left, *right))
        pairs.append((label, right, spans))
    output.add("\nAgreement compares normalized words; casing and punctuation are ignored.\n")
    for label, right, spans in pairs:
        output.add(f"\n## {reference} vs {label}\n")
        if not spans:
            output.add("\nNo divergence.\n")
        for _, i1, i2, j1, j2 in spans:
            anchor = left[min(i1, len(left) - 1)] if left else right[j1] if j1 < len(right) else None
            stamp = _md_stamp(anchor.utterance.start) if anchor and anchor.utterance.start is not None else "untimed"
            before, after = left[max(0, i1 - 4):i1], left[i2:i2 + 4]
            def shown(tokens):
                return _md_text(" ".join(t.text for t in tokens)) if tokens else "*(nothing)*"
            text = (f"\n### [{stamp}]\n\nContext: …{shown(before)} ⟦…⟧ {shown(after)}…\n\n"
                    f"- {reference}: {shown(left[i1:i2])}\n- {label}: {shown(right[j1:j2])}\n")
            attributed(text, (*before, *left[i1:i2], *after, *right[j1:j2]))
    body = bytes(output.body)
    descriptor = ConversionDescriptor(source,
        Converter("ai-transcribe.convert.diff-md", "1", {"format": "diff-md", "algorithm": "sequence-matcher",
            "autojunk": False, "context_words": 4, "agreement_denominator": "reference-words",
            "word_normalization": "lowercase-alphanumeric", "line_endings": "LF"}),
        Artifact(name, Sha256.of(body), len(body), "diff-md"),
        {"words": ("Structured word intervals and probabilities.",),
         "timing_origins": ("Word timing origins.",), "review_flags": ("All review flag records.",),
         "coverage": ("All coverage records.",),
         "attribution": ("Producer options, evidence references, region IDs and labels, and speakers.",),
         "text": ("Full transcript text; punctuation omitted from compared spans.",),
         "timing": ("Utterance end times; display starts truncated to whole seconds.",)},
        tuple(output.mappings), normalizations=("compare-normalized-words", "join-span-words-with-spaces"),
        comparisons=tuple(item[0] for item in loaded))
    return body, descriptor
