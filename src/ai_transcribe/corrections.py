"""Auditable literal proposals over original code-point text."""
from __future__ import annotations

import re
from bisect import bisect_left
from dataclasses import dataclass
from typing import Literal
from unicodedata import category

from .domain import Sha256, Wire

SCHEMA = "ai-transcribe-correction-rules/1"
TOKENIZER = "ascii-letter-token/1"
UNICODE_POLICY = "identity-codepoints-ascii-case/1"
LITERAL_TOKENIZER = "unicode-bounded-literal/1"
LITERAL_UNICODE_POLICY = "identity-codepoints-unicode-casefold/1"
TOKEN = re.compile(r"[A-Za-z]+")
CODE = re.compile(r"(`+|~{3,})[\s\S]*?\1|(`+|~{3,})[\s\S]*$")
UNICODE_CHUNK = re.compile(r"\S+")
CHUNK = re.compile(r"[^ \t\r\n\f\v]+")


@dataclass(frozen=True)
class CorrectionRule(Wire):
    id: str
    languages: tuple[str, ...]
    match: str
    case_policy: Literal["exact", "ascii-insensitive", "unicode-insensitive"]
    replacement: str
    reason: str
    action: Literal["apply", "candidate"]
    left: tuple[str, ...] = ()
    right: tuple[str, ...] = ()

    def __post_init__(self):
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}", self.id):
            raise ValueError("rule IDs must be bounded literal names")
        if self.case_policy not in ("exact", "ascii-insensitive", "unicode-insensitive") or self.action not in ("apply", "candidate"):
            raise ValueError("unknown case policy or action")
        if not self.reason.strip() or len(self.left) > 3 or len(self.right) > 3:
            raise ValueError("rules need a reason and at most three context tokens per side")
        if self.case_policy == "unicode-insensitive":
            if (self.left or self.right or any(not _literal(value) for value in (self.match, self.replacement))
                    or not (_word_char(self.match[0]) and _word_char(self.match[-1]))):
                raise ValueError("literal rules need bounded printable text and a word-bounded match")
        elif any(not re.fullmatch(r"[A-Za-z]{1,256}", token) for token in (self.match, self.replacement, *self.left, *self.right)):
            raise ValueError("this tokenizer accepts one ASCII letter token per match and replacement")
        if any(not re.fullmatch(r"[a-z]{2,3}(?:-[A-Za-z0-9]{2,8})*", language) for language in self.languages):
            raise ValueError("rule languages must be explicit language tags")

    def key(self, text):
        if self.case_policy == "unicode-insensitive":
            return text.casefold()
        return text.lower() if self.case_policy == "ascii-insensitive" else text


def _literal(text):
    return isinstance(text, str) and 0 < len(text) <= 256 and text.isprintable() and text.strip() == text


def _word_char(char):
    return char.isalnum() or category(char) in ("Mn", "Mc", "Me", "Pc")


@dataclass(frozen=True)
class CorrectionRules(Wire):
    rules: tuple[CorrectionRule, ...]
    schema: str = SCHEMA
    tokenizer: str = TOKENIZER
    unicode_policy: str = UNICODE_POLICY

    def __post_init__(self):
        legacy = (self.tokenizer, self.unicode_policy) == (TOKENIZER, UNICODE_POLICY)
        literal = (self.tokenizer, self.unicode_policy) == (LITERAL_TOKENIZER, LITERAL_UNICODE_POLICY)
        if self.schema != SCHEMA or not (legacy or literal):
            raise ValueError("unsupported correction schema, tokenizer or Unicode policy")
        if any((rule.case_policy == "unicode-insensitive") != literal for rule in self.rules):
            raise ValueError("case policy must match the correction tokenizer")
        if len(self.rules) > 1000 or len({rule.id for rule in self.rules}) != len(self.rules):
            raise ValueError("rules must have unique IDs and a bounded count")


def protected_spans(text, *, literal=False):
    protected = [match.span() for match in CODE.finditer(text)]
    for chunk in (UNICODE_CHUNK if literal else CHUNK).finditer(text):
        punctuation = '.,;:!?()[]{}<>"\''
        if literal:
            punctuation += "‘’“”«»‹›…。，！？（）【】"
        value = chunk.group().strip(punctuation)
        identifier = (any(char in value for char in ("/", "\\", "_", "@", "=", "#", "$", "-"))
                      or (any(char.isdigit() for char in value) and not (literal and value.isdigit()))
                      or "." in value or "::" in chunk.group() or "()" in chunk.group()
                      or (not literal and any(ord(char) > 127 for char in value))
                      or (any(a.islower() and b.isupper() for a, b in zip(value, value[1:])) if literal
                          else bool(re.search(r"[a-z][A-Z]", value))))
        if identifier:
            protected.append(chunk.span())
    return protected


def _legacy_proposals(text, rules, language):
    tokens = list(TOKEN.finditer(text))
    protected = protected_spans(text)
    proposals = []
    for index, token in enumerate(tokens):
        start, end = token.span()
        if any(start < last and end > first for first, last in protected):
            continue
        matches = []
        for rule in rules.rules:
            if rule.key(token.group()) != rule.key(rule.match) or token.group() == rule.replacement:
                continue
            left = tokens[max(0, index - len(rule.left)):index]
            right = tokens[index + 1:index + 1 + len(rule.right)]
            if ([rule.key(t.group()) for t in left] != [rule.key(t) for t in rule.left]
                    or [rule.key(t.group()) for t in right] != [rule.key(t) for t in rule.right]):
                continue
            # Context cannot use an identifier or cross a line boundary.
            context = [*left, *right]
            if any(any(t.start() < last and t.end() > first for first, last in protected) for t in context):
                continue
            first = left[0].start() if left else start
            last = right[-1].end() if right else end
            if "\n" in text[first:last] or "\r" in text[first:last]:
                continue
            matches.append(_proposal(rule, token.group(), start, end, language))
        if len(matches) > 1:
            raise ValueError("overlapping correction rules require an explicit resolution")
        proposals.extend(matches)
    return proposals


def _proposal(rule, before, start, end, language):
    reason = ("rule-candidate" if rule.action == "candidate" else
              "matching-language-unattributed" if rule.languages and language not in rule.languages else None)
    return {"rule_id": rule.id, "reason": rule.reason, "span": [start, end],
            "before": before, "after": rule.replacement, "action": "candidate" if reason else "apply",
            "candidate_reason": reason}


def _literal_proposals(text, rules, language):
    # A casefold may expand one source code point. Only its outer boundaries can match.
    pieces, offsets, cursor = [], {0: 0}, 0
    for index, char in enumerate(text, 1):
        piece = char.casefold()
        pieces.append(piece)
        cursor += len(piece)
        offsets[cursor] = index
    folded = "".join(pieces)
    starts, ends = [], []
    for start, end in sorted(protected_spans(text, literal=True)):
        starts.append(start)
        ends.append(max(ends[-1], end) if ends else end)
    by_span = {}
    for rule in rules.rules:
        needle = rule.match.casefold()
        cursor = folded.find(needle)
        while cursor >= 0:
            start, end = offsets.get(cursor), offsets.get(cursor + len(needle))
            cursor = folded.find(needle, cursor + 1)
            if (start is None or end is None or (start and _word_char(text[start - 1]))
                    or (end < len(text) and _word_char(text[end]))):
                continue
            last = bisect_left(starts, end) - 1
            if last >= 0 and start < ends[last]:
                continue
            before = text[start:end]
            if before != rule.replacement:
                proposal = _proposal(rule, before, start, end, language)
                by_span.setdefault((start, end), []).append((not rule.languages or language in rule.languages, proposal))

    proposals = []
    for _, group in sorted(by_span.items()):
        scoped = [item for matches, item in group if matches]
        proposals.extend(scoped or [item for _, item in group])
    active = [item for item in proposals if item["action"] == "apply"]
    end = -1
    for index, item in enumerate(active):
        start, stop = item["span"]
        if start < end or (index + 1 < len(active) and active[index + 1]["span"][0] < stop):
            item.update(action="candidate", candidate_reason="overlapping-literals")
        end = max(end, stop)
    return proposals


def _render(text, proposals, projection_sha256, utterance_id):
    parts, previous, offset, edits, candidates = [], 0, 0, [], []
    for proposal in proposals:
        item = {**proposal, "projection_sha256": projection_sha256, "utterance_id": utterance_id}
        start, end = proposal["span"]
        if proposal["action"] == "candidate":
            candidates.append(item)
            continue
        parts.extend((text[previous:start], proposal["after"]))
        item["output_span"] = [start + offset, start + offset + len(proposal["after"])]
        offset += len(proposal["after"]) - (end - start)
        previous = end
        edits.append(item)
    return "".join((*parts, text[previous:])), edits, candidates


def correct_text(text, rules, *, projection_sha256, utterance_id, language=None):
    """Return edits and candidates without touching evidence, timing or provider confidence."""
    Sha256.parse(projection_sha256)
    if not isinstance(text, str) or not isinstance(utterance_id, str) or not utterance_id:
        raise ValueError("corrections need text and an attributable utterance ID")
    literal = rules.tokenizer == LITERAL_TOKENIZER
    propose = _literal_proposals if literal else _legacy_proposals
    proposals = propose(text, rules, language)
    result, edits, candidates = _render(text, proposals, projection_sha256, utterance_id)
    if edits and any(p["action"] == "apply" for p in propose(result, rules, language)):
        if not literal:
            raise ValueError("correction rules are not idempotent on this utterance")
        # Surrounding text can form a new phrase after an otherwise valid edit.
        for item in proposals:
            if item["action"] == "apply":
                item.update(action="candidate", candidate_reason="non-idempotent-literals")
        result, edits, candidates = _render(text, proposals, projection_sha256, utterance_id)
    digest = str(Sha256.of(result.encode("utf-8")))
    return {"text": result, "output_text_sha256": digest,
            "rules_sha256": str(Sha256.of(rules.to_bytes())), "rule_snapshot": rules.to_dict(),
            "edits": [{**e, "output_text_sha256": digest} for e in edits], "candidates": candidates}
