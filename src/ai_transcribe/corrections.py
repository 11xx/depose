"""Pure, auditable single-token proposals over original code-point text."""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

from .domain import Sha256, Wire

SCHEMA = "ai-transcribe-correction-rules/1"
TOKENIZER = "ascii-letter-token/1"
UNICODE_POLICY = "identity-codepoints-ascii-case/1"
TOKEN = re.compile(r"[A-Za-z]+")
CODE = re.compile(r"(`+|~{3,})[\s\S]*?\1|(`+|~{3,})[\s\S]*$")
CHUNK = re.compile(r"[^ \t\r\n\f\v]+")


@dataclass(frozen=True)
class CorrectionRule(Wire):
    id: str
    languages: tuple[str, ...]
    match: str
    case_policy: Literal["exact", "ascii-insensitive"]
    replacement: str
    reason: str
    action: Literal["apply", "candidate"]
    left: tuple[str, ...] = ()
    right: tuple[str, ...] = ()

    def __post_init__(self):
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}", self.id):
            raise ValueError("rule IDs must be bounded literal names")
        if self.case_policy not in ("exact", "ascii-insensitive") or self.action not in ("apply", "candidate"):
            raise ValueError("unknown case policy or action")
        if not self.reason.strip() or len(self.left) > 3 or len(self.right) > 3:
            raise ValueError("rules need a reason and at most three context tokens per side")
        if any(not re.fullmatch(r"[A-Za-z]{1,256}", token) for token in (self.match, self.replacement, *self.left, *self.right)):
            raise ValueError("this tokenizer accepts one ASCII letter token per match and replacement")
        if any(not re.fullmatch(r"[a-z]{2,3}(?:-[A-Za-z0-9]{2,8})*", language) for language in self.languages):
            raise ValueError("rule languages must be explicit language tags")

    def key(self, text):
        return text.lower() if self.case_policy == "ascii-insensitive" else text


@dataclass(frozen=True)
class CorrectionRules(Wire):
    rules: tuple[CorrectionRule, ...]
    schema: str = SCHEMA
    tokenizer: str = TOKENIZER
    unicode_policy: str = UNICODE_POLICY

    def __post_init__(self):
        if (self.schema, self.tokenizer, self.unicode_policy) != (SCHEMA, TOKENIZER, UNICODE_POLICY):
            raise ValueError("unsupported correction schema, tokenizer or Unicode policy")
        if len(self.rules) > 1000 or len({rule.id for rule in self.rules}) != len(self.rules):
            raise ValueError("rules must have unique IDs and a bounded count")


def protected_spans(text):
    protected = [match.span() for match in CODE.finditer(text)]
    for chunk in CHUNK.finditer(text):
        value = chunk.group().strip('.,;:!?()[]{}<>"\'')
        identifier = (any(char in value for char in ("/", "\\", "_", "@", "=", "#", "$", "-"))
                      or any(char.isdigit() for char in value)
                      or "." in value or "::" in chunk.group() or "()" in chunk.group()
                      or any(ord(char) > 127 for char in value)
                      or bool(re.search(r"[a-z][A-Z]", value)))
        if identifier:
            protected.append(chunk.span())
    return protected


def _proposals(text, rules, language):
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
            applicable = rule.action == "apply" and (not rule.languages or language in rule.languages)
            matches.append({"rule_id": rule.id, "reason": rule.reason, "span": [start, end],
                            "before": token.group(), "after": rule.replacement,
                            "action": "apply" if applicable else "candidate",
                            "candidate_reason": None if applicable else "rule-candidate" if rule.action == "candidate"
                                                else "matching-language-unattributed"})
        if len(matches) > 1:
            raise ValueError("overlapping correction rules require an explicit resolution")
        proposals.extend(matches)
    return proposals


def correct_text(text, rules, *, projection_sha256, utterance_id, language=None):
    """Return edits and candidates without touching evidence, timing or provider confidence."""
    Sha256.parse(projection_sha256)
    if not isinstance(text, str) or not isinstance(utterance_id, str) or not utterance_id:
        raise ValueError("corrections need text and an attributable utterance ID")
    proposals = _proposals(text, rules, language)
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
    result = "".join((*parts, text[previous:]))
    if any(p["action"] == "apply" for p in _proposals(result, rules, language)):
        raise ValueError("correction rules are not idempotent on this utterance")
    digest = str(Sha256.of(result.encode("utf-8")))
    return {"text": result, "output_text_sha256": digest,
            "rules_sha256": str(Sha256.of(rules.to_bytes())), "rule_snapshot": rules.to_dict(),
            "edits": [{**e, "output_text_sha256": digest} for e in edits], "candidates": candidates}
