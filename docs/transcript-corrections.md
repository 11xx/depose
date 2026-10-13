# Literal transcript correction rules

`ai_transcribe.corrections` validates `ai-transcribe-correction-rules/1` JSON and
returns single-token spelling/case edits and review candidates over an original
utterance. It is a pure library: no provider, credential, filesystem or network
access. Rules are never discovered by converters or everyday render replay.

The document pins tokenizer `ascii-letter-token/1` and Unicode policy
`identity-codepoints-ascii-case/1`. The tokenizer accepts ASCII letter tokens only;
all other code points remain identical. Each rule needs a unique id, `languages`
(empty means unrestricted), `match`, `case_policy` (`exact` or
`ascii-insensitive`), `replacement`, `reason`, and `action` (`apply` or
`candidate`). `left` and `right` each accept at most three literal tokens.
There are no regex, fuzzy, callback, domain-detection or multi-token rules.

```json
{
  "schema": "ai-transcribe-correction-rules/1",
  "tokenizer": "ascii-letter-token/1",
  "unicode_policy": "identity-codepoints-ascii-case/1",
  "rules": [{
    "id": "whisper-spelling",
    "languages": ["en"],
    "match": "whispr",
    "case_policy": "ascii-insensitive",
    "replacement": "Whisper",
    "reason": "literal spelling",
    "action": "apply"
  }]
}
```

`CorrectionRules.from_bytes` rejects unknown fields, duplicate JSON keys and rule
ids. `correct_text` takes an exact source projection digest, utterance id and an
attributable language. Language-scoped apply rules become candidates without an
exact matching language; hints must not be passed as observed language. Context
stays inside the utterance and cannot cross a newline or use protected tokens.
URLs, paths, emails, code spans, identifiers and non-ASCII chunks are protected
conservatively. Edits use original code-point spans, with corrected spans, text
hashes, rule ids, reasons and the snapshotted rules. Overlap and non-idempotent
cascades refuse the entire result.

A caller must verify selected-projection completeness and timed-word ownership
before publishing a corrected contribution. These library results alone do not
certify coverage, timing or corrected evidence. Corrected projection publication,
confidence removal and named normalized exports require that transform boundary;
ordinary `transcript.md` exports continue to describe the explicitly selected
projection.
