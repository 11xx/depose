# Literal transcript correction rules

`ai_transcribe.corrections` validates `ai-transcribe-correction-rules/1` JSON and
returns literal spelling and case edits and review candidates over an original
utterance. It is a pure library: no provider, credential, filesystem or network
access. Rules are never discovered by converters or everyday render replay.

A rule document pins a tokenizer and Unicode policy. The ASCII tokenizer,
`ascii-letter-token/1`, uses
`identity-codepoints-ascii-case/1`. The tokenizer accepts ASCII letter tokens only;
all other code points remain identical. Each rule needs a unique id, `languages`
(empty means unrestricted), `match`, `case_policy` (`exact` or
`ascii-insensitive`), `replacement`, `reason`, and `action` (`apply` or
`candidate`). `left` and `right` each accept at most three literal tokens.
The ASCII tokenizer accepts only single-token rules.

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

The [personal dictionary](personal-dictionary.md) uses tokenizer
`unicode-bounded-literal/1` with policy `identity-codepoints-unicode-casefold/1`
and case policy `unicode-insensitive`. It matches complete literals, including
phrases, within one utterance. The matcher preserves source code-point offsets
when folding case, skips protected code and identifiers, and leaves overlapping
edits or edits that would trigger a second correction as candidates.

`CorrectionRules.from_bytes` rejects unknown fields, duplicate JSON keys and rule
ids. `correct_text` takes an exact source projection digest, utterance id and an
attributable language. Language-scoped apply rules become candidates without an
exact matching language; hints must not be passed as observed language. ASCII context
stays inside the utterance and cannot cross a newline or use protected tokens.
ASCII rules also protect non-ASCII chunks and refuse overlapping or
non-idempotent edits. Edits from either tokenizer use original code-point
spans, with corrected spans, text hashes, rule IDs, reasons and the
snapshotted rules.

`correct_text` results alone do not certify coverage, timing or corrected
evidence. Publication is the separate transform below.

## Publishing a correction

```python
from ai_transcribe.correct import correct

result = correct("/path/to/bundle", "/path/to/rules.json")
corrected = result.data["corrected_projection_id"]
```

```bash
ai-transcribe evidence correct JOB_ID --rules /path/to/rules.json
ai-transcribe evidence correct /path/to/bundle --rules /path/to/rules.json \
  --projection PROJECTION_ID --bundle-dir /path/to/correction
ai-transcribe evidence export /path/to/correction
ai-transcribe evidence export /path/to/correction --projection CORRECTED_PROJECTION_ID \
  --format vtt --output /path/to/exports/transcript.normalized.vtt
```

The command prints one `ai-transcribe-provider/1` envelope and uses the
provider command exit codes: 0 for a published correction and 2 for an invalid
request, including an incomplete projection or invalid rules. `--operation-key`
names the submission explicitly.

`ai_transcribe.correct.correct(source, rules, projection=None, bundle_dir=None,
operation_key=None)` applies one rule document to one verified projection and
publishes a [contribution](evidence-passes.md#contributions-over-retained-evidence).
`source` is a job handle or bundle directory; `rules` is the document bytes, a
path to them, or a `CorrectionRules` value. `projection` defaults to the bundle's
default selection: the latest contribution's projection, otherwise the primary
pass. No provider, credential, network, subprocess or model is involved.

The request freezes the source manifest digest, the selected projection
artifact, the rule document and its two digests, and goes through the job
store as enrichment does. The same source, projection and rules replay the
established job and publish nothing new. The default contribution directory is
`corrections/<request digest>` beside the source bundle. The returned envelope
names `bundle_dir`, the untransformed `projection_id` and the
`corrected_projection_id`. ASCII rules that overlap, cascade or edit across existing word
boundaries refuse before submission with `invalid-request` on
`rules` or `projection`. Both tokenizers require a recorded layer selection.

### Completeness

Before submission and again before publication, the transform accounts for
the selected projection against its recorded map, plan and coverage, not
against speech reaching the end of the media:

- each selected map region must be partitioned by the plan's executable cores;
- an unselected region must be non-speech that the region policy skipped;
- `transcribed-empty` windows and `not-selected` exclusions are complete;
- any `failed` or `not-attempted` coverage refuses. That covers failed and
  truncated generations, interrupted or indeterminate cloud requests, and
  windows that never started, including under a job whose processing succeeded
  with a partial result.

A refusal is `invalid-request` on field `projection`. Its recovery arguments
list each incomplete record with the windows it intersects. Nothing is
submitted or written, and the source bundle stays verifiable and convertible.

### Published evidence

The contribution inherits the source closure byte for byte and adds:

- the rule document as a `correction-rules` file, exactly as supplied;
- a `transcript-correction` record (`ai-transcribe-transcript-correction/1`)
  binding the source projection artifact, the rule document and its SHA-256,
  the canonical rule snapshot and its SHA-256, the completeness accounting,
  every edit and candidate, per-utterance source and output text digests,
  counts and `no_op`;
- the corrected projection, with its own projection ID and layer selection;
- a `contribution` record whose `projection` stays the untransformed selected
  projection and whose `correction` names the transformation record and the
  corrected projection artifact.

`verify_bundle` checks that the corrected projection is an inventoried closure
member whose digest matches the contribution's binding.

The corrected projection keeps utterance IDs, order, timing, speakers, region
labels, coverage and review flags. An ASCII edit replaces its token inside one
word and records that `word_index` (null for an utterance without words).
A Unicode literal edit carries source and output text spans, with
`word_index: null` and no words on the edited utterance. In the corrected layer
selection, corrected utterances and edited ASCII words name the transformation
record as their text supplier. Timing, language and speaker suppliers stay
those of the source. Recognizer confidence stays attached to the original
reading.

A language-scoped `apply` rule applies only where the utterance's window has
an attributable language: an identified language from an `identify-language`
pass, or the recognizer's own per-window observation. A supplied language hint
is not an observation, so those rules record candidates instead.

An empty or candidate-only rule set, or one whose rules match nothing, still
publishes a contribution: its transformation record has `no_op: true` and no
edits, and the corrected projection's text equals its source. Correcting a
corrected projection with the same rules changes nothing.

### Normalized exports

Conversion stays a reader: no converter discovers or applies rules, and a
render replays only what a contribution recorded. Rendering a correction
bundle (`ai-transcribe evidence export BUNDLE`, or `ai_transcribe.everyday.render`)
converts its corrected projection
through the ordinary Markdown and segment JSONL converters into
`transcript.normalized.md` and `segments.normalized.jsonl`, each with an
ordinary `.conversion.json` descriptor that `verify_conversion` replays byte
for byte. `transcript.md` and `segments.jsonl` keep describing the
untransformed selected projection. When another bundle owns the directory's
primary transcript, the names carry the route, as in
`transcript-<route>.normalized.md`. When a sibling correction already owns
that name, the start of the bundle's directory name, by default its digest,
follows the route, as in `transcript-<route>-<digest>.normalized.md`. Any
other export of the corrected projection selects it by ID, for example
`convert(bundle, projection=corrected, format="vtt", output=...)`. Applying
newer rules is a new correction, never a render option.
