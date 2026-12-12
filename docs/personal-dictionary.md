# Personal dictionary

depose reads `$XDG_CONFIG_HOME/depose/dictionary.json` for a
new call that resolves a source and setup. With no `XDG_CONFIG_HOME`, the
directory is `~/.config/depose`. The dictionary stays in the XDG config
directory when `--config` or `DEPOSE_CONFIG` selects a different TOML file.
A missing dictionary is empty.

```sh
depose dictionary
depose dictionary add Exampleword --setup notes --language en \
  --unambiguous Exampelword --mishearing Examplewords
depose dictionary amend Exampleword --unambiguous Exampulword
depose dictionary share Exampleword --setup evidence
depose dictionary list
depose dictionary check
depose dictionary remove Exampleword
```

Bare `dictionary` prints help. `list` prints the JSON document, including
terms. `check` validates the file and counts unscoped corrections without
printing terms. Use the exact canonical spelling. `remove` removes every
grant for that spelling. Edits are serialized and published atomically.
The file has mode `0600`. For manual
edits, preserve the private mode and avoid concurrent command-line edits.

The same entry, with an optional recipient restriction, as a complete file:

```json
{
  "schema": "ai-transcribe-dictionary/1",
  "entries": [
    {
      "term": "Exampleword",
      "setups": ["notes", "technical"],
      "recipients": ["openai:gpt-transcribe"],
      "language": "en",
      "unambiguous": ["Exampelword"],
      "mishearings": ["Examplewords"]
    }
  ]
}
```

Only `term` is required per entry. Omitted or empty `setups` includes all
setups. Omitted or empty `recipients` lets the term use any permitted route of
the selected setup. Specify either list with repeatable `--setup` or
`--recipient` on `dictionary add`. Recipient restrictions govern uploads.
Local corrections use the setup and language scopes. An omitted language
includes every language. Use lowercase tags such as `en` or `pt-br`.

## Edit and share

For personal speech, [open the dictation dictionary](desktop-dictation.md#teach-a-spelling)
or use explicit scopes. For example, to correct a name on a desktop and in
personal voice notes, then add a second spelling and move the first to review:

```sh
depose dictionary add Foldmark --local-only --setup dictation --setup notes --unambiguous "fold mark"
depose dictionary amend Foldmark --unambiguous Foldmarc
depose dictionary amend Foldmark --drop "fold mark" --mishearing "fold mark"
depose dictionary share Foldmark --setup evidence
```

`amend` can set the complete setup list with repeated `--setup` options.
`--drop` removes a mishearing, ignoring capitalization. When multiple
grants exist, select one by `--for-setup`, `--for-rule` or `--spelling-only`.
`share` adds the spelling to a setup with no mishearings. Without an explicit
`--recipient` this has no effect on transcript text or uploaded vocabulary.
`--local-only` on add or amend prevents term upload even when a setup
allows a recipient. Omitting `--setup` on add still applies to all setups.

The desktop helper defaults to `dictation`. To include an additional named
local dictation setup on new writes, set `voice_setups = ["local_dictation"]`
under `[dictation]` in the TOML configuration and define that local setup.
Existing entries retain their explicit scopes. Voice notes are a separate
choice in the helper.

Version 1 dictionaries remain readable. The first write requiring separate
permissions publishes `ai-transcribe-dictionary/2`. Each entry grants a
spelling and its optional rules to the named setups. Multiple entries may
share a spelling. The boolean `hints` controls eligibility to send that
spelling and a new document `generation` protects edits against stale saves.
Previously eligible terms keep that eligibility, subject to their existing
restrictions. Upgrade every reader before using version 2. Earlier readers
reject the new format. Retained audio requests and historical correction
snapshots keep their original settings.

## Upload recipients

Authorize each exact `backend:model` in the selected setup's dictionary table
in `config.toml`. The default is an empty allowlist. For example:

```toml
[setups.technical.routing]
model = "openai:gpt-transcribe"

[setups.technical.dictionary]
recipients = ["openai:gpt-transcribe"]
```

```sh
depose run recording.ogg --setup technical --language en \
  --keyword Anotherword --retention none
```

A language-scoped entry can be sent when the request supplies that single
language tag. The actual upload route must appear in the setup's allowlist
and, if present, the entry's recipient list. Its adapter must support the
vocabulary control at an admitted price. Cloud access, ZDR, feature and cost
requirements still apply. The same restrictions apply per additional reading,
fallback, continuation and retry. The dictionary leaves route order and
selection to the request planner.

Direct ElevenLabs Scribe v3 accepts keyterms, including phrases. It validates
the deduplicated union of the caller's keywords and that route's permitted
dictionary terms. Scribe accepts up to 1,000 terms, at most 50 characters and
five words per term, and excludes angle brackets, braces, square brackets and
backslashes. Any keyterms incur a surcharge. More than 100 terms incur at least
20 billable seconds on each upload. A plan accounts for each padded chunk.
Dispatch and retries reserve their actual upload windows against one job
ceiling. See [the Scribe price and evidence contract](transcription-catalog.md#direct-elevenlabs-scribe-v3).

Direct OpenAI GPT Transcribe uses keyword parts. Direct OpenAI routes with
a supported prompt and the same audio tariff can carry terms in a
route-specific vocabulary block appended to the call's prompt.
OpenRouter Scribe v2 and Voxtral Mini and Small Transcribe 3 accept
top-level keyterms on their qualified plain-text requests. Scribe v2 adds
a per-audio-second charge when any terms are sent. An unavailable or stale
conditional price blocks that upload. A `notes` setup on MAI-Transcribe 2
can still apply local corrections with an empty recipient list.
[Measured vocabulary controls and prices](stt-roster-2026-11-19.md#request-qualifications)

Repeat `--keyword` to add call-specific hints on routes that support it.
Explicit keywords keep the existing request validation. The dictionary adds
only terms that the call did not already supply.
For resume and cache identity, an evidence job keeps its resolved
route-scoped terms. An old job runs its stored request even if the
dictionary changes. Changing the resolved vocabulary can require a fresh
audio reading. Changing only correction rules leaves the audio job reusable.

## Corrections

`unambiguous` marks a mishearing the local correction engine may replace.
`mishearings` records candidates only. A literal mishearing can be a number,
an accented word or a phrase. Matching uses Unicode case folding and requires
word boundaries on both ends. Internal spaces and accents are literal. Code,
URLs and identifiers are protected. For example:

```sh
depose dictionary add Sevenfold --mishearing 7
depose dictionary add Foldmark --unambiguous "fold mark"
depose dictionary add Café --language por --unambiguous cafê
```

A language-scoped correction requires an exact producer-observed tag. Use
the tag the route reports, such as `por` for Portuguese from direct Scribe.
A caller language hint only constrains upload scope. Mutually exclusive
setup or language scopes can assign the same mishearing to different terms.
Identical mishearings and direct replacement chains are refused in
overlapping scopes. Edits that overlap or would trigger a new edit are
reported as candidates instead. Existing rule snapshots use the tokenizer
and Unicode policy recorded in their rule document.

`none` and `receipt` return corrected primary text and matching segments.
Layer observations in JSON describe their original readings. `none` leaves
no job or receipt. `receipt` adds usage measurements without keeping terms
or transcript text.

An evidence run returns the original primary text and segments. A waiting
`provide` returns the original bundle handle. When a complete primary reading
matches rules, either command publishes a separate correction bundle and
returns a `dictionary_correction` binding
with its manifest digest and corrected projection ID. The correction
bundle keeps the original reading and the correction contribution.
`evidence view` shows both readings. Select the corrected projection ID to
consume the corrected reading. The contribution identifies the input
manifest, projection, rule snapshot, edits and candidates. Edits name
half-open code-point spans in the source and corrected utterance. A corrected
utterance carries its text and segment bounds. The original reading retains
its native words and confidence.
An unavailable correction leaves the original job result usable and reports
the correction status separately.

Apply the current rules to an existing complete projection without submitting
audio:

```sh
depose evidence correct ./bundle --dictionary --setup technical
```

For this command the default correction scope is `evidence`. Use
`--projection ID` to choose a specific reading. This also works on evidence
from a deferred job.
