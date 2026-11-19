# Personal dictionary

ai-transcribe reads `$XDG_CONFIG_HOME/ai-transcribe/dictionary.json` for a
new call that resolves a source and setup. With no `XDG_CONFIG_HOME`, the
directory is `~/.config/ai-transcribe`. A missing dictionary is empty.

```sh
ai-transcribe dictionary
ai-transcribe dictionary add Exampleword --setup notes --language en \
  --unambiguous Exampelword --mishearing Examplewords
ai-transcribe dictionary list
ai-transcribe dictionary check
ai-transcribe dictionary remove Exampleword
```

Bare `dictionary` prints help. `list` prints the JSON document, including
terms. `check` validates the file without printing the terms. `add` and
`remove` take the exact canonical spelling. Additions and removals are
serialized and published atomically. The file has mode `0600`. For manual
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

## Upload recipients

Authorize each exact `backend:model` in the selected setup's dictionary table
in `settings.toml`. The default is an empty allowlist. For example:

```toml
[setups.technical.routing]
model = "openai:gpt-transcribe"

[setups.technical.dictionary]
recipients = ["openai:gpt-transcribe"]
```

```sh
ai-transcribe run recording.ogg --setup technical --language en \
  --keyword Anotherword --retention none
```

A language-scoped entry can be sent when the request supplies that single
language tag. The actual upload route must appear in the setup's allowlist
and, if present, the entry's recipient list. Its adapter must support the
vocabulary control at an admitted price. Cloud access, ZDR, feature and cost
requirements still apply. The same restrictions apply per additional reading,
fallback, continuation and retry. The dictionary leaves route order and
selection to the request planner.

Direct OpenAI GPT Transcribe uses keyword parts. Direct OpenAI routes with
a supported prompt and the same audio tariff can carry terms in a
route-specific vocabulary block appended to the call's prompt.
OpenRouter's documented options do not qualify its vocabulary or prompted
tariffs for dispatch. For example, the `notes` setup on MAI-Transcribe 2 can
use local corrections even with an empty recipient list.

Repeat `--keyword` to add call-specific hints on routes that support it.
Explicit keywords keep the existing request validation. The dictionary adds
only terms that the call did not already supply.
For resume and cache identity, an evidence job keeps its resolved
route-scoped terms. An old job runs its stored request even if the
dictionary changes. Changing the resolved vocabulary can require a fresh
audio reading. Changing only correction rules leaves the audio job reusable.

## Corrections

`unambiguous` marks a mishearing the local correction engine may replace.
`mishearings` records candidates only. The matcher handles standalone ASCII
letter tokens and ASCII case variants. It skips protected spans such as code,
URLs and identifiers. A correction needs a producer-observed matching
language when the rule has a language. An upload language hint does not supply
that observation. Overlapping mishearings and potential cascades within a
setup are refused. Terms without mishearings can also be phrases or
non-ASCII text.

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
manifest, projection, rule snapshot, edits and candidates. Provider timing
and word confidence remain observations of the original reading.
An unavailable correction leaves the original job result usable and reports
the correction status separately.

Apply the current rules to an existing complete projection without submitting
audio:

```sh
ai-transcribe evidence correct ./bundle --dictionary --setup technical
```

For this command the default correction scope is `evidence`. Use
`--projection ID` to choose a specific reading. This also works on evidence
from a deferred job.
