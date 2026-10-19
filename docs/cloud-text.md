# Structured cloud text

Segment text supplies utterances in returned order. Without segments, each
nonempty line of top-level text supplies one utterance. Flat word arrays supply
timing only; they cannot supply chunk-only transcript text. Provider boundaries
remain separate when speaker ownership is absent.

MAI-Transcribe-2 requests `verbose_json`, segment and word granularities, and
`provider.options.azure.diarization.enabled = true`. Diarization supplies
chunk-local IDs for text assembly; it does not qualify native timing or establish
speaker identities across uploads. The independent timing qualification accepts
segment and word timing only with generation-lookup identity
`microsoft/mai-transcribe-2-20260903` from Azure and valid response intervals.
Missing identity or invalid timing retains the text; word timing requests use
the local alignment fallback when native words cannot be accepted.
`--no-mai-diarization` disables the default
request by omitting the diarization key, retaining `provider.options.azure: {}`.
`--mai-diarization` enables it. Native timing is accepted only for the
qualified request shape, so a request without diarization keeps chunk-only text
(`unqualified-option-combination`). Selection follows the same shape: without
diarization or an applied speaker request, a segment-timed job plans another
route, a word-timed job uses MAI only with local alignment, and an explicit MAI
route with `--timestamps segment` is an invalid request. `--diarize` (or
`--speakers`) requires the speaker request; `--speakers prefer|optional` sends
the same request. Labels
containing both chunk and speaker IDs are exposed once the generation lookup
confirms the qualified Azure supplier, and a response without labels keeps its
text while the speakers layer records the omission. Without a speaker request,
labels are absent from projected utterances, and the request records the hidden
`text-assembly` purpose. Direct OpenAI speaker labels follow the same explicit
chunk-scoping rule.
Alignment preserves the labels and their scope in supplying unit metadata.

Defaults can be configured in `settings.toml`:

```toml
[cloud]
mai_diarization = true
regroup_max_gap_seconds = 2.0
regroup_max_fragment_seconds = 0.8
```

`ProvideRequest.cloud_text` accepts these same keys. Effective values are frozen
with each submission and participate in everyday request reuse. Changing the
assembly settings requires a separate job. `ai-transcribe settings --json`
reports `cloud_text` independently of retry policy. A frozen submission without
a `cloud_text` table disables automatic MAI diarization. Its executed request and
cloud-request evidence carry `cloud_text_legacy: true`; its original submission
and digest remain intact.

## Alternating fragments

`chunk-local-alternating-fragments/1` considers consecutive segments within one
chunk. A candidate run alternates between exactly two speakers, and both must
occur at least twice. Every fragment after the initial lead-in must fit the
fragment duration limit. Both the adjacent-fragment gap and each speaker's
return gap must fit the gap limit. Times must be valid within the input and
starts must follow returned order. A speaker's sentence-ending `.`, `!`, `?`,
`。`, `！` or `？` closes that speaker's run. Missing ownership, a third speaker,
long fragments or gaps, and ordinary single interruptions preserve boundaries.

Each speaker's fragments join in their own returned order. Adjacent CJK
characters and punctuation join directly; other words receive a separating
space unless whitespace is already present. Resulting turns follow their first
start. Their approximate spans extend from the first fragment's start through
the latest fragment end. Recognized text is retained; spelling and speaker IDs
are not corrected. This rule is a conservative text heuristic, not verified
speaker diarization or word alignment.

Every OpenRouter `cloud-request` records `text_assembly`: rule, effective options,
source segment indices, chunk-local speaker IDs, merged text and provider spans.
Qualified timing retains nonempty provider segments instead of applying the
heuristic. Speaker labels pair by original source index; blank segments cannot
shift the labels of subsequent turns.
Every chunk-only turn retains its chunk's core interval, including regrouped
turns and separate fragments. Provider spans supply grouping evidence only;
they cannot establish coverage gaps, overlap reviews or enrichment ordering.
Projection `source_units` records `text_timing_basis: chunk-core`, the
input-relative `provider_span_input_seconds` for regrouped turns, and contributing
`fragment_indices`. Provider spans do not satisfy a segment or word timing
request. Exposed speaker IDs carry `speaker_scope: chunk-local`
in the projection header and in each supplying unit.

## Word ownership and chunk boundaries

Both structured cloud adapters require text agreement before attaching words.
Flat words are consumed in segment text order only across disjoint segment
intervals, with each word midpoint inside its segment
(`segment.start <= midpoint < segment.end`). Word endpoints can cross a segment
boundary; their original intervals remain intact. Overlapping segments require
explicit segment-owned words with full interval containment. Ambiguous ownership keeps segment timing and
records the reason; it never guesses which speaker supplied a flat word.

Chunk overlap ownership operates on the ordered projected utterance texts,
including regrouped turns and separate provider lines. It compares adjacent
chunk boundaries and distributes any accepted prefix cut across those
utterances. It does not regroup speakers, merge whole chunks, or inspect raw
word timing. Synthetic fixtures `alternating-speakers.json` and
`alternating-lines.json` exercise the same interleaved shapes with generic text.
They provide offline regression coverage and do not qualify a production route.

`whisper-boundary-jitter.json` is a synthetic Whisper verbose-JSON-shaped
response with a word ending at 1.02 seconds against a segment ending at 1.00.
It verifies text-ordered midpoint ownership without clipping word intervals or
qualifying a production route.

## Projection and export cost

Regrouping and word ownership retain provider text order. Dense region attribution
can supply hundreds of labels to each projected turn. Wire decoding resolves class
metadata once, and closure verification shares a projection's decoded records
within its operation. Work scales with the serialized attribution inventory;
projection and conversion preserve every attributed label. Shared label sets and
canonical catalogues retain each distinct attribution once, with digest-bound
references from utterances and exports. A synthetic regression
covers 400 words, 40 alternating segments and 600 detector frames through
projection, publication, export and conversion verification. Its bound compares
process CPU time against the same work at a fifth of the size and fails when cost
grows faster than the size raised to the power 1.5, so it rejects quadratic work
without depending on the machine's speed or load.
