# Cloud timing fixtures

`openrouter-roster-2026-11-15.json` retains the 31 model IDs returned by the
public transcription catalog, with its source URL and response digest.
`openrouter-roster-2026-11-10.json` (31 IDs, the same response byte for byte),
`openrouter-roster-2026-10-21.json` (28 IDs) and `openrouter-roster-2026-10-10.json`
(25 IDs) are earlier snapshots in the same shape, and each roster contains the
one before it. They test dated roster completeness without a network request.

The JSON examples describe synthetic adapter responses for offline contract
tests. They do not qualify any production model or provider. `word-timing.json`
and `segments-only.json` provide complete timing; the other examples exercise
omission, invalid intervals, provider substitution and HTTP 429.

Production qualification requires a successful live response to locally
generated speech, a reported provider/model identity and valid timing for each
declared granularity. Its catalog record names the sanitized fixture and SHA-256.
Sanitization retains transcript, timing, model/provider and billing observations
while excluding request identifiers, headers, credentials and account data.

`scribe-v2-qualification-2026-10-10.json` and
`scribe-v2-medical-qualification-2026-10-10.json` retain successful live
responses to the same locally synthesized English sentence. Both requested
`verbose_json`, segment and word timing, and `tag_audio_events: false`.
Each contains one segment and 18 words plus an independently retrieved
ElevenLabs generation identity. Confidence values are provider-native
observations. The fixtures establish response normalization and supplier
identity, not general accuracy, diarization or word-boundary error rates.

`mai-qualification-429.json` is a sanitized live observation dated 2026-10-05.
One 5.319875-second locally synthesized clip requested MAI-Transcribe-2
`verbose_json` with segment and word granularities and intended provider `azure`.
HTTP 429 returned no model/provider identity, timing or billed cost. Its generic
error message replaces the upstream message; other retained fields describe the
synthetic input and request. The estimated cost was $0.0001477743 against a $0.02
total cap. This refusal does not qualify the route.

`mai-pacing-sequence.json` contains sanitized timing observations for 34 MAI
passes: 227 request durations, statuses, `Retry-After` values and scheduled
retry sleeps. Aggregate pass starts are relative to the earliest pass. A
request's relative dispatch time is reconstructed by adding previous durations
and sleeps to that pass start; no exact dispatch timestamps are available.
The ledger SHA-256 binds the source snapshot. Recording names, request/run IDs,
transcript text, generation IDs, paths and account data are excluded.

The replay test uses a fixed minimum-interval server model and the production
pacing learner, with shared process state and bounded job waiting. Model headers
are generated from remaining bucket capacity; retained statuses provide the
observed comparison count, not a causal server model. Results are simulations,
including refused waits, with assumptions described in the resilience guide.

`reading-parity.json` binds deterministic observations from offline jobs on
the response bodies above and on a scripted local worker stream. The digest
covers the retained request body hash, normalized source-time units, route
and supplier identity, timing decision, exported usage fields and the layer
states where applicable.
