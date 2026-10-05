# Cloud timing fixtures

The JSON examples describe synthetic adapter responses for offline contract
tests. They do not qualify any production model or provider. `word-timing.json`
and `segments-only.json` provide complete timing; the other examples exercise
omission, invalid intervals, provider substitution and HTTP 429.

Production qualification requires a successful live response to locally
generated speech, a reported provider/model identity and valid timing for each
declared granularity. Its catalog record names the sanitized fixture and SHA-256.
Sanitization retains transcript, timing, model/provider and billing observations
while excluding request identifiers, headers, credentials and account data.

`mai-qualification-429.json` is a sanitized live observation dated 2026-10-05.
One 5.319875-second locally synthesized clip requested MAI-Transcribe-2
`verbose_json` with segment and word granularities and intended provider `azure`.
HTTP 429 returned no model/provider identity, timing or billed cost. Its generic
error message replaces the upstream message; other retained fields describe the
synthetic input and request. The estimated cost was $0.0001477743 against a $0.02
total cap. This refusal does not qualify the route.
