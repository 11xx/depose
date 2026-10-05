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
