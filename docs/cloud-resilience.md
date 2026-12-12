# Cloud retries and route availability

A chunk has at most three attempts for ordinary transient failures and eight
for an eligible 429 carrying a positive `Retry-After` within the retry wait cap.
The default bounds are ten seconds per retry wait, thirty seconds of retry
waiting per chunk, and sixty seconds of retry waiting shared across the entire
job. Pacing has a separate allowance of ten seconds per planned transport chunk. Network processing time is
separate: the HTTP transport uses a 120-second timeout and a 30-second connect
timeout. HTTP timeouts bound individual network operations, not an overall chunk or job
deadline. Retry and pacing sleeps use separate allowances.

An inference run opens its HTTP client at first dispatch and closes it when
the run exits. It shares the client across chunks, retries, continuation
routes and generation lookups. Each operation uses its own timeout and
backend credential. Response cookies are discarded. A standalone
reconciliation owns a separate client, and local-only work opens none.
Public catalog metadata uses an anonymous client.

```toml
[cloud]
retry_max_attempts = 3
retry_max_wait_seconds = 30.0
retry_wait_cap_seconds = 10.0
retry_base_seconds = 1.0
retry_job_max_wait_seconds = 60.0
retry_rate_limit_max_attempts = 8
pacing_max_interval_seconds = 10.0
pacing_wait_seconds_per_chunk = 10.0
rate_limit_chunk_fallback = true
generation_lookup_max_seconds = 20.0
```

Ordinary attempts must be an integer from 1 to 10; rate-limit attempts accept
1 to 20. The attempt limit counts all dispatches for the current chunk. Only
a qualifying 429 extends that limit; a subsequent 5xx or setup failure uses
the ordinary limit. Wait values must be finite numbers
from zero to sixty seconds for chunk waits and from zero to 3,600 seconds for
the job wait limit. These are [request](request.md) fields under `cloud`,
without flags: the settings file, a setup, a request document or
`--set cloud.retry_max_attempts=1` sets them. One attempt disables retries,
including the larger rate-limit budget. `cloud.pacing_wait_seconds_per_chunk`
is the pacing allowance per planned transport chunk (zero to sixty seconds).
A job runs under the values of the request it was submitted with. These fields
are excluded from transcript reuse identity: a call that differs only in them
reuses a finished job, while a changed source misses reuse. If the transcript
directory names a job absent from the store, a fresh job is submitted and
existing output bundles are retained.

HTTP 429, 500, 502, 503, 504 and Cloudflare edge statuses 520–524 are transient.
A complete OpenRouter error response without transcript output or reported charges is eligible under a
recorded failed-request billing assumption. A 429 or ordinary 5xx response must
parse to an object containing an `error` object; empty bodies and proxy HTML are `unverified`
and are not retried. OpenRouter edge statuses 520–524 remain `unverified`,
including JSON errors and proxy HTML, but permit bounded retries when the response
is complete and contains neither transcript output nor reported charges. Each
dispatched edge attempt is counted at its estimate; no refund or zero charge is
established without billing evidence. The cost ceiling caps the accumulated
reservations. Edge failures use the ordinary attempt and wait bounds. A confirmed
connection setup failure (`ConnectError` or `ConnectTimeout`) is eligible for either backend.
HTTP 400, 401, 403 and 404 are never retried. Direct OpenAI error responses
have no failed-transcription billing guarantee established by this adapter,
so they are not retried.

`Retry-After` accepts integer seconds or an HTTP date, clamps past dates to
zero. A header asking for more than the individual cap ends retries on that
route with `retry-after-exceeds-cap`; execution can advance through the existing
fallback order without retrying early. Otherwise wait is
`min(cap, base * 2 ** (attempt - 1)) * uniform(0.5, 1.0)`.
A wait that would exceed the total allowance ends retries; the adapter does
not shorten it to fit. Each dispatch has its own durable attempt and authority
check. Each `cloud-request` evidence record retains the HTTP status, allowed
rate-limit/request-identification headers, exact retained response bytes,
attempt number, billing treatment, chosen wait and reason. Dispatch records
include `dispatched_at_utc` (UTC ISO 8601) and `dispatch_job_offset_seconds`
(monotonic seconds from pipeline start, shared across routes and passes).
Known credential and connection-setup refusals retain null timestamps and do
not move the route's dispatch clock. Confirmed responses and ambiguous delivery
retain the transport invocation's timestamp; response receipt publishes that
captured start time rather than substituting completion time. Benchmark spend records carry
the same fields at their guarded transport boundary and retain the allowed
response headers. Successful retries
carry `retried=true`. Authorization and cookies are excluded from headers.
A retry wait has a scheduling record before sleeping and a terminal request
record with completed or cancelled wait state and elapsed time. Ctrl-C during
a wait cancels the request evidence, inference and job without another dispatch;
the completed HTTP dispatch retains its original outcome. The request's
`dispatch_failure` field retains that dispatch's status and problems beside
the cancellation status. CLI and usage exports
retain the cancelled wait and any reserved spend.

Read/write timeouts, connection resets after dispatch, interrupted or oversized
responses, transcript output in an error response and reported charges do not
permit retry. Ambiguous delivery retains an indeterminate attempt and stops
fallback. Every dispatched transient failure retains its reserved estimate, including
when evidence labels it `documented-unbilled`. That label records an assumption;
it establishes neither a refund nor a zero cost. Before another attempt,
`exceeds()` checks the shared reservation against the job ceiling. No wait or
retry is scheduled when another estimate would breach it. Successful responses
use the exact reported `usage.cost` or `usage.total_cost`; absent reports leave
the job's actual cost unknown until generation metadata confirms the charge.
Reserved-but-unconfirmed spend is reported
separately from reported charges. Observed charges remain counted even on errors.

## Route pacing

A process retains pacing state independently for each backend/model route.
A 429's `Retry-After` raises its minimum dispatch interval and establishes a
cooldown from response receipt. When an accepted dispatch occurred within the
pacing cap, its elapsed time through the 429 response is added to `Retry-After`
to learn the full spacing rather than only the remaining cooldown. Older
accepted dispatches do not inflate spacing. Evidence retains that calculation's
basis, observed elapsed time and header delay. Request headers `X-RateLimit-Limit`,
`X-RateLimit-Remaining`, and `X-RateLimit-Reset` (also the `-Requests` variants)
can establish spacing as reset delay divided by remaining capacity, or the
limit when remaining is absent. Zero remaining establishes a full reset
cooldown. Resets accept epoch seconds, HTTP dates, seconds, or durations such
as `2s` and `1m30s`. Token-limit headers are retained but do not establish
request spacing. Unrecognized or malformed values are retained without inference.

Learned intervals only increase during the process lifetime and are bounded by
`pacing_max_interval_seconds` (default ten, range zero to sixty). Zero disables
pacing. A server cooldown exceeding the individual pacing cap refuses dispatch
until it fits; it is never shortened to send early. Different routes have
independent state. Dispatch, pacing and response observation are serialized
per route, including concurrent jobs in one process. State is not persisted
across process restarts. Retry sleeps already elapsed satisfy the cooldown;
pacing only schedules the remaining delay before a dispatch, anchored to the
last accepted dispatch rather than a rejected request. Scheduled pacing waits
consume `pacing_wait_seconds`, independently of the retry wait limit. Their
job allowance is `pacing_wait_seconds_per_chunk * sum(C_r)`, where `C_r` is the
transport chunk count of each attempted cloud route/pass plan, including
continuation plans and upload subdivisions. Each plan allocates its allowance
before dispatch. Pacing evidence and outcomes retain allocated chunk counts,
allowance, spent waits and rate-limit provenance. Scheduled and terminal wait
evidence includes cancellation and elapsed duration. No transport reservation is made
for a refused or cancelled pacing wait.

Allowed response headers include `Retry-After`, every `X-RateLimit-*`,
`X-Generation-ID` and `X-Request-ID`. Retained transcription evidence can carry
`Retry-After` and `X-Generation-ID` without request-capacity headers; absence of
capacity headers requires pacing learned from 429s.

## OpenRouter transcription contract

The [speech-to-text guide](https://openrouter.ai/docs/guides/overview/multimodal/stt)
uses `/api/v1/audio/transcriptions`. Its structured MAI-Transcribe-2 example
requests `response_format: "verbose_json"` and
`timestamp_granularities: ["segment", "word"]`. Normalized timing fields belong
at the top level. Azure diarization is a provider option. Request evidence
records the forwarded `provider_options`, such as `{ "azure": {} }`, separately
from the reported provider. These options select neither Azure nor any other
provider. The MAI adapter retains structure in response evidence. Native timing
requires the catalog qualification, matching generation-lookup provider/model
identity and valid timing. Missing or substituted identity retains chunk-timed
text; word requests use the separate local alignment fallback.

Transcription automatically balances providers. Chat routing controls such as
`order`, `only`, `allow_fallbacks` and `sort` do not select transcription
providers. The [transcription routing contract](https://openrouter.ai/blog/tutorials/transcription-on-openrouter/#how-does-provider-routing-work-for-transcription)
supports `provider.zdr` as a data policy. When effective request policy requires
ZDR, each upload carries `provider.zdr: true` alongside any supplier options in
`provider.options`. Catalog eligibility records endpoint availability and the
retained HTTP body or recipe records the directive sent. The guide specifies a
sixty-second upstream processing timeout, so
long recordings need chunks; this is separate from client transport timeouts.

The [limits reference](https://openrouter.ai/docs/api_reference/limits) says
model limits vary and adding keys does not increase capacity. Rate limits
return 429 and can expose `X-RateLimit-*` headers. It recommends exponential
backoff and honouring `Retry-After`. The
[error reference](https://openrouter.ai/docs/api_reference/errors-and-debugging)
describes that header on 429/503, plus certain transient in-flight-budget 402
responses. This adapter's retry status set excludes 402.

The speech-to-text guide documents request shape, provider routing and the
sixty-second upstream timeout; it makes no statement about failed-request
billing. The
[reliability explanation](https://openrouter.ai/blog/insights/reliability-failover/)
says “a few 429 paths and partial outputs have slipped through” billing and
recommends hard spend limits. A failure without reported usage therefore does
not establish a zero charge. The cost ceiling reserves each dispatched attempt
so failed and retried requests count toward the worst-case estimated spend.
Provider activity and usage reports establish actual billing; prices or charges
above the estimates can still exceed an estimate-based ceiling.

## OpenRouter generation metadata

The [generation reference](https://openrouter.ai/docs/api/api-reference/generations/get-request-&-usage-metadata-for-a-generation)
documents authenticated `GET /api/v1/generation?id=...`. The ID must match
`^gen-[0-9A-Za-z-]+$` and contain at most 128 characters. Its OpenAPI response
schema includes `stt` in `data.api_type`, so transcription is represented in
the metadata contract. The response fields include:

| Field | Meaning |
| --- | --- |
| `data.model` | Model used for the generation |
| `data.provider_name` | Served provider name; nullable |
| `data.total_cost` | Total generation cost in USD |
| `data.upstream_inference_cost` | Upstream provider charge; nullable, distinct from total cost |
| `data.finish_reason`, `data.native_finish_reason` | Generation and provider finish reasons; nullable |
| `data.cancelled` | Cancellation indicator; nullable |
| `data.provider_responses` | Upstream attempts, including fallbacks; nullable |
| `data.provider_responses[].status` | Upstream HTTP status; nullable |

There is no top-level generation `status` field in this schema. An upstream
status describes a provider attempt, not the lookup's HTTP status or the
client's transcription outcome. The reference documents lookup errors,
including 404 and 429; these do not establish a transcription charge.

The [API overview](https://openrouter.ai/docs/api_reference/overview#querying-cost-and-stats)
describes querying statistics after request completion, without a publication
delay, readiness signal, or availability SLA. The
[logs guide](https://openrouter.ai/docs/guides/features/logs)
describes metadata access for completed generations and upstream attempts;
its upstream-request view excludes failures before upstream dispatch. Neither
guide describes lookup results for a failed transcription carrying
`X-Generation-ID`, including HTTP 429, or defines missing-record
semantics for such failures. Schema support for STT and upstream attempt
statuses alone does not establish failed transcription lookup behavior.

The [transcription tutorial](https://openrouter.ai/blog/tutorials/transcription-on-openrouter/)
states that failed transcription is unbilled under Zero Completion Insurance.
The [insurance reference](https://openrouter.ai/docs/guides/features/zero-completion-insurance)
describes token-usage protection for error finish reasons or zero completion
tokens with a blank finish reason, while auxiliary services can still incur
charges. These statements describe billing policy, not the existence or
publication time of a failed transcription's generation record. A missing
record, null provider, error status, or policy statement supplies neither
per-request zero-cost evidence nor served identity. Retained failed-request
reservations remain unconfirmed until billing evidence establishes their cost;
structured timing requires observed served identity and valid timing.

### Lookup reconciliation

After all cloud transcription dispatches in a job, metadata lookups reconcile
each retained generation ID. Transcription is not retried during this phase.
Lookup failure or unavailable metadata leaves the transcript usable and its
cost unconfirmed. For jobs with dispatched cloud requests, Ctrl-C records a
cloud user-cancellation observation, retains completed text and billing evidence,
and stops lookup and enrichment work. Cancellation before reconciliation finalizes
response-usage costs with metadata lookups disabled; zero response costs retain
their unconfirmed reservations. Each lookup has its own
`cloud-generation-lookup` evidence, with retained response bytes, HTTP statuses,
attempt timestamps, elapsed time, retry waits and failure types. The original
`cloud-request` evidence is immutable. `cloud-generation-request` and
`cloud-generation-inference` records connect reconciled observations to it.

The in-job phase looks up the oldest dispatches first, with three attempts per
ID, at most 64 lookup dispatches, and a short scheduling allowance independent
of job size. `[cloud].generation_lookup_max_seconds` defaults to twenty
seconds and accepts finite values from zero to twenty. Zero disables in-job
metadata requests; billing evidence and unconfirmed reservations are still
recorded. The field is part of the job's request and is excluded
from transcript reuse identity. Native cloud segment and word timing is
accepted only for chunks whose lookup confirmed the served identity, so a job
requesting segment or word timestamps scales its in-job phase with its `U`
unique generation IDs as `reconcile` does: `min(512, max(64, 3 * U))`
dispatches and `min(300, max(15, 4 * U))` scheduling seconds, never fewer
seconds than the configured allowance. Such a job keeps retrying a succeeded
request's ID that returns 404 until that allowance runs out, oldest dispatch
first, so metadata published seconds after the transcription still confirms the
identity; failed requests' IDs keep three attempts. A configured zero disables
that phase as well. Remaining confirmations can be retrieved with
`depose evidence reconcile` after the transcript is available. Network operations have a timeout of at
most two seconds, clipped to the remaining scheduling allowance; an operation
already in progress can finish beyond that allowance. Responses are capped at
256 KiB. Lookups are serialized across jobs in the process, with at least
250 milliseconds between dispatches. A lookup 429's `Retry-After` establishes
a shared cooldown; an over-budget cooldown prevents another lookup rather
than sending early. Missing records (404), transient server errors and
transport failures permit bounded retries. Authentication failures and invalid
generation responses stop that ID's lookup. IDs are cached within the job;
reusing a completed job reuses its retained reconciliation without network
requests. IDs left unresolved by these bounds remain unconfirmed.

A usable metadata response must echo the generation ID and declare
`api_type: "stt"`. Only a finite, nonnegative `total_cost` confirms a lookup
charge. `first_observed_available_at_utc` and elapsed seconds since transcription
dispatch record when the client first found the record; they do not claim its
server publication time. Nullable finish reasons and upstream status fields
remain observations and do not imply zero cost. Exact served model strings,
including dated versions, and provider names remain distinct from requested
model aliases. A structured-timing qualification names the exact served
model/provider; a different version, conflicting response-body identity, or
invalid timing degrades timing. Lookup identity alone never qualifies a route.
For word-timing jobs, local alignment is decided after reconciliation: segments
still missing words use the existing alignment fallback, including unavailable
lookups, model substitutions and invalid provider timing. Native valid words
are preserved. Job word and utterance counts describe selected pass projections;
provisional projections remain available as evidence.

A received OpenRouter response without `X-Generation-ID` is labelled
`no-generation-created`, with `unconfirmed: true`. This is the strongest
available observation: there is no ID to query, but header absence cannot
prove that the server created no billing record or charged nothing. An absent
ID cannot confirm a zero charge. Zero response usage, with or without an ID,
remains unconfirmed unless generation metadata confirms the zero. Its
unconfirmed reservation stays in the conservative total. Explicit positive
response usage remains billing evidence. A transport failure with no response
is labelled `response-unavailable`, since generation creation is unknown. A
response withheld because it could carry a credential records no header, so
its request is labelled `response-withheld`: its positive reported cost stands
and a zero or absent one stays at the estimate.

`usage.json` and the CLI separate confirmed charges, the conservative estimated
total, and reserved unconfirmed spend. They also report the count and reserved
cost of `no generation created (unconfirmed)` requests. Per-request usage
includes the cost source, confirmation state, served identity and lookup
evidence. Generation exports allow model, provider, charge, timestamps, latency,
finish reasons and audit IDs; account identifiers, origin, referrer and arbitrary
provider fields remain only in bundle evidence. The total actual cost remains unknown while any dispatched request's
cost is unconfirmed. Confirmed lookup charges replace their reservations only
after dispatches have stopped, including a confirmed zero for a failed request.
Estimates govern admission during transcription; reconciliation cannot
retroactively make a refused retry executable.
The CLI cost report ends with a one-line `depose evidence reconcile` hint when
an unresolved request has a generation ID, including reused jobs and regenerated
exports. The hint names the retained bundle; requests without a generation ID
require billing evidence from another source. Reusing a reconciliation contribution
also reports the bundle containing its latest cost outcome.

### Later reconciliation

```sh
depose evidence reconcile /srv/media/evidence \
  --bundle-dir /srv/media/reconciled-evidence --json
depose evidence export /srv/media/reconciled-evidence \
  --output-dir /srv/media/exports
```

`reconcile` reads a verified local bundle and looks up retained unresolved
generation IDs. It makes metadata GET requests, without transcription,
media acquisition, model loading or alignment. Each invocation has a fresh
bounded lookup phase, so records unavailable during the original job can be
retrieved later. Confirmed STT metadata with served identity is reused from
the source evidence; requests without an ID remain unconfirmed.
This command scales its allowance with `U` retained unique generation IDs:
three attempts per ID, `min(512, max(64, 3 * U))` dispatches, and
`min(300, max(15, 4 * U))` scheduling seconds. The in-job lookup setting does
not restrict later reconciliation, including when it is zero.

The output is a separate, self-contained bundle containing the source's
artifacts as logical bytes and additional reconciliation evidence. `--bundle-dir`
must be outside the source bundle and empty; without it, a unique output is created
under a sibling `reconciliations` directory. The original bundle, manifest,
request records and projections are unchanged. The contribution records the
source manifest digest and the previous cost outcome. Rendering the contribution
uses its latest reconciled costs and identities, with the same metadata
export allowlist. Use the returned bundle as the source of another reconciliation
to retain confirmed metadata and query only the remaining unresolved IDs.

The command leaves transcript timing unchanged. Ctrl-C stops the phase,
records cancellation in the contribution and returns exit status 130; completed
lookup evidence and the original transcript remain available.

## Job fallback and everyday reporting

Cloud fallback selects a route for the job before any chunk completes. Each
unavailable route exhausts eligible retries, then execution advances through
the resolved preset/backend order within the shared cost ceiling. Local routes
follow cloud routes only when `routing.fallback` allows that crossing. An
explicit model stays on its selected route; disabling local fallback still
allows other cloud candidates in a preset. Eligibility and runtime price
checks both govern dispatch.

Complete HTTP 520–524 errors from either OpenAI or OpenRouter can activate
another eligible route before any chunk completes, provided they contain
neither transcript output nor reported charges. Direct OpenAI errors remain
unverified and are not retried on the same route.

An eligible exhausted 429 or OpenRouter edge status 520–524 after completed chunks can continue the remaining
cores on the next eligible cloud route in the resolved order. The default
`rate_limit_chunk_fallback = true` favours completion for automatic cloud
routing: completed chunks are retained, never resent, and the continuation's
remaining padded estimate must fit alongside every retained reservation.
`cloud.rate_limit_chunk_fallback = false` disables continuation for a job. An explicit model has no alternate
route. The continuation uses only cloud candidates with the same resolved
region policy, preserving the pass's selected audio; it never crosses to local.

A complete 429 classified `documented-unbilled` or OpenRouter edge status
520–524 classified `unverified` permits continuation.
Exhaustion includes attempt and wait bounds and an over-cap `Retry-After`.
A paced retry refused before dispatch preserves eligibility from the immediately
preceding safe 429. A pacing refusal after a successful response can continue when the route's
interval was learned from a complete, documented-unbilled 429. This provenance
is retained across successful requests and jobs in the process while the learned
basis remains in effect. Replacing that basis clears its continuation eligibility;
a complete, documented-unbilled 429 can establish eligibility for the replacement.
Pacing refusals
learned only from successful-response capacity headers do not permit rate-limit
continuation.
Reported charges, output-bearing errors, unverified bodies outside edge statuses,
ambiguous delivery, cancellation and other HTTP failures stop with a partial transcript. A
continuation that fails on another eligible 429 or edge status may advance again; other failures
on that route stop. The billing label records an assumption, and every failed
attempt's reservation remains counted. Completed chunks can differ in supplier
and output style; users requiring a single route can disable continuation.

A mixed pass retains each original inference and dispatch alongside continuation
plans and the combined inference. Its pass and projection carry `chunk_routes`,
including successful empty chunks. Markdown and segment JSONL exports attribute
each utterance through its source window. CLI and usage reports enumerate the
chunk routes and all suppliers used. `usage.json`, the summary and route
reports retain `route_suppliers`, with each route's backend, requested model,
reported models and reported providers. Missing reported identities stay empty.
A multi-route pass marks its engine and model `mixed`; its backend is retained
when shared by every route, otherwise it is `mixed`. Transport subdivision applies independently
to remaining cores and its original parent relationships stay in referenced
transport evidence. Text and overlap ownership follow the shared projection
rules. Separate additional passes retain their own full audio and route policy.

The everyday CLI prints routes tried, final transcription routes, retry count,
and each scheduled wait with its chunk, attempt, duration and reason. Cost
output preserves every reported decimal digit represented by the response
parser; unknown actual cost stays explicitly unavailable alongside its estimate.
Known reported subtotals are shown as incomplete when another request has no
cost report. Failed-request billing assumptions and reserved-but-unconfirmed spend are
labelled separately. Reusing
a job prints its recorded route/wait history and job cost with zero cost for the
current invocation. `usage.json` contains the same `route_report` object.


## Job waiting bound

For each attempted route/pass `r` with `C_r` transport chunks, let
`A = max(retry_max_attempts, retry_rate_limit_max_attempts)` (or one when
ordinary retries are disabled). The per-chunk retry-wait bound is
`W = min(retry_max_wait_seconds, (A - 1) * retry_wait_cap_seconds)`.
Retry waiting across every cloud route, chunk and pass is bounded by
`min(retry_job_max_wait_seconds, sum(C_r * W))`. A retry wait that cannot fit
ends retries with `job-wait-limit`.

Each dispatch may additionally schedule at most `pacing_max_interval_seconds`.
The total pacing allowance is `pacing_wait_seconds_per_chunk * sum(C_r)`.
A pacing wait that cannot fit is refused with `pacing-total-wait-limit`; one
above the individual cap is refused with `pacing-wait-exceeds-cap`. With the
defaults, sixty transport chunks have a separate 600-second pacing allowance
and a sixty-second retry allowance. Zero excludes positive waits from the
corresponding allowance. An independent route without a pending cooldown can
still execute. Scheduled waits reserve their duration before sleeping;
cancellation retains that wait reservation and records elapsed time. Network
processing, lock contention, local work and operating-system scheduling
overhead are outside these allowances. CLI usage reports split pacing and
retry waiting and retain the pacing allowance.

The pacing allowance scales with chunk count and has no absolute job cap.
At the defaults, a three-hour recording with 180 sixty-second transport chunks
allocates 1,800 seconds (about thirty minutes) per attempted route plan;
fallback, continuation and additional passes each add an allowance for their
own planned chunks. With two-second chunks and sixty seconds of pacing allowance
per chunk, one such plan allocates ninety hours. These are waiting allowances,
not predicted elapsed times. An overall wall-time ceiling would require a
separate job-deadline policy and implementation.

## Modeled timing replay

The sanitized timing fixture contains 34 MAI passes and 227 requests from a
retained sequential transcription probe: 123 HTTP 200s and 104 HTTP 429s.
Its rate-limit headers range from one to six seconds. Pass starts retain
relative aggregate timing; request dispatch times are reconstructed from
transport durations and scheduled retry waits. They omit per-request storage
and scheduling overhead and are not observed dispatch timestamps.

The offline replay uses a capacity-one token bucket: an accepted request
consumes capacity until a fixed interval elapses, and an early request receives
429 with the remaining interval rounded up as `Retry-After`. There is no external
traffic, provider switching or changing capacity. Both comparisons keep the
same request slots, retained transport durations and original retry sleeps,
even after a modeled success. The pacing comparison runs the production learner,
shares route state across passes, and enforces the default ten-second pacing
cap and separate sixty-second retry allowance. Its modeled pacing plan has
one chunk per retained request slot and allocates ten seconds for each slot;
this isolates scheduling without simulating chunk completion. Unaffordable
waits stop the pass and remaining slots are counted as undispatched.

| Modeled interval | Unpaced 429s | Paced 429s | Denied slots admitted with pacing | Undispatched slots | Added pacing seconds |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 second | 32 | 1 | 31 | 0 | 278.810 |
| 2 seconds | 99 | 1 | 98 | 0 | 541.886 |
| 3 seconds | 120 | 1 | 119 | 0 | 879.428 |
| 4 seconds | 131 | 1 | 130 | 0 | 1088.996 |
| 6 seconds | 157 | 1 | 156 | 0 | 1525.623 |

All counts in this table are simulated. Admitted slots count only a baseline
modeled 429 that becomes a dispatched modeled success, excluding undispatched
slots. These models do not reproduce every retained status or identify the
real server limit. Keeping retry slots and sleeps after modeled successes
isolates scheduling and can exaggerate waiting compared with execution that
stops retrying after success. The replay predicts neither recording completion
nor paid cost savings. Dispatch timestamps and pacing evidence are required to
measure live behaviour.

## Chunk text ownership

Word-timed output owns words whose midpoint lies in the half-open chunk core.
Chunk-only output uses local text alignment across adjacent, completed cores
with shared input context. Units use Unicode NFKC normalization, case folding
and punctuation separation; CJK units are individual characters. With an EN/PT
language hint, single-token number words from zero through twenty and the tens
through ninety match digits. Portuguese feminine forms and common spelling
variants are included. Compound number phrases are not interpreted.

Each boundary window contains at most `floor(shared_seconds * rate)` units,
capped at 32 words or 64 CJK characters. The generous search rate is eight words
or sixteen CJK characters per second. Mixed units consume the sum of their
respective duration allowances. Expected shared units are
`shared_seconds * min(rate, (left_units / left_input_seconds +
right_units / right_input_seconds) / 2)`. The required run length is
`max(floor_units, ceil(0.55 * expected_shared_units))`, where `floor_units` is
three words or four CJK characters. Density is estimated from supplied chunk
text, not inferred word timing.

The longest contiguous normalized run must reach the left tail's end or leave at
most one trailing unit, and start within the first four right units. An offset
on either side requires one extra matched unit. The run needs three distinct
units; word runs also need two units outside a fixed EN/PT function-word list
and numeric tokens. Both chunks must contain surrounding text beyond the run.
An immediately repeated phrase, equally strong competing positions, or a run
continuing beyond the bounded window prevents merging. A matching motif of three
to six words with two content units, or four CJK characters, repeated within
either boundary window also prevents merging. A matching two-word content motif
repeated in both windows does the same. These guards include shifted matches
across repeated content phrases; function-word motifs do not trigger them.
Weak matches, gaps, absent context, incomplete output and timed output retain
both copies.

Boundary comparisons apply any preceding prefix cut before checking for empty
text. A merge requires distinct surrounding text and retains a nonempty right
suffix. A shared boundary between completed chunk-only outputs records `empty-output`
when either chunk has no segments or empty text. Missing, incomplete or timed
output records `missing-incomplete-or-timed-output`, including timed words
outside the owned core.

The left chunk keeps its spelling and punctuation. The right projection omits
everything through the shared run, including up to three preceding unmatched
units. Raw responses remain intact. The projection header's `chunk_text_overlap`
records each boundary's rule, language, search windows, expected size, threshold,
matched length, offsets and decision reason. Merges also retain the normalized
run, original left tail, omitted right prefix and owner. Across a continuation
boundary, the merge keeps the left chunk's route and removes a prefix supplied
by the right chunk's route; `chunk_routes` and boundary evidence record both.

Text alignment does not establish timestamps or exact acoustic ownership.
Different wording, compound numbers and short or repetitive overlaps can retain
duplicates. Trailing unmatched left units stay owned by the left chunk; unmatched
right-leading units are treated as alternate renderings of shared context.
A sufficiently distinct real repetition at a boundary can still resemble
shared context, so every decision remains auditable.

Enrichment rebuilds chunk-only text from retained native rows before combining
it with accepted word timing and evaluating boundary ownership across remaining
chunk-only pairs. When a remaining chunk-only pair already has a recorded coarse
cut, that cut is replayed once in its original decision language after
validating the recorded offsets, phrase ownership, and remaining distinct
surrounding text against any preceding or compatible neighboring cuts; unchanged
chunk-only cues keep their prior text, intervals, identities, review flags, and
suppliers rather than rediscovering matches under a different enrichment
language. Compatible accepted prefix or suffix adjustments from a neighboring
timed window remain in force alongside an adjacent recorded coarse cut whenever
the recorded cut still retains distinct surrounding text. A change in surrounding
script can change the search window for new matches. When that happens,
`max_units` describes the current search and `recorded_max_units` retains
the limit under which the selected passage was matched. When a boundary has a
recorded overlap cut and only one neighbor is timed, reconciliation assigns one
owner per overlapped portion using the timed window's pre-filter word ownership
for that exact occurrence:

- When the left window is timed and the right window remains chunk-only, the
  right window omits the contiguous matched prefix that the left window keeps
  (together with any original right-leading unmatched units) and restores only
  the missing suffix. Keeping the full matched phrase preserves the original
  prefix cut (`bounded-local-alignment`); keeping a proper prefix applies a
  partial prefix cut (`partial-timed-overlap`); dropping the entire matched
  phrase restores the raw right text and records a declined merge
  (`missing-incomplete-or-timed-output`).
- When the right window is timed and the left window remains chunk-only, the
  left window omits the contiguous matched suffix that the right window keeps
  in its core (along with any trailing unmatched left units beyond that split),
  recording `partial-timed-overlap`. Dropping the entire matched phrase into
  left padding leaves the left window intact and records
  `missing-incomplete-or-timed-output`.
- When a newly aligned window cannot prove correspondence with the recorded
  overlap occurrence (for example, when alignment rewrites or normalizes tokens),
  has a non-monotonic drop across the matched phrase, or would cause a cut (or
  colliding cuts on a chunk-only neighbor) to leave empty text or collide with
  an adjacent coarse cut, the merge declines that alignment and preserves the
  prior selected text, timing, cue identity, and boundary lineage (whether
  coarse or previously aligned). When a carried (already-timed) neighbor on a
  recorded-cut boundary has uncertain ownership, the merge preserves the
  chunk-only neighbor's prior selected text, identity, and boundary record
  instead of restoring raw text. When both neighbors are timed, word-midpoint
  core ownership governs each window and the boundary records
  `missing-incomplete-or-timed-output`.

Reconciled and deactivated boundaries preserve their original cut metadata in
`source_overlap` alongside `retained_left_units`, so subsequent enrichments
reconcile against that exact original cut independent of already-selected text
even after a prior pass restored the full overlap or when the same phrase
repeats legitimately elsewhere in a window. Each provably unchanged chunk-only
utterance on a reconciled boundary keeps its prior ID, supplier metadata, and
review flags even when another utterance in the same window changes; changed or
recovered utterances cite only the preceding rows that contributed to them in
`source_utterance_ids` (or an empty list when recovered from a previously
removed row), falling back to window-level ancestry only when row-level
correspondence cannot be established.

When a selected text supplier is a literal correction, enrichment keeps that
window and its connected, recorded overlap cuts intact. Native offsets cannot
locate spelling edits or attribute a mixed row to a single supplier. Independent
windows can still receive timing. Blank rows wholly inside a removed span stay
outside the reading and subtitle exports.

Historical projections without ownership metadata replay without text cuts
during evidence viewing and export; when a later enrichment accepts alignment
on another window, remaining chunk-only pairs are cut normally and record fresh
boundary decisions in the enriched projection's header. If no window accepts
alignment, the source text and ownership header pass through unchanged. Fully
removed text segments produce no utterance or subtitle cue, and text review
flags describe the owned text. Restored units use their regenerated native
review flags; merge-level reviews retain their window attribution without
duplicating flags for the same target and reason.
