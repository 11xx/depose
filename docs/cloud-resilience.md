# Cloud retries and route availability

A chunk has at most three attempts, ten seconds per retry wait, and thirty
seconds of total scheduled waiting per chunk, with sixty seconds shared across
the entire job, by default. Network processing time is
separate: the HTTP transport uses a 120-second timeout and a 30-second connect
timeout. HTTP timeouts bound individual network operations, not an overall chunk or job
deadline. The total wait limit applies only to scheduled retry sleeps.

```toml
[cloud]
retry_max_attempts = 3
retry_max_wait_seconds = 30.0
retry_wait_cap_seconds = 10.0
retry_base_seconds = 1.0
retry_job_max_wait_seconds = 60.0
```

Attempts must be an integer from 1 to 10. Wait values must be finite numbers
from zero to sixty seconds for chunk waits and from zero to 3,600 seconds for
the job wait limit. A job's `cloud_retry` object overrides these keys;
unspecified keys use settings or built-in defaults. Submission retains every
resolved value. API overrides and CLI flags share this merge: supplying all
per-chunk keys still inherits the configured job wait limit unless explicitly
overridden. Retry policy is excluded from transcript reuse identity:
changing these settings or flags reuses an existing job. Its original policy
stays frozen. Stored signatures that included retry settings are checked against
the original submission before reuse; source/content changes still miss reuse.
If that signature check names a job absent from the store, a fresh job is
submitted and existing output bundles are retained.
CLI overrides use `--cloud-retry-max-attempts`,
`--cloud-retry-max-wait-seconds`, `--cloud-retry-wait-cap-seconds`, and
`--cloud-retry-base-seconds`, and `--cloud-retry-job-max-wait-seconds`. One
attempt disables retries.

HTTP 429, 500, 502, 503 and 504 are transient. A complete OpenRouter error
response without transcript output or reported charges is eligible under a
recorded failed-request billing assumption. A 429 or 5xx response must parse to an
object containing an `error` object; empty bodies and proxy HTML are `unverified`
and are not retried. A confirmed connection setup
failure (`ConnectError` or `ConnectTimeout`) is eligible for either backend.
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
attempt number, billing treatment, chosen wait and reason. Successful retries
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
the job's actual cost unknown. Reserved-but-unconfirmed spend is reported
separately from reported charges. Observed charges remain counted even on errors.

## OpenRouter transcription contract

The [speech-to-text guide](https://openrouter.ai/docs/guides/overview/multimodal/stt)
uses `/api/v1/audio/transcriptions`. Its structured MAI-Transcribe-2 example
requests `response_format: "verbose_json"` and
`timestamp_granularities: ["segment", "word"]`. Normalized timing fields belong
at the top level. Azure diarization is a provider option. Request evidence
records the forwarded `provider_options`, such as `{ "azure": {} }`, separately
from the reported provider. These options select neither Azure nor any other
provider. The MAI adapter requests this shape even before qualification, retaining
structure in response evidence. Projection remains chunk-timed until a live
qualification establishes returned provider/model identity and valid timing.

Transcription automatically balances providers. Chat provider controls such as
`order`, `only`, `allow_fallbacks`, `data_collection` and `sort` do not select
transcription providers. `provider.options` forwards provider-specific options
only. The guide specifies a sixty-second upstream processing timeout, so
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

## Job fallback and everyday reporting

Cloud fallback selects a route for the job before any chunk completes. Each
unavailable route exhausts eligible retries, then execution advances through
the resolved preset/backend order within the shared cost ceiling. Local routes
follow cloud routes only when `routing.fallback` allows that crossing. An
explicit model stays on its selected route; disabling local fallback still
allows other cloud candidates in a preset. Eligibility and runtime price
checks both govern dispatch.

A completed chunk commits the job to that transcription route. Subsequent
chunks still receive safe retries, but exhausted failures preserve a partial
transcript and stop. This prevents successful, billed chunks from being sent
again and keeps every transcript pass attributable to one route. Separate
`--also` passes retain their own route and projection. Supporting continuation
with mixed cloud routes requires a projection and pass contract that carries
route identity per chunk.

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

For each attempted route/pass `r` with `C_r` transport chunks, the per-chunk
scheduled-wait bound is `W = min(retry_max_wait_seconds,
(retry_max_attempts - 1) * retry_wait_cap_seconds)`. Without a shared job limit,
waiting could grow to `sum(C_r * W)`: long recordings multiply the chunk limit,
and fallback routes or additional cloud passes add their own waits. Transport
subdivision can increase `C_r`.

The shared job limit bounds scheduled retry waiting to
`min(retry_job_max_wait_seconds, sum(C_r * W))`. The budget spans every cloud
chunk, fallback route and `--also` pass in the job. A wait that cannot fit ends
retries with `job-wait-limit`; fallback eligibility is unchanged, and fresh route
requests can still execute without a retry wait. Zero excludes positive retry
waits. Scheduled waits reserve their duration before sleeping; cancellation
retains that reservation and records elapsed time. Network processing, local
work and operating-system scheduling overhead are outside this wait budget.
