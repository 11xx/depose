# Evidence provider library

[Evidence passes](evidence-passes.md) defines independent layers, explicit
alignment and language passes, and immutable contribution bundles.
[Evidence for programs](evidence-view.md) defines the verified command
interface and attributed external synthesis contributions.

`depose.domain` defines stdlib dataclasses and string enums. Wire objects
support `to_dict`, `to_bytes`, `from_dict`, and `from_bytes`. JSON uses UTF-8,
finite numbers, unique object keys, and deterministic key order. Wire class field
declarations and resolved type hints are cached per process. Readers reject
unknown contract fields and enum values; evidence record `kind` and `data` are
extensible strings and JSON objects, so unfamiliar producer records remain
readable without interpreting their payload.

Opaque identifiers contain a kind and 128 random bits. `OpaqueId.mint` creates
identities; `OpaqueId.parse` reads identities. `Sha256.of` and `Sha256.parse`
identify bytes, never jobs or attempts. Identical bytes can belong to distinct
observations. Producer identities record package, version, source revision and
whether that source was modified; unknown build coordinates are null.

## Pipeline and retention

Both explicit evidence runs and everyday transcription submit durable jobs.
When a job needs transcription, the runner orders acquisition, custody, audio
preparation, region selection, planning, inference, reconciliation, projection
and summary. Each stage consumes the preceding values and returns its own.
Media and native tracks use paths for streaming access. Producers supply the
metadata, clock, route, request and inference observations that later stages
need.

Successful cloud attempts eligible for generation lookup keep a private
scratch copy of their retained response bytes. Reconciliation can verify the
copy against the attempt and interpret one body at a time with the qualified
supplier identity. A withheld response never enters scratch. The job removes
its scratch on exit, and the original retained response remains in the bundle.

A stage can yield a publication or dispatch checkpoint before it continues.
The runner passes the checkpoint to the evidence sink and resumes the stage
with its acknowledgement or failure. Subsequent passes can use the acknowledged
artifact identities and input records to describe their provenance. The sink
publishes the request representation before admitting a paid attempt and
commits that attempt's authorization before invoking the provider. It keeps
the evidence for failures and interruptions at the same checkpoints and
publishes the verified manifest last.

Job replay, export and enrichment read and verify evidence at their persisted
input boundaries. Enrichment passes those inputs to the same language,
alignment and layer-selection stages used in a transcription run.

## Schemas

`ai-transcribe-evidence/1` is an `EvidenceManifest` with bundle and job IDs,
producer, status, artifact inventories (`files`, `records`, `projections`),
gaps and fallback observations. Each artifact carries a relative path, byte
length, SHA-256 and role. `EvidenceRecord` carries an ID, extensible kind,
producer, effective options, status, explicit references, opaque data and
fallbacks. Only the explicit `references` fields establish closure edges.

`ai-transcribe-transcript/1` and `/2` are JSONL: one `TranscriptHeader`, followed by
`Utterance`, `Coverage`, and `ReviewFlag` records. The header identifies the
projection, job, segmentation, plan, producer, options and evidence references.
Utterances preserve text, speaker, words, source-time intervals, timing origins,
region IDs and attributed region labels. Timing origins are `engine`, `aligned`,
`interpolated`, `chunk-only`, or `untimed`; untimed text has null endpoints.
Coverage names `not-selected`, `transcribed-empty`, `failed`,
`not-attempted`, or `classification-unknown`. A review flag attributes a concern
to a producer and exactly one subject: `utterance_id`, or `coverage_id` with
null `utterance_id`. Coverage reviews can describe empty vocal output without
inventing an utterance. An absent `coverage_id` retains the utterance-only form.
Flags do not remove text.

`ai-transcribe-provider/1` is a `ProviderEnvelope` containing an operation,
optional job ID, mutation receipt, status, handles, counts and typed problems.
Bodies are opt-in through explicit reads of handles. A receipt identifies the
mutation, job, operation key and request digest.
Optional `data` carries operation metadata such as a provider page or route plan;
it does not contain acquired media or transcript bodies.

## Route catalog

`depose.catalog` reads every route from one data file, `catalog.toml`
in that package: cloud rows, local rows, presets, special modes, use cases and
what is known of each feature on a route. `catalog.data` validates the file
into the typed rows of `catalog.rows`; no code in the package names a model, a
price or a date. Cloud presets and the CLI's
model table describe cloud routes. The local catalog contains faster-whisper
`large-v3` and `turbo`, priced at zero USD and explicitly `unqualified`.
Their native segment and word timing capabilities and English, Portuguese and
Chinese language support are declarations, not qualification results; the
language list is not exhaustive.

`catalog_snapshot()` contains all route metadata, the snapshot date and ordered
preset membership. `catalog_digest()` hashes its canonical JSON with SHA-256.
Mapping and codec-set iteration order do not affect the digest; route metadata
and preset candidate order do. Installed assets and credentials are separate
observations and do not change catalog identity.

## Model listing

```python
from depose.provider import ProviderBounds, ProviderPolicy, provider_list
from depose.setups import resolve

policy = ProviderPolicy(resolve(call={"cloud.price_max_age_days": 30}))
page = provider_list(policy, 600, bounds=ProviderBounds(limit=20))
```

Listing returns an `ai-transcribe-provider/1` envelope. Its `data` contains route
metadata, the catalog and observation scope digests, the effective page limit,
omitted counts before and after the page, and a continuation cursor. Envelope
counts state total, returned, omitted and eligible routes. The page also retains
the policy the request states. Limits are 1..100;
each cursor binds the duration, the request, the catalog and observed route state.
Asset, credential, price or policy changes refuse continuation with
`scope-advanced`, naming `model list` as recovery. Invalid cursors receive
`invalid-request`. Restarting observes the current scope.

Every route carries engine/model identity, native versus chunk-only segment
timing, native versus unavailable word timing, declared languages, dated price
evidence, the duration-based cost estimate and explicit `unqualified` status.
Cloud language rosters are unknown (`null`); language hint cardinality follows
the route's request contract. Local catalog language declarations are a
non-exhaustive set; other imported manifests have unknown language support.
Declared languages are known-supported hints. Other local hints remain eligible
and carry a passing `language` check with reason `undeclared-language` in listing,
route plans and retained route-plan evidence. The engine validates the hint;
an explicit local route never substitutes a cloud route if inference rejects it.
Listing checks prepared audio input and requested timing, hint count, prompt,
keyword and diarization support. It does not acquire or prepare media.

Cloud price observations carry independent dates and primary sources; the
catalog snapshot date does not refresh them. A price is written in the unit its
source quotes and has a standard rate and, where one applies, a promotion with
its own rate, last day, sources and observation date. The rate charged on the
policy's `as_of` date is the promotion's through its last day and the standard
rate after it; that rate, with its own observation date, decides the estimate,
the ceiling check and freshness. Price evidence for a row with a promotion
states both rates and whether the promotion was applied. Listings order routes
by the standard rate. Roster shutdown announcements
include announcement, shutdown and observation dates, service and source.
Listing and resolution retain these as route metadata and warnings, including
skipped routes. A shutdown warning does not itself change route eligibility.

**Scribe catalog routes.** `openrouter:elevenlabs/scribe-v2` and
`openrouter:elevenlabs/scribe-v2-medical` are explicit `--model`/`--also`
candidates. Short live probes on 2026-10-10 accepted WAV, Ogg, MP3, FLAC, M4A
and WebM; Portuguese without a language hint remained Portuguese. Uploads use
the common OpenRouter Ogg/Opus policy. Short format acceptance does not establish
long-file limits or accuracy across languages.
Both have ZDR-listed ElevenLabs endpoints. The 2026-10-10 catalog observation
is approximately $1.833333 per 1,000 audio minutes during OpenRouter's 50%
launch discount, ending 2026-10-19 at 08:00 PT; the undiscounted rate is about
$3.666667. The listing and budget estimates use the undiscounted rate so a job
ceiling does not depend on the promotion remaining active. Price observations
are snapshots, not live quotes.
The [Scribe benchmark observations](stt-presets-2026-10-10.md) separate
independent accuracy, vendor clinical results and measured route behavior.

[OpenRouter's Scribe guide](https://openrouter.ai/blog/announcements/elevenlabs-on-openrouter/)
documents `verbose_json`, word timestamps and `provider.options.elevenlabs`
options for diarization, speaker count, audio-event tags, verbatim policy and
seed. Both routes have qualified native segment and word timing. Speech requests
set `tag_audio_events: false` so sound tags cannot contaminate spoken-word timing
or text. Missing generation identity or inconsistent timing still degrades the
observation explicitly. Diarization and keyword hints remain unsupported by this
adapter; a provider feature does not silently enable an unverified output.

The direct [ElevenLabs conversion endpoint](https://elevenlabs.io/docs/api-reference/speech-to-text/convert)
accepts recorded audio as multipart with `model_id=scribe_v3`. The first
`--language` sets the primary language and subsequent hints set secondary
languages. Repeat `--keyword` for up to 1,000 keyterms. A free-text prompt is
unsupported. `--speakers` requests chunk-local diarization and the wire
requests word timestamps. Segment boundaries can be derived from those
word intervals. The provider's native word `logprob` retains its scale
and can be exported with `--word-confidence optional`. If a response omits
model identity, its log probabilities are scoped to that attempt.

The bundle retains the full provider response. Text comes from the
authoritative transcript, and spacing and audio-event tokens are excluded
from the lexical word list. The verified view includes observed audio events
with their own source-clock times and dispatch evidence. Speaker IDs appear
only when supplied. Language codes and any reported language probability
remain attributed to the attempt.

Speaker-count bounds, event tagging, text policy, seed, number formatting,
and character timestamps are documented provider controls. Required requests
for a layer or parameter without an available request contract are refused.
Synthetic fixtures exercise the documented wire shape. Live feature
qualification requires retained observations of actual dispatches.

Eligibility is independent of qualification. Each route reports separate checks
for offline mode, engine installation, model verification, credential presence,
input support, data policy and price. Cloud is allowed by default; offline mode,
`allow_cloud=False` or an unmet `require_zdr` restriction disallows it. Costs are
estimated from media duration and the catalog's comparable per-minute rate,
including rates labelled as observed estimates. The default ceiling is 0.20
USD per job. `ProviderPolicy` holds the resolved [request](request.md) and reads
every such value from it: `routing.prefer`, `routing.fallback`,
`cloud.max_cost_usd`, `local.gpu_memory_margin_mb` and the rest.
`cloud.price_max_age_days` defaults to 90; `as_of` defaults to the
local calendar date. Evidence older than that limit, future-dated evidence and
unknown rates yield `cost-unverifiable` with a null estimate. A verifiable
estimate above the ceiling yields `cost-ceiling-exceeded`. Local provider
charges are invariant at zero; hardware and electricity costs are not estimated.

Listing verifies runtime and owned or borrowed model bytes with persistent reuse keyed by
complete inventory stat facts, without constructing HTTP
clients, importing engines, probing hardware, loading weights or starting
workers. It reports CPU and CUDA profiles separately and accepts only runtime
locks matching the packaged profile. Friendly names `large-v3` and `turbo`
resolve to retained manifest digests; their labels are supplier assignments,
not a verification of model family. Other retained manifests are listed by
digest. Local eligibility establishes asset availability, not GPU usability,
memory sufficiency or worker startup; execution must check those separately.
File changes invalidate reuse; packaged locks and the worker digest are checked
on every observation. Successful inventory hashes and complete stat facts are
retained under the data root in `local/verification`; missing, corrupt or
unreadable records require full rehashing and atomic replacement.
`models verify` and `local status --verify` force full rehashing. The worker
verifies its model before engine import using the same persistent record,
rehashing whenever stat facts differ. Inference evidence records runtime and
model verification as `full-sha256` or `stat-matched-record`, with `hashed_at`,
`hash_method` and `observed_at`. Planning skips local asset observation when
the request permits only cloud routes; model listing
observes all routes.
Borrowed verification also keys reuse on resolved blob identities and their
complete stat facts, retaining the full hashing time separately from each
observation time.

Credential presence comes from the key resolver's configured sources: the
store recorded for the backend in the key registry, the default Secret Service
item, or the one-off environment variable. The observation returns no key, runs no lookup
command and unlocks nothing; a backend with no configured source yields
`credential-absent`, and a recorded store that cannot be asked yields
`credential-store-missing`, `credential-store-empty` or
`credential-store-refused`, the reason dispatch would give. Dispatch resolves the key from the same sources, so a
route a plan calls keyless has no key at dispatch either. A caller may supply
its own observation as `credentials={"openai": True}` (or another backend's
equivalent); this is a presence observation, not dispatch authority.
[Keys](usage-examples.md#keys) describes the sources.

An invalid packaged runtime lock produces an unavailable envelope with
`engine-not-installed`, field `runtime.lock`, and manual recovery to restore the
packaged locks and requirements. Listing and planning preserve the same refusal.

## Route plans

```python
from depose.provider import ProviderPolicy
from depose.resolution import RoutePlan, resolve_plan
from depose.setups import resolve

policy = ProviderPolicy(resolve(call={"routing.preset": "balanced", "cloud.price_max_age_days": 30}))
envelope = resolve_plan(policy, 600)
plan = RoutePlan.from_dict(envelope.data)
```

`resolve_plan` returns an `ai-transcribe-provider/1` envelope with a deterministic
`RoutePlan` in `data` for one pass of the request over audio of the given
duration. The plan retains the duration, the pass's `route` or `preset`, the policy, catalog
snapshot digest, observation scope digest, ordered eligible routes, each route's
activation and rationale, and every skipped route's selection and eligibility
reasons. It performs the same local observations as listing and dispatches
nothing. Qualification remains `unqualified`; eligibility does not promote it.

A preset request orders kinds by `prefer` (`local` or `cloud`). Local models use catalog model order
and then CUDA/CPU profile order, followed by other retained local manifests in
digest order. Cloud candidates use the preset's declared order, filtered by
credentials, input, data policy and the per-job price ceiling.
`routing.preset` is `balanced` unless the request sets it. `resolve_plan(policy,
duration, route=...)` plans an explicit pass by the full
route ID returned by listing, such as `local:faster-whisper:cuda:large-v3` or
`openai:gpt-transcribe`, and includes only that route; it does not expand into
a preset. Unknown selections produce `invalid-request`; an empty eligible plan
produces `route-exhausted` with the deterministic operations that remain.

Planning also reads `routing.backend`, `routing.sort` and `routing.for`. Backend selection
restricts routes and disables cross-kind fallback; cloud speed ordering
preserves kind preference. A use case selects the catalog model it designates,
the unique cloud candidate with its highest positive use-case leaning, and plans
it as an explicit route: the plan holds that one route, retains it as
`route`, and has no preset. An explicit route naming
another model, or a backend excluding the designated one, is `invalid-request`;
an ineligible designated route is skipped with its reasons and nothing replaces
it. `tech` plans as `technical`, and a job keeps `technical` as its `routing.for`. The catalog
snapshot binds the leanings that designate each model and the aliases as well as
preset membership, and a catalog with no unique top positive leaning for a use
case fails validation. Explicit route selection keeps its single route.
With `routing.fallback` false, only the preferred kind is
planned; its typed refusal offers allowing fallback or using the other kind.
Native timestamp requirements append the special timestamp route to the preset.
Diarization filters the preset to speaker-capable candidates, then appends
other catalog candidates declaring diarization; an explicit or designated route
plans only itself and is eligible only when it declares diarization. Eligibility checks
apply the backend, credentials, data policy and verified cost ceiling to every
candidate. Route reports expose `speaker_scope: "chunk-local"` for diarized inference.
Local routes incompatible with the requested
capabilities are skipped, rather than receiving unsupported hints.

The request's `features` fields are the requested features. A required feature adds a `features` eligibility check
whose failure reason is `feature-unsupported`, with the route's
`unsupported_features`; like `input-unsupported`, it skips a route rather than
refusing with it, and a preferred kind left without routes still offers allowing
fallback or using the other kind. A preferred feature stable-sorts each
kind's routes by the number of preferred features they apply, after `sort`; local
and cloud keep their order, and an explicit or designated route has nothing to
reorder. An optional feature changes no order or eligibility, only the scope
digest. Each planned route records every requested feature's `mode` and
`decision`, `apply` or `unsupported`.

A route's native segment and word timing is judged
for the provider options the request forwards on it, built as execution builds
them: MAI asks for diarization when speakers apply on it or `cloud.mai_diarization` is true.

Speakers follow the diarization request contract: a route applies them when it
declares diarization, outside word timing, and only while no `max_speakers` is
requested, since no route qualifies that parameter. Every other feature needs an
available (`qualified` or `contract`) descriptor admitting its parameters and an
implemented application. `word_confidence` has both on the Scribe routes and
local faster-whisper; `sound_events`, `text_policy` and `seed` are unsupported on
every route.

`initial` activates the first eligible preferred route or an explicit route.
`local-unavailable` activates subsequent local routes and the first cloud
candidate only when local execution is unavailable. Unavailability is absence
of an installed engine, an unverified model, failed hardware preflight,
inability to start the worker, insufficient resources during model load,
or an unavailable required region provider.
These conditions are recorded as `engine-not-installed`, `model-not-verified`,
`preflight-unavailable`, `worker-start-failed`, `local-resources-unavailable`
and `regions-unavailable`;
`cloud_fallback_allowed(reason)` accepts only that set.
Cloud-preferred plans place local routes after the cloud candidates with
`cloud-route-unavailable` activation. Missing credentials, failed connection
setup, provider unavailability, excessive cost and unverifiable or stale prices
can activate those local routes. Subsequent cloud candidates also use
`cloud-route-unavailable` activation. Poor,
empty, partial, cancelled or failed inference results never activate cloud
fallback. A plan's cloud candidates are conditional options, not authorization
to retry successful-empty output or to send another indeterminate attempt.

An executor retains the chosen manifest/runtime identities and rechecks
availability and price before dispatch. It records the actual unavailability
reason, destination and cost estimate in the job and bundle. Price evidence
and the catalog snapshot must be retained as evidence when executing a plan;
the listing's metadata and digest alone are not bundle closure artifacts.

## Status and recovery

Status fields stay independent:

- `processing`: `not-run`, `running`, `succeeded`, `abstained`, `failed`,
  `unavailable`, `cancelled`, `indeterminate`.
- `result_kind`: `nonempty`, `successful-empty`, `partial`, `none`.
- `reference_integrity`: `intact`, `missing`, `corrupt`, `erased`, `unknown`.
- `context_currency`: `current`, `stale`, `unknown`.

The closed `ErrorCode` vocabulary covers operation-key conflicts, unverifiable
or excessive cost, invalid bundles or requests, exhausted routes, absent engines
or unverified models, missing authority, indeterminate dispatch, publication
conflicts and storage failures. `Problem` carries recovery operations with
arguments. Callers supply the concrete recovery coordinates to `Problem.make`.
`bundle-invalid` always names its failing field and has no retry. An exhausted
route includes the deterministic capabilities that remain. Indeterminate
attempts recover through observation, not automatic dispatch.

Cost estimates record duration, per-minute price, estimated USD, ceiling
(default 0.20 USD) and price evidence. Unknown prices and estimates are null.
Fallback observations retain source route, destination route, reason and cost
estimate; these types do not perform routing or authorize expenditure.

## Provider operations

```python
from depose.jobs import JobStore
from depose.provider import submit, run, job_status, job_result, provide
from depose.setups import resolve

with JobStore("/path/to/job-store") as store:
    request = resolve(setup="evidence", call={
        "source.location": "/path/to/media.webm", "source.info_json": "/path/to/media.info.json",
        "output.bundle_dir": "/path/to/bundle", "routing.preset": "balanced"})
    submitted = submit(request, operation_key="example-operation", store=store)
    result = run(submitted.job_id, store=store)
    status = job_status(submitted.job_id, store=store)
    verified_result = job_result(submitted.job_id, store=store)
```

Each operation returns `ai-transcribe-provider/1`. A job takes a resolved
[request](request.md) with a `source.location` and an `output.bundle_dir`;
the reference lists every field. `routing.model` names one model, `routing.also`
names extra passes, and without a model the request's preset or use case
chooses. Presets filter candidates by the requested capabilities;
explicit models, a use case's designated model and extra routes refuse
unsupported hints and required features with `invalid-request` before submission.
The `features` fields `speakers`, `sound_events` and `word_confidence` take a
mode (`off`, `optional`, `prefer` or `require`); `text_policy` and `seed` take
a value and have their mode in `text_policy_mode` and `seed_mode`; `max_speakers`
(at least 1) bounds requested speakers. A clean text policy with sound events,
`max_speakers` without speakers, and required speakers with word timestamps are
refused. A `routing.for` with a
`routing.model` naming another model, or a backend excluding its designated model, is
also `invalid-request`; a preset beside it does not apply. Language, prompt and keyword values reach the engine request.
The local worker accepts one language hint. Cohere without a hint plans a
separate faster-whisper language-identification pass and consumes its per-window
observations; unsupported languages retain typed window outcomes. OpenRouter accepts one language hint;
OpenAI fields follow each catalog route's declared contract.

All passes acquire and prepare once and share the segmentation and base chunk
plan. Cloud upload subdivisions are recorded child intervals of that plan.
A `transcription-passes` record identifies the primary projection and every
route's projection, inference, processing status, segmentation, executed plan
and shared source plan. The consumer summary describes the primary pass;
`provider-outcome` records total estimated and reported job cost. Every extra
route shares the job's cumulative cloud budget. Repeated extra routes and an
extra route already executed as the primary are reused within the job.

Explicit faster-whisper requests also accept `profile` (`cuda` or `cpu`) and
`compute_type`: CUDA supports `float16` and `int8_float16`; CPU supports `int8`.
A compute override requires an explicit profile. Defaults are FLOAT16 on CUDA
and INT8 on CPU. Unset profile/compute fields are omitted from persisted requests and their
operation-key identity.
Relative local paths are bound to absolute paths at submission. `provide(request,
wait=True)` submits and runs synchronously. `wait=False` only submits; it does
not start a background worker. Omitting `store` uses the default job directory.
An operation key replays its receipt and established result. `run` starts at
most one pipeline attempt per submission, including under concurrent callers.
An interrupted or indeterminate attempt is observed rather than redispatched.

The pipeline attempt is persisted and granted by `DispatchAuthority` before
acquisition or execution. Standalone calls use `LocalDispatchAuthority`.
Remote requests are separate child attempts under the authorized pipeline.
Each child is durably registered and granted before its transport is called.
Only one child may be active; an indeterminate child blocks further dispatch.
Child outcomes describe requests, while the pipeline outcome owns job status,
result handles and terminal problems. Request failures retained on child
attempts remain historical evidence when another eligible route succeeds.
Parent linkage is retained in the job store.
Execution acquires media, prepares Opus and reference PCM, builds a
full-duration map and chunk plan, resolves routes, runs the selected engine,
projects its output, writes a summary, and publishes the manifest last.
`run(..., progress=callable)` calls `progress(phase, **detail)` as each phase
starts: `acquire`, `prepare`, `regions` (`provider`), `identify-language`,
`transcribe` (`route`), `chunk` (`route`, `chunk`, `chunks`) before each cloud
request and as the local worker starts each chunk, `align`, `reconcile` when
cloud requests were made, and `publish`. Local `chunk` calls come from a thread
that reads the worker's output file while the worker runs; it only reads, and
it stops before `run` continues. Progress is presentation only: nothing
records it, and an exception the callback raises is ignored. Enrichment jobs
report no progress.
Disposable media and stage scratch files are removed after publication or failure.
`retain_pcm=True` keeps the reference PCM as an inventoried evidence artifact.
`retain_source=True` requests source keeping through the configured hold, with
bundle retention as fallback, and preserves derived prepared Opus.
`keep_source_in_hold=True` requires an available hold and forbids local source
fallback. The job request freezes the keep policy and custody settings;
`source-custody` records the selected disposition and verified receipt or local
retention. A historical submitted snapshot with an omitted `retain_source`
field cites the acquired source and retains prepared Opus; operator settings
apply to unsubmitted requests. See [source custody](evidence-storage.md#source-custody).
The bundle keeps supplied or downloaded info JSON when available, native worker
JSONL and logs, worker requests, model/runtime identity snapshots, catalog and
price evidence, map, plans and projections. Acquisition records source SHA-256,
size, local path or URL, format selection, info JSON identity, container and
streams. Preparation records the prepared identity, PCM identity and clock.
Native Opus preparation uses audio-only inputs verbatim. Opus inputs with
video or other non-audio streams are remuxed into audio-only Matroska with stream
copy and preserved source timestamps. Derived Opus uses bitexact encoding for
[digest-checked reproduction](evidence-storage.md#source-custody).
Absent supplier metadata stays unknown; local acquisition does not fabricate an
info JSON file. No operation installs engines or downloads models. OpenAI and
OpenRouter routes execute through the cloud engine.

Preset selection uses the resolver's configured kind preference and fallback policy. Explicit local engine
and model selection chooses the first eligible profile for that model, retaining
its manifest digest; it does not expand into a preset. Asset preflight is
repeated before worker start. Hardware or engine setup failures before chunk
inference are `preflight-unavailable`; inability to start is `worker-start-failed`. Runtime
usage-lock refusals before launch are `worker-start-failed`. Engine absence or
model verification failure are the other fallback triggers. CUDA admission
checks free memory against catalog requirements plus the configured margin
before worker startup; refusals carry `local-resources-unavailable`. Local
inference evidence retains the observation in `gpu_admission`; unavailable
probes are explicitly unmeasured. [Local resources](local-runtime.md#gpu-memory-admission)
describes measurement, units and requirement provenance. Worker load
allocation failures produce `local-resources-unavailable`, preserving the exact
worker message and requested device/compute type in recovery arguments and
inference evidence. CUDA out-of-memory errors, cuDNN/cuBLAS allocation failures,
CTranslate2 allocation errors and `MemoryError` are resource failures. NVIDIA
allocation statuses follow the [cuBLAS](https://docs.nvidia.com/cuda/archive/12.4.0/cublas/index.html#cublasstatus-t)
and [cuDNN](https://docs.nvidia.com/deeplearning/cudnn/backend/v9.16.0/api/cudnn-adv-library.html)
status definitions. Explicit asset-error codes take precedence; other preflight/load errors retain their
actual messages with the existing codes. Observed device/compute type stays
unknown when load never completes.

Resource recovery offers `submit` with `request_changes`, a map of request keys to new values, for CUDA
`int8_float16`, the CPU profile when the same verified model/runtime is
available, or a preset with the effective cloud ceiling and price-age policy.
Cloud recovery is offered only when the current policy permits cloud.
`manual` requests freeing GPU or system memory; it never stops applications.
Retries require a new submission, operation key and bundle directory. The
provider never automatically changes precision or device after a resource
refusal, and explicit local selection
never expands into cloud routes. Resource failures before any chunk starts can
activate the plan's remaining routes; cost checks still govern cloud dispatch.
A started chunk's failed, partial, poor, empty or cancelled result cannot activate
fallback. Observed transitions and their referenced cost estimates are retained
in both the job and bundle. Costs and price age are configurable per request;
unverifiable or excessive cloud estimates produce the corresponding typed
refusal. Cloud requests follow the resolver's candidate order. Credential refusals,
connection setup failures and HTTP 401, 403, 404, 429, 500, 502, 503, 504 or
edge status 520–524 from either OpenAI or OpenRouter before
any successful chunk can activate another eligible route. Those failures carry
`credential-unavailable` or `cloud-unavailable`. A media rejection,
successful-empty response, partial inference or indeterminate dispatch stops
that transition. Read/write timeouts and interrupted responses preserve an
indeterminate attempt because remote delivery cannot be established; only a
confirmed connection setup failure permits network fallback. Explicit
cloud selection executes only that route, subject to the same cost policy.
Actual cost stays null when a potentially billed dispatched request reports
none. Every dispatched transient failure retains its estimate; retry eligibility
records a billing assumption rather than establishing a zero charge. Complete
OpenRouter edge errors without output or reported charges remain unverified but
permit bounded retries and continuation of remaining chunks; their estimates
stay counted without evidence of a refund.
Reserved-but-unconfirmed spend is reported separately from provider charges.
[Cloud resilience](cloud-resilience.md) defines retry eligibility and waits.

`job_status` reads persisted attempt status, problems and fallbacks.
`job_result` verifies bundle closure before returning artifact inventories,
digests and projection counts; missing or corrupt artifacts affect reference
integrity independently of processing. Envelopes carry a manifest handle and
bundle directory, never transcript bodies. Reading the projection is explicit.

```bash
depose run --setup evidence /path/to/media.webm --bundle-dir /path/to/bundle \
  --info-json /path/to/media.info.json --model faster-whisper:large-v3 \
  --offline --json
depose run --setup evidence 'https://example.invalid/media' --bundle-dir /path/to/bundle \
  --preset balanced --max-cost 0.20 --price-max-age-days 90 --json
depose run --setup evidence /path/to/media.webm --bundle-dir /path/to/retry-bundle \
  --model faster-whisper:large-v3 --profile cuda \
  --compute-type int8_float16 --offline --json
depose evidence view JOB_ID --status
depose model list --json
```

The command surface prints one JSON document with `--json`. `run` emits an
`ai-transcribe-result/1` result, and `model list` emits the bounded
`ai-transcribe-provider/1` route inventory. `model list` also accepts
duration, offline, cost, price-age, page limit and cursor options. Exit codes
are 0 for complete, 1 for failed, 2 for invalid, 3 for partial, 4 for unavailable,
and 130 for interrupted. Media refused before its chunk plan exists, during
acquisition, preparation or planning, fails with result kind `none` and an
`invalid-request` problem, so it exits 2. SIGINT and SIGTERM during local
inference signal the worker and retain its flushed output in a partial bundle.
A crash or forced kill can leave an indeterminate job and an unpublished
directory; neither is success.

## Cloud execution

Local and cloud engines consume `EngineContext` and return `EngineResult`:
a retained inference record, native rows, the executed plan, processing state,
and explicit unavailability or problems. The projector uses the executed plan
and the same speech map for either engine.

OpenRouter requests carry `model`, base64 `input_audio` and temperature zero,
with the catalog-verified language field. Its routes use the catalog's per-model safe
encoding and upload cap: WAV for AssemblyAI and Meta, Ogg/Opus for the other
routes. AssemblyAI's cap is 3.5 MiB. Native AAC is not sent to OpenRouter.

Structured OpenRouter timing requires a `StructuredTimingQualification` on the
individual catalog candidate. The record names requested model/provider,
`verbose_json`, qualified `word` and/or `segment` granularities, observed reported
model/provider, observation date, sanitized response fixture and its SHA-256.
An aggregator feature flag cannot qualify a route. Qualification concerns timing,
not transcription accuracy; the route's general accuracy status stays `unqualified`.
Requests carry the recorded format and granularities, with the intended provider
slug under `provider.options`. OpenRouter transcription does not enforce provider
`order` or `only`, so the reported provider must match the qualification.
Runtime identity comes from the generation lookup, rather than the transcription
body. Both the dated model and provider must match; a missing lookup or identity
also degrades timing. The provider options the request forwarded must equal the
qualification's: another shape, such as MAI without diarization, is `unqualified`
with reason `unqualified-option-combination` and keeps chunk-only text.
Selection applies the same comparison, so a timed request does not plan a route
for native timing whose forwarded shape is unqualified, and names it explicitly
only as an `invalid-request` for segment timestamps.
MAI-Transcribe-2 qualifies for segment and word timing with
`microsoft/mai-transcribe-2-20260903` from Azure, observed on 2026-10-06.
[Timing qualification observations](stt-presets-2026-10-05.md#timing-qualification-observations)
records the fixture and retained-response validation counts.
Scribe v2 and Scribe v2 Medical qualify with their `20260929` model revisions
from ElevenLabs, observed on 2026-10-10. Their synthetic fixtures retain native
word confidence values as provider observations; no cross-model calibration or
timing-error benchmark is implied.

Provider segments supply text in returned order. Without segments, each nonempty
line of top-level text is a separate utterance. Flat words never supply chunk-only
text. Unqualified routes retain these boundaries while ignoring unsolicited timing.
[Structured cloud text](cloud-text.md) defines chunk-local speaker regrouping and
its unqualified provider span metadata.

Qualified timing requires finite numeric intervals within the chunk input,
ordered starts, and transcript consistency after Unicode, case, whitespace and
punctuation normalization. Flat word starts and ends must be monotonic; explicit segment-owned word arrays
are validated independently.
Flat words attach only to disjoint segments by consuming matching text in returned
order and checking midpoint ownership in half-open segment intervals. Word
endpoints can cross segment boundaries without changing their original intervals.
Overlapping segments require explicit
segment-owned words with full containment; ambiguous flat ownership retains
segment timing with a reason.
Missing or invalid word timing also retains valid segment intervals. Invalid segment
timing or identity retains the provider text boundaries on the core interval.
No words receive estimated times. OpenAI direct uses the same word ownership rule.

A typed `TimingObservation` in each OpenRouter `cloud-request` records `accepted`,
`degraded`, `unqualified` or `unavailable`, its basis, reason, requested model,
forwarded `provider_options` and reported model/provider identities. OpenAI requests
record `word_assignment` with its rule and any omission reason. Timing degradation
completes the transcription without activating route fallback.

A request that asked for speakers, or forwarded a speaker option, records
`speakers`: the `requested` mode (or false), what was `forwarded` (the wire
fragment, its purpose `speakers` or hidden `text-assembly`, and supplier
`identity`), what was `observed` (nonempty segments with and without a label), and
whether labels were `exposed`. Forwarding and observation are separate facts. An
OpenRouter supplier is `confirmed` only when the route's speakers qualification
matches the reported model and provider, forwarded options, response format and
granularities; until then labels stay hidden. A generation lookup inside the job
re-projects them once confirmed; `reconcile` records metadata and cost only.
Retained direct OpenAI diarization evidence has `direct` identity. A response
without labels completes its attempt and the speakers layer records the omission.

OpenAI requests use the catalog's form contract. Timestamp-capable routes ask
for native timestamps; an explicit segment request asks for segment timing.
Plain routes ask for JSON. Retained direct diarization requests used diarized JSON.
A word timing request can plan an explicit local alignment pass over cloud
text. Qualified cloud output without accepted words uses that alignment fallback
after generation lookup, including model substitution and missing lookup identity.
Every pass retains its producer, exact inputs and outcome. The transport plan
re-encodes exact sample intervals from the shared reference PCM into the
route's safe encoding. Each upload is retained with its digest, codec options,
ffmpeg identity and interval. Oversized encodings are retained with the cap
refusal; their inputs subdivide parent cores on sample boundaries, with recorded
children and clipped child inputs. Subdivision uses the measured upload-size
ratio to balance sample counts, and inherits the recorded minimum core duration.
A cap requiring shorter children refuses before HTTP dispatch, retaining the
rejected encoding and a `transport-refusal` record with the effective minimum.
A short recording remains one input; its upload must fit without subdivision.
Plain Ogg encoding starts at zero rather than using the segment muxer.

Every HTTP attempt stores a credential-free snapshot with method, endpoint,
nonsecret headers, payload SHA-256 and length, a bundle recipe reference, plan
and interval. Runtime snapshots contain no upload media. The bundle retains an
`http-request-recipe` JSON skeleton with the audio replaced by its digest and
length, exact wire prefix and suffix, and a transport-plan regeneration reference.
`depose.request_payload.reconstruct_request(bundle, path)` reproduces the
HTTP bytes offline and checks both upload-audio and payload digests. Literal
historical `http-request-body` artifacts remain readable and verifiable. Upload audio exists in job scratch
through dispatch; the bundle retains its SHA-256 and length in each transport
adaptation, including rejected oversized encodings. The retained audio,
preparation filters and clock, plan intervals, encoder identity, codec arguments
and bitexact flags describe regeneration. Decode the retained audio with the
preparation parameters, check its reference PCM digest, then apply the
adaptation's sample trim and codec parameters with `-bitexact -flags:a +bitexact`.
Check the resulting bytes against `audio_sha256` and `bytes`; encoder versions
must match for byte identity. Historical bundles may also inventory upload audio. The production transport
resolves each backend's key once and holds it in memory; it appears only in the authorization header.
A response body that could carry a credential is never retained: the body of every HTTP 401 or 403, where
providers repeat part of the key, and any response that carried the key that was sent. The transport looks
for the key in everything that came over the wire before a header is dropped or a byte cut off: every
header's name and value, the body's bytes, and every string of the body once its JSON escapes are decoded,
member names as well as values, at any depth, and each of two members that share a name. A body that
cannot be walked as JSON is screened as bytes. Such an attempt records
`response: null`, `response_withheld: "credential"`, the status and the byte count, and the manifest gains
a `files/response-withheld-<attempt>.bin` gap carrying a `credential-unavailable` problem. A body is
retained whole or not at all.

Withholding changes what is kept, never what is decided. Billing, the reported cost, whether a retry or
another route is allowed, the wait a `Retry-After` asks for and the problem reported are all taken from the
whole response in memory, by the functions that take them for a retained one; then the response is dropped.

Nothing is copied from a withheld response. Its request record has a fixed shape, every name the tool's
own and every value one the tool computed:

| Field | Value |
| --- | --- |
| `http_status` | the status, an integer |
| `response` | `null` |
| `response_withheld` | `"credential"` |
| `response_bytes` | the body's length |
| `response_truncated`, `response_interrupted` | booleans |
| `response_headers` | `{}` |
| `retry_after_seconds` | the wait `Retry-After` asked for, parsed to seconds, or `null` |
| `billing` | one of the tool's billing words |
| `provider_reported_cost_usd` | the cost the cost function reads from the whole response, or `null` |

No header is recorded, by name or by value, so the record has no `x-request-id`, no rate-limit header and
no `x-generation-id`: the cost of such a request is the one its response reported, or the estimate, and its
`generation.state` is `response-withheld`. No member name the provider chose and no string it sent is
recorded: `reported_model`, `reported_provider`, `language` and `usage` are absent. The pacer keeps the
pace it computed from a withheld response and none of its headers, in memory as in the record: a later
request's `pacing.learned_headers` is `{}` when its pace was learned from one. To recognise a response
that repeats the headers a pace was learned from, the pacer holds a digest of them keyed with a value
drawn at random in each process, so a withheld rate limit paces exactly as a retained one. A
withheld success fails its attempt, with `billing: "reported-charge"` when it reported a cost and
`"indeterminate"` otherwise.

The generation lookup follows the same rule. A withheld answer's attempt records `response: null`,
`response_withheld`, `response_bytes`, `response_headers: {}` and `retry_after_seconds`; its metadata is
the identifier the tool asked for, `api_type: "stt"`, and these fields when the answer gave each as a
finite number (`cancelled` as a boolean): `total_cost`, `upstream_inference_cost`, `latency`,
`generation_time`, `cancelled`. It has no `model` or `provider_name`, so it confirms a cost and no identity.

The rule covers what it can recognise: every 401 and 403, and any response carrying the whole key. A
response that is not withheld keeps its allowed headers (`retry-after`, `x-request-id`, `x-generation-id`
and the rate-limit family) and its body. A provider that put a masked or partial key in one of those on a
response that is neither a 401 nor a 403 would have it retained in the bundle and, for the headers, in the
request record: a fragment of a key cannot be told from an identifier.
`run(..., http_transport=callable)` injects a transport without resolving keys.
The transport receives `HTTPRequest` and returns `HTTPResponse`.

Response bodies are retained verbatim before interpretation, including 4xx and
5xx errors. Retention is bounded at 4 MiB per request; the retained prefix and
a declared gap describe a truncated or interrupted body. Redirects are not
followed. Requested and reported models and providers, usage, provider-reported cost, HTTP
status and dispatch identity are retained in `cloud-request` records. Failed
JSON interpretation cannot remove the response artifact. Transport exceptions
leave the child attempt indeterminate and prevent further automatic dispatch.
A response interrupted during reading retains its prefix with the same rule.

Price evidence and the duration estimate are rechecked before each chunk.
Each retry checks its reserved estimate against the remaining cost ceiling.
Missing or stale rates refuse with `cost-unverifiable`; an estimate exceeding
the ceiling refuses with `cost-ceiling-exceeded`, naming `--max-cost`.
The job also tracks conservative charges for every authorized request, including
padding and requests on unavailable routes. A fallback cannot reset that budget.
A known provider charge above the estimate increases the committed amount.
Credential failure before sending releases its reservation. Estimates guard
further dispatch; provider-reported charges can exceed the listed estimate.
Actual cost sums provider reports across dispatched routes and stays unknown
when any dispatched request has no report.

Qualified OpenRouter words use `native-cloud-word`. Normalized segments use
`cloud-segment` when the provider supplied segment intervals, and
`cloud-word-derived` when only word intervals establish their bounds. Projected
utterances with owned cloud words use `cloud-word-derived` and take the first
owned word's start and last owned word's end; individual words retain their
native origin. Segment-only projections retain `cloud-segment` and the provider's
interval. OpenAI direct timestamps keep `engine` timing. Each unit lifts
through the plan's reference clock exactly once. Word midpoints belong to
half-open cores; segment-only overlap is retained with an `unresolved-overlap`
review flag. Responses without accepted native timing use `chunk-only`; regrouped turns
retain provider spans as metadata on core-timed units. Empty output is a
successful-empty result and cannot activate fallback.

With `word_confidence` requested, a Scribe word accepted under the qualified
timing keeps the response's `confidence` in the
[word-observation sidecar](#word-observations), attributed to the route and the
model the generation lookup reported. Degraded, unqualified or unconfirmed timing
projects no native words, so it yields no observations; text and timing outcomes
are unchanged.

Closure verification decodes each projection once per operation and shares that
result with layer-selection checks. Conversion reuses that decoding after checking
the selected artifact's current length and digest and confirming the manifest is
unchanged. Verification reads and checks every declared artifact on each operation;
all words, region labels, references and review flags retain their wire values.

## Shared region attribution

Transcript `/2` utterances reference a `label_set` in the header's
`region_attribution` artifact binding. That record stores each distinct interval's
ordered labels as indices into its segmentation map's canonical label catalogue.
The artifact length, SHA-256, decoded-data digest and each label-set digest bind
recovery. `read_projection(bundle, projection)` verifies the source closure and
returns utterances with exact producer identities, scores and label order restored.
In-memory utterances retain their labels; serialized utterances carry references.
Transcript `/2` also shares identical reference tuples through header
`reference_sets`; verified readers restore their exact order. Transcript `/1`
inline labels and references remain readable.

For converter versions `5`–`7`, segments JSONL starts with the attribution artifact binding.
Its utterance rows reference shared sets. Conversion descriptors reference the
verified layer-selection artifact instead of copying every supplying unit.
`unit_provenance(bundle, descriptor)` recovers those units by utterance ID.
Versions `6` and `7` record chunk-turn Markdown layout and retain compact mappings.
Version `7` omits empty chunk-turn lines while preserving their header mappings.
Markdown converter version `8` retains that layout and uses fractional coverage
endpoints when whole seconds would collapse a nonzero interval. Version `9`
keeps the version `8` Markdown layout and the version `7` SRT and WebVTT
layouts, and adds the singing-coverage rule for lyrics annotations; Markdown,
SRT and WebVTT use it. Segments JSONL uses converter version `7`.
Legacy converter versions retain their formats and verification behavior.

Derived metadata uses the `ai-transcribe-json/1` envelope when large: canonical
UTF-8 JSON compressed with DEFLATE and encoded as base64, with the decoded byte
length and SHA-256. Readers bound expansion, reject trailing data, duplicate keys
and non-finite values, and verify the digest. `read_map(path, read)` recovers
full logical speech maps, including shared label regions; domain readers restore
source-unit tables, layer selections and conversion byte mappings.
Native provider and Phonotope logical bytes are retained losslessly;
[storage compression](evidence-storage.md) preserves their digests.

Segmentation records keep effective settings with `options_from: data.speech_map`;
large map options have one authoritative copy. Selected maps reference their
source map's label regions, active labels and disagreements through a digest-bound
`label_regions_reference`. `read_map(path, read)` follows declared closure edges,
checks identities and digests, and restores the full map for enrichment and
benchmark readers. Detector options are inspected after map decoding. Per-region
observations and detector states remain exact within the lossless map encoding.

## Word observations

A projection made for a `word_confidence` request binds its producers' native word
confidence through the header option `word_observations`, the way
`region_attribution` is bound: the artifact path, length and SHA-256, the decoded
data digest, and a header closure reference. The `word-observations` record uses
`ai-transcribe-word-observations/1`:

```json
{"schema": "ai-transcribe-word-observations/1", "projection_id": "prj_…",
 "producers": {"openrouter:elevenlabs/scribe-v2@elevenlabs/scribe-v2-20260929":
   {"route": "openrouter:elevenlabs/scribe-v2", "model": "elevenlabs/scribe-v2-20260929",
    "inference": {"path": "records/rec_….json"}}},
 "words": [{"utterance_id": "rec_…", "index": 0, "confidence": {"native_field": "confidence",
   "value": 0.9999, "scale": "provider-0-1", "calibration": "uncalibrated",
   "comparable_within": "openrouter:elevenlabs/scribe-v2@elevenlabs/scribe-v2-20260929"}}]}
```

`index` addresses the utterance's projected words. Only a word whose timing its
producer supplied, on a route that applies word confidence, carries an
observation: an accepted OpenRouter word
(`native-cloud-word`) keeps the provider's `confidence` on scale `provider-0-1`,
and a local faster-whisper word (`engine`) keeps the engine's `probability` on
scale `engine-probability`. A local producer's model is its model digest. Aligned,
untimed and derived words carry none, and a value outside 0..1 is not observed.
Values are retained as supplied, never compared across producers, merged between
passes or used to rank routes. Transcript wire, converters and raw provider bytes
are unchanged. Verification refuses a binding whose artifact or data digest
differs, that names another projection, or that addresses a missing, repeated or
non-producer word. Corrected and enriched projections carry no binding; the source
projection keeps its observations.

## Transcription summary

Every primary provider bundle contains exactly one `transcription-summary` evidence
record with data schema `ai-transcribe-transcription-summary/1`. It is a small
consumer view over the records and files that establish its facts. Every group
has direct `references` to those records and files, also flattened into the
record's closure references. Copied digests and identities are verifiable from
each group's references without following another record's references. Unknown
facts are null. The groups are:

- `source`: platform, raw `extractor_key`, video ID, URL, title and supplier
  assertion status. `platform` is a lowercase token derived from yt-dlp's
  extractor key (for example, `Youtube` becomes `youtube`), with `extractor`
  as fallback when the key is absent. `extractor_key` preserves the supplied
  key verbatim. Unknown values are null.
- `acquisition`: observation time (UTC epoch seconds), acquisition tool and
  version, format ID, info JSON file/digest and media file/digest, byte length,
  codec, bitrate and duration in milliseconds.
- `retained_audio`: file, digest, bytes, codec, bitrate, `native`, `remux` or `transcode`
  derivation, and source digest when derived. The file is null when neither
  `evidence.retained_audio` nor source retention keeps the prepared rendition in
  bundle closure; its digest and byte length still identify the prepared rendition.
- `inference`: engine/version, model/repository/revision/manifest digest,
  model acquisition provenance (`hub-verified`, `supplier-asserted`, or unknown),
  observed device/compute type, decoding, language, local/cloud route kind,
  fallback reason, estimated/actual costs and attempt start/finish times.
- `projection`: ID, file/digest, segmentation and plan IDs, and timing origins.
- `status`: processing, result kind, reference integrity and context currency.
- `coverage`: interval counts for each coverage state and merged covered and
  missing source intervals. Missing includes failed/unattempted cores and
  unresolved selection; yielded partial text remains retained.

Acquisition time records the provider's observation of acquired bytes, not a
supplier's original download time. `acquired_at`, `started_at` and `finished_at`
are JSON numbers in UTC epoch seconds and may be fractional; unknown times are
null. Native and remuxed retained-audio bitrate comes from the retained file's
ffprobe audio stream, falling back to its audio-only format observation when the
stream has no usable bit rate. A remux's video-bearing source bitrate remains an
acquisition observation. An
unreported bitrate is null. Local actual provider cost is zero; cloud actual cost is the sum of
provider-reported costs only when every request reports a cost. Unreported
cloud cost stays null. Inference cost observations are cumulative through that
stage; `provider-outcome` holds the final total across all passes. Consumers verify that group
references resolve and copied file digests agree with the manifest inventory.
Original source digests with no retained source file are observations from the
referenced acquisition record; source-byte verification requires explicit source
retention. The summary is never the sole source of a fact.

## Transcript conversions

```python
from depose.convert import convert, verify_conversion

descriptor = convert(
    "/path/to/bundle", projection="projection-00000000000000000000000000000001",
    format="md", output="/path/to/exports/transcript.md",
)
assert verify_conversion("/path/to/bundle", "/path/to/exports/transcript.md") == ()
```

```bash
depose evidence export /path/to/bundle --projection PROJECTION_ID \
  --format md --output /path/to/exports/transcript.md --json
depose evidence export /path/to/bundle --projection PROJECTION_ID \
  --format segments-jsonl --output /path/to/exports/segments.jsonl
depose evidence export /path/to/bundle --projection PROJECTION_ID \
  --format vtt --output /path/to/exports/transcript.vtt
depose evidence export /path/to/bundle --projection PROJECTION_ID \
  --format srt --output /path/to/exports/transcript.srt
```

Conversions verify the entire `ai-transcribe-evidence/1` closure before selecting
an inventoried `ai-transcribe-transcript/1` projection. They read that projection
without inference, credential lookup, subprocesses or bundle mutation. Outputs
and descriptors must be outside the bundle. Each output has a companion named
`<output-name>.conversion.json`; existing identical pairs can be reused, and
conflicting bytes or file types are refused without replacement. Publication
writes the output before its descriptor; an interrupted pair requires completion
through the same conversion and cannot pass verification with a missing descriptor.

`ai-transcribe-conversion/1` records the exact manifest digest, projection ID and
artifact (path, digest, length and role), converter name/version/effective options,
output artifact, loss inventory, presentation normalizations and output mappings.
Descriptors use only a basename for the output and bundle-relative paths for
source artifacts. Mapping byte ranges are zero-based, half-open UTF-8 offsets
into the output. Each mapping
names the source records, any utterance subjects and their full timing origins;
coverage notes have no utterance subject. Inventories describe format losses,
including fields absent from a particular projection. Empty loss arrays mean the
format retains that category. `verify_conversion` checks closure, regenerates the expected bytes and
descriptor, and compares the full derivation, including mappings, normalizations
and losses. Human formats trim each utterance's outer whitespace and record that
presentation normalization separately from losses. Segment JSONL retains the
source text verbatim.

Markdown groups consecutive chunk-only turns with the same source window and
exact interval under one bold timestamp header, one turn per line with Markdown
hard breaks. Without source-window metadata, equal intervals identify the group.
Lyrics, route annotations, region-conflict and text-in-non-vocal-region reviews
appear once in the header; other reviews remain beside their utterance. Descriptor
mappings retain all supplying utterances and review records. A turn without text,
a speaker or a turn-specific review emits no line and remains mapped to its
chunk header. Other utterances write one paragraph each, led by a bold start timestamp such
as `**[00:00:05]**`, followed by the speaker and text. Start timestamps truncate
to whole seconds. Coverage ranges use whole seconds when their endpoints are
distinct at that precision; otherwise both endpoints use at least three decimal
places, rounded half away from zero. Precision increases until the endpoints
are distinct, including intervals shorter than one millisecond. Exact intervals
remain in the source projection. Utterance IDs
and full timing origins belong to descriptor mappings. Engine timing has no
inline marker, chunk-only timing carries `≈ (chunk-only)`, interpolated timing
carries `≈`, aligned timing
carries `(aligned)`, and untimed text carries `[untimed]`. Source line breaks and
indentation fold to spaces, recorded as a presentation normalization.

Review flags appear beside their utterance as short notes using the reason's
prefix before its first colon. Failed and not-attempted coverage intervals and
classification uncertainty appear as short interval notes near their source
starts, in stable source-time order. Reviewed completed-empty observations
include their coverage state and review prefix. Other completed-empty and
unselected non-speech observations are omitted from the body and listed in its
loss inventory. Notes
link to the full source records through descriptor mappings. Source Markdown
syntax such as heading and list markers, code and emphasis delimiters, links and
HTML is escaped without decorating ordinary punctuation. Word structure, word
timing origins, detailed review reasons, evidence references, region IDs/labels,
utterance end times and detailed producer coordinates are listed as losses.
Segment JSONL writes one full utterance object per line with its `review_flags`
array, including word timing, labels and evidence references. It omits coverage
records and the projection header, and records those losses. Both formats accept
untimed text; Markdown identifies it as untimed and JSONL retains null endpoints.

WebVTT and SRT write one cue per utterance, with millisecond endpoints rounded
half away from zero. Chunk-only turns share their recorded chunk interval;
per-turn times are not inferred. Cue starts must be nonnegative and nondecreasing after
rounding, and each rounded end must exceed its start; overlaps are retained.
`UnrepresentableTimingError` refuses incompatible intervals without shifting,
clipping, extending or synthesizing them. Any untimed utterance, including in a
mixed projection, causes `UntimedProjectionError`, an `invalid-request` problem
with `convert` recovery. A caller can select a separately recorded timed
projection explicitly, including one with interpolated timing origins. Conversion
does not create that projection or infer timing from coverage, words or core
bounds. Empty projections produce an empty SRT file or a WebVTT header.

WebVTT uses utterance IDs as cue identifiers and voice annotations for speakers.
Coverage and review flags are retained as full JSON objects in
[`NOTE` blocks](https://www.w3.org/TR/webvtt1/#webvtt-comment-block), with JSON
escaping to prevent arrow strings from violating note syntax. Those notes carry
their original intervals, reasons, producers and references; players ignore
notes. A timing-quality NOTE identifies chunk-only inference-window intervals.
SRT uses consecutive cue numbers and speaker text prefixes. It omits
coverage and review records, and its descriptor lists those losses. Both formats
omit structured words, timing origins, utterance evidence references and region
labels. Payload markup characters are entity-escaped, blank payload lines are
removed to protect cue boundaries, and speaker whitespace is collapsed. The
descriptor records these text and timing reductions and effective options.

Partial coverage stays explicit; a conversion does not certify transcript
completeness or accuracy. Utterance order follows the projection. WebVTT notes
follow their source record order; Markdown coverage notes use source start time,
with record order breaking ties. All files use deterministic UTF-8
with LF endings and no generated wall-clock timestamps. JSON keys have stable
ordering. `--json` prints the descriptor on success and a provider problem envelope
on failure; without it, the command prints output paths or a diagnostic. Exit 0
means a published conversion, 2 an invalid request, and 1 a closure, storage or
publication failure. Library failures expose a `ProviderFailure.problem` with a
typed code, field and recovery operation where recovery is possible.

## Transcript corrections

`depose.correct.correct(source, rules)` applies an explicit
`ai-transcribe-correction-rules/1` document to one complete, verified
projection and publishes a contribution with a separately identified corrected
projection. It uses no provider, credential or network, and it refuses a
selected window that failed, was truncated or never ran.
`depose evidence correct JOB_ID --rules RULES.json` is the command form.
[Transcript corrections](transcript-corrections.md) defines the rules, the
completeness check, the transformation record, the normalized exports and the
guarantees about timed words and confidence.

## Speech maps

`SpeechMap` covers its full duration with adjacent, non-overlapping regions.
Each region has a classification (`speech`, `non_speech`, `unclassified`,
`unknown`), a separate selection decision and reason, and a multi-label set.
Each label carries a detector identity and a score in [0, 1]. Speech, music and
singing may coexist; labels do not imply exclusion. A fixed segmenter can leave
labels empty. Projection utterances carry the labels of their source regions.
Consumer selection maps retain the detector's finer partition in
`options.label_regions`. Timed utterances take labels from its intersecting
cells; chunk timing uses the owned core interval. Label boundaries do not
fragment executable windows.
Detector maps retain native interval scores for selection and their
`options.active_labels` for projection. Projected core labels describe active
classes; inactive vocal scores stay in the retained detector evidence and
namespaced labels. Markdown, SRT and WebVTT mark a passage as lyrics when active singing
evidence covers at least 50% of its interval. Coverage uses the union of
intersecting detector intervals in source time; overlapping observations are
counted once. Chunk-only turns sharing an interval use that whole interval.
Untimed, zero-duration and unsupported evidence intervals receive no lyrics
annotation. A segmentation or plan record that the manifest declares as a gap
leaves singing coverage unknown, so no passage receives one; the conversion
still proceeds. Converter version 9 records this policy; versions 2 through 8
retain their rendering and verification rules.

## Acquisition

`depose.acquire.acquire_local(path, writer, provenance=..., retain_source=False)`
observes the entire regular file's SHA-256 and byte length. `MediaFacts` retains
duration, container, all stream facts, the first audio stream, ffprobe identity,
effective arguments and a reference to the verbatim ffprobe JSON. The duration
is the container's, else the first audio stream's, else the span of that
stream's packets: the latest packet end minus the earliest packet timestamp,
read with ffprobe without decoding. Browser MediaRecorder WebM carries no
Duration element and takes the packet span. `duration_source` names `format`,
`stream` or `packets`; `duration_packets` retains the packet probe's arguments,
time base, packet count and first and end timestamps. A changing file, absent
audio or codec, or no positive finite duration from any source, including a
stream without timed packets, causes a typed `invalid-request` refusal.
`SuppliedProvenance(info_json, yt_dlp_version, format_id)` records caller assertions
separately from observed facts. Its exact JSON bytes are retained; assertions do
not establish the file's origin. Source retention is an explicit option; the record cites its local path and
`custody_subject` whether or not source bytes enter closure.

`acquire_url(url, writer, work_directory=...)` runs yt-dlp with configuration
disabled, selects an audio-only format, prefers native Opus and otherwise uses
the best eligible audio in yt-dlp's format ordering. Original-language markers
(`language_preference=10` or an original format note) restrict the eligible
tracks. Explicit dub tracks are excluded; unmarked multiple languages are
refused. A reported original language also restricts selection. yt-dlp's actual
download info JSON and the format-selection metadata are kept verbatim.
`retain_source=True` keeps downloaded bytes verbatim; `False` leaves the download
in the caller-owned work directory for preparation and cleanup. The selected format, yt-dlp/ffmpeg identities and exact command
arguments are acquisition evidence. Extraction, transcoding and automatic
fixups are disabled during download. With source retention, temporary acquisition files are removed after evidence
import and returned paths name retained bundle files. Provider execution retains
source bytes only when explicitly requested.

Both entry points return `AcquiredMedia` with facts, acquisition record,
optional source and info JSON references, selected format ID and a usable path.
`runner(argv) -> CompletedProcess[bytes]` is the subprocess seam for yt-dlp,
ffprobe and ffmpeg; failures expose a `ProviderFailure` with a recovery operation.

## Prepared audio and reference samples

`depose.prepare.prepare_audio(acquired, writer, work_directory=...,
retain_pcm=False, retain_audio=False, opus_kbps=64)` prepares audio-only native
Opus bytes unchanged. `retain_audio=True` retains the prepared media in bundle
closure (enabled independently by `evidence.retained_audio = true` without
copying raw source bytes into `acquired-media`, or by `custody.retain_source =
true` according to custody disposition).
Containers with non-audio streams and Opus are remuxed without re-encoding to
audio-only Matroska, with `opus-remux` policy, exact arguments and input/output
digests. The remux preserves source timestamps and Opus packet payloads. Other
codecs produce audio-only Opus with libopus; the bitrate accepts integers from
1 through 64 kbps. The `retained-audio` record distinguishes verbatim and derived
artifacts. A derived artifact records source format ID and container, input and
output digests and lengths, ffmpeg identity, exact arguments and filters.

The prepared media is decoded to 16-bit mono PCM WAV at 16 kHz. Preparation
records its input/output digests, sample count, format and retention policy.
The WAV is disposable by default: `PreparedAudio.path` stays available in an
owned temporary directory until `close()` or context-manager exit. With
`retain_pcm=True` it names a retained bundle artifact. Logs and digest records
are retained in both cases; an intentionally disposable WAV is not a closure
reference or a missing-artifact gap. `retained_audio` is an optional bundle
reference; `retained_content` binds the prepared media regardless of retention,
and `retained_record` describes its derivation.

`SampleClock(offset, rate)` maps a reference sample index to source audio
presentation time: `offset + index * rate`, with rate in seconds per sample.
The source clock uses ffmpeg's decoded presentation timestamps with `-copyts`;
zero is the source timestamp origin, which can differ from the first audio
sample. The first resampled frame's integer PTS and sampling rate establish
the offset. An Opus transcode resets its timestamps and records the source
offset; preparation composes that offset with the retained file's decode
offset. The reference WAV starts at sample zero. Codec skip, discard, padding,
priming and delay reports remain in compact clock diagnostics and are listed in
the derivation record. Decoder handling is already reflected in frame PTS;
the mapping does not apply those reports twice.

Decoding places audio at its source timestamps. Each resampled frame's PTS is
compared with the position its samples would take. A deviation up to the
tolerance is timestamp jitter and passes unchanged; the tolerance is the larger
of the decoded stream's time base in samples and 20 ms, since browser capture
stamps packets several milliseconds off their sample count. Beyond it, a
forward gap is filled with silence and a backward overlap is trimmed, so audio
after either stays within the tolerance of its source time. A second
`aresample` with `async=1` and the tolerance as its compensation thresholds
applies these corrections; preparation computes them from the frame reports and
refuses when ffmpeg's reported corrections differ. The native, remuxed and
transcoded paths share this clock: the transcode corrects the source before
encoding Opus, and every path corrects the retained audio's reference decode.

`ai-transcribe-ffmpeg-clock/2` diagnostics retain first PTS, sample rate,
tolerance and gap bound in samples, source frame and sample totals, the
corrected sample total, deduplicated codec reports and runs of source frames
with identical sample counts and PTS corrections. Each run is
`[frame_count, samples_per_frame, pts_correction]`. A run's `pts_correction` is
relative to first PTS plus cumulative preceding source samples; these runs
reconstruct every `ashowinfo` clock fact. `corrections` lists each gap filled
and overlap trimmed with its source frame, corrected-timeline position and size
in samples; `gaps_filled` and `overlaps_trimmed` hold their counts and sample
totals. Unrelated debug and progress lines are omitted. Missing timestamps, a
frame-number discontinuity, a sample-rate change, a non-positive frame size, a
gap or overlap over 10 seconds, or disagreement with ffmpeg's corrections or the
WAV sample count causes a typed `invalid-request` refusal, before planning, and
the command exits 2. Source time may be negative; prepared-audio chunk bounds
are relative to reference sample zero.

## Segmentation and chunk plans

`depose.segment.Segmenter.segment(prepared)` returns a `SpeechMap` over
reference samples. `segment_audio(prepared, writer, segmenter=...)` validates
full-duration coverage, unique region IDs and prepared-audio lineage, then
publishes a `segmentation` record. `SpeechMap.options` holds effective detector
options; it defaults to an empty object when absent from stored maps.
`FixedSegmenter(region_seconds=60, min_region_seconds=2)` divides all reference
samples into adjacent regions. A final region below the minimum merges into the
previous region; a recording shorter than the minimum stays one region. Its
classifications are `unclassified`, label sets are empty and every region is
selected. Region widths and the minimum are rounded to sample counts; requested
seconds, effective counts and the tail policy are recorded in the map options.

`plan_chunks(prepared, segmentation, writer, limits=EngineLimits(engine),
padding_seconds=1)` produces a `ChunkPlan` and its `chunk-plan` evidence record.
`EngineLimits` records an engine producer and optional maximum input seconds and
samples; null limits mean unbounded. Both limits apply to the entire padded
input. Padding is rounded to samples and clipped to reference audio bounds.
Region bounds must lie on samples. Selected regions supply cores; all other
selection decisions remain in the speech map and supply no inference chunk.

Plans retain the map ID, explicit map/preparation references, reference WAV
digest, sample rate/count, source clock, producer and effective options.
Chunk IDs and intervals are deterministic for the same map, samples and
options. Each plan observation receives a distinct opaque ID. A core that
exceeds an engine input limit is split left to right with a core width of
`input cap - 2 * padding`. Each child reserves enough samples for the remaining
children to meet the map's minimum region duration (two seconds when absent).
The original interval is retained in `parents`, and each child names its parent
and region. Children cover their parent core without gaps; the planner refuses
limits that cannot satisfy both the minimum core and the padded input cap.
Subdivision changes neither the map nor selection; the minimum seconds and
sample count are retained in the plan options.

`RegionSegmenter(detected, policy)` derives a separate consumer
selection map while retaining the attributed detector map by reference.
`off` and absent regions use fixed segmentation. `observe` keeps the same fixed
cores, inputs and capped subdivisions and attaches labels. Gate selection
uses contiguous selected spans when audio is excluded, retaining every short
vocal island. Capped subdivisions reserve at least 2 seconds per created core;
shorter natural selected spans remain intact. Without exclusions, gate
preserves the fixed plan exactly. Interior non-vocal gaps at most
`bridge_seconds` stay selected. Longer runs qualify for exclusion only if they
meet `min_skip_seconds` and every native AED frame has trusted speech and
singing scores with `max(speech, singing) < vocal_threshold`.
Phonotope evidence requires `rule: "consecutive-on-hysteresis-v1"` in energy
options and every class and segment hysteresis object. Learned options require
the resolved `device` member: succeeded passes require a nonempty device name;
other outcomes may retain a nonempty resolved device or null. A non-null
`cpu_identity` requires device `"cpu"`; a null identity has the same meaning as
an absent identity. Missing or unknown contract fields are refused.
Detection runs for every request; retained phonotope bundles are historical
outputs and are not reused. Integrity verification accepts settled documents
and the last pre-settled v1 shape, which omits hysteresis and energy `rule`
members and requires a non-nullable device. Historical compatibility checks
validate CPU identity structure but do not require a nonempty device name or
bind a non-null CPU identity to device `"cpu"`. These execution consistency
requirements apply to settled documents and executable ingestion.
Earlier prerelease shapes are unsupported and verify as incompatible, including those without disagreement
`kind`, `requested_device` or class `smoothing_frames`. `job result` reports
only evidence documents as `settled` or `historical` in
`data.phonotope_contracts`; manifest and partition documents share the same
contract across these shapes. This compatibility state is independent of
reference integrity and permits conversion, export and enrichment. Digests,
references and input identity remain mandatory. Documents matching neither
shape fail verification with the settled reader's contract mismatch.
Region consumers read retained native tracks and attributed maps without
requiring settled projection rules. Executable verification cache entries remain
bound to the registered executable identity and bytes.
`published-unsynced` (exit 8) continues to destination verification and records
the publication outcome in `options.phonotope_execution`; detection is not
retried. `metadata-limit` (exit 4) makes regions unavailable for the input
without retrying. Observe continues with fixed segmentation, and gate follows
its `requires_regions` rule. `asset-integrity` (exit 9)
makes regions unavailable until an intact executable is registered. Bundle
`integrity` (exit 4) remains an evidence refusal.

The detection map's `options.vocal_evidence` records the retained sidecar
reference, frame grid, native track descriptor and fully trusted sample spans.
Selection streams native scores and verifies the sidecar digest. Each frame starts at `origin_samples + i * hop_samples`
and ends at the next hop or the input end. Both vocal states must fully contain
the frame as present or absent; uncertainty, unevaluated states and overlap
with uncovered spans prevent trust. Missing frame evidence stays selected.
Partition interval maxima cannot establish continuous absence.
The comparison rounds the threshold to binary32, matching the native score
array's comparison precision in the qualification policy.
Music scores do not participate in this decision.

The minimum run duration is measured before padding. Selection retains
`padding_seconds` at both ends of each candidate, including recording edges;
a fully non-vocal recording dispatches the retained edges. Consecutive frames
merge into `vocal_track` cells by decision: trusted low, trusted high, or
untrusted/vetoed. Each cell records its frame range and vocal score minimum and
maximum. The region map's `vocal_evidence_reference` names the detection record;
it contains no native score rows.
Gate and observe retain the same merged decision cells and hypothetical skip
spans. Observe selects all samples and reproduces the off-mode executable plan.
Gate uses that same plan when no samples are excluded, including its input
padding. With actual exclusions, gate uses the policy padding and the fixed
capped subdivision rule. Vocal scores do not move chunk boundaries.
Plans retain a `vocal_track_reference` to
the region record and the policy, without copying cells or native rows.
Further cap reductions read that region record and check its retained digest.
Cohere's padded input cap is 35 seconds;
faster-whisper gate planning with actual exclusions caps padded inputs at 60 seconds.

`PlannedAudio.worker_request(prepared, language="auto")` returns the existing
`WorkerRequest`, with only executable chunks in the worker's ID/core/input
shape and the worker's fixed decoding options. `PlanInterval.worker_chunk()`
also exposes that JSON shape. Bounds are seconds of reference PCM; the worker
recovers exact sample bounds with `round(seconds * sample_rate)`. Source times
come from the recorded clock. Keep disposable PCM open through worker use.
Unchanged reference bytes are checked before segmentation, planning and request
construction. Invalid stage inputs raise typed problems with recovery operations.

## Publication and closure

`depose.project.project(rows, plan, speech_map, job_id=..., references=...,
review=ReviewPolicy(...))` builds a transcript projection from native worker
records. Word midpoint ownership uses half-open core intervals. Native word
times are lifted through the worker's recorded sample offset and the reference
clock exactly once. Source intervals permit negative timestamps and zero-width
native word intervals. Segment-only text remains intact; crossing a core
boundary receives an `unresolved-overlap` review flag. Missing segment timing
uses core bounds with `chunk-only` origin. Utterances carry intersecting map
regions and their attributed labels.

Coverage records describe selection, inference outcomes and detector failures.
Unselected classified non-speech is `not-selected`; other unselected regions are
`not-attempted` unless their classification is `unknown`. Selected cores that
never start are `not-attempted`; started incomplete cores are `failed`, alongside
any yielded text. Complete cores without owned text are `transcribed-empty`
where retained utterance and word intervals from any chunk do not overlap.
`classification-unknown` describes regions whose label states or detector
failure establish an unknown classification. Missing scores keep uncovered
spans selected independently of their classification. Unknown coverage records
unselected regions and completed cores with text. A complete
`unclassified` core with text and no classified source cells emits no coverage
record; the map and its segmentation reference establish that no classification
was made. Classified
cores record intervals without emitted text as `transcribed-empty` after final
cross-chunk ownership. Neighbouring words can extend beyond their owning core;
their retained intervals are subtracted from completed-empty claims without
clipping or moving the words. Timing merges also subtract retained intervals
from source empty coverage and rebind its reviews to the surviving fragments,
preserving their producers and evidence references. Clipped omission reviews
use the candidate's vocal intervals and reference-duration cutoff. A clipped
`region-conflict` review stays only on fragments its own disagreement span
intersects, using the candidate's reviewed conflicts. Source projections remain
immutable. Failed, not-attempted, selection and classification observations keep
their inference and detector meanings even where text overlaps. Coverage
describes observations, not a guarantee of silence or transcript accuracy.

Policy exclusions have reason `not-transcribed-non-vocal` with an optional
`decision` object naming the consumer decider, options, detectors, source cells,
half-open native frame range and the candidate range before padding. Vocal score
statistics record the minimum, maximum and mean weighted by clipped hop samples
inside the excluded span. `decision.context_only` lists excluded core
samples that entered a neighboring padded input, with window IDs and source
times. Exclusion does not claim those context samples were never submitted.
Region-policy maps also retain `classification-unknown` coverage for the exact
detector-failed spans while attempting their audio, including empty ASR output.

### Projection review policy

`ReviewPolicy` records every threshold in the projection header. Marker phrases
match whole utterances after case folding and punctuation/whitespace
normalization. Defaults are “thank you for watching”, “thanks for watching” and
“please subscribe”. The diagnostic flag requires no-speech probability above
0.6 together with average log probability below -1.0. Contiguous token loops
flag at least three repetitions of a phrase of up to eight words. Flags name
the projector and their subject; they never delete suspected text. Text wholly
inside evaluated non-vocal cells receives `text-in-non-vocal-region`. Completed
empty coverage receives `empty-output-in-vocal-region` when its continuous
intersection with observed speech or singing lasts at least
`omission_min_seconds` (default 0.5, positive and finite). Adjacent empty coverage
and adjacent vocal cells are joined before measuring that intersection, so a
material omission split across cores reviews every intersecting coverage
fragment. Empty utterances use the same minimum on their vocal intersection.
Duration is measured in reference-audio seconds, before applying the source
clock's rate or offset. Half a second is a review triage threshold for brief
pauses and boundary jitter, not a calibrated accuracy threshold. Shorter gaps
remain explicit coverage observations; the cutoff changes review flags only.
Failed recognition and unknown vocal capability do not establish empty vocal output.
`region-conflict` reviews name a presence disagreement or a silence/learned
conflict and its subject label. Presence disagreements receive reviews at any
duration: opposing evaluated detector states can change vocal selection or
speech/singing attribution. A silence/learned disagreement receives a review
only when its full retained sample span lasts at least
`region_conflict_min_seconds` (default 1.0, positive and finite). Duration is
measured in reference-audio seconds, before applying the source clock's rate or
offset. The full conflict duration determines eligibility; an intersecting text
or coverage interval can be shorter. Intersection uses half-open intervals,
including point timestamps inside a conflict.

Energy silence inside smoothed learned presence is expected at short pauses.
The one-second cutoff identifies sustained disagreement: retained conversational
speech has 392 silence/learned disagreements lasting 0.01–0.22 seconds. A
17-recording local off/gate comparison has 425 distinct disagreements across
seven distinct conflict sets, lasting at most 0.22 seconds for speech and 0.43
seconds for music. One second exceeds both observed ranges; these samples do
not establish a calibrated detector-error threshold. None contains a presence
disagreement. Synthetic tests cover short presence conflicts and the inclusive
duration boundary.

The review comparison below counts flags, rather than unique disagreement
spans. One span can intersect several utterances and coverage records. The local
comparison projects 34 retained worker outputs; cloud counts inspect 153 retained
projections whose region passes are off and whose maps contain no disagreements.

| Retained sample | Region flags, all disagreements | Region flags, one-second cutoff | All flags, all disagreements | All flags, one-second cutoff |
| --- | ---: | ---: | ---: | ---: |
| 50-minute conversational speech | 1,532 | 0 | 1,534 | 2 |
| 17-recording local off/gate comparison | 401 | 0 | 2,244 | 1,843 |
| 17-recording cloud comparison | 0 | 0 | 108 | 108 |

Region-reviewed chunk counts are 50 versus 0 for conversational speech and 72
versus 0 across the local comparison's 466 planned chunks. Native outputs,
text, timing, coverage and other review reasons are identical under both
policies. Segmentation references retain every exact sample span and separately
attributed `(pass_id, label)` observation, including conflicts below the cutoff.
Reviews can target text, empty coverage or policy exclusions. Short conflicts
do not suppress `text-in-non-vocal-region` when text lies wholly inside evaluated
non-vocal cells, or `empty-output-in-vocal-region` for observed vocals without
text. These diagnostics remain independent of conflict duration.

The projector producer version is `3`. A retained projection's flags are
evidence; converters render them without reclassifying detector disagreements.
Converter versions describe output for a given projection, independently of
the projector's review policy.

`read_worker_output` accepts flushed JSONL records and ignores only a malformed,
unterminated final record. The raw worker artifact retains those bytes, and
absence of completion leaves the corresponding core incomplete.

`depose.evidence.EvidenceWriter(directory, job_id=..., producer=...)`
accepts bytes, chunk iterators, files, producer records and transcript projections.
Use it as a context manager and call `finish()` to publish the manifest. File
imports and byte imports preserve the supplied bytes, including JSON whitespace.
Chunk iterators support large artifacts without loading them into memory.

The layout is `manifest.json`, `files/sha256-<digest>.<ext>`,
`records/<id>.json`, and `projections/<id>.jsonl`. Extensions are lowercase
alphanumeric names. Files and directories are synchronized to disk. Temporary
files are staged in the bundle's parent, outside the closure; a complete file is
linked into place without replacement. Identical existing bytes can be reused.
Conflicting bytes, symlinks or other member types cause a typed publication
refusal. Opening a writer requires an empty bundle directory and holds an
exclusive OS lock on that directory until close. Concurrent writers and
unpublished crash remnants are refused before acquisition or provider dispatch.
The lock creates no closure member and is released when the process exits.

Source read and byte-validation failures refuse with `invalid-request`;
producer programming exceptions propagate to the caller. Storage I/O failures
contribute a declared `storage-failure` gap and no partial member.
References may name a declared gap, whose absence is explicit.
The manifest reports missing reference integrity when gaps exist. A process
crash can leave complete members without a manifest, or a staging file outside
the bundle. Such an unpublished directory has no valid bundle result; callers
must retain or remove it deliberately. `finish()` checks closure and publishes
the manifest last. A manifest publication failure leaves the bundle unpublished.
After published closure verification, `finish()` compresses eligible members
using atomic replacement. Logical bytes and hashes are preserved; literal and
compressed members can coexist. Compression failures leave verified publication
usable and record a warning plus a sibling diagnostic when the parent is writable. See [retained evidence storage](evidence-storage.md)
for the output-directory layout, codec measurements and inspection commands.

`verify_bundle(directory)` reads logical bytes through the zstd-aware storage layer and returns a tuple of
`bundle-invalid` problems, each with the failing field and no retry. It checks
schema and enum values, relative layout, regular files, all byte lengths and
hashes, ID/name agreement, transcript record IDs, job identity, explicit evidence
references, segmentation and plan references, review-flag subjects, price
evidence, declared gaps, and extra members. It rejects symlinks in the root,
artifact directories and files without traversing them. Source paths and
ancestors outside the bundle may resolve through symlinks. Unknown
producer payloads stay opaque; their closure edges belong in `references`.

## Job receipts and dispatch

`depose.jobs.JobStore(directory)` stores durable submissions and attempts
in `jobs.sqlite3` with SQLite transactions, FULL synchronization and directory
barriers. The library accepts a caller-provided directory. Its default is
`$XDG_STATE_HOME/depose/jobs`, or `~/.local/state/depose/jobs` when
XDG state home is absent or relative. Opening the store, submitting a request,
and reading status do not run engines or contact providers.

`submit(request, operation_key=...)` commits the JSON request before returning a
`Receipt`. Identical canonical JSON under the same key replays the same receipt;
different JSON under that key raises `operation-key-conflict`. Object key order
does not affect equality; numeric encodings such as 1 and 1.0 remain distinct.
Requests contain JSON values with string object keys. Omitted operation keys
are minted from 128 random bits and returned in the receipt. Caller-supplied
keys must be content-free and contain 1..128 ASCII letters, digits or `_.:-`.
The store retains keyed hashes of keys under a per-store secret rather than
plaintext keys. The key syntax provides no confidentiality guarantee.

`dispatch(job_id, route=..., request=..., executor=..., authority=...)` registers
an `AttemptRecord` in a committed transaction before invoking authority or
executor code. It persists the authority's `DispatchGrant` before the executor
runs. `DispatchAuthority` is a protocol; `LocalDispatchAuthority` grants
standalone execution without an external service. An injected authority can
refuse an attempt with a typed problem. A refusal is durably recorded as denied
without reaching the executor. Authorization does not estimate cost or choose
routes; callers perform those checks before dispatch.
An exception before a grant is persisted records a denied attempt with
`authority-missing`. An ungranted crash remnant can also be resolved through
`record_outcome(..., denied=True)`; granted attempts cannot be marked denied.

Attempts are registered as `indeterminate` until a terminal `AttemptOutcome` is
recorded. This is conservative even during live execution: registration alone
cannot establish whether a side effect occurred. A process crash before, during,
or after execution without a committed outcome leaves that state intact.
`job_status` reports `dispatch-indeterminate` with job and attempt IDs and the
`job status` recovery operation and `processing: indeterminate`. This state
describes uncertainty rather than process liveness, including during execution.
Any unresolved attempt blocks another dispatch
for that job, including across processes. Receipt replay never starts execution.
There is no background retry, restart redispatch or timeout reset. The cloud
executor can register bounded retries after a terminal, retry-eligible failure;
[cloud resilience](cloud-resilience.md) defines the limits and billing checks.

An executor returns `AttemptOutcome` with terminal status, artifact handles and
problems. Exceptions preserve indeterminacy because transport errors do not
establish whether the provider acted. `record_outcome(attempt_id, outcome)`
records an externally established result; identical outcomes replay and a
conflicting outcome is refused. The caller must establish the result rather
than infer it from elapsed time. Completed attempts remain retained; a caller
can explicitly register another attempt after a terminal outcome. Fallback
reason and cost observations are persisted with registration and exposed in the
job snapshot, independently of outcome status.

## Disagreement conversion

`convert(..., format="diff-md", comparisons=(OTHER_PROJECTION_ID, ...))` writes
only divergent spans and nearby reference words. The CLI equivalent is:

```bash
depose evidence export /path/to/bundle --projection PRIMARY_PROJECTION_ID \
  --compare OTHER_PROJECTION_ID --format diff-md --output /path/to/transcript.diff.md
```

Each compared projection must belong to the same job, segmentation and base
source plan. Recorded cloud transport child plans preserve that base identity.
Separate jobs are refused. Agreement is matching normalized words divided by
the reference word count; an empty reference reports `n/a`. Case and punctuation
are ignored. Display timestamps come from the reference utterance containing the
span, with the compared utterance as fallback for an empty reference; unknown
timing stays untimed. Empty readings are displayed explicitly.

The `ai-transcribe-conversion/1` descriptor's optional `comparisons` inventory
contains the exact source manifest and projection artifacts for every compared
route. Byte mappings attribute context and divergent text to utterances on both
sides, including their timing origins. Full transcripts, coverage, review flags,
word timing, speakers and evidence attribution remain in the bundle and are
listed as losses. Verification regenerates both the disagreement view and its
complete descriptor from the verified sources.

## Requests, jobs and bundles

A job is submitted with a resolved [request](request.md): every field with its
value, and nothing about where a value came from. The job store keeps it as
`{"schema": "ai-transcribe-request/1", "request": {...}}` beside the bundle
directory, and running the job reads that request and resolves nothing again,
so a settings file edited after submission changes nothing about the job.
An unattempted job with a pre-schema request is refused with `job-outdated`.
Its entry remains available for inspection.

A bundle written from a request holds one record of kind `request`. Its
`options.schema` is `ai-transcribe-request/1` and its data is the request
document. The `provider-outcome` record holds `plan_sha256`, the digest of the
job's route plans without their observation scope, so the same request over the
same catalog and assets has the same digest. A bundle with no `request` record
was written before requests were recorded: it verifies, reads, converts and
exports the same way, and its `route-plan` records state what was planned.

Transcript-directory reuse compares the request without its `output` and
`custody` groups, `evidence.reference_pcm` and the fields that retry and pace
cloud requests, together with the digest of the source. [Cloud
resilience](cloud-resilience.md) defines the retry and pacing fields.
For a pre-schema job, reuse also requires recognizable frozen request values,
a matching transcript index signature and a verified result bound to the job.
An unrecognized checkpoint with the same apparent inputs is reported as
`job-outdated`. Inspect the job before choosing to submit separately with
`--force`.

Region fields apply per engine family. A field under `regions.cohere-transcribe`,
`regions.faster-whisper` or `regions.cloud` applies to that family's routes;
an unset one takes the common `regions` field. Route plans include the
selected family's policy, so a fallback or an additional route has its own
decision.

Modes are `auto`, `off`, `observe` and `gate`, and every family defaults to
`auto`: it observes when the region provider is registered or regions are
required, and classifies nothing otherwise. Then fixed segmentation applies,
regions are `not-requested`, and the layer does not make transcription partial.
Exclusion requires `gate`.
The recommended Cohere configuration is an operator opt-in after consumer
qualification passes the corpus control-insertion, subtitle-retention and
ungated Whisper audits. The [benchmark gate arms](../war/README.md#region-policy-arms-and-audits)
produce this evidence; detector-label qualification alone does not establish
consumer qualification:

```toml
[regions.cohere-transcribe]
mode = "gate"
requires_regions = true
```

The request keeps `auto`, and the route plan records the mode it resolved to.
`observe` or `gate` requests regions outright:
an absent provider yields `unavailable` and partial evidence. A true
`requires_regions` refuses the route without
a provider. Registration presence is observed without hashing or invoking the
executable; registered providers retain their independent verification contract.

The built-in options are `vocal_threshold = 0.20`, `min_skip_seconds = 30`,
`bridge_seconds = 2`, `padding_seconds = 1` and `provider = "phonotope"`.
Their qualification source is phonotope's `docs/qualification.md` at revision
`23345f3`. A chunk plan made under exactly those thresholds names that source
in its `region_policy_qualification` option; other thresholds name none.
Gate uses `max(speech, singing)` and excludes only continuously low vocal
scores in sufficiently long runs after short-gap bridging; music cannot
cause exclusion. Uncertain, failed and unavailable classifications stay
selected. These thresholds are recorded options, not calibrated guarantees.
Observed vocal presence remains selected even when its native frame score is below
the consumer threshold; recorded detector hysteresis determines presence.
Frames overlapping detector-classified vocal presence remain selected. This
veto makes selection stricter than the qualified frame rule and can reduce
skipping. Unknown or uncertain classifications also remain selected. The qualified policy's
full Jamendo and MUSDB18 audits report vocal loss of 0.014% / 0.023% and longest
lost runs of 0.59 s / 1.33 s, within the 0.5% / 2 s targets. These detector-label
measurements do not qualify ASR word retention or insertion reduction.
`--regions`, `--requires-regions` / `--no-requires-regions`, `--region-provider`
and `--region-vocal-threshold`, `--region-min-skip-seconds`,
`--region-bridge-seconds`, `--region-padding-seconds` set the common fields.
`depose setup show NAME` prints every family's fields without loading assets.

## Serial local ASR and alignment

`local:cohere-transcribe` selects an untimed transcription provider. A word
request plans a separate `align` pass using independently verified Qwen3 assets.
Each pass has its own model manifest, immutable repository revision, runtime
lock, installed runtime identity, inputs and outcome. Cohere stays outside
automatic preset selection; the default local priority is large-v3, then turbo.
The [pass contract](evidence-passes.md) defines layer selection and contributions.

```bash
depose /srv/media/recording.webm --model local:cohere-transcribe \
  --language pt-BR --profile cuda --compute-type bfloat16 --timestamps word
```

ASR and alignment execute serially in separate worker processes. A recorded
child plan partitions shared cores into inputs capped at 35 seconds. Hypotheses
are retained before alignment; exact window text and PCM reach the aligner.
ASR bounds generation by `min(1000, ceil(input_seconds * 25) + 1)`, including
padded input duration and an EOS allowance, retains generated token IDs and
counts, and distinguishes EOS from bound exhaustion. A bound hit without EOS
retains the text and a typed `generation-truncated` observation, yields partial
result status and failed core coverage for the affected window, and skips
alignment. Controlled partial windows with at least one completed peer produce
successful processing; no completed windows or actual execution errors fail. Other ASR windows
are still attempted. EOS at the bound retains the limit-hit fact with a complete
outcome. The bound and its tokenizer/frame-rate budget are documented in
[the local runtime contract](local-runtime.md#transformer-runtime-families).
Hypothesis repetition produces a typed `repetition-loop` observation and an
attributed review flag that survives alignment, including unspaced CJK phrases.
The full text is retained; repetition detection is observational.
Matched word or Chinese-character boundaries use the existing source-clock
projector and midpoint ownership. Null units retain supplied text with `untimed`
origin and an attributed review flag. A completed alignment with at least one usable placement succeeds; unmatched
units produce a partial result, counts, raw observations and review flags.
An actual aligner error or zero placements for nonempty text retains the ASR
projection and an independent `alignment-failed` problem. Refusals retain
`alignment-unavailable`. The [completion rules](evidence-passes.md#completion-and-partial-evidence)
keep processing and result completeness independent for jobs and contributions. It never triggers another ASR or a cloud pass.

A faster-whisper worker serializes each native word with its `probability`; with
`word_confidence` requested, engine-timed words keep it in the
[word-observation sidecar](#word-observations), attributed to the local route and
model digest. Words placed by the aligner never inherit it.

Each stage retains its request, raw output, log, runtime identity, model manifest,
model acquisition, licence text reference, storage kind and verification
observation. Pass evidence links both stage records and the executed and shared plans. Rechecking a different runtime identity refuses the attempt rather
than substituting it. Borrowed snapshot verification reuses unchanged inventory
and resolved-blob stat facts across processes. Forced verification hashes all
borrowed bytes; workers check the same facts and rehash on a mismatch before
engine import.

GPU admission runs separately before each stage. Cohere BF16 uses a measured
batch-one peak of 4919 MiB above the resident baseline on an RTX 3080 for
windows of at most 35 seconds. Qwen BF16 uses a measured batch-one bound of
2560 MiB for windows of at most 35 seconds, rounded up from a sampled peak of
2394 MiB; requirements for longer windows are estimates.
Qwen's variable allowance scales with the longest padded window as documented in
[local alignment admission](local-runtime.md#qwen-forced-alignment); the configured
margin is added once. Admission is a point-in-time check, not a reservation. The routes
remain `unqualified`; matched alignment predicts where supplied text fits and
cannot establish that the text was audible.

## Enrichment operations

```python
from depose.provider import enrich

result = enrich("/srv/media/evidence", align=True, language="pt")
```

```bash
depose evidence enrich JOB_ID --align --language pt --json
depose evidence enrich /srv/media/evidence --identify-language --profile cpu --json
```

`enrich` accepts a verified source job or bundle and explicit alignment and/or
language identification. `--route` selects the aligner when alignment is
requested, or the language detector otherwise. Full local route IDs bind a
profile and model; `local:qwen3-align` selects its verified catalog model.
`--projection` selects a source projection; the source's primary or latest
contribution projection is the default. `--bundle-dir` selects a fresh external
destination. Without it, storage uses a deterministic sibling contribution
directory. A source digest, selected projection, pass options, verified model
and runtime identities and policy bind the operation key. Replaying the same
request observes its established job without inference. `wait=False` submits
only; `run` executes that job under the usual dispatch authority.

Contributions preserve the original content job ID; the operation receipt has
a separate job ID. `job_result` names both and verifies contribution source
bindings before returning handles. An `enrichment-summary` describes the
selected merged projection while the inherited `transcription-summary` retains
its original meaning. The [contribution schema](evidence-passes.md#contributions-over-retained-evidence)
contains the exact source manifest, consumed artifacts, pass outcomes and output
references. Source artifacts are retained verbatim; the original directory is
never mutated. A consumer can verify and convert the contribution independently
of source storage. Consumers ingesting only primary bundles retain their
existing contract.

Qwen3 alignment accepts inputs up to the pinned model card's 300-second limit.
Cohere's independent ASR limit is 35 seconds. Default cloud windows, including
padding, can be aligned in the same job or enriched later without changing
their plan. Oversized windows retain unavailable alignment outcomes and text.
`openrouter:microsoft/mai-transcribe-2` supplies text and, after a confirming
generation lookup, native words. `local:qwen3-align` supplies words for windows
without accepted native words under `--timestamps word`, and for every window
under a later `enrich JOB_ID --align --language pt`.
Retained PCM is reused; disposable PCM is decoded from retained audio with
exact digest, sample and clock equality required before a worker starts.

Converter version 4 defaults to the selected primary or latest contribution
projection when `--projection` is omitted. Its descriptor options include
`timing_quality`, `chunk_only`, the exact `layer_selection` artifact and
`unit_provenance`, keyed by utterance ID. Each unit names text, timing and
language suppliers, source windows or utterances, word suppliers, speakers and
region-label evidence. These options preserve attribution for every output
format, including SRT. Human command output also reports chunk-only timing.
Its `region_labels` option records singing-as-lyrics presentation: Markdown
uses a lyrics annotation, and SRT/WebVTT use a `[lyrics]` prefix. Markdown
shows coverage review reasons beside empty-output observations; WebVTT retains
the complete flag as a note. SRT review loss remains recorded in its descriptor.
Version-2 and version-3 descriptors retain their rendering and verification rules.

Enrichment preserves speaker text units when normalized aligned units match
their complete original text in order. Units cannot be divided across a word
without an explicit boundary; a mapping failure retains original text and
speakers with a typed alignment problem and a review flag. Existing successful
layers remain selected when a later producer fails.

Automatic route selection honors dated quality constraints in the catalog. A route
marked `auto_requires_language_hint` is skipped with `language-hint-required` until
an explicit, nonempty hint fits its accepted hint count. Discovery retains the
observation's date, tested languages and provider. This conditional eligibility
also applies to fallback and continuation pools. A hint establishes eligibility,
not reliability for untested languages.

Explicit `--model` and `--also` selection permits an unhinted request and retains a
warning in the route plan and everyday route report, printed on stderr. Backend,
data policy, price, credentials and timing checks still apply. Preset membership
and ordering are independent catalog choices.

## Feature discovery

`depose model compare --json` reports a closed feature vocabulary per catalog
route. `model show openrouter:elevenlabs/scribe-v2 --json` returns one catalog entry.
These commands read local catalog observations without checking credentials or dispatching inference.
`model list --json` includes the same descriptors alongside eligibility.

A `qualified` descriptor binds a retained fixture hash to the exact transport,
requested and reported model, supplier, options, response format and timestamp
granularities. `Qualified.matches` requires that whole combination. Availability
means this native shape was observed; it does not qualify other option combinations,
price effects, or an extracted sidecar.

A `contract` descriptor reports what an existing request field already applies on
the route: prompt, vocabulary (keywords), language hints and speakers
(diarization) follow the route's request capabilities, and timing lists its native
`segment` and `word` details. Local engines accept one language hint and no
prompt, vocabulary or speakers. Aligned word timing is a separate pass, not route
timing. Local faster-whisper's `word_confidence` is also `contract`: its worker
retains each engine-timed word's native probability. A contract descriptor cites
no document or fixture, and a legacy one is available exactly where the provider
listing admits its legacy field.
`qualified` and `contract` are available; `documented`, `unsupported` and
`unknown` are not. A `documented` descriptor cites the public document read and the
reading date.

The legacy flags keep their capability checks, and requested speakers follow the
diarization capability. Other requested features need a qualified descriptor and
an implemented application. Descriptor discovery does not extract speaker, event
or confidence sidecars.

MAI speaker claims have chunk scope. Scribe confidence has word scope and is
uncalibrated. Scribe speaker/event/seed controls and base clean policy need retained
combination qualification; Medical clean policy remains unknown. Source documents
are specific to each transport, including the [OpenRouter Scribe guide](https://openrouter.ai/blog/announcements/elevenlabs-on-openrouter/).
