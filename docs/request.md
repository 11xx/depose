# The request

Every call is one request: every field below with a value. This page is generated from the
field table in `src/depose/request.py` and the built-in setups in
`src/depose/setups.py`; `python -m depose.reference > docs/request.md` rewrites it.

## Where a value comes from

Each layer is laid over the one before it, so the last one that sets a field decides it:

1. the default in the table below;
2. the top level of the settings file;
3. the built-in setup the call names with `--setup NAME`;
4. `[setups.NAME]` in the settings file, which may also define a setup of the user's own;
5. the call: a request document given with `--request FILE|-`, then the flags, then `--set KEY=VALUE`.

The config file holds request keys as TOML. Lookup uses `--config PATH`, then a
nonempty `DEPOSE_CONFIG`, then `config.toml` in the Depose XDG config directory.
An explicitly selected file must be readable. Default discovery refuses a
legacy `settings.toml` in that directory, even when `config.toml` also exists.
Move the legacy configuration to `config.toml` before using default discovery.
Relative `output.dir` and `state.jobs_dir` values written in a TOML config file
resolve against that config file's parent directory rather than the process
working directory. Relative paths supplied through command-line flags (`--output-dir`,
`--jobs-dir`), `--set`, or a JSON `--request` document resolve against the process
working directory. Job-handle evidence commands (`evidence view`, `verify`, `read`,
`correct`, `enrich`, and `custody`) accept `--setup NAME` (defaulting to `cli`, like `run`)
and `--jobs-dir PATH` to select the matching job store without touching the global store.
`usage.jsonl` and `keys.toml` remain in their global XDG directories unless the
XDG environment variables are overridden.
A request document holds its keys as JSON. The setup-only
`[setups.NAME.dictionary]` table authorizes recipients as described in the
[personal dictionary guide](personal-dictionary.md). Set `hints.dictionary = false`
(`--no-dictionary`) to disable personal dictionary rules and upload hints for a
config, setup, or call.
`hints.dictionary_terms` is resolved for storage and dispatch when a new call
names a source. A key outside the request and settings schemas is refused with exit 2.
A layer that sets a common `regions` field replaces what an earlier layer set for one
engine under `regions.ENGINE`.
The [local dictation service](dictation-service.md) reads its spending limits from
`[service]` in settings and its optional worker expiry from `[setups.NAME.service]`.
URL acquisition diagnostics and optional self-updates read `[yt_dlp]` in settings
(`update = "prompt" | "auto" | "never"`, `prompt_timeout_seconds`, and `stale_after_days`,
defaulting to `"prompt"`, `15`, and `30`; `DEPOSE_YT_DLP_UPDATE` overrides `update` and
`DEPOSE_NONINTERACTIVE=1` disables interactive prompts). `[yt_dlp]` is machine-local and
does not affect `request_sha256` or `policy_sha256`.

A bundle keeps the resolved fields as its `request` record, and a job runs the request it was
submitted with. Stored requests may omit the default `output.retention = evidence`, an
unset `output.caller_tag`, an unset `state.jobs_dir`, the default `hints.dictionary = true`,
and the default `evidence.retained_audio = false`.

## Retention

`run --retention none` returns the transcription in text or with `--json`. Media and intermediate
files use private scratch that is removed when the call ends. `receipt` keeps one content-free usage
record per call. `evidence` also keeps the job and bundle and supports exports and source custody.
See the [usage report](../README.md#usage-report) for the stored measurements and report.

Private calls reuse installed asset verification records when the recorded digest and stat
facts still match. They read those records without updating timestamps and keep verification
refreshes, locks and worker caches in private scratch.

The top-level settings for bundle output, request capture and source keeping apply to evidence
runs. An evidence-only output or keeping option set by a named setup or the call conflicts
with `none` and `receipt`. To use those options, select `evidence`.

`plan` shows the effective retention, ZDR policy, route, estimated cost and whether the
known input can use the single-utterance route. It dispatches no transcription or usage
receipt. With regions and optional output layers off, a compatible audio-only clip of up to
30 seconds and within one requested chunk can skip PCM preparation and padding. Short
private input quotes round the observed duration up to a whole millisecond. A whole-file
upload uses that clock for per-attempt admission, with current prices and any spend already
reserved by the call.

## Layers and independent readings

`layers` is a table keyed by `text`, `segments`, `words`, `speakers`, `confidence`,
`events`, `language` or `regions`. Set each entry to `require`, `prefer` or `optional`,
or supply an object with `mode` and an exact supplier `route`. The default mode in an
object is `require`. For regions the supplier name is the registered region provider.
Each run has a primary text reading. A text pin or `routing.model` fixes its producer.
`readings` takes a count of additional distinct producers or a list of exact routes.
For example, `--layer speakers=require --layer confidence=prefer --readings 1`
asks for speakers and two distinct text readings, with confidence preferred where feasible.

The planner admits the smallest affordable set of passes that satisfies the required
layers and named readings, then considers preferred layers and route order. An optional
layer can come from a selected pass. The plan names each supplied or omitted layer,
the binding, any region pass and the combined estimated charge. A required layer
without a qualified supplier refuses the request before transcription. Cloud uploads
and retries use one cumulative ceiling, with price admission again at dispatch.
Estimates include staged chunk padding. Uploads may still be refused after a price
change or after earlier billable attempts consume the remaining ceiling.

Layer decisions and observations are retained in evidence bundles. Each reading has its
own projection and supplier observations. Segments, words and confidence describe that
reading. Speaker labels are local to the supplying pass and chunk. A speaker comparison
uses covered sample intervals on the same prepared audio clock. Untimed or chunk-only
units can carry window associations. Competing claims, incomplete coverage and timing
limited to a window leave the corresponding units unassigned. The comparison
preserves provider labels as claims. It carries no recording-wide speaker identity.
Private runs return the readings and their layer observations in the JSON result.

A prior verified bundle can supply content observations via `source.observations`
and `source.observations_sha256`. Supply the digest of the verified logical manifest
bytes, as reported by `evidence verify --json`. The acquired source bytes must also match.
Fully observed language and singing or music coverage can favor a route with a dated,
matching catalog preference. Missing or conflicting observations leave route order
to the normal preference. The plan records any content observation and preference used.

`routing.also` and the legacy `features` fields remain valid. When using the layer
planner, legacy extra routes add distinct readings to the primary. Repeating the
same route, including the primary, produces one reading for that route. Legacy
feature fields still control transcriber requests. Vocabulary, prompt, text policy
and seed are controls.

## Command output

Bare sources and `run` use the same request and result. `--hold ROOT SUBJECT`
(`source.hold`) transcribes an existing `mediahold` archive subject offline by
resolving it through `mediahold resolve --request - --json`, verifying archive
UUID, managed locator containment, byte length, and streaming SHA-256 before
reading media. It prefers an unambiguous audio-only `media` rendition and falls
back to offline audio extraction from a held playable `derivative` or `media`
video rendition with an unambiguous audio stream. Held bytes are cited by
default without re-depositing or duplicating raw media into the bundle, and
supplier metadata is synthesized from the capture's verified
`mediahold.selection/1` sidecar when present. Human stdout holds
the transcript or, when one was exported, its path. A refusal has no
transcript on stdout. Use `--json` for one result document, with the export
path when available. Human stderr reports status, routing and costs. On a
terminal, each route updates one chunk line in place. Redirected stderr
prints fallback decisions and the final account without cursor controls.
Retained evidence preserves the underlying observations in either mode.

## Setups

| Setup | For | Sets |
|---|---|---|
| `cli` | What the bare command uses. | `routing.setup_order = evidence` |
| `fast` | Quick offline transcription with Parakeet v3 on CUDA, with a usage receipt. | `routing.model = local:scriptrs:cuda:parakeet-v3`, `routing.backend = local`, `routing.prefer = local`, `routing.offline = true`, `routing.cloud = false`, `routing.fallback = false`, `routing.for = unset`, `routing.also = ()`, `routing.profile = cuda`, `routing.compute_type = float16`, `output.retention = receipt`, `audio.chunk_seconds = 28`, `regions.mode = off`, `regions.requires_regions = false` |
| `evidence` | A bundle for a program that reads evidence. | `routing.setup_order = evidence` |
| `notes` | The user's own speech, kept as notes. | `routing.setup_order = protected`, `output.retention = receipt`, `routing.zdr = true`, `regions.mode = observe` |
| `dictation` | The user's own speech, typed where the cursor is. | `routing.setup_order = protected`, `output.retention = receipt`, `routing.prefer = cloud`, `routing.zdr = true`, `routing.fallback = false`, `cloud.max_cost_usd = unset`, `regions.mode = off`, `regions.requires_regions = false` |

`depose setup list` names every setup and `depose setup show NAME` prints the
request one resolves to. `run`, `plan` and the bare command use `cli` when no setup is named.
Select `--setup evidence` for evidence consumers. Cloud dispatches under `notes` and `dictation` require
zero data retention, including when an override sets `routing.zdr` to false. Their built-in
cloud order is MAI-Transcribe 2 followed by OpenRouter Scribe v2. The `cli` and `evidence`
cloud order is MAI-Transcribe 2, Grok STT 2.0, then OpenRouter Scribe v2. An explicit preset
or speed sort uses preset routing. Local preference, backend restrictions, exact selectors,
credentials, privacy and price still govern eligibility. Direct ElevenLabs requires an exact
model selector. Both protected setups default
to `receipt`. Set `--retention none` or put `retention = "none"` under
`[setups.dictation.output]` for write-free dictation. Select `evidence` to keep a job and bundle.

`depose setup show [NAME] --json` prints the `ai-transcribe-request/1` request envelope
(adding `file` when `NAME` is omitted). `depose setup policy [NAME] --json` (also
accepting `--setup NAME`, defaulting to `cli` like `run` and `plan`) prints a
source-independent `depose-policy/1` JSON document with `setup`, `policy_sha256`, and the
canonical `policy` object; without `--json` it prints `policy_sha256`. `depose plan --json`
emits the same `policy_sha256` for the same effective request policy. `policy_sha256` is
the SHA-256 digest of the canonical `depose-policy/1` JSON object containing `routing`
(with canonicalized `routing.for`, `routing.setup_order`, `routing.offline`, and without
`routing.fixture_sha256`), `layers`, `readings`, `features`, effective per-engine
`regions`, `audio`, `cloud`, `local`, caller `hints` (`languages`, `keywords`, `prompt`),
and a content-free `dictionary` fingerprint (`enabled: false` when disabled, or
`enabled: true` with `rules_sha256` and `terms_sha256` of applicable rules and upload
terms without exposing raw terms). `source.*`, `output.*`, `state.*`, `evidence.*`,
`custody.*`, and realized route or runtime availability are excluded so `policy_sha256`
is computable before acquisition and independent of source or storage paths. Use `--set`
for retry and pacing overrides.

## Fields

A field that is unset has no value. On a command line a boolean flag also has a `--no-` form, a
flag that takes a list repeats, and `--set KEY=` unsets a field that may be unset; `--set` writes
a list as `KEY=a,b`.

### `source`

| Key | Takes | Default | Flag | Meaning |
|---|---|---|---|---|
| `source.location` | text | unset | `SOURCE` | URL, local media or local .info.json to transcribe; `-` reads audio from standard input |
| `source.hold` | an object with root and subject (and optional archive_id) | unset | `--hold ROOT SUBJECT` | Mediahold archive root and subject (`platform/kind/native_id`) to transcribe offline |
| `source.info_json` | text | unset | `--info-json` | Supplier metadata for local media, as a yt-dlp info JSON file |
| `source.cookies_from_browser` | text | unset | `--cookies-from-browser` | Browser whose cookies yt-dlp reads to fetch a URL |
| `source.observations` | text | unset | `--observations` | Prior evidence bundle supplying optional observed content |
| `source.observations_sha256` | text | unset | `--observations-sha256` | Logical manifest SHA-256 of the observations bundle |

### `layers`

| Key | Takes | Default | Flag | Meaning |
|---|---|---|---|---|
| `layers` | a table of layer modes and route pins | none | `--layer` | Requested output layers, each require, prefer or optional; repeat NAME=MODE or NAME=MODE@ROUTE |

### `readings`

| Key | Takes | Default | Flag | Meaning |
|---|---|---|---|---|
| `readings` | a nonnegative count or a list of routes | unset | `--readings` | Extra independent text readings by count or comma-separated exact routes |

### `output`

| Key | Takes | Default | Flag | Meaning |
|---|---|---|---|---|
| `output.caller_tag` | text | unset | `--caller-tag` | Short application label for usage accounting, such as tray |
| `output.retention` | none, receipt or evidence | `evidence` | `--retention` | Keep a bundle and job, a usage receipt, or nothing after the call |
| `output.dir` | text | unset | `--output-dir` | Directory that holds one transcript directory per source, with its runs and readable exports; unset, the transcripts folder of the data directory |
| `output.bundle_dir` | text | unset | `--bundle-dir` | Write the evidence bundle exactly here and render no exports |
| `output.force` | true or false | false | `--force`, `--no-force` | Start a separate job in the transcript directory and keep prior evidence and exports |
| `output.primary` | true or false | false | `--primary`, `--no-primary` | Make this run's primary pass the transcript directory's transcript.md, segments.jsonl and reports |
| `output.operation_key` | text | unset | `--operation-key` | Name under which a bundle written to output.bundle_dir is submitted once; the same name with the same request returns the same job |

### `state`

| Key | Takes | Default | Flag | Meaning |
|---|---|---|---|---|
| `state.jobs_dir` | text | unset | `--jobs-dir` | Directory that holds the durable job store; unset, the jobs folder of the state directory |

### `evidence`

| Key | Takes | Default | Flag | Meaning |
|---|---|---|---|---|
| `evidence.requests` | digest or full | `digest` | `--request-retention` | What a bundle keeps of each cloud request: its digest and recipe, or the full body with the uploaded audio |
| `evidence.reference_pcm` | true or false | false | `--keep-temp-media`, `--no-keep-temp-media` | Keep the reference PCM beside the evidence |
| `evidence.retained_audio` | true or false | false | `--keep-prepared-audio`, `--no-keep-prepared-audio` | Keep the prepared Opus audio in the evidence bundle, independently of source custody |

### `custody`

| Key | Takes | Default | Flag | Meaning |
|---|---|---|---|---|
| `custody.retain_source` | true or false | false | `--keep-source`, `--no-keep-source` | Keep the source: in the hold when one is configured, in the bundle otherwise |
| `custody.hold_only` | true or false | false | `--keep-source-in-hold`, `--no-keep-source-in-hold` | Keep the source only in the hold, and refuse before acquisition when the hold is unavailable |
| `custody.custodian` | mediahold | unset |  | Program that holds kept sources |
| `custody.root` | text | unset |  | Absolute path of the custodian's archive |
| `custody.archive_id` | text | unset |  | UUID of the custodian's archive |

### `routing`

| Key | Takes | Default | Flag | Meaning |
|---|---|---|---|---|
| `routing.prefer` | local or cloud | `local` | `--prefer` | Kind of route tried first when the route is chosen automatically |
| `routing.fallback` | true or false | true | `--fallback`, `--no-fallback` | Try the other kind of route after the preferred kind is refused |
| `routing.cloud` | true or false | true | `--cloud`, `--no-cloud` | Allow routes that send audio off the machine |
| `routing.zdr` | true or false | false | `--zdr`, `--no-zdr` | Require catalog ZDR eligibility and send `provider.zdr: true` on OpenRouter uploads |
| `routing.offline` | true or false | false | `--offline`, `--no-offline` | Local source and local engines only, with no model download |
| `routing.backend` | auto, local, openai, openrouter, elevenlabs or fixture | `auto` | `--backend` | Restrict automatic selection to one backend; `auto` follows routing.prefer |
| `routing.preset` | text | `balanced` | `--preset` | Catalog preset whose candidates automatic selection tries |
| `routing.setup_order` | protected or evidence | unset |  | Cloud order selected by a built-in setup |
| `routing.sort` | preset or speed | `preset` | `--sort` | Order of a preset's cloud candidates: as the preset lists them, or fastest first |
| `routing.for` | text | unset | `--for` | Use case whose designated catalog model is the route |
| `routing.model` | text | unset | `--model` | The route: a catalog model, BACKEND:MODEL, or local:ENGINE:PROFILE:MODEL |
| `routing.fixture_sha256` | text | unset |  | SHA-256 of the script selected by the fixture route |
| `routing.also` | a list of text | none | `--also` | Further routes, each transcribing the same audio as a pass of its own |
| `routing.profile` | cpu or cuda | unset | `--profile` | Device of an explicit local route |
| `routing.compute_type` | float16, int8_float16, int8, bfloat16 or float32 | unset | `--compute-type` | Numeric precision of an explicit local route |

### `hints`

| Key | Takes | Default | Flag | Meaning |
|---|---|---|---|---|
| `hints.languages` | a list of text | none | `--language` | Languages spoken in the audio, as codes a route accepts |
| `hints.keywords` | a list of text | none | `--keyword` | Terms the audio is expected to contain |
| `hints.dictionary` | true or false | true | `--dictionary`, `--no-dictionary` | Apply personal dictionary vocabulary hints and local corrections |
| `hints.dictionary_terms` | an object mapping exact routes to lists of terms | none |  | Personal terms resolved for exact recipients by the setup |
| `hints.prompt` | text | unset | `--prompt` | Free text describing the audio to a route that takes a prompt |

### `audio`

| Key | Takes | Default | Flag | Meaning |
|---|---|---|---|---|
| `audio.chunk_seconds` | a number at least 2 | `60.0` | `--chunk-seconds` | Width of the fixed regions the audio is cut into |

### `cloud`

| Key | Takes | Default | Flag | Meaning |
|---|---|---|---|---|
| `cloud.max_cost_usd` | a number at least 0 | unset | `--max-cost` | Optional ceiling in US dollars shared by every cloud pass of a run |
| `cloud.price_max_age_days` | a whole number at least 0 | `90` | `--price-max-age-days` | Age in days past which an observed price no longer verifies a cost |
| `cloud.mai_diarization` | true or false | true | `--mai-diarization`, `--no-mai-diarization` | Ask MAI routes for chunk-local speakers, which regroup their text into turns |
| `cloud.regroup_max_gap_seconds` | a number from 0 to 10 | `2.0` |  | Longest silence between fragments regrouped into one turn |
| `cloud.regroup_max_fragment_seconds` | a number from 0 to 10 | `0.8` |  | Longest fragment regrouped into a neighbouring turn |
| `cloud.retry_max_attempts` | a whole number from 1 to 10 | `3` |  | Attempts per chunk |
| `cloud.retry_max_wait_seconds` | a number from 0 to 60 | `30.0` |  | Total retry wait per chunk, in seconds |
| `cloud.retry_wait_cap_seconds` | a number from 0 to 60 | `10.0` |  | Longest single retry wait, in seconds |
| `cloud.retry_base_seconds` | a number from 0 to 60 | `1.0` |  | First exponential retry wait, in seconds |
| `cloud.retry_job_max_wait_seconds` | a number from 0 to 3600 | `60.0` |  | Total retry wait across every cloud route and chunk of a run, in seconds |
| `cloud.retry_rate_limit_max_attempts` | a whole number from 1 to 20 | `8` |  | Attempts per chunk after a rate limit that names a short wait |
| `cloud.pacing_max_interval_seconds` | a number from 0 to 60 | `10.0` |  | Longest learned spacing between requests to one route, in seconds; zero disables pacing |
| `cloud.pacing_wait_seconds_per_chunk` | a number from 0 to 60 | `10.0` |  | Pacing wait allowed per planned chunk, in seconds |
| `cloud.rate_limit_chunk_fallback` | true or false | true |  | Continue the remaining chunks on another eligible cloud route after a route exhausts its rate-limit retries |
| `cloud.generation_lookup_max_seconds` | a number from 0 to 20 | `20.0` |  | Longest wait for a provider's cost report after a run, in seconds |

### `local`

| Key | Takes | Default | Flag | Meaning |
|---|---|---|---|---|
| `local.gpu_memory_margin_mb` | a whole number at least 0 | `512` | `--gpu-memory-margin-mb` | Free GPU memory kept beyond what a local model needs, in mebibytes |

### `regions`

| Key | Takes | Default | Flag | Meaning |
|---|---|---|---|---|
| `regions.mode` | auto, off, observe or gate | `auto` | `--regions` | What region classification does: `gate` skips audio classified as not vocal, `observe` records the classification and transcribes everything, `off` classifies nothing, and `auto` observes when the region provider is registered |
| `regions.requires_regions` | true or false | false | `--requires-regions`, `--no-requires-regions` | Refuse a route whose regions cannot be classified |
| `regions.provider` | text | `phonotope` | `--region-provider` | Registered executable that classifies regions |
| `regions.vocal_threshold` | a number from 0 to 1 | `0.2` | `--region-vocal-threshold` | Frame score at or above which audio counts as vocal |
| `regions.min_skip_seconds` | a number above 0 | `30.0` | `--region-min-skip-seconds` | Shortest non-vocal stretch that is skipped |
| `regions.bridge_seconds` | a number at least 0 | `2.0` | `--region-bridge-seconds` | Longest non-vocal gap kept inside vocal audio |
| `regions.padding_seconds` | a number at least 0 | `1.0` | `--region-padding-seconds` | Audio kept on each side of a skipped stretch |
| `regions.faster-whisper.mode` | auto, off, observe or gate | unset |  | `regions.mode` for faster-whisper routes; unset, the common value |
| `regions.faster-whisper.requires_regions` | true or false | unset |  | `regions.requires_regions` for faster-whisper routes; unset, the common value |
| `regions.faster-whisper.provider` | text | unset |  | `regions.provider` for faster-whisper routes; unset, the common value |
| `regions.faster-whisper.vocal_threshold` | a number from 0 to 1 | unset |  | `regions.vocal_threshold` for faster-whisper routes; unset, the common value |
| `regions.faster-whisper.min_skip_seconds` | a number above 0 | unset |  | `regions.min_skip_seconds` for faster-whisper routes; unset, the common value |
| `regions.faster-whisper.bridge_seconds` | a number at least 0 | unset |  | `regions.bridge_seconds` for faster-whisper routes; unset, the common value |
| `regions.faster-whisper.padding_seconds` | a number at least 0 | unset |  | `regions.padding_seconds` for faster-whisper routes; unset, the common value |
| `regions.cohere-transcribe.mode` | auto, off, observe or gate | unset |  | `regions.mode` for cohere-transcribe routes; unset, the common value |
| `regions.cohere-transcribe.requires_regions` | true or false | unset |  | `regions.requires_regions` for cohere-transcribe routes; unset, the common value |
| `regions.cohere-transcribe.provider` | text | unset |  | `regions.provider` for cohere-transcribe routes; unset, the common value |
| `regions.cohere-transcribe.vocal_threshold` | a number from 0 to 1 | unset |  | `regions.vocal_threshold` for cohere-transcribe routes; unset, the common value |
| `regions.cohere-transcribe.min_skip_seconds` | a number above 0 | unset |  | `regions.min_skip_seconds` for cohere-transcribe routes; unset, the common value |
| `regions.cohere-transcribe.bridge_seconds` | a number at least 0 | unset |  | `regions.bridge_seconds` for cohere-transcribe routes; unset, the common value |
| `regions.cohere-transcribe.padding_seconds` | a number at least 0 | unset |  | `regions.padding_seconds` for cohere-transcribe routes; unset, the common value |
| `regions.cloud.mode` | auto, off, observe or gate | unset |  | `regions.mode` for cloud routes; unset, the common value |
| `regions.cloud.requires_regions` | true or false | unset |  | `regions.requires_regions` for cloud routes; unset, the common value |
| `regions.cloud.provider` | text | unset |  | `regions.provider` for cloud routes; unset, the common value |
| `regions.cloud.vocal_threshold` | a number from 0 to 1 | unset |  | `regions.vocal_threshold` for cloud routes; unset, the common value |
| `regions.cloud.min_skip_seconds` | a number above 0 | unset |  | `regions.min_skip_seconds` for cloud routes; unset, the common value |
| `regions.cloud.bridge_seconds` | a number at least 0 | unset |  | `regions.bridge_seconds` for cloud routes; unset, the common value |
| `regions.cloud.padding_seconds` | a number at least 0 | unset |  | `regions.padding_seconds` for cloud routes; unset, the common value |

### `features`

| Key | Takes | Default | Flag | Meaning |
|---|---|---|---|---|
| `features.timestamps` | chunk, segment or word | `chunk` | `--timestamps` | Finest timing the transcript must carry |
| `features.speakers` | off, optional, prefer or require | `off` | `--speakers [MODE]` | Chunk-local speaker labels |
| `features.max_speakers` | a whole number at least 1 | unset | `--max-speakers` | Upper bound on speakers per chunk |
| `features.sound_events` | off, optional, prefer or require | `off` | `--sound-events [MODE]` | Provider-tagged non-speech events |
| `features.word_confidence` | off, optional, prefer or require | `off` | `--word-confidence [MODE]` | Producer-native, uncalibrated word confidence |
| `features.text_policy` | verbatim or clean | unset | `--text-policy` | Transcription style asked of the provider |
| `features.text_policy_mode` | optional, prefer or require | `require` |  | How strongly features.text_policy is asked for |
| `features.seed` | a whole number at least 0 | unset | `--seed` | Reproducibility hint passed to the provider |
| `features.seed_mode` | optional, prefer or require | `require` |  | How strongly features.seed is asked for |
