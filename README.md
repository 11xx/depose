# depose

Local-first transcription with cited source media, evidence bundles and readable exports.

A transcript alone cannot show which audio was transcribed, which engine produced
each passage, or where a run stopped. depose keeps those facts beside the
text so a recording can be checked, compared and transcribed again.

The command acquires URL or local media and tries the configured preferred kind, local by default. Cloud execution requires a dated
price estimate and enforces a job cost ceiling when `cloud.max_cost_usd` (`--max-cost`) is configured. Transcription
never installs an engine or downloads a model.

Local media needs an audio stream that ffprobe reads. Its duration comes from
the container, the audio stream or, as in browser MediaRecorder WebM, the span
of its audio packets. Audio stays at its source timestamps: jitter up to 20 ms
passes unchanged, a longer timestamp gap is filled with silence and an overlap
is trimmed, and the evidence records each one. A gap or overlap over 10 seconds,
a sample-rate change or a broken frame sequence refuses the input with exit
status 2. See [acquisition](docs/evidence-provider.md#acquisition) and
[prepared audio](docs/evidence-provider.md#prepared-audio-and-reference-samples).

Provider jobs retain raw responses, stage records, projections and explicit
coverage gaps. Markdown, subtitles, segment JSONL and model disagreement views
are conversions with source digests and loss inventories.

OpenAI direct `whisper-1` supplies native cloud word and segment timing.
OpenRouter qualifies timing by the exact control fields and the generation
lookup's supplier and model. MAI-Transcribe 2, both OpenRouter Scribe v2
variants, Grok STT 2.0 and Gemini 3.5 Transcribe have qualified word timing.
Voxtral Mini and Small Transcribe 3 qualify for native segments. Valid segment
timing survives missing or inconsistent words. A response with neither keeps
chunk-only text.

OpenRouter MAI-Transcribe 2 and Scribe v2 can request chunk-local speaker labels.
A response without labels keeps its transcript and records the missing speaker
coverage. `--word-confidence` retains each eligible producer-timed word's native,
uncalibrated confidence. `--text-policy clean` uses the separate Scribe v2
clean-text request. Timed event tracks, speaker-count bounds and deterministic
seeds remain unqualified on those OpenRouter routes.
See [feature requests](docs/usage-examples.md#feature-requests).
See [cloud timing](docs/evidence-provider.md#cloud-execution).
The [dated cloud roster](docs/stt-presets-2026-10-05.md) records prices and
qualification observations; [Scribe comparisons](docs/stt-presets-2026-10-10.md)
cover its normal pricing, measured results and preset placement.
The [October 21 roster](docs/stt-roster-2026-10-21.md) covers Voxtral Transcribe 3
and Universal-3.6 Pro, including documented features and qualification limits.
The [November 10 roster](docs/stt-roster-2026-11-10.md) covers Grok STT 2.0,
Nemotron 3.5 Transcribe and Parakeet Ultra. The [November 19 qualification](docs/stt-roster-2026-11-19.md)
records their observed media, capability boundaries and preset placement.
The [technical comparison](docs/stt-technical-2026-10-22.md) records why
MAI-Transcribe 2 is the technical model.

The catalog is one data file, `src/depose/catalog/catalog.toml`: every
route, its price with the observation date and sources, its media policy
and what is known of each feature on it. A price has a standard rate and, where
one applies, a promotion with its last day. Estimates and the cost ceiling use
the rate charged on the day of the request, rounding conversions and estimates
upward as needed. `model compare` compares standard rates and prints a
promotion beside its standard rate. A price is usable for
`--price-max-age-days` (90 by default) after its observation, and a route whose
price has lapsed is refused as `cost-unverifiable`, naming the route and the
observation date. Run `depose model list` to see the observed routes and
eligibility. With `--json` it emits the bounded route inventory, including
policy, estimates, eligibility checks and a cursor for the next page. Run `depose model refresh` to verify public OpenRouter
duration prices into local state. Duration estimates derived from token billing
retain the billing observation date. Exact OpenRouter IDs outside the packaged
catalog can be used with `--model` or `--also` for plain text when public
metadata verifies a duration price. See [catalog selection and price refresh](docs/transcription-catalog.md).
OpenRouter Scribe v2 keyterms add a duration surcharge to the base rate.
Admission requires both corroborated prices and counts the terms sent to that
route, including authorized dictionary terms. Whisper-1 carries an announced OpenAI API shutdown
date of 2027-02-26 in route-resolution warnings.

`--for <use case>` selects the one catalog model that use case designates, the
way `--model` selects one: `--for evidence` selects Scribe v2, `--for medical`
Scribe v2 Medical, `--for technical` (alias `tech`) or `--for verbatim`
MAI-Transcribe 2, and `--for readable` GPT Transcribe. `model compare` names
each designation. A finished historical job can reuse its verified evidence under
the built-in cloud order when the request and source still match. Presets, `--sort` and local/cloud preference do not apply to it.
Backend, credential, data-policy, budget and capability checks still do, and an
ineligible designated model is refused with its reason, never replaced:

```bash
depose --for evidence /path/to/recording.wav
depose --for medical /path/to/clinical-dictation.wav
```

## Install

Python 3.11 or later, `yt-dlp`, `ffmpeg` and `ffprobe` are required. From a checkout:

```bash
make install
depose --help
```

Use `depose run --setup dictation --json -` to transcribe audio from
standard input. Dictation and notes keep a content-free usage receipt by
default and require a zero-data-retention cloud route. Use `--retention none`
for a call that leaves no persistent files, or `--retention evidence` to
keep a job and bundle. Use `plan` with the same arguments to inspect the
route and quote before dispatch. [Request and setup reference](docs/request.md#retention)

For [live speech to text](docs/desktop-dictation.md#live-transcription), native dictation offers two optional OpenRouter Scribe routes and a **Live transcript** switch in the indicator customizer. Run `depose model list --published` for [published rankings, billing units and limitations](docs/transcription-catalog.md#published-openrouter-inventory).

For desktop push-to-talk on Hyprland, run `make install-dictation` in the graphical session. It installs the same CLI, builds the native desktop helpers (including `depose-dictation-edge` for low-latency `start`/`stop`/`paste` key bindings) and enables the recorder for this user. See [Depose Dictation](docs/desktop-dictation.md) for key bindings and login setup. For hyprwhspr, see the [socket-activated dictation service](docs/dictation-service.md)
for user units, recovery and spending limits.

`make install` uses uv, pipx or pip; `INSTALLER=uv|pipx|pip` selects one explicitly.
For checkout development, use `uv sync` and `uv run depose`.
For existing installations, see [Moving from ai-transcribe](docs/rename.md).

The checks a change must pass, with their commands and time budgets, are declared in
`.arc/gates.toml`: a lint gate, the landing tests directly under `tests/`, and the
`suite` gate, which runs before publication over the whole tree: the landing tests
again, then `tests/publication/` with the benchmark tooling tests and breadth over
single surfaces. The shipped catalog is held to invariants over whatever rows it has. A matrix marked `landing_cases`
names one case for each guarantee it guards; the landing gate runs those and `suite`
runs every case.

Each gate checks `uv.lock` and the environment itself and runs inside a network
namespace with nothing reachable (`unshare --map-current-user --net`), so no test,
worker or child process can connect anywhere; `make test` runs the whole tree the
same way. A plain `uv run pytest` runs the same tests without the namespace: the
test process still refuses network sockets, child processes are not confined, and
the test that witnesses their confinement reports itself skipped with that reason.
The landing gate treats any skip as a failure.

Every test runs with a private home, XDG roots and temporary directory, without
credentials, and against an invented catalog (`tests/support/catalog.py`); only a
test marked `production_catalog` reads the shipped one. The opt-in hardware smoke
test is marked `owned_runtime`: inside its private directories it is given links to
the machine's owned runtimes and imported models, the hub cache location and its
`AI_TRANSCRIBE_SMOKE_*` inputs, and nothing else of the machine. Tests wait up to `AI_TRANSCRIBE_TEST_COMMAND_TIMEOUT`
seconds (default 120) for each child process they start, such as `depose`,
a helper script, FFmpeg or phonotope; a test that checks a child's own documented
deadline waits that deadline instead. Owned local runtimes target Linux x86_64
and include their pinned Python and engine libraries.

## Quick offline text and batch transcription

For English, Portuguese and [other supported European languages](docs/local-runtime.md#parakeet-on-cuda),
the `fast` setup runs Parakeet TDT 0.6B v3 locally on an NVIDIA GPU.
There is no provider fee or cloud fallback. The first install needs network access,
`uv` and room for the CUDA runtime plus 2.51 GB of model files.

```sh
depose model local
depose model install fast
depose --setup fast clip.wav
depose batch --output-dir transcripts recordings/
```

A single fast call prints the text and keeps a content-free usage receipt.
Use `--retention none` to skip the receipt or `--retention evidence` to keep
a job, bundle and readable exports. For an independent reading alongside
another model, add `--also local:scriptrs:cuda:parakeet-v3` to an evidence run.
The primary route keeps its own network and cost policy.

`batch` takes files, directory trees or a newline-delimited list. It keeps one
worker loaded and saves evidence per source by default. Rerun the same command
to reuse matching finished jobs and retry incomplete ones. Use `--force` for
fresh readings after an upgrade. Paths in a list are relative to the working
directory. JSON output has one line per processed file with its index, path
and full result. Keep it private because it includes the transcript.

```sh
depose batch first.wav second.flac
depose batch --hold /path/to/archive youtube/videos/VIDEO_ID local/recordings/MEETING_ID
depose batch --files-from recordings.txt --json > results.jsonl
depose batch --retention receipt --json clips/ > notes.jsonl
depose model update fast --dry-run
depose model update fast
```

With `--hold ROOT` the arguments and list entries are subject identities.
Depose pins the archive ID, resolves and verifies each subject independently,
and keeps its transcript outside the archive. To add a transcript to custody,
run `depose evidence custody deposit-transcripts BUNDLE --hold ROOT` explicitly.

### Sending a queue from another program

Start `depose batch --requests` once. Write one UTF-8 JSON object per line
(up to 4 MiB including the newline), starting at ID 1 and increasing by one.
Read the matching line from stdout after every write. For example,

```json
{"schema":"depose-batch-request/1","id":1,"request":{"source":{"location":"clip.wav"}}}
```

Each `request` uses the [request fields](docs/request.md) with the offline
`fast` setup, evidence retention, one reading and its own source. A held
source takes `source.hold` with `root`, `subject` and optionally `archive_id`.
An explicit `output.bundle_dir` lets the caller manage a separate destination
and retries for each item. Keep diagnostics on stderr separate from stdout.

Each `depose-batch-result/1` reply has the matching `id`, the individual
`exit_code` and the complete `ai-transcribe-result/1` in `result`. Inspect
each reply even when the process exits successfully. Closing stdin releases
the worker and returns 0 after a complete exchange. Invalid framing stops
the queue with exit 2. Cancellation stops it with exit 130. Treat a missing
acknowledgement as an uncertain outcome and check the job before retrying.

Use `depose model install large-v3` for Whisper Large V3, or add
`--profile cpu` for a CPU installation. The [local model guide](docs/local-runtime.md)
covers updates, recovery, advanced downloads and verification.

For offline caller tests, the [scripted fixture backend](docs/fixture-engine.md)
runs the transcription pipeline with synthetic readings.

## The request

Every call is one request: a value for every field of one table. The
[request reference](docs/request.md) lists each field with its key, what it
takes, its default and its flag, and is generated from the table the program
reads. A key the table lacks is refused by name with exit status 2, wherever
it is written.

A request is resolved from layers, each laid over the one before: the table's
defaults; the settings file's top level; the built-in setup the call names;
`[setups.NAME]` in the settings file; and the call itself, which is a request
document, then the flags, then `--set KEY=VALUE`. The resolved request holds
every field and nothing about which layer set it. A bundle keeps it, and a job
that is resumed runs the request it was submitted with, whatever the settings
file says by then.

`$XDG_CONFIG_HOME/depose/config.toml` holds the same tables of keys as
a request document. `XDG_CONFIG_HOME` defaults to `~/.config`, and an existing
`ai-transcribe` XDG config directory is supported. Select a different file with
`--config PATH` before or after a subcommand, or set `DEPOSE_CONFIG`. The flag
takes precedence, and an explicitly selected file must be readable.
Default discovery refuses any legacy `settings.toml` in the selected XDG config
directory, including when `config.toml` is present. Move the configuration to
`config.toml` and remove the legacy name from that directory. Invalid TOML,
unknown keys, and invalid field values are reported with the file path.

```toml
[routing]
fallback = false
[cloud]
max_cost_usd = 0.05
retry_max_attempts = 2
[features]
speakers = "prefer"

[setups.lecture]
hints.languages = ["en"]
features.timestamps = "segment"
```

A setup is request fields under a name. The built-in setups are listed below.

| Setup | For | Sets |
|---|---|---|
| `cli` | The bare command | Evidence route order |
| `fast` | Quick local text and batch work | Parakeet v3 on CUDA, offline, usage receipt for single calls |
| `evidence` | `run --setup evidence`, for a program that reads evidence | nothing |
| `notes` | The user's own speech, kept as notes | `output.retention = receipt`, `routing.zdr = true` |
| `dictation` | The user's own speech, typed where the cursor is | `output.retention = receipt`, `routing.prefer = cloud`, `routing.zdr = true`, `routing.fallback = false` |

`[setups.NAME]` in the settings file is laid over the built-in setup of that
name, or defines a setup of the operator's own, as `lecture` above.
`depose setup list` names every setup and `depose setup show NAME`
prints the whole request one resolves to; `--json` prints it as a request
document.

`depose setup show --json` prints the settings file path and resolved
top-level values under `file` and `request`. It accepts request overrides
for inspection, including `--max-cost`, region flags and `--set`.
Pass a setup name to print a strict `ai-transcribe-request/1` document.
`depose setup policy [NAME] --json` prints the source-independent
`depose-policy/1` document with `policy_sha256` matching `depose plan --json`.

`routing.cloud = false` (`--no-cloud`) leaves no route that sends audio off the
machine, and `routing.zdr = true` (`--zdr`) leaves only cloud routes with zero
data retention beside the local ones. The fields that retry and pace cloud
requests have no flag: set them in the settings file, a request document or
with `--set`, as in `--set cloud.retry_max_attempts=1`.

## Run, plan and the result

```bash
depose run /srv/media/recording.webm --json
depose run /srv/media/recording.webm --setup notes --caller-tag tray --json
depose plan /srv/media/recording.webm --prefer cloud --json
depose run --hold /srv/media/archive youtube/videos/example0001 --offline --json
depose plan --hold /srv/media/archive youtube/videos/example0001 --offline --json
depose run --request request.json
ffmpeg -i /srv/media/recording.webm -f wav - | depose run - --setup dictation --json
```

`run` transcribes its request and `plan` dispatches nothing: it reports the
routes each pass would take in order, the ones it would not with the reason,
and the estimated cost. `--hold ROOT SUBJECT` (`source.hold`) resolves an
already-archived `mediahold` subject offline, verifies its archive UUID,
managed locator containment, size, and SHA-256, prefers an unambiguous
audio-only `media` rendition or extracts audio offline from a held playable
video rendition, cites the held bytes by default, and synthesizes supplier
metadata from `mediahold.selection/1` when present. A multi-pass estimate rounds up to cover the sum of its quoted passes. Both take `--setup NAME`, `--request FILE|-`,
`--set KEY=VALUE`, every flag of the table and `--json`. A source of `-` reads
audio from standard input into a private temporary file that is removed when
the call ends, and `--request -` reads the request document from standard
input. The resolved source and request document may claim stdin only once.
Use exact option names.

`--for` selects the primary pass. Each `--also` names an independent pass over
the same audio. The plan estimates the first eligible route in each pass,
counting any shared route once. A total above the shared `--max-cost` makes the
plan unavailable. Execution applies the same ceiling to accumulated charges
and reservations before each cloud dispatch.

Each call returns one result document, `ai-transcribe-result/1`. `--json`
prints it; without `--json` the text goes to standard output and an account
rendered from the same document to standard error.

| Field | Holds |
|---|---|
| `operation` | `run` or `plan` |
| `status` | `succeeded`, `planned`, `failed`, `refused`, `partial`, `unavailable` or `cancelled` |
| `text`, `segments` | The primary reading and its utterances. A segment carries text, source-clock start and end in seconds, timing origin and any available speaker label. Untimed bounds are null. |
| `language`, `duration_seconds` | A language supplied for the primary reading when the observations agree, and the probed source audio length. |
| `partial`, `reused` | Whether the result is partial and whether the call used an established evidence job. |
| `layers` | Available layers such as text, timing and speakers. |
| `requested_route`, `route`, `reported_model` | The explicit model selector, the primary reading's route and the observed model for that route. A missing or ambiguous observation is null. |
| `cost` | For `plan`, the planned estimate. For `run`, the estimated and known charge in USD for the current call across its cloud transcription attempts. The estimate uses per-POST quotes. A source refused before dispatch or a reused reading reports zero. If the charge for an attempted POST is unknown, the total charge is null. |
| `timings`, `provider_inference_seconds` | Client wall seconds per stage and for the whole call. Provider generation time is separate and null when unavailable. |
| `problems` | Each problem with its code, message and recovery |
| `bundle` | `path`, `job_id`, `bundle_id` and `manifest_sha256` of the job's verified evidence |
| `request_sha256` | Digest of the resolved request |
| `plan` | `sha256` of the plan and, per pass, its `routes` and `skipped` routes |

```json
{
  "schema": "ai-transcribe-result/1",
  "operation": "run",
  "status": "succeeded",
  "text": "An example sentence.",
  "segments": [{"text": "An example sentence.", "start": 0, "end": 12.5, "timing_origin": "engine", "speaker": null}],
  "language": "en",
  "duration_seconds": 12.5,
  "provider_inference_seconds": null,
  "partial": false,
  "reused": false,
  "requested_route": null,
  "layers": ["text", "timing"],
  "route": "openai:example-model",
  "reported_model": "example-model-2026-01-01",
  "cost": {"estimated_usd": 0.0031, "reported_usd": 0.003},
  "timings": {"acquire": 0.4, "prepare": 0.9, "transcribe": 3.2, "publish": 0.1, "total": 4.7},
  "problems": [],
  "bundle": {"path": "/srv/transcripts/example/runs/0001", "job_id": "job_example",
             "bundle_id": "bundle_example", "manifest_sha256": "0000…0000"},
  "request_sha256": "2d71…4881",
  "plan": {"sha256": "1111…1111", "passes": [{"selection": "preset:balanced", "duration_seconds": 12.5,
           "routes": [{"route": "openai:example-model", "activation": "initial", "estimated_usd": 0.0031}],
           "skipped": []}]}
}
```

| Exit | Status |
|---|---|
| 0 | `succeeded`, `planned` |
| 1 | `failed` |
| 2 | `refused`: the input itself, with a named problem such as `invalid-request` or `unknown-key` |
| 3 | `partial` |
| 4 | `unavailable` |
| 130 | `cancelled` |

With `output.bundle_dir` set, `run` writes the evidence bundle exactly there.
Without it, `run` writes a transcript directory under `output.dir` with the
bundle and the readable exports, and reuses a finished job for the same
request and source.

The bare command, `depose SOURCE`, is equivalent to `run` over the
`cli` setup. Human stdout contains the transcript text or its export path
when available. A refusal prints no transcript path. Use `--json` for one
result document. Routing, progress and the cost account go to human stderr.
A terminal updates each route's chunk progress on one line. Redirected
stderr keeps fallback decisions and the final account as plain lines.

Use `depose --help` to discover the command tree.

| Command | Purpose |
|---|---|
| `run`, `plan` | Execute a request or inspect its plan without dispatch |
| `evidence verify/read/view/export/correct/enrich/reconcile/custody` | Read and publish verified evidence and contributions |
| `batch` | Transcribe files, directories or held subjects with the fast setup |
| `model local/install/update` | Inspect, install and update pinned local models and runtimes |
| `model list/show/compare/refresh` | Inspect route eligibility, capabilities and prices |
| `setup list/show/policy`, `key list/set/use`, `dictionary list/add/amend/share/remove/check` | Inspect and manage request defaults, policies and local inputs |
| `usage` | Report usage by route, model, setup or caller |
| `doctor` | Report unmigrated legacy directories, pre-transcripts exports, and yt-dlp health read-only |
| `local runtime`, `local model` | Manage runtime and model manifests |
| `serve`, `replay` | Serve dictation and recover undelivered dictation |

## Personal dictionary

For desktop speech, `depose-dictation-edge dictionary` opens the
[dictation editor](docs/desktop-dictation.md#teach-a-spelling). Select the
words to replace or paste your edited passage and keep just the corrections.
`depose-dictation-edge collect` queues changes from a fresh selection.

Use `depose dictionary add TERM` to keep a term for future calls.
A setup can authorize specific routes to receive vocabulary. The dictionary
can also correct explicit mishearings locally, including in the `notes` setup.
See the [personal dictionary guide](docs/personal-dictionary.md) for the
file format, recipient policy and verified correction contributions.

## Usage report

```bash
depose usage --by route --since 2026-11-01 --until 2026-12-01
depose usage --by model --setup dictation
depose usage --by setup --caller tray --json
```

`--by route|model|setup|caller` groups the ledger by reading route, observed
model, setup name or caller tag. The default is route. A call with no reading can use its single
dispatched route. Use `--route`, `--model`, `--setup` and `--caller` to filter exact values.
`--since` is inclusive and `--until` is exclusive. Both accept ISO dates and
timestamps, interpreted as UTC when no offset is given.

A resolved transcription with `receipt` or `evidence` appends one line to
`$XDG_STATE_HOME/depose/usage.jsonl` (default `~/.local/state`). The line
covers the whole call, including retries, additional transcription passes,
refusal or cancellation after request resolution, and running an existing
transcription job from verified evidence, including a historical run that ended in cancellation.
Queuing a job, planning, inspecting and rendering an existing bundle
with `evidence export` add no transcription usage. Retention `none` exposes
measurements in the result and writes no ledger. A hard kill or storage
failure can prevent the append.

Use `--caller-tag tray` or `output.caller_tag` in a request, settings or a
setup. Use an application label starting with an ASCII letter, followed by
up to 31 ASCII letters, digits, underscores or hyphens. The ledger omits
source names, content, provider diagnostics and key-shaped labels. A stored
job retains its submitted label. A call made through `run` uses its current
label when it reuses a prior reading.

Exact-ID OpenRouter routes enter the ledger when the dispatch or verified
reading carries the matching public duration price. The observed model is
recorded separately when the reading corroborates it. Usage reports read only
the local ledger.

Bytes count transcription POST bodies including encoding overhead, across
all attempts. A partial or indeterminate upload leaves the byte total unknown.
Cost is in USD. A provider-reported zero, a run without a cloud POST, and a
reused reading can have known zero spend. A repeated generation ID leaves the
call's total charge uncertain. A missing observation is separate from zero. The report includes older receipt rows and gives known and missing
call counts for every sum. Every sum covers the calls in the selected group,
including other dispatched routes and examples with no known duration.

Rates use the sum of the numerator divided by the sum of audio duration from
the same eligible calls. Each rate gives its paired call count and audio
seconds. Reuse is excluded. Speed uses end-to-end wall seconds per audio
second for successful and partial calls. Provider speed uses the reported
generation seconds per audio second when every cloud POST has a distinct,
verified generation and a reported time. Other providers can leave that
quantity unknown. Cost uses USD per audio hour from calls with a known amount
and positive duration. Route and model rates also exclude calls without
attributable dispatches, including historical rows whose other-route spend
is unknown. [OpenRouter generation timing](https://github.com/OpenRouterTeam/skills/blob/main/skills/openrouter-analytics-schema/SKILL.md)

## Routing

`regions.mode` is `auto` for every engine family: it observes when the region
provider is registered or regions are required, and classifies nothing
otherwise, so ordinary transcription stays complete and regions are
`not-requested`. `--regions off|observe|gate` sets the mode; `observe` or
`gate` keeps missing regions visible as unavailable and partial evidence. After the consumer qualification passes its control-insertion,
subtitle and ungated Whisper audits on the corpus, the operator enables Cohere
with `mode = "gate"` and `requires_regions = true` under
`[regions.cohere-transcribe]`. The [benchmark gate arms](war/README.md#region-policy-arms-and-audits)
produce that qualification evidence.
The [region policy reference](docs/evidence-provider.md#requests-jobs-and-bundles)
describes thresholds and provider registration.
Register a region executable with `depose local runtime register phonotope
/opt/phonotope/bin/phonotope`. The shared `classify-regions` pass verifies the
prepared audio identity and clock and retains the complete detector bundle.
Energy-only evidence observes sound without establishing vocal absence.

Local-first and cloud-first one-off requests use the same shared ceiling:

```bash
depose /srv/media/recording.webm --prefer local --max-cost 0.20
depose /srv/media/recording.webm --prefer cloud --max-cost 0.20
depose /srv/media/recording.webm --prefer cloud --no-fallback
depose /srv/media/recording.webm --prefer cloud --fallback
depose /srv/media/recording.webm --backend local
```

Set `routing.prefer = "cloud"` for a cloud-first default. With fallback enabled,
cloud cost refusals, unavailable credentials, connection failures and provider
unavailability activate local execution. Local setup or resource refusals can
activate cloud execution. `routing.fallback = false` or `--no-fallback` restricts
automatic selection to the preferred kind. `--fallback` enables fallback for a
single job even when settings disable it. `--backend local|openai|openrouter`
restricts selection to that backend; an explicit model selects one route.
Empty, poor and indeterminate results do not activate fallback. Safe exhausted
OpenRouter 429s or OpenRouter edge statuses 520–524 can continue remaining chunks on another
eligible cloud route, with route attribution per chunk;
`cloud.rate_limit_chunk_fallback = false` disables this.
Transient cloud failures receive bounded retries before another route is tried.
Every dispatched transient failure retains its estimate against the cost ceiling;
reserved-but-unconfirmed spend is reported separately from provider charges. [Cloud retry policy](docs/cloud-resilience.md) documents billing
treatment, wait limits, evidence and per-job overrides.

CUDA execution checks the selected GPU's free memory before worker startup.
The catalog's model/compute requirement plus `local.gpu_memory_margin_mb` must
fit; insufficient memory produces `local-resources-unavailable`. Recovery can
select `--compute-type int8_float16`, `--profile cpu`, free GPU memory or cloud.
The provider retains admission observations and applies the routing policy; a
resource refusal never silently changes device or precision. An unavailable
memory query is recorded as unmeasured and allows startup with load failures as
the backstop. See [local resources](docs/local-runtime.md#gpu-memory-admission).

## Keys

Cloud backends `openai`, `openrouter` and `elevenlabs` each take one API key.
A key lives in a store. `config.toml` holds nothing about keys; which store
holds each key is recorded by the `key` commands in
`$XDG_DATA_HOME/depose/keys.toml`, a file that never contains a key.

```bash
depose key list                                   # each backend's store and whether its key resolves
depose key list --check --json                    # also ask each provider; remaining credit where reported
depose key set openrouter                         # hidden prompt, or one line on standard input
depose key set openai --store pass:example/openai-key
depose key use elevenlabs pass:example/elevenlabs-key   # a key the store already holds
depose key forget openai
```

Stores are `pass:ENTRY`, `secret-service`, `file` (the key unencrypted on this
disk, never chosen implicitly, written only by `key set`) and `command ARGV...`
(read-only; its arguments are recorded and must not carry a secret). A backend
with no recorded store uses the Secret Service item
`service ai-transcribe provider BACKEND`, then the environment variable
`DEPOSE_<BACKEND>_API_KEY`, meant for one-off use. The corresponding
`AI_TRANSCRIBE_<BACKEND>_API_KEY` is accepted when the canonical variable is absent.

A store is asked without a terminal and under a timeout; a store that stays
silent or refuses produces `credential-unavailable` instead of a prompt.
Planning and dispatch read the same sources, no child process inherits a key,
and a provider response that could repeat the key is never retained. [Everyday usage](docs/usage-examples.md#keys) has the details.

## Transcribe and compare

```bash
depose 'https://example.invalid/watch/VIDEO_ID'
depose /path/to/audio.webm --language en --also openai:gpt-transcribe
depose evidence export 'https://example.invalid/watch/VIDEO_ID'
```

Outputs live under
`$XDG_DATA_HOME/depose/transcripts/<domain>/<uploader> __ <date> __ <title> [<id>]/`,
with `~/.local/share` as the XDG default. V1 directories remain under
`$XDG_DATA_HOME/depose/<domain>/` and are left untouched.
An explicit `--output-dir` selects the root beneath which domain directories live.
The command prints `transcript.md`, routes tried, retries and waits, final
transcription routes and task cost. While a job runs and stderr is a terminal,
stderr also names each phase as it starts (`acquire`, `prepare`, `regions`,
`identify-language`, `transcribe`, `align`, `reconcile`, `publish`, `export`)
and each chunk as `Chunk n/N: route`, when its cloud request is sent or when the
local worker starts it. Redirected stderr carries no progress, and stdout and
retained files never do. OpenRouter response costs of
zero stay unconfirmed until generation metadata confirms the charge. Requests whose
lookups are interrupted retain an unconfirmed label and their catalog reservation.
Reported costs retain their available precision; missing cost reports are
identified explicitly. Extra routes share one
segmentation and base chunk plan; their
readings appear in per-route files and `transcript.diff.md`. Repeated identical
requests reuse a job. `--force` creates a separate job and keeps prior evidence
and exports. Later runs add per-model files beside the first run's
`transcript.md`; `--primary` makes a run's transcript the main one. [Everyday usage](docs/usage-examples.md) covers selection, credentials,
cost refusals and the directory layout.

Retained evidence lives under each source's `runs/run-<id>/evidence/` beneath
`--output-dir`. Use `depose evidence view BUNDLE` for verified readings
and `depose evidence read BUNDLE PATH` for a member's logical bytes.
See the [consumer interface](docs/evidence-view.md) and
[retained evidence storage](docs/evidence-storage.md).
Cloud request retention defaults to `--request-retention digest`, keeping payload
digests and audio-free regeneration recipes. `--request-retention full` explicitly
retains complete request bodies, including upload audio, for audits. The choice
is recorded per job and bundle; changing it creates a separate job.

## Read and export evidence

```bash
depose run --setup evidence /path/to/audio.webm --bundle-dir /path/to/evidence \
  --model faster-whisper:large-v3 --offline --json
depose evidence view JOB_ID
depose evidence view JOB_ID --status
depose model list --json
depose evidence export /path/to/evidence --projection PROJECTION_ID \
  --format vtt --output /path/to/transcript.vtt
```

The Python library exposes the same durable submissions, job handles and verified
results. [Provider documentation](docs/evidence-provider.md) describes evidence,
receipts, status axes and conversion descriptors. Command options are available
through `--help`; `model compare` prints the cloud catalog and selection order.

## Correct spellings

```bash
depose evidence correct JOB_ID --rules /path/to/rules.json
depose evidence export /path/to/correction
```

`correct` applies a literal one-token rule document to a complete, verified
projection without network, credentials or inference. It publishes a separate
contribution with a corrected projection, and its JSON envelope names the
contribution directory and the `corrected_projection_id`. A failed, truncated
or unattempted window refuses the correction. Rendering the contribution adds
`transcript.normalized.md` and `segments.normalized.jsonl`; `transcript.md`
keeps the recognized text. See [transcript corrections](docs/transcript-corrections.md)
for the rule format and guarantees.

## Cloud word timing

MAI-Transcribe-2 supplies qualified native word timing:

```bash
depose /srv/media/recording.webm \
  --model openrouter:microsoft/mai-transcribe-2 --language pt --timestamps word
```

A chunk keeps its native words when the generation lookup confirms
`microsoft/mai-transcribe-2-20260903` from Azure and the returned intervals pass
validation. When every chunk does, no local engine runs. Otherwise the local
Qwen3 forced aligner runs in a separate, attributed
[evidence pass](docs/evidence-passes.md) and supplies word timing for the chunks
without accepted native words; every chunk keeps its cloud text. That fallback
needs verified Qwen3 assets and, without `--language`, verified faster-whisper
assets for language identification. Without them, the align pass is recorded as
unavailable and the text and any accepted native words are retained.

To add local alignment to an existing cloud job:

```bash
depose /srv/media/recording.webm \
  --model openrouter:microsoft/mai-transcribe-2 --timestamps chunk
depose evidence enrich JOB_ID --align --language pt
```

The job handle is printed during transcription. Enrichment aligns every window,
including windows with native cloud words, verifies the retained source and
publishes a contribution bundle and merged projection. Default
60-second cloud chunks fit the aligner's 300-second input limit, including
padding. GPU admission scales its memory estimate to the longest input window.
Unmatched alignment units retain null boundaries and review flags. A completed
pass with usable placements succeeds with a partial result when units remain
unmatched; errors and zero usable placement remain failures. ASR truncation
with completed peer windows also has successful processing and a partial result.
Runtime and model installation remain explicit; transcription performs neither.

Convert a contribution's selected projection:

```bash
depose evidence export /srv/media/contribution --format vtt \
  --output /srv/media/exports/transcript.vtt
```

Markdown and VTT identify chunk-only timing; every conversion descriptor records
timing quality and the per-unit evidence suppliers.

Cohere can consume an explicit language hint or an attributed language pass:

```bash
depose /srv/media/recording.webm --model local:cohere-transcribe
```

Without `--language`, verified faster-whisper assets supply language evidence
per window before Cohere recognition. Cohere ASR uses 35-second inputs; its
alignment pass follows the aligner's own limit. Missing assets and unsupported
identified languages have explicit outcomes.

Inspect dated route feature evidence without credentials or inference.

```sh
depose model show openrouter:elevenlabs/scribe-v2
depose model compare --json
```

Qualified descriptors bind exact retained request shapes. Contract descriptors
report what the existing transcription flags already apply on a route. Documented
options remain unavailable until qualified. See
[feature discovery](docs/evidence-provider.md#feature-discovery).
