# ai-transcribe

Local-first transcription with cited source media, evidence bundles and readable exports.

A transcript alone cannot show which audio was transcribed, which engine produced
each passage, or where a run stopped. ai-transcribe keeps those facts beside the
text so a recording can be checked, compared and transcribed again.

The command acquires URL or local media, retains native Opus or a recorded Opus
transcode, and tries the configured preferred kind, local by default. Cloud execution requires a dated
price estimate within the job's cost ceiling, $0.20 by default. Transcription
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
OpenRouter timing requires a per-model qualification with the requested and
reported provider, format, granularities, date and response fixture. MAI-Transcribe-2
qualifies for word and segment timing when its generation lookup identifies
`microsoft/mai-transcribe-2-20260903` from Azure. Unqualified routes remain
chunk-only. Scribe v2 and Scribe v2 Medical qualify with their `20260929`
revisions from ElevenLabs. Qualified responses with
missing or inconsistent word timing retain valid segment timing with a recorded
reason; invalid segment timing retains chunk-only text. MAI uses chunk-local
speakers for [text regrouping](docs/cloud-text.md) and exposes labels only when
speakers are requested and the generation lookup confirms the qualified supplier; a
response without labels keeps its text, and the speakers layer records the
omission. `--diarize`, or its alias `--speakers`, requires them and
selects eligible diarization routes under the cost ceiling, in preset order;
`--speakers prefer` moves speaker routes ahead within each kind and `--speakers
optional` exposes labels wherever the selected route supplies them. Route reports
identify speaker labels as chunk-local. `--word-confidence` selects Scribe or local
faster-whisper and binds each producer-timed word's native, uncalibrated confidence
to the transcript as an attributed sidecar. Other feature requests (`--sound-events`,
`--text-policy`, `--seed`, `--max-speakers`) take the same modes and are refused
when required, since no route qualifies them yet; see
[feature requests](docs/usage-examples.md#feature-requests).
See [cloud timing](docs/evidence-provider.md#cloud-execution).
The [dated cloud roster](docs/stt-presets-2026-10-05.md) records prices and
qualification observations; [Scribe comparisons](docs/stt-presets-2026-10-10.md)
cover its normal pricing, measured results and preset placement.
The [October 21 roster](docs/stt-roster-2026-10-21.md) covers Voxtral Transcribe 3
and Universal-3.6 Pro, including documented features and qualification limits.
The [November 10 roster](docs/stt-roster-2026-11-10.md) covers Grok STT 2.0,
Nemotron 3.5 Transcribe and Parakeet Ultra, and where the leading routes stand
against MAI-Transcribe 2.
The [technical comparison](docs/stt-technical-2026-10-22.md) records why
MAI-Transcribe 2 is the technical model.

The catalog is one data file, `src/ai_transcribe/catalog/catalog.toml`: every
route, its price with the observation date and sources, its media policy
and what is known of each feature on it. A price has a standard rate and, where
one applies, a promotion with its last day. Estimates and the cost ceiling use
the rate charged on the day of the request, rounding conversions and estimates
upward as needed. `--list-presets` orders routes by the standard rate and prints
a promotion beside it. A price is usable for
`--price-max-age-days` (90 by default) after its observation, and a route whose
price has lapsed is refused as `cost-unverifiable`, naming the route and the
observation date. Duration estimates derived from token billing retain the
billing observation date. See the [November 15 prices](docs/stt-prices-2026-11-15.md).
Whisper-1 carries an announced OpenAI API shutdown
date of 2027-02-26 in route-resolution warnings.

`--for <use case>` selects the one catalog model that use case designates, the
way `--model` selects one: `--for evidence` selects Scribe v2, `--for medical`
Scribe v2 Medical, `--for technical` (alias `tech`) or `--for verbatim`
MAI-Transcribe 2, and `--for readable` GPT Transcribe. `--list-presets` names
each designation. Presets, `--sort` and local/cloud preference do not apply to it.
Backend, credential, data-policy, budget and capability checks still do, and an
ineligible designated model is refused with its reason, never replaced:

```bash
ai-transcribe --for evidence /path/to/recording.wav
ai-transcribe --for medical /path/to/clinical-dictation.wav
```

## Install

Python 3.11 or later, `yt-dlp`, `ffmpeg` and `ffprobe` are required. From a checkout:

```bash
make install
ai-transcribe --help
```

`make install` uses uv, pipx or pip; `INSTALLER=uv|pipx|pip` selects one explicitly.
For checkout development, use `uv sync` and `uv run ai-transcribe`.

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
seconds (default 120) for each child process they start, such as `ai-transcribe`,
a helper script, FFmpeg or phonotope; a test that checks a child's own documented
deadline waits that deadline instead. Owned local runtimes target Linux x86_64
and include their pinned Python and engine libraries.
Model installation is explicit:

```bash
ai-transcribe local install faster-whisper --profile cuda
ai-transcribe models fetch --engine faster-whisper --repo example/whisper-model \
  --revision aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa --name large-v3
ai-transcribe models verify large-v3
ai-transcribe models fetch --engine faster-whisper --repo example/whisper-turbo \
  --revision bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb --name turbo
ai-transcribe models verify turbo
```

Use compatible converted large-v3 and large-v3-turbo repositories and immutable
revisions in place of the placeholders, or import a model
with its manifest. CPU runtimes are available through `--profile cpu`. See
[local assets](docs/local-runtime.md) for installation and model contracts.

## Configuration

`$XDG_CONFIG_HOME/ai-transcribe/settings.toml` supplies operator defaults;
`XDG_CONFIG_HOME` defaults to `~/.config`. An absent file uses these values:

```toml
[routing]
prefer = "local"
fallback = true
[cloud]
max_cost_usd = 0.20
retry_max_attempts = 3
retry_max_wait_seconds = 30.0
retry_wait_cap_seconds = 10.0
retry_base_seconds = 1.0
retry_job_max_wait_seconds = 60.0
retry_rate_limit_max_attempts = 8
pacing_max_interval_seconds = 10.0
pacing_wait_seconds_per_chunk = 10.0
rate_limit_chunk_fallback = true
[local]
gpu_memory_margin_mb = 512
```

Explicit request fields and command flags override settings. Unknown keys,
invalid values and malformed TOML refuse with the file and key. Cloud passes
share one job ceiling. `ai-transcribe settings --json` prints each effective
value and its source (`default`, `settings` or `request`); it accepts the same
policy overrides as transcription. `provider list` also reports the policy.
Submissions retain the effective values and sources, so pending jobs keep their
policy even if the settings file changes. Request reuse includes routing
policy and excludes retry settings.

A `[features]` table defaults [feature requests](docs/usage-examples.md#feature-requests).
`speakers`, `sound_events` and `word_confidence` take `off`, `optional` or `prefer`:

```toml
[features]
speakers = "prefer"
word_confidence = "optional"
```

`require` is refused, so no settings file makes every job refuse; `text_policy`
and `seed` need a value and are set per request. A request mode wins over the
table, and `off` (`--speakers off`, `--feature NAME@off`) withdraws a default.
Submissions retain the resolved features with each one's source in
`feature_sources`. Request reuse compares the resolved features, not their sources.

Region selection defaults to `observe` for every engine family. Without a
registered provider, inherited modes resolve to `off`; ordinary transcription stays complete and regions are
`not-requested`. `--regions off|observe|gate` overrides the mode. An explicit
mode in settings or a request keeps missing regions visible as unavailable
and partial evidence. After the consumer qualification passes its control-insertion,
subtitle and ungated Whisper audits on the corpus, the operator enables Cohere
with `mode = "gate"` and `requires_regions = true` under
`[regions.cohere-transcribe]`. The [benchmark gate arms](war/README.md#region-policy-arms-and-audits)
produce that qualification evidence.
The [region policy reference](docs/evidence-provider.md#operator-settings-and-submissions)
describes thresholds, provider registration and retained provenance.
Register a region executable with `ai-transcribe local register phonotope
/opt/phonotope/bin/phonotope`. The shared `classify-regions` pass verifies the
prepared audio identity and clock and retains the complete detector bundle.
Energy-only evidence observes sound without establishing vocal absence.

Local-first and cloud-first one-off requests use the same shared ceiling:

```bash
ai-transcribe /srv/media/recording.webm --prefer local --max-cost 0.20
ai-transcribe /srv/media/recording.webm --prefer cloud --max-cost 0.20
ai-transcribe /srv/media/recording.webm --prefer cloud --no-fallback
ai-transcribe /srv/media/recording.webm --prefer cloud --fallback
ai-transcribe /srv/media/recording.webm --backend local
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
`--no-cloud-rate-limit-chunk-fallback` disables this.
Transient cloud failures receive bounded retries before another route is tried.
Every dispatched transient failure retains its estimate against the cost ceiling;
reserved-but-unconfirmed spend is reported separately from provider charges. [Cloud retry policy](docs/cloud-resilience.md) documents billing
treatment, wait limits, evidence and per-job overrides.

CUDA execution checks the selected GPU's free memory before worker startup.
The catalog's model/compute requirement plus `local.gpu_memory_margin_mb` must
fit; insufficient memory produces `local-resources-unavailable`. Recovery can
select `--compute-type int8_float16`, `--device cpu`, free GPU memory or cloud.
The provider retains admission observations and applies the routing policy; a
resource refusal never silently changes device or precision. An unavailable
memory query is recorded as unmeasured and allows startup with load failures as
the backstop. See [local resources](docs/local-runtime.md#gpu-memory-admission).

## Keys

Cloud backends `openai`, `openrouter` and `elevenlabs` each take one API key.
A key lives in a store. `settings.toml` holds nothing about keys; which store
holds each key is recorded by the `key` commands in
`$XDG_DATA_HOME/ai-transcribe/keys.toml`, a file that never contains a key.

```bash
ai-transcribe key list                                   # each backend's store and whether its key resolves
ai-transcribe key list --check --json                    # also ask each provider; remaining credit where reported
ai-transcribe key set openrouter                         # hidden prompt, or one line on standard input
ai-transcribe key set openai --store pass:example/openai-key
ai-transcribe key use elevenlabs pass:example/elevenlabs-key   # a key the store already holds
ai-transcribe key forget openai
```

Stores are `pass:ENTRY`, `secret-service`, `file` (the key unencrypted on this
disk, never chosen implicitly, written only by `key set`) and `command ARGV...`
(read-only; its arguments are recorded and must not carry a secret). A backend
with no recorded store uses the Secret Service item
`service ai-transcribe provider BACKEND`, then the environment variable
`AI_TRANSCRIBE_<BACKEND>_API_KEY`, meant for one-off use.

A store is asked without a terminal and under a timeout; a store that stays
silent or refuses produces `credential-unavailable` instead of a prompt.
Planning and dispatch read the same sources, no child process inherits a key,
and a provider response that could repeat the key is never retained. [Everyday usage](docs/usage-examples.md#keys) has the details.

## Transcribe and compare

```bash
ai-transcribe 'https://example.invalid/watch/VIDEO_ID'
ai-transcribe /path/to/audio.webm --language en --also openai:gpt-transcribe
ai-transcribe 'https://example.invalid/watch/VIDEO_ID' --render-only
```

Outputs live under
`$XDG_DATA_HOME/ai-transcribe/transcripts/<domain>/<uploader> __ <date> __ <title> [<id>]/`,
with `~/.local/share` as the XDG default. V1 directories remain under
`$XDG_DATA_HOME/ai-transcribe/<domain>/` and are left untouched.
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
`--output-dir`. Browse logical bytes with `ai-transcribe evidence cat BUNDLE PATH`;
see [retained evidence storage](docs/evidence-storage.md) for layout and compression.
Cloud request retention defaults to `--request-retention digest`, keeping payload
digests and audio-free regeneration recipes. `--request-retention full` explicitly
retains complete request bodies, including upload audio, for audits. The choice
is recorded per job and bundle; changing it creates a separate job.

## Use the provider

```bash
ai-transcribe provide /path/to/audio.webm --bundle-dir /path/to/evidence \
  --engine faster-whisper --model large-v3 --offline --json
ai-transcribe jobs status JOB_ID --json
ai-transcribe provider list --json
ai-transcribe convert /path/to/evidence --projection PROJECTION_ID \
  --format vtt --output /path/to/transcript.vtt
```

The Python library exposes the same durable submissions, job handles and verified
results. [Provider documentation](docs/evidence-provider.md) describes evidence,
receipts, status axes and conversion descriptors. Command options are available
through `--help`; `--list-presets` prints the cloud catalog and selection order.

## Correct spellings

```bash
ai-transcribe correct JOB_ID --rules /path/to/rules.json
ai-transcribe --render-only /path/to/correction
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
ai-transcribe /srv/media/recording.webm \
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
ai-transcribe /srv/media/recording.webm \
  --model openrouter:microsoft/mai-transcribe-2 --timestamps chunk
ai-transcribe enrich JOB_ID --align --language pt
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
ai-transcribe convert /srv/media/contribution --format vtt \
  --output /srv/media/exports/transcript.vtt
```

Markdown and VTT identify chunk-only timing; every conversion descriptor records
timing quality and the per-unit evidence suppliers.

Cohere can consume an explicit language hint or an attributed language pass:

```bash
ai-transcribe /srv/media/recording.webm --model local:cohere-transcribe
```

Without `--language`, verified faster-whisper assets supply language evidence
per window before Cohere recognition. Cohere ASR uses 35-second inputs; its
alignment pass follows the aligner's own limit. Missing assets and unsupported
identified languages have explicit outcomes.

Inspect dated route feature evidence without credentials or inference:

```sh
ai-transcribe features --model openrouter:elevenlabs/scribe-v2
ai-transcribe features --json
```

Qualified descriptors bind exact retained request shapes. Contract descriptors
report what the existing transcription flags already apply on a route. Documented
options remain unavailable until qualified. See
[feature discovery](docs/evidence-provider.md#feature-discovery).
