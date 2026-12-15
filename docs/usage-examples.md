# Everyday transcription

`depose SOURCE [options]` submits a provider job and exports its rich
projections. Sources are HTTP/HTTPS URLs supported by yt-dlp, local media files,
or yt-dlp `.info.json` sidecars with media beside them. Paths and URLs below are
placeholders.

## Install and local assets

```bash
uv tool install -e /path/to/depose
depose local runtime install faster-whisper --profile cpu
depose local model import /path/to/converted-model --name large-v3
depose local model verify large-v3
depose local runtime status
```

An import requires a pinned `model-manifest.json`. Fetching a model requires an
explicit repository and immutable revision. [Local assets](local-runtime.md)
explains those contracts, CUDA installation and
[GPU memory admission](local-runtime.md#gpu-memory-admission). Insufficient free
GPU memory refuses worker startup; `--profile cpu` selects the CPU profile of
an explicit local model. Device and compute type changes require a request. Transcription runs offline with
respect to model assets and never downloads missing weights.

## Everyday usage and selection

```bash
depose 'https://example.invalid/watch/VIDEO_ID'
depose /path/to/recording.webm
depose /path/to/recording.info.json
depose /path/to/recording.webm --info-json /path/to/source.info.json
depose --hold /path/to/archive youtube/videos/example0001 --offline
depose plan --hold /path/to/archive youtube/videos/example0001 --offline --json
depose /path/to/recording.webm --for technical
depose /path/to/recording.webm --for evidence
depose /path/to/clinical-dictation.wav --for medical
depose /path/to/recording.webm --model faster-whisper:large-v3 --profile cpu --offline
depose /path/to/recording.webm --backend openai --preset balanced --max-cost 0.20
depose /path/to/recording.webm --model openrouter:microsoft/mai-transcribe-2
```

Local media and supplier info JSON, whether selected with `--info-json` or
discovered as a sidecar, must be regular files at their final path, not symlinks.
This binds content identity and retained provenance to the files opened for
acquisition.

`auto` follows the [request](request.md)'s routing fields, with local-first,
fallback enabled and a $0.20 ceiling as the table's defaults. `--prefer local|cloud`
and `--fallback` / `--no-fallback` set preference and cross-kind fallback
for one call.
Local models use catalog order and CUDA before CPU; cloud routes use preset
order. Local absence, verification failure, hardware preflight or worker
startup/load resource failure can activate cloud. Cloud cost refusals,
unavailable credentials, failed connection setup or provider unavailability
before any successful chunk can activate local. Poor, empty, partial or failed
inference and ambiguous remote delivery cannot activate fallback. Local routes
remain unqualified until benchmark evidence establishes their accuracy.

`--backend local|openai|openrouter` restricts selection. `--model` selects exactly
one catalog route or an imported local model; an explicit route has no preset
fallback. A bare cloud model infers its backend; `--also` uses the same syntax.
Full local route IDs such as `local:faster-whisper:cpu:large-v3` select a profile.
Unknown cloud models are refused because their capabilities and prices are not
verified. `--sort speed` reorders cloud candidates by catalog speed observations;
`routing.sort` in the settings file sets it for every call.

`--for technical|verbatim|readable|evidence|medical` selects the one catalog
model its use case designates, the way `--model` selects one. Each use case
designates the model with its highest positive leaning, a dated material-fitness
observation or routing choice that `model compare` names under SUITS; its USE
CASES section lists the designations. `tech` aliases `technical` and is stored
as that canonical value. `--for evidence` selects Scribe v2 for attributed
transcription evidence and `--for medical` selects Scribe v2 Medical for
clinical terminology, whatever the preset. The use case replaces preset, sort
and local/cloud preference; `--also` routes still run beside it, and `--model`
may only name the same model.

Every candidate, a designated one included, still passes backend, credentials,
capability, data-policy and price checks. A designated model that fails one is
refused with its reason and never replaced by another route; flags it cannot
honor, such as `--timestamps` or `--speakers`, are `invalid-request` before
acquisition. Use `--backend openrouter` or `--prefer cloud` to prefer a cloud
route within a preset. Evidence selection uses the existing timing/confidence
retention; it does not request unsupported speaker or event tracks.

## Cloud cost

`cloud.max_cost_usd` is unset by default. Set `--max-cost` or `[cloud] max_cost_usd` to enforce a per-job ceiling shared by all passes, uploads, padding and fallback attempts. Every cloud request checks price evidence and, when a ceiling is configured, remaining budget; `--price-max-age-days` defaults to 90.
Missing, future-dated or stale prices produce `cost-unverifiable`; excessive
estimates produce `cost-ceiling-exceeded`. Recovery is to raise or unset the ceiling or
make the local route available; cloud-preferred requests can fall back to local.
Fallback-disabled refusals also offer allowing fallback or using the other kind.
Provider-reported charges may exceed estimates;
the guard controls further dispatch rather than promising a final invoice.
`--offline` requires a local source and prevents cloud dispatch.

## Keys

Each cloud backend, `openai`, `openrouter` and `elevenlabs`, takes one API key.
A key lives in a store. One resolver serves planning and dispatch, and takes a
backend's key from the first of:

1. the store recorded for the backend in the key registry;
2. the Secret Service item with attributes `service ai-transcribe provider BACKEND`;
3. the environment variable `DEPOSE_OPENAI_API_KEY`,
   `DEPOSE_OPENROUTER_API_KEY` or `DEPOSE_ELEVENLABS_API_KEY`,
   meant for one-off use.

A recorded store is final: when it refuses or stays silent, the request is
refused, and no later source is tried. Variables other tools read, such as
`OPENAI_API_KEY`, are not consulted.

### Stores

| Store | Read | Written by `key set` |
|---|---|---|
| `pass:ENTRY` | first line of `pass show ENTRY` | `pass insert`, the key on standard input |
| `secret-service` | the item `service ai-transcribe provider BACKEND`, through `secret-tool` | the same item |
| `file` | `$XDG_DATA_HOME/depose/keys/BACKEND`, mode 0600 | the same file |
| `command ARGV...` | first line the command prints | never; the store is read-only |

The `file` store keeps the key unencrypted on this disk, for a machine with no
keyring. It is used only when named, and `key list` marks it as unencrypted
wherever it lists it. It holds only what `key set --store file` wrote: `key use`
refuses it, and an existing key file is piped into `key set` instead.

The data directory and its `keys` directory must be real directories of the
user; they are tightened to mode 0700, and refused when that fails. The
registry and a key file are opened without following a link and without
waiting, and must be small regular files of the user, the key file with no
access for others. A link, a FIFO or anything else in their place is refused
at once, on reading and on writing.

A `pass` entry is a relative name inside the password store: an absolute path,
an empty component and a `.` or `..` component are refused. A `command` store
is shown everywhere as `command:` and its program's name. Its arguments are
recorded in the registry, which is not secret, so they must not carry one.

### The registry

`config.toml` holds nothing about keys; a `keys` table there is refused. The
record of which store holds each key is depose's own data, in
`$XDG_DATA_HOME/depose/keys.toml` (`XDG_DATA_HOME` defaults to
`~/.local/share`), mode 0600, in a directory created with mode 0700. Only the
`key` commands write it:

```toml
timeout_seconds = 5.0

[stores.openai]
store = "pass:example/openai-key"

[stores.openrouter]
store = "secret-service"

[stores.elevenlabs]
store = "command"
command = ["example-key-helper", "--print"]
```

The registry never contains a key and is safe to print. A store name, entry
name or command argument with anything key-shaped inside it is refused, without
being repeated. A `file` record whose key file fails the checks above is
refused when the registry is read; `key forget` removes such a record.

### The `key` commands

```bash
depose key
depose key list
depose key list --json
depose key list --check
depose key unlock openrouter
depose key set openrouter
depose key set openai --store pass:example/openai-key
printf '%s\n' "$EXAMPLE_KEY" | depose key set elevenlabs --store file
depose key use openai pass:example/openai-key
depose key use elevenlabs command example-key-helper --print
depose key forget openai
depose key timeout 3
```

`depose key` alone prints the verbs and the registry's location, and
reads no store.

`key list` resolves every backend and prints its store and whether a key resolved.
`--json` prints one `ai-transcribe-keys/1` document with the same rows.
`--check` also sends each resolved key to its provider's free account endpoint
and reports whether the provider accepts it, with the remaining credit where
the provider reports one. No form prints a key or part of one.

`key set BACKEND [--store STORE]` reads a key from a hidden prompt, or from
standard input when that is not a terminal, writes it to the store, confirms
the store gives the same key back, and records the store. Without `--store` it
writes to the store already recorded; with none recorded it uses the Secret
Service when one answers, and otherwise refuses and lists the stores to choose
from. A key is never accepted as an argument.

`key use BACKEND STORE` records the store of a key that already exists, in
`pass`, the Secret Service or behind a command. It starts no process and reads
no key. It refuses the `file` store.

`key forget BACKEND` removes the record. For the `file` store it also deletes
the key file, when that is the private regular file `key set` wrote, and says
so when it leaves anything else in place. It deletes nothing from `pass`, the
Secret Service or a command's store.

`key timeout SECONDS` sets how long a store may take to answer, above 0 and
at most 60; the default is 5.

`key unlock [BACKEND]` explicitly unlocks a locked key store interactively
(allowing graphical or terminal passphrase prompts), confirms a key resolves,
and discards the secret without printing it. Without `BACKEND`, it unlocks any
configured backend whose store is currently locked.

A `pass` entry holds the provider key encrypted with GPG. After a restart
or passphrase cache expiry, `depose key list` can show both the entry
and **GPG locked**. Run `depose key unlock openrouter` for OpenRouter
and enter the GPG passphrase in the system prompt. The saved API key
stays in place.

### Non-interactive lookup

During normal lookup, `pass`, `secret-tool` and a store command run with no
terminal and with the display variables removed, under the timeout. Non-interactive
`pass` lookups also pass `--pinentry-mode cancel` to GnuPG so a locked key fails
cleanly instead of spawning a displayless pinentry dialog. At the deadline
the command and its children are killed. A locked `pass` or Secret Service store
yields `credential-unavailable` with reason `store-locked`, naming the backend,
the store, and `depose key unlock`. A store that does not answer, exits
with another failure or prints nothing yields `credential-unavailable` with the
corresponding reason; only explicit `depose key unlock` or a desktop unlock
action prompts interactively.

### Planning

A plan asks whether a key's store can be asked, and reads no key. A recorded
store counts when the program it needs is on `PATH` (`pass`, `secret-tool`, or
the command's own program), and the `file` store when its key file exists as a
private regular file. Otherwise the plan reports what dispatch would: the
route's reason is `credential-store-missing`, `credential-store-empty` or
`credential-store-refused`, and the problem is the one a request would end
with. A recorded store is final here too; nothing later is tried.

With no recorded store, the default Secret Service item is found by a search
that reads no secret and unlocks nothing. Only a search that ran and found
nothing means the item is absent. When the search fails, times out or cannot
be made, a plan assumes the item may exist, and dispatch tries the lookup
under the timeout before it considers the environment variable. The variable
counts when set. A backend with none of these has reason `credential-absent`.
A plan never reports a key unavailable that dispatch would find.

### Where a key can be seen

A key exists in its store, in the memory of the running process and in the
authorization header of a provider request. A provider's answer is kept out of
evidence when it could repeat the key: the body of an HTTP 401 or 403, and any
response with the whole key anywhere in its headers or body. Nothing is
copied from such a response: its record holds the status, the length and what
depose computed from it, such as the billing treatment, the reported
cost and the wait a rate limit asked for, and no header, name or text the
provider sent. What the response decides is decided before it is dropped. Any
other response keeps its body and its rate-limit and identifier headers, so a
provider that put only part of a key in one of those would have that part
retained. The key is absent from the registry,
settings, bundles, request recipes and retained request bodies, the job store,
exports, and standard output and error. depose removes the one-off
variable from its own environment at startup, so ffmpeg, ffprobe, yt-dlp, local
workers and every other child process start without it.

## Hints, timing and segmentation

```bash
depose /path/to/recording.webm --model gpt-transcribe \
  --prompt 'Example support conversation' --keyword TERM --language en --language pt
depose /path/to/recording.webm --language pt --timestamps word
depose /path/to/recording.webm --model whisper-1 --timestamps segment
```

Presets filter candidates by capabilities. Explicit models and extra routes
refuse unsupported `--prompt`, `--keyword`, `--language`, `--timestamps` or
`--speakers` with `invalid-request` before acquisition. GPT Transcribe accepts
literal keywords and multiple language hints; OpenRouter accepts one language
hint and has no verified prompt/keyword contract. The local worker accepts one
language hint and has no prompt, keyword or diarization capability.

`--timestamps chunk` accepts the route's available timing, including native
local word times. `segment` selects declared native timing. `word` accepts native
words or a separate local alignment pass over cloud text. OpenRouter native timing
requires a dated model/provider timing qualification; MAI-Transcribe-2 qualifies
for word and segment timing with generation-lookup identity
`microsoft/mai-transcribe-2-20260903` from Azure. Missing lookup or substituted
identity degrades timing and uses local alignment for a word request.
Qualified responses retain text boundaries and
independently valid segment timing when word timing fails, with the reason in
the evidence.
MAI requests chunk-local speaker IDs for [text regrouping](cloud-text.md);
`--no-mai-diarization` preserves provider fragments without requesting IDs, and
since native MAI timing is qualified only with diarization, MAI then returns
chunk-only text: `--timestamps segment` plans another route and refuses an
explicit MAI model, and `--timestamps word` uses MAI only with local alignment.
A speaker request that applies on MAI still sends diarization. `--speakers`
exposes MAI labels with their chunk identity once the generation lookup confirms
the qualified supplier, without qualifying native timing; required
speakers that are missing or unconfirmed leave the transcript partial. Rich
projections retain the timing actually accepted. `--speakers` plans the preset's
speaker-capable candidates, then other catalog routes that declare diarization,
and applies the backend, credential, data-policy and verified cost-ceiling checks
to each. MAI-Transcribe 2 supplies qualified cloud speaker labels through Azure.
The request refuses when no candidate stays eligible. An explicit `--model` or
`--for` plans its own route, which must declare diarization. Required speakers
cannot be combined with word timing.


## Feature requests

```bash
depose /path/to/recording.webm --speakers prefer
depose /path/to/recording.webm --model openrouter:microsoft/mai-transcribe-2 --speakers optional
depose /path/to/recording.webm --model openrouter:elevenlabs/scribe-v2 --text-policy clean
depose plan /path/to/recording.wav --model openrouter:elevenlabs/scribe-v2 --keyword Lorvessa
```

Feature flags request `speakers`, `sound_events`, `text_policy`, `seed` and
`word_confidence` in one of three modes. A bare flag requires the feature:
`--speakers` is `--speakers require`. `prefer` moves
routes that apply the feature ahead within each kind, without crossing from local
to cloud or past an explicit or `--for` model. `optional` applies the feature
where the selected route supports it and changes no selection. A required feature
filters presets and refuses an explicit, `--also` or `--for` route that lacks it
with `invalid-request` before acquisition.

`--speakers prefer|optional` exposes chunk-local labels on a speaker-capable route;
a response without labels keeps its transcript. `--word-confidence [MODE]` applies
on Scribe v2, Scribe v2 Medical and local faster-whisper: each word whose timing
its producer supplied keeps that producer's native confidence in a
[word-observation sidecar](evidence-provider.md#word-observations); values are
uncalibrated and never comparable across producers. `--max-speakers N` bounds a
speaker request and needs `--speakers`. A speaker bound, a structured
`--sound-events` layer, `--text-policy verbatim` and `--seed N` lack a qualified
mapping. `--text-policy clean` applies on OpenRouter Scribe v2 using ElevenLabs
supplier options. It uses a separate wire shape from the speaker and keyterm
requests. The text policy and seed default to required unless their mode field
says `prefer` or `optional`.

OpenRouter Scribe v2 and Voxtral Mini and Small Transcribe 3 accept
`--keyword` through the plain top-level keyterms request. The Scribe v2 charge
includes the audio-second keyterm surcharge. Confirm the combined price with
`plan` before supplying terms under a tight ceiling.

A `[features]` table in the [settings file](../README.md#the-request) sets any of
these for every call. A flag
on the command line is laid over the table, and `off` withdraws it for one
job: `--speakers off` or `--word-confidence off`.

The fixed segmenter selects the full recording in 60-second regions, marking
them `unclassified` because it makes no speech claim. `--chunk-seconds` sets
that region width, with a two-second minimum. Short tails merge with the previous
region. Each plan pads selected cores by one second, clipped to the reference
samples. Upload caps may subdivide a core into recorded child intervals; they
do not redefine the base plan. A failed detector's `unknown` classification is
separate from intentional `unclassified` regions. Coverage records identify
failed, unattempted, empty and unselected regions without deleting yielded text.

## Compare readings

```bash
depose /path/to/recording.webm --also openai:gpt-transcribe \
  --also openrouter:microsoft/mai-transcribe-2
```

All passes in the job share acquired audio, reference samples, segmentation and
base chunk plan. Extra routes do not create independent jobs. Each route gets
Markdown and segment JSONL with conversion descriptors. `transcript.diff.md`
lists divergent spans, nearby reference words and normalized word-agreement
rates against the primary projection. Its descriptor identifies every compared
projection and maps displayed readings to their utterances. Separate jobs are
not compared automatically.

## Evidence and output layout

```text
$XDG_DATA_HOME/depose/transcripts/<domain>/<uploader> __ <date> __ <title> [<id>]/
  current.json
  exports.json
  transcript.md                    # primary projection of the primary run
  transcript-<model>.md             # per-route projection, one per pass of every run
  transcript.diff.md               # two or more projections
  segments.jsonl
  segments-<model>.jsonl
  *.conversion.json
  meta.json
  usage.json
  runs/run-<id>/
    run.json                       # job handle and request fingerprint
    evidence/
      manifest.json
      files/sha256-<digest>.<ext>
      records/<id>.json
      projections/<id>.jsonl
    exports/render-<id>/            # retained conversion outputs and descriptors
    corrections/<digest>/           # depose evidence correct contributions
    corrections/rendered/           # evidence export of a correction, with *.normalized.* exports
```

`XDG_DATA_HOME` defaults to `~/.local/share`; `--output-dir` changes the output
root. V1 directories remain under `$XDG_DATA_HOME/depose/<domain>/` and
are left untouched. `current.json` names the latest submitted job, while `exports.json` names
the bundle behind each visible export and the primary run.

The first run that renders into a directory becomes its primary run: it owns
`transcript.md`, `segments.jsonl`, `transcript.diff.md`, `meta.json` and
`usage.json`. Later runs add their own `transcript-<model>.md` and
`segments-<model>.jsonl` and leave the primary files and other runs' files in
place. A per-pass name already owned by another run gets the run ID prefix as
a suffix, as in `transcript-<model>-<run>.md`. A contribution or correction
bundle takes that suffix from the start of its own directory name, by default
its digest, so siblings rendered into one `rendered/` directory keep distinct
files. A later run with extra routes writes its comparison to
`transcript-<model>.diff.md`. `--primary` makes the
run's primary pass the directory's primary. Every run's evidence and render
outputs remain under `runs/`. A job that fails before projection can
leave earlier visible exports in place. Evidence manifests publish last and
are verified before rendering. The job store lives under
`$XDG_STATE_HOME/depose/jobs/`, with `~/.local/state` as the state default.

Source media is cited by SHA-256, size, container, streams and acquisition
provenance. Native Opus is decoded verbatim; other inputs use a recorded Opus
transcode at 64 kbps. The prepared identity, reference PCM digest and source
clock bind every pass. Media is disposable by default. `--keep-source` keeps
the acquired source in an available configured hold, with bundle retention as
fallback, and preserves derived prepared Opus. `--keep-source-in-hold` requires
an available hold before acquisition. `--keep-prepared-audio`
(`evidence.retained_audio = true`) retains the prepared Opus member in the
bundle without copying raw source media or requesting source custody.
`--keep-temp-media` retains reference PCM independently. `[custody].retain_source = true` in the settings file keeps the source on every call;
`--no-keep-source` unsets it for one. A job runs under the keep fields of its request.
Changes to source custody or reference PCM choices reuse an existing transcript
and perform only explicit custody work without submitting another inference
request; changing `evidence.retained_audio` starts a separate job so the bundle
closure carries the requested prepared audio.
`custody deposit BUNDLE` publishes thin evidence registered against the job,
so `enrich JOB_ID` discovers it without copying the original media.
HTTP responses and audio-free request recipes remain evidence.
[Source custody](evidence-storage.md#source-custody) describes optional mediahold
resolution, explicit deposits and later audio reproduction.
`meta.json` derives from retained source metadata; `usage.json` identifies the
job, primary route, pass projections and total estimated/reported charges.
Absent provider billing stays null. Task cost uses provider reports when complete,
otherwise the conservative estimate, and prints zero for a reused job.

## Reuse and re-render

```bash
depose /path/to/recording.webm
depose /path/to/recording.webm --force
depose evidence export 'https://example.invalid/watch/VIDEO_ID'
depose evidence export /path/to/recording.webm
depose evidence export /path/to/recording.info.json
depose evidence export /path/to/output-directory
depose evidence export /path/to/evidence/manifest.json
```

A request matching the current job reuses its result without inference. Local
media and sidecar byte digests participate in the match. A URL matches by its
retained source location. Completed checkpoint
jobs can be reused when the recorded options and source match and the bundle
verifies. An unrecognized checkpoint for the same apparent inputs returns
`job-outdated` so the caller can inspect it before using `--force`.
Failed or indeterminate jobs are observed without dispatch, and replaying a
non-succeeded job prints a diagnostic noting that `--force` submits a separate job.
If the output directory names a job absent from the store, the request submits
a separate job regardless of whether its options match the recorded request.
Changing request options also creates a separate job. Prior bundles and exports
are retained, and the primary run keeps `transcript.md` unless `--primary` is given.
`evidence export` on a directory re-renders every run named in `exports.json`. Concurrent identical commands serialize at the output directory.
URL identity lookup can contact yt-dlp even when a job is reused; on a fresh URL run,
acquisition reuses the metadata fetched during identity lookup rather than querying
yt-dlp a second time.

When yt-dlp fails on extractor, challenge, or format errors (or when the installed
build is older than `[yt_dlp].stale_after_days`, default 30 days), failures include
relevant yt-dlp warnings and update guidance. In an interactive terminal, the default
`[yt_dlp] update = "prompt"` offers a timed `yt-dlp -U` update and single retry
(defaulting to No on timeout so unattended or agent-driven terminals do not hang);
set `[yt_dlp] update = "auto"` (or `DEPOSE_YT_DLP_UPDATE=auto`) to auto-update once
without prompting, or `"never"` to report diagnostics only. `depose doctor` checks
yt-dlp availability and release age read-only without network access.

`evidence export` selects no route, resolves no credential and contacts no provider.
It accepts the original URL, local media or info JSON, as well as a per-video
directory, evidence directory or `manifest.json`. Source lookup reads local IDs
and retained URL observations, then matches the directory's `[<id>]` suffix
under the output root. It ignores changes to title and date. Missing or ambiguous
matches produce `invalid-request` with candidate directories; select a directory
explicitly when an ID has several matches. URL lookup runs no downloader or
other subprocess. `--output-dir` selects the root to search, and `--info-json`
supplies a local source's identity.

A standalone bundle exports beside itself under `rendered/`; an everyday bundle
exports into its per-video directory. Every rendering retains its own export
snapshot. Current derived files can be rebuilt, and stale per-route views are
removed using the export inventory. Back up the evidence directories and job
store for results and receipts; the visible Markdown alone omits evidence.

The everyday command uses provider exits: 0 complete, 1 failed, 2 invalid,
3 partial, 4 unavailable and 130 interrupted. Typed refusals identify recovery;
partial evidence and successful empty transcripts remain explicit.
