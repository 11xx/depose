# Usage Examples

These examples are generic. Replace paths, password-store entries, and URLs with
local values.

## Install

Run from a checkout without installing:

```bash
cd /path/to/ai-transcribe
uv sync
uv run ai-transcribe --help
```

Install the `ai-transcribe` command on `PATH` with uv:

```bash
uv tool install -e /path/to/ai-transcribe
ai-transcribe --help
```

The editable install is best for a personal checkout because code changes are
reflected without reinstalling. If uv's tool bin directory is not on `PATH`, run:

```bash
uv tool update-shell
```

## Environment

The CLI can read provider keys from environment variables, key commands,
Secret Service, or authinfo/netrc files. For command-backed secrets:

```bash
AI_TRANSCRIBE_OPENROUTER_API_KEY_CMD='pass show api/openrouter' \
ai-transcribe --backend openrouter --check-auth
```

For a durable per-user setup, put the command variable in a private
`environment.d` file:

```conf
AI_TRANSCRIBE_OPENROUTER_API_KEY_CMD='pass show api/openrouter'
AI_TRANSCRIBE_OPENAI_API_KEY_CMD='pass show api/openai'
```

New shells or user services that import `environment.d` can then use the command
without repeating those variables.

## Transcription

Evidence bundles with an installed local engine and verified model:

```bash
ai-transcribe provide /path/to/audio.webm --bundle-dir /path/to/evidence \
  --engine faster-whisper --model large-v3 --info-json /path/to/audio.info.json \
  --offline --json
ai-transcribe jobs status JOB_ID --json
ai-transcribe provider list --json
```

The result envelope contains handles, digests and counts. Rich transcripts,
retained audio, coverage and the consumer summary live in the bundle. See the
[provider library contract](evidence-provider.md) for receipts, cost policy,
partial results and library operations.

Default run. This uses `--preset balanced` and chunk-level timestamps. With
`--backend auto`, provider choice depends on configured credentials and the
preset's candidate order:

```bash
ai-transcribe 'https://www.youtube.com/watch?v=VIDEO_ID'
```

Recommended direct choices:

```bash
# Final/high-accuracy transcript.
ai-transcribe --backend openai --preset best URL

# Everyday quality/speed.
ai-transcribe --backend openai --preset balanced URL

# Domain vocabulary, code-switching, or prompt-guided formatting.
ai-transcribe --backend openai --preset best \
  --prompt 'Customer-support call about account AC-42.' \
  --keyword AC-42 --keyword 'premium plan' \
  --language en --language fr URL

# Cheap bulk context.
ai-transcribe --backend openrouter --preset cheap URL

# OpenRouter-only quality baseline.
ai-transcribe --backend openrouter --preset best URL
```

Cheaper or faster preset shortcuts:

```bash
ai-transcribe --preset cheap URL
ai-transcribe --preset fast URL
```

The `fast` preset should be treated as environment-sensitive rather than
automatically best for throughput. In current benchmark data, the cheap
OpenRouter route was slightly faster, cheaper, and cleaner than the fast route.

## Context Hints

`--prompt` is recording context or transcription-formatting guidance, not an
instruction to rewrite the speaker. It selects only candidates with a verified
prompt contract. `--keyword` is repeatable and uses GPT Transcribe's documented
literal-term biasing. `--language` is repeatable; multiple values select GPT
Transcribe's `languages[]` API field. A single language hint can use the
OpenRouter routes, but their provider-specific context behavior is not assumed.

An explicit `--model` is plain-transcription-only unless it is in the built-in
roster. This prevents an unknown model from silently accepting then ignoring
advanced context fields.

Local media and yt-dlp sidecars:

```bash
ai-transcribe '/path/to/video.m4a'
ai-transcribe '/path/to/video.info.json'
ai-transcribe --info-json '/path/to/video.info.json' '/path/to/video.m4a'
```

## Matching a Model to the Material

```bash
ai-transcribe --preset best --for technical URL
ai-transcribe --preset best --for verbatim URL
```

`technical` favors proper nouns, product names, and acronym casing; `verbatim`
favors keeping hesitations; `readable` favors clean sentences and normalized
disfluencies. `--list-presets` shows each model's leanings and the dated
observation behind them.

These are field observations, not benchmark results, so `--for` reorders a
preset's candidates and never excludes one. It has no effect on `--model`.

When the choice matters, transcribe both and read `transcript.diff.md`:

```bash
ai-transcribe --preset best --for technical \
  --also openrouter:microsoft/mai-transcribe-1.5 URL
```

## Timestamp Modes

Chunk timestamps are cheapest because they require one STT pass:

```bash
ai-transcribe --timestamps chunk URL
```

Segment timestamps are the best default for LLM context with citations. The CLI
runs the selected accuracy model, then adds a Whisper timestamp pass, then
deterministically aligns the accurate text to the timed transcript:

```bash
ai-transcribe --timestamps segment URL
```

Word timestamps are heavier and should be reserved for precise quote or clip
alignment:

```bash
ai-transcribe --timestamps word URL
```

For important material where quality is worth the extra cost:

```bash
ai-transcribe --backend openai --preset best --timestamps segment URL
```

## Chunk Length Notes

The default chunk size is 20 minutes. That is efficient for many providers, but
it can be too large for the legacy OpenAI `gpt-4o-transcribe` model on dense
speech. Benchmark runs showed that model returning successful responses that
hit exactly `2048` output tokens for a chunk, leaving the transcript truncated
even though the command exited successfully. `--backend openai --preset best`
now selects `gpt-transcribe`, so this warning applies only when the older model
is selected explicitly or reached as a fallback.

Chunk preparation starts with the first selected accuracy route. An
OpenRouter-first run therefore preserves size-capped Opus/Ogg for MAI; a later
OpenAI fallback or Whisper timestamp pass gets a cached AAC/M4A adaptation of
the same chunk. MAI's opaque media rejection can arrive as HTTP 400 or 422, so
both statuses get one bounded Opus/Ogg recovery retry for MAI models only. The
recovery is observed behavior, not a published MAI capability.

Incomplete runs retain `.retry-media` under the output directory: downloaded
audio for URL inputs, plus canonical chunks and route adaptations for every
input. Re-running the same command reuses valid media. The manifest records the
source, policy, and chunk inventory hashes, so changed, missing, or truncated
chunks rebuild instead of silently omitting audio. Identical concurrent commands
serialize per output directory, so a second process reuses the first completed
bundle instead of reading in-progress chunks or paying for a duplicate pass. The
cache is deleted after successful output unless `--keep-temp-media` is set;
`--force` discards it before a new attempt.

Use `usage.json` as a sanity check. If a `gpt-4o-transcribe` run shows a chunk
with `"output_tokens": 2048`, treat that transcript as suspect and rerun with a
shorter `--chunk-seconds` value.

## Output Files

Each run writes an output directory under:

```text
~/.local/share/ai-transcribe/<domain>/<uploader> __ <date> __ <title> [<id>]/
```

Important files:

- `transcript.bundle.json`: canonical machine-readable source of truth.
- `transcript.md`: default human and LLM context file.
- `transcript-<model>.md`: one render per model transcribed for this source.
- `transcript.diff.md`: where the models disagree; only with two or more.
- `segments.jsonl`: structured timestamp blocks for scripts and retrieval.
- `segments-<model>.jsonl`: the same blocks per model transcribed.
- `usage.json`: provider/model/cost summary.
- `meta.json`: source metadata snapshot.

The bundle stores pass history, raw provider responses, usage, timestamp tracks,
and alignment data. It does not embed human-readable views; those are derived
files and can be regenerated.

`usage.json` describes the canonical model, which is the one the most recent run
selected. `transcript.md` and `segments.jsonl` are byte copies of that model's
per-model files.

## Multiple Models Over One Source

Transcribe several models in one run with `--also`, which reuses the same
canonical chunks so the passes stay comparable and the audio is fetched once:

```bash
ai-transcribe --backend openai --preset best \
  --also openrouter:microsoft/mai-transcribe-2 URL
```

Read `transcript.diff.md` for the spans where the models disagree, rather than
diffing the full renders yourself.

A second model in a later run also adds a pass rather than replacing the first:

```bash
ai-transcribe --preset best URL
ai-transcribe --backend openai --preset best URL
```

An `--also` model that cannot honor an active `--prompt`, `--keyword`,
`--language`, or `--diarize` is an error naming the model and the flag. The
roster declares only verified request capabilities, so the CLI never returns a
transcript that silently ignored a hint.

Rerunning a model that is already recorded costs nothing and calls no provider;
it re-renders from the bundle and reports `Task cost: $0`. Use `--force` to
discard the recorded passes and transcribe again.

Chunk boundaries follow the first selected route's media policy, so models
transcribed in separate runs may split the same audio differently. Prefer
`--also` when comparability matters; across separate runs, pass an explicit
`--chunk-seconds` to each and `--keep-temp-media` on the first.

## Re-rendering Without Transcribing

```bash
ai-transcribe --render-only ~/.local/share/ai-transcribe/DOMAIN/DIRECTORY
ai-transcribe --render-only /path/to/transcript.bundle.json
```

Rebuilds every derived file from the bundle with no route selection, no
credential lookup, and no provider call. Use it to restore deleted Markdown or
to pick up render changes from a new version of this CLI.

## LLM Ingest

Default: give the agent `transcript.md`.

Use `segments.jsonl` when the agent or a retrieval script needs structured
timestamp chunks.

Use `transcript.bundle.json` only when the consumer needs provenance, raw
provider responses, usage, or alignment internals. It is intentionally too noisy
for normal prompt context.

Recommended ingestion patterns:

```text
Summarization, Q&A, notes:
  transcript.md from --backend openai --preset balanced
  or --backend openai --preset best

Timestamped citations or retrieval:
  transcript.md + segments.jsonl

Audit, rerendering, debugging, or future passes:
  transcript.bundle.json
```

The bundle should be treated as the canonical state file. Human-readable files
are disposable derived artifacts. In timestamp modes, context hints are used by
the accuracy pass only; the Whisper timing pass stays context-free so it uses
only fields supported by that specialized route.
