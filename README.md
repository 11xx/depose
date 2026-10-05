# ai-transcribe

Cloud-first transcription CLI for agent workflows. YouTube support is included
through `yt-dlp`, but local media files are first-class inputs too.

The command downloads audio with `yt-dlp`, chunks it with `ffmpeg`, sends the
chunks to a speech-to-text provider, and writes deterministic local artifacts:

- `transcript.bundle.json`
- `transcript.md`
- `transcript-<model>.md` (one per model transcribed)
- `transcript.diff.md` (only with two or more models)
- `segments.jsonl`
- `segments-<model>.jsonl` (one per model transcribed)
- `meta.json`
- `usage.json`

## Install

From a checkout, the toolchain-independent path:

```bash
make install
ai-transcribe --help
```

`make install` verifies the system dependencies, then performs an editable
install with the best available installer (`uv`, `pipx`, or `pip --user`);
override with `make install INSTALLER=pipx`. `make uninstall`, `make dev`, and
`make test` cover the rest of the loop.

Run from a checkout without installing:

```bash
uv sync
uv run ai-transcribe --help
```

Or install the command on `PATH` with uv directly:

```bash
uv tool install -e /path/to/ai-transcribe
ai-transcribe --help
```

Use `-e` for a local checkout so code changes are reflected without reinstalling
the tool. `uv tool update-shell` can add the uv tool executable directory to
`PATH` when it is not already present.

System commands required:

```bash
yt-dlp --version
ffmpeg -version
```

Owned local engine and model management is available through `ai-transcribe
local` and `ai-transcribe models`. See [local runtime documentation](docs/local-runtime.md)
for explicit installation, pinned model imports and offline verification.

Evidence bundle projections can be exported without inference through
`ai-transcribe convert BUNDLE --projection ID --format md|vtt|srt|segments-jsonl --output PATH`.
Every export carries a digest, loss inventory and utterance mappings in a companion
descriptor. See [evidence provider documentation](docs/evidence-provider.md#transcript-conversions)
for the library interface and verification contract.

## Quick Start

```bash
uv run ai-transcribe 'https://www.youtube.com/watch?v=...'
```

The default backend is `auto` with the `balanced` preset. It chooses the first
configured provider/model from the preset list, and falls back to the next
candidate when the provider rejects the model for the account (for example
OpenRouter workspaces with zero-data-retention enforcement). See
[docs/stt-presets-2026-10-02.md](docs/stt-presets-2026-10-02.md) for the dated
model table and rationale.

`--sort speed` reorders the preset's candidates by benchmark speed factor
(fastest first) instead of the curated cost/quality order; set
`AI_TRANSCRIBE_SORT=speed` to make it the default. A prompt, keyword, or
multilingual request filters preset candidates to models with a verified request
contract, so the command does not silently discard those hints. Audio policy is
also route-aware: canonical chunks use the first selected route's policy, so an
OpenRouter-first MAI run keeps size-capped Opus/Ogg instead of being pre-encoded
for a possible OpenAI fallback. Later fallback and timestamp routes receive
cached per-route adaptations without changing chunk boundaries.

Check credential lookup without touching YouTube or calling a paid API:

```bash
uv run ai-transcribe --check-auth
uv run ai-transcribe --backend openrouter --check-auth
uv run ai-transcribe --list-presets
```

See [docs/usage-examples.md](docs/usage-examples.md) for install, environment,
timestamp, local-file, and LLM-ingest examples.

Useful variants:

```bash
uv run ai-transcribe --preset best URL
uv run ai-transcribe --backend openai --preset best URL
uv run ai-transcribe --backend openai --preset balanced URL
uv run ai-transcribe --backend openrouter --preset cheap URL
uv run ai-transcribe --preset cheap URL
uv run ai-transcribe --preset fast URL
uv run ai-transcribe --preset best --prompt 'Customer-support call about account AC-42' --keyword AC-42 URL
uv run ai-transcribe --preset best --language en --language fr URL
uv run ai-transcribe --preset best --for technical URL
uv run ai-transcribe --preset best --also openai:gpt-transcribe URL
uv run ai-transcribe --timestamps segment URL
uv run ai-transcribe --timestamps word URL
uv run ai-transcribe --diarize URL
uv run ai-transcribe --backend openai --preset best URL
uv run ai-transcribe --backend openrouter --preset best URL
uv run ai-transcribe '/path/to/already-downloaded-video.m4a'
uv run ai-transcribe '/path/to/video.info.json'
uv run ai-transcribe --info-json '/path/to/video.info.json' '/path/to/video.m4a'
```

## Practical Preset Choices

Use these as starting points for direct CLI usage:

- Final/high-accuracy transcript:
  `ai-transcribe --backend openai --preset best URL`
- Everyday quality/speed:
  `ai-transcribe --backend openai --preset balanced URL`
- Cheap bulk context:
  `ai-transcribe --backend openrouter --preset cheap URL`
- OpenRouter-only quality baseline:
  `ai-transcribe --backend openrouter --preset best URL`
- Domain vocabulary, code-switching, or prompt-guided formatting:
  `ai-transcribe --backend openai --preset best --prompt '…' --keyword TERM --language en --language fr URL`
- Jargon-heavy technical material:
  `ai-transcribe --preset best --for technical URL`

OpenAI `--preset best` now selects `gpt-transcribe`. The older
`gpt-4o-transcribe` remains a fallback and can finish a 20-minute chunk while
hitting its `2048` output-token ceiling, producing a truncated transcript. When
selecting that fallback explicitly, use shorter chunks such as
`--chunk-seconds 300`.

`--prompt` selects only verified prompt-capable candidates. `--keyword` and
repeated `--language` select GPT Transcribe, whose API accepts literal keyword
biases and multiple expected languages. A plain `--language` hint can still use
single-language OpenRouter routes, but this does not imply that their provider
honors context or formatting instructions.

The `fast` preset is worth re-testing in your environment, but in the current
benchmark it was not faster than the cheap OpenRouter route and produced weaker
domain-term handling.

## Matching a Model to the Material

Benchmark word error rate averages away the words that carry the meaning. Two
models can score within a point of each other while one keeps `Sol`,
`Tailscale`, and `open weight` and the other hears `Saul`, `tail scaled`, and
`open wait` — which is the whole value of the transcript for technical
material.

`--for` reorders a preset's candidates by observed fitness:

```bash
ai-transcribe --preset best --for technical URL
```

- `technical` — proper nouns, product and model names, acronym casing, code terms
- `verbatim` — hesitations and false starts kept rather than tidied away
- `readable` — clean sentence segmentation and normalized disfluencies

`--list-presets` shows each model's leanings in its `SUITS` column and the dated
observation behind them. These are field observations over a small roster, not
benchmark results, so `--for` only reorders candidates and never excludes one: a
model with no recorded observation stays reachable as a fallback. `--for` has no
effect on `--model`, which already names one exact model.

Chunk granularity is not a model property. A route's media policy sets the copy
budget, so an OpenRouter run may split into smaller chunks than an OpenAI one
for reasons unrelated to model quality. Use `--chunk-seconds` to control it.

When it matters which model is right, transcribe both and read the
disagreements:

```bash
ai-transcribe --preset best --for technical --also openrouter:microsoft/mai-transcribe-1.5 URL
```

## Inputs and Outputs

Incomplete runs retain canonical chunks and route adaptations in a hidden
`.retry-media` directory under the transcript output directory, plus downloaded
audio for URL inputs. The next invocation reuses valid media instead of
repeating download and preprocessing. Successful output removes the cache unless
`--keep-temp-media` is set; `--force` discards it before rebuilding.

For local inputs, pass either a media file or a yt-dlp `.info.json` sidecar. When
the sidecar exists beside the media file, the CLI uses it automatically. This is
meant to work with files downloaded by `yt-dlp --write-info-json`, including
custom yt-dlp output templates that include source identity fields such as
domain, uploader, upload date, title, and id.

Transcript output directories use the same identity fields, but as a directory
for transcript artifacts:

```text
~/.local/share/ai-transcribe/<domain>/<uploader> __ <date> __ <title> [<id>]/
```

`transcript.bundle.json` is the canonical programmatic file. It stores source
metadata, run config, pass records, raw provider responses, usage, and canonical
tracks. The human/export files are deterministic renders derived from the
bundle, so they can be deleted and regenerated without losing transcript state.
`usage.json` describes the canonical model only; use the bundle's `passes` for
the others. Every derived file can be rebuilt from the bundle with
`--render-only`.
The bundle is published atomically; an incomplete JSON file is treated as an
unfinished run so retained media can resume it.
Downloaded audio and generated media chunks are failure-only cache data by
default: retained for retries after an error, then removed after successful
output. Use `--keep-temp-media` to retain them after success for debugging.

At completion, the CLI prints `Task cost` after the transcript path. It prices
the passes this run actually transcribed, so reusing recorded passes reports
`$0`. It uses provider-reported cost when available; otherwise it labels an
estimate derived from the selected model's listed per-minute rate. Timestamp
passes are included, and unsupported pricing is reported as unavailable rather
than guessed.

## Multiple Models Over One Source

Each transcription pass is recorded in the bundle and rendered to its own
`transcript-<model>.md` and `segments-<model>.jsonl`. Use `--also` to transcribe
several models in one run, repeating the flag per model:

```bash
ai-transcribe --backend openai --preset best \
  --also openrouter:microsoft/mai-transcribe-2 --also openai:whisper-1 URL
```

Every `--also` model reads the same canonical chunks, so the audio is downloaded
and chunked once and the resulting passes are directly comparable. The spec is
`backend:model`, or a bare model id whose backend is inferred the way `--model`
infers it.

Running a second model in a later run works too, and adds a pass rather than
replacing one:

```bash
ai-transcribe --preset best URL
ai-transcribe --backend openai --preset best URL
```

File names use the bare model id; a backend prefix is added only for models
whose bare name would collide across backends (`transcript-openai-whisper-1.md`
beside `transcript-openrouter-whisper-1.md`).

`transcript.md` and `segments.jsonl` are byte copies of the most recent run's
model files, so the default context files always match one variant exactly and
cannot drift from it.

An `--also` model must be able to honor the run's other flags. A model whose
verified capabilities do not cover an active `--prompt`, `--keyword`,
`--language`, or `--diarize` is an error naming the model and the flag, never a
transcript that quietly ignored the request.

A pass is also the unit of caching. A run whose models, response kind, and
timestamp mode are all already recorded reuses the recordings: no download, no
chunking, no provider call, and `Task cost: $0`. A run that needs a pass the
bundle does not have transcribes only that pass and keeps the rest. `--force`
discards the recorded passes and transcribes from scratch.

Prefer `--also` over separate runs when the passes need to be comparable. Chunk
boundaries follow the first selected route's media policy, so models transcribed
in *separate* runs may be split differently and their per-chunk timestamps will
not line up. Across separate runs, pass an explicit `--chunk-seconds` to each
and `--keep-temp-media` to reuse the downloaded audio.

### Where the models disagree

With two or more models recorded, `transcript.diff.md` lists only the spans
where they differ, each with its timestamp and both readings:

```text
### [12:41]

Context: …decide when I should use ⟦…⟧ or GPT or…

- gpt-transcribe: `Claude`
- microsoft/mai-transcribe-1.5: `cloud`
```

Agreement is measured on normalized words, so casing and punctuation never count
as disagreement. The header reports each model's word-agreement rate against the
canonical one. Disagreement concentrates on names, jargon, and numbers — the
tokens most likely to be wrong in one of the models — which makes this the
fastest way to find the parts of a transcript worth checking by ear.

### Re-rendering without transcribing

`--render-only` rebuilds every derived file from a recorded bundle. It selects no
route, resolves no credential, and contacts no provider:

```bash
ai-transcribe --render-only ~/.local/share/ai-transcribe/DOMAIN/DIRECTORY
```

It accepts the output directory or the `transcript.bundle.json` path. Use it
after deleting Markdown files, or to pick up render changes from a new version
of this CLI without paying for the audio again.

## Timestamp Detail

OpenRouter STT models currently return plain transcript text through this CLI,
so their timestamps are chunk-level only. With the default 20-minute chunk size,
a short video may produce one transcript block such as `[00:00-13:59]`, not
sentence-level timestamps. Lower `--chunk-seconds` for coarser navigation points.

Use `--timestamps segment` or `--timestamps word` when timestamp precision
matters. Those modes keep the selected accuracy preset and add an OpenAI
`whisper-1` timestamp pass because Whisper can return provider segment/word
timestamps. The extra pass intentionally does not inherit the accuracy pass's
prompt, keywords, or language hints; the canonical transcript keeps the
accuracy-pass text and deterministically aligns it to the timestamp pass. No
LLM rewriting is used. Use `--diarize` when speaker labels matter; diarization
is currently separate from the extra timestamp pass modes.

## API Keys

Secret lookup order is:

1. Command-specific environment variable:
   - `AI_TRANSCRIBE_OPENAI_API_KEY`
   - `AI_TRANSCRIBE_OPENROUTER_API_KEY`
2. Provider environment variable:
   - `OPENAI_API_KEY`
   - `OPENROUTER_API_KEY`
3. Command-specific key command:
   - `AI_TRANSCRIBE_OPENAI_API_KEY_CMD`
   - `AI_TRANSCRIBE_OPENROUTER_API_KEY_CMD`
4. Freedesktop Secret Service through `secret-tool`
5. Netrc/authinfo files:
   - `~/.authinfo.gpg`
   - `~/.authinfo`
   - `~/.netrc`

For `.authinfo`, use one of these entries:

```netrc
machine api.openai.com login apikey password sk-...
machine openrouter.ai login apikey password sk-or-...
```

The unencrypted file must be readable only by your user, for example `0600`.

## Secret Recommendations

For this kind of programmatic CLI usage on Linux, prefer an encrypted secret
source over a plaintext shell startup file or a project `.env`.

Good options:

- `pass` or another GPG-backed password-store, called via
  `AI_TRANSCRIBE_OPENAI_API_KEY_CMD='pass show api/openai'`
- Freedesktop Secret Service with `secret-tool`, if your graphical session keeps
  it unlocked
- `~/.authinfo.gpg` if you want compatibility with tools that read authinfo

Plain `~/.authinfo` with `0600` permissions is acceptable for local-only use, but
it is not the best long-term home for paid API credentials.

Store a Secret Service item like this:

```bash
secret-tool store --label='ai-transcribe OpenAI API key' \
  service ai-transcribe provider openai
```

For OpenRouter, use `provider openrouter`.

For private per-user shell/session setup, an `environment.d` entry works well:

```conf
AI_TRANSCRIBE_OPENROUTER_API_KEY_CMD='pass show api/openrouter'
```

New shells or user services that import `environment.d` can then use
`ai-transcribe` without setting the command variable each time.

## LLM Ingest

Use `transcript.md` as the default context file for chat or coding agents. It is
compact, timestamped, and deterministic.

Use `segments.jsonl` when an agent or script needs structured timestamp blocks.
Use `transcript.bundle.json` only when the consumer needs audit data, raw
provider responses, usage, or pass history. The bundle is intentionally more
verbose than normal LLM context.

Common choices:

```bash
ai-transcribe --timestamps segment URL
ai-transcribe --backend openai --preset best --timestamps segment URL
ai-transcribe --timestamps word URL
```

Prefer `--timestamps segment` for general LLM context. Use `--preset best` only
when quality is worth the extra cost. If selecting legacy OpenAI
`gpt-4o-transcribe` explicitly, use shorter chunks to avoid its long-chunk
output truncation. Use `--timestamps word` only for precise quote or clip
alignment.

## Archival and Bulk Research

Accuracy and timestamps are separate axes, and combining them is what makes a
transcript both quotable and citable. `--preset best` chooses the model that
gets the words right; `--timestamps segment` adds a Whisper pass whose only job
is to say when those words were spoken. The accuracy pass keeps the text, the
timestamp pass supplies the times, and alignment is deterministic token
matching, so nothing is rewritten by a model in between:

```bash
ai-transcribe --preset best --timestamps segment URL
```

That is the archival default. It costs two passes over the same audio and
produces a transcript whose every segment can be cited back to a position in the
recording — the property that matters when the transcript outlives your memory
of the source.

For a corpus, hold chunking fixed so runs stay comparable, and keep the audio
while a source is still being worked on:

```bash
ai-transcribe --preset best --timestamps segment --chunk-seconds 600 \
  --keep-temp-media URL
```

The bundle is the archival artifact and every other file is a disposable render.
Back up `transcript.bundle.json` alone; `--render-only` rebuilds the rest at no
cost and without credentials.

Recommended shape per use:

- Searchable archive: `--preset best --timestamps segment`, keep the bundles.
- Cheap bulk sweep, exact times not needed: `--preset cheap` alone.
- Jargon-heavy or name-dense material: add `--for technical`.
- Quote or clip extraction: `--timestamps word`.
- Model comparison on a sample before committing a corpus to one model:
  `--also` a second backend and read `transcript.diff.md`.
- Speaker attribution: `--diarize`, which currently cannot be combined with
  `--timestamps segment` or `word`.
