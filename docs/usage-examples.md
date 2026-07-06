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

Default run. This uses `--preset balanced` and chunk-level timestamps:

```bash
ai-transcribe 'https://www.youtube.com/watch?v=VIDEO_ID'
```

Higher-quality plain transcript:

```bash
ai-transcribe --preset best 'https://www.youtube.com/watch?v=VIDEO_ID'
```

Cheaper or faster runs:

```bash
ai-transcribe --preset cheap URL
ai-transcribe --preset fast URL
```

Local media and yt-dlp sidecars:

```bash
ai-transcribe '/path/to/video.m4a'
ai-transcribe '/path/to/video.info.json'
ai-transcribe --info-json '/path/to/video.info.json' '/path/to/video.m4a'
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
ai-transcribe --preset best --timestamps segment URL
```

## Output Files

Each run writes an output directory under:

```text
~/.local/share/ai-transcribe/<domain>/<uploader> __ <date> __ <title> [<id>]/
```

Important files:

- `transcript.bundle.json`: canonical machine-readable source of truth.
- `transcript.md`: default human and LLM context file.
- `segments.jsonl`: structured timestamp blocks for scripts and retrieval.
- `usage.json`: provider/model/cost summary.
- `meta.json`: source metadata snapshot.

The bundle stores pass history, raw provider responses, usage, timestamp tracks,
and alignment data. It does not embed human-readable views; those are derived
files and can be regenerated.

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
  transcript.md

Timestamped citations or retrieval:
  transcript.md + segments.jsonl

Audit, rerendering, debugging, or future passes:
  transcript.bundle.json
```

The bundle should be treated as the canonical state file. Human-readable files
are disposable derived artifacts.
