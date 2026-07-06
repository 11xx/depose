# WAR Benchmark Workspace

This directory contains a reusable benchmark harness for comparing
`ai-transcribe` presets, backends, timestamp modes, and chunk settings.
Generated outputs and local input configs are ignored by git so benchmark
transcripts, source URLs, local paths, and provider logs stay out of published
history.

The benchmark runner is conservative by default:

- it performs a dry run unless `--run` is passed;
- it skips variants that already have a successful `result.json`;
- it isolates each variant in its own output directory;
- it de-duplicates equivalent variants before running;
- it caps planned new paid transcription passes unless you raise the limit.

## Quick Start

Copy the template and put real sources only in the local copy:

```bash
cp war/bench.toml war/bench.local.toml
```

Edit `war/bench.local.toml`, enable one short input, and keep the default
`balanced-best` profile for a small first pass.

Preview the commands:

```bash
python war/benchmark.py --config war/bench.local.toml
```

Run at most the configured paid-pass budget:

```bash
python war/benchmark.py --config war/bench.local.toml --run
```

Run a wider preset sweep:

```bash
python war/benchmark.py --config war/bench.local.toml --profile preset-sweep
```

Raise the cap only when the planned command list is intentionally small:

```bash
python war/benchmark.py --config war/bench.local.toml --run --max-new-passes 6
```

## Recommended Small Benchmark

For normal quality comparison, test:

- `balanced`
- `best`

Use `--timestamps chunk` first so each variant is one transcription pass.
Only add `segment` timestamps once you have chosen the accuracy preset you want
to use, because `segment` adds a Whisper timestamp pass.

## Direct-Use Recommendations

Use these as starting points when benchmarking `ai-transcribe` directly:

| Category | Suggested preset/settings | Why |
|---|---|---|
| Default use | `--preset balanced --timestamps chunk` | Good speed/quality tradeoff and a single paid transcription pass. |
| Highest quality | `--backend openai --preset best --timestamps chunk --chunk-seconds 300` | Keeps chunks short enough to avoid long-output truncation on providers with small completion limits. |
| Low cost | `--preset cheap --timestamps chunk` | Useful for bulk drafts where minor cleanup is acceptable. |
| Timestamp citations | Chosen quality preset plus `--timestamps segment` | Adds alignment detail after you know which text-quality setting wins. |

## Output Layout

The runner writes under:

```text
war/runs/<video-id>/<variant-id>/
```

Each variant directory contains:

- `command.json`: exact command and effective settings;
- `stdout.txt` and `stderr.txt`: process logs;
- `result.json`: elapsed time, exit status, transcript path, bundle path, usage;
- `output/`: the `ai-transcribe` output root for that variant.

The runner also writes:

```text
war/runs/benchmark-summary.md
```

Use that summary plus each variant's `transcript.md`, `segments.jsonl`, and
`usage.json` when asking an LLM to compare results. See `LLM-COMPARE.md`.

Keep real benchmark inputs and generated comparison notes in ignored paths such
as `war/bench.local.toml` and `war/runs/`. Commit only generic templates or
summaries that do not include private source links, local paths, transcript
contents, or provider-specific credentials.

## Cost Control Notes

The runner counts planned transcription passes, not exact provider uploads.
Long media can still split into multiple chunks. Keep benchmark inputs short
when comparing models.

Rough pass count:

- `--timestamps chunk`: one transcription pass;
- `--timestamps segment`: accuracy pass plus Whisper timestamp pass;
- `--timestamps word`: accuracy pass plus Whisper timestamp pass.

Avoid `--force` during benchmarking unless you intentionally want to pay again.
