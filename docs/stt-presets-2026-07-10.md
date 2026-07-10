# STT Presets Snapshot

Snapshot date: 2026-07-05

This document explains the built-in `ai-transcribe` preset choices as of this
date. Speech-to-text pricing, routing, and benchmark results change often; treat
this as a versioned implementation note, not a permanent buying guide.

For install commands, environment setup, local-file usage, timestamp examples,
and LLM-ingest recommendations, see [usage-examples.md](usage-examples.md).

## Presets

`balanced` is the default. It keeps ad hoc transcription costs lower while still
favoring better-than-baseline quality. Use `best` explicitly when the transcript
is important enough to pay for the strongest plain-text model.

`balanced` prefers a low-cost, better-than-GPT-4o benchmarked OpenRouter model
when an OpenRouter key is configured, then falls back to the best economical
OpenAI direct model.

`best` optimizes plain transcript quality. It prefers Microsoft
MAI-Transcribe 1.5 through OpenRouter, then falls back to OpenAI
`gpt-4o-transcribe`.

`cheap` optimizes cost while keeping general-purpose transcript quality in a
usable range. It prefers OpenRouter-hosted Whisper Large V3 Turbo.

`fast` optimizes throughput. It prefers NVIDIA Parakeet through OpenRouter.

`--timestamps segment`, `--timestamps word`, and `--diarize` are explicit
feature modes rather than presets. Segment and word timestamp modes add an
OpenAI Whisper timestamp pass while the selected preset still controls the
accuracy pass. Diarization currently forces OpenAI direct because it changes the
main transcription response shape.

## Practical Recommendations

Use explicit backends when you care about predictable behavior:

| Use case | Recommended command shape | Notes |
|---|---|---|
| Final/high-accuracy transcript | `ai-transcribe --backend openai --preset best --chunk-seconds 300 URL` | Best current quality result. Shorter chunks avoid long-chunk output truncation. |
| Everyday quality/speed | `ai-transcribe --backend openai --preset balanced URL` | Complete and high quality with better runtime than OpenAI best on shorter chunks. |
| Cheap bulk context | `ai-transcribe --backend openrouter --preset cheap URL` | Strong speed/cost tradeoff for rough LLM context. |
| OpenRouter-only quality baseline | `ai-transcribe --backend openrouter --preset best URL` | Useful when you want OpenRouter routing and explicit cost estimates. |

Treat `fast` as a candidate to re-benchmark rather than a guaranteed best
throughput choice. In current benchmark runs, the cheap OpenRouter route
was slightly faster, cheaper, and cleaner than the fast route.

Be careful with `--backend auto` for benchmarking. It chooses the first
configured candidate, so provider account policy, routing availability, or
credential presence can change the effective model without changing the command.

## Timestamp and Formatting Notes

Plain OpenRouter transcription routes, including MAI-Transcribe 1.5, are used as
text-output models by this CLI. That is good for word accuracy, cost, and speed,
but it does not provide sentence-level or word-level timestamps. The transcript
therefore uses chunk-level timestamp blocks for those routes. With the default
20-minute chunks, a 14-minute video can legitimately produce one block such as
`[00:00-13:59]`.

For more navigation points while staying on a text-output model, reduce
`--chunk-seconds`. For provider segment or word timestamps, use
`--timestamps segment` or `--timestamps word`, which currently adds an OpenAI
`whisper-1` timestamp pass. The canonical transcript keeps the accuracy-pass
text and deterministically aligns it to the timestamp pass using token matching;
LLM cleanup is intentionally outside this command.

OpenAI `gpt-4o-transcribe` needs special care on longer chunks. Benchmark runs
showed successful responses with `output_tokens` exactly `2048`, accompanied by
visibly truncated transcript text. For final `--backend openai --preset best`
outputs, prefer `--chunk-seconds 300` and inspect `usage.json` for any chunk
that reports `"output_tokens": 2048`. If you see that value, rerun with shorter
chunks before using the transcript as final context.

## Runtime Selection

When `--backend auto` is used, the CLI walks the selected preset's ordered
candidate list and chooses the first model whose provider key is available. It
does not silently ignore broken credential configuration, such as unreadable
authinfo files or failing key commands.

Examples:

```bash
ai-transcribe --preset best URL
ai-transcribe --preset cheap URL
ai-transcribe --preset fast URL
ai-transcribe --backend openai --preset balanced URL
ai-transcribe --backend openai --preset best --chunk-seconds 300 URL
ai-transcribe --backend openai --preset best URL
ai-transcribe --backend openrouter --preset best URL
```

## Bundle Output

The canonical programmatic artifact is `transcript.bundle.json`. It stores the
source metadata, selected config, transcription pass records, raw provider
responses, usage, and canonical transcript tracks. Human-readable files such as
`transcript.md` are deterministic renders and are not embedded in the bundle.

## Model Table

AA-WER is Artificial Analysis' Word Error Rate index. Lower is better. Speed is
audio seconds transcribed per wall-clock second. Higher is better.

| Model | Route | Price snapshot | AA-WER | Speed | Preset role |
|---|---|---:|---:|---:|---|
| `microsoft/mai-transcribe-1.5` | OpenRouter | `$0.36/hour`, `$6/1000 min` | `2.4%` | `~262x` | First choice for `best`, second for `fast` |
| `mistralai/voxtral-mini-transcribe` | OpenRouter | `$0.003/min` on OpenRouter; `$2/1000 min` on AA | `3.5%` | `~69x` | First choice for `balanced` |
| `nvidia/parakeet-tdt-0.6b-v3` | OpenRouter | `$0.0015/min`, `$1.50/1000 min` | `~4.1%` | `~918x` | First choice for `fast`, second for `cheap` |
| `openai/whisper-large-v3-turbo` | OpenRouter | `$0.04/hour`, `~$0.67/1000 min` | `~4.6%` | `~149x` benchmark, provider says up to `216x` | First choice for `cheap` |
| `gpt-4o-transcribe` | OpenAI direct | `$2.50/$10 per 1M input/output tokens`; AA estimates `$6/1000 min` | `4.0%` | `~32.5x` | OpenAI fallback for `best` |
| `gpt-4o-mini-transcribe-2025-12-15` | OpenAI direct | `$1.25/$5 per 1M input/output tokens`; AA estimates `$3/1000 min` | `4.5%` | `~48.5x` | OpenAI fallback for `balanced`, `cheap`, and `fast` |
| `whisper-1` | OpenAI direct | `$0.006/min`, `$6/1000 min` | not preferred for quality | medium | Added by `--timestamps segment` and `--timestamps word` |
| `gpt-4o-transcribe-diarize` | OpenAI direct | `$2.50/$10 per 1M input/output tokens` | 4o family | medium | Forced by `--diarize` |

## Sources

- OpenRouter STT model discovery API:
  `https://openrouter.ai/api/v1/models?output_modalities=transcription`
- OpenRouter STT docs:
  `https://openrouter.ai/docs/guides/overview/multimodal/stt`
- OpenRouter model pages:
  `https://openrouter.ai/microsoft/mai-transcribe-1.5`
  `https://openrouter.ai/mistralai/voxtral-mini-transcribe`
  `https://openrouter.ai/nvidia/parakeet-tdt-0.6b-v3`
  `https://openrouter.ai/openai/whisper-large-v3-turbo`
  `https://openrouter.ai/openai/gpt-4o-transcribe`
  `https://openrouter.ai/openai/gpt-4o-mini-transcribe`
- OpenAI model pages:
  `https://developers.openai.com/api/docs/models/gpt-4o-transcribe`
  `https://developers.openai.com/api/docs/models/gpt-4o-mini-transcribe`
  `https://developers.openai.com/api/docs/models/whisper-1`
- Artificial Analysis STT leaderboard:
  `https://artificialanalysis.ai/speech-to-text`
