# STT Presets Snapshot

Snapshot date: 2026-09-25

This document explains the built-in `ai-transcribe` preset choices as of this
date. Speech-to-text pricing, routing, and benchmark results change often; treat
this as a versioned implementation note, not a permanent buying guide.

For install commands, environment setup, local-file usage, timestamp examples,
and LLM-ingest recommendations, see [usage-examples.md](usage-examples.md).

## Presets

`balanced` is the default. It keeps ad hoc transcription costs lower while still
favoring better-than-baseline quality. Use `best` explicitly when the transcript
is important enough to pay for the strongest plain-text model.

MAI-Transcribe 2 leads both `balanced` and `best`: it has the lowest AA-WER in
the roster, the second-highest speed factor, and costs less than every other
benchmarked OpenRouter route except Parakeet and Whisper Turbo. There is no
cost/quality tradeoff left to make between the two presets at their first
candidate; they differ in their fallbacks.

`balanced` falls back to the two $3/1000-minute Voxtral routes, then to the best
economical OpenAI direct models.

`best` falls back by benchmark WER: MAI-Transcribe 1.5, Voxtral Small, OpenAI
`gpt-transcribe`, then the older `gpt-4o-transcribe`.

`cheap` optimizes cost while keeping general-purpose transcript quality in a
usable range. It prefers OpenRouter-hosted Whisper Large V3 Turbo, then
Parakeet, then MAI-Transcribe 2, whose price is only slightly above Parakeet's.

`fast` optimizes throughput. It prefers NVIDIA Parakeet through OpenRouter,
then MAI-Transcribe 2.

The preset order is for plain transcription. When `--prompt`, `--keyword`, or
multiple `--language` values request a verified capability, the CLI filters that
order rather than sending a field a candidate might ignore. GPT Transcribe is
the built-in route for keywords and multilingual context; its prompt can guide
transcription formatting, but it is not structured-output rewriting. The generic
OpenRouter prompt field is not used because the router documents it as ignored.

`--timestamps segment`, `--timestamps word`, and `--diarize` are explicit
feature modes rather than presets. Segment and word timestamp modes add an
OpenAI Whisper timestamp pass while the selected preset still controls the
accuracy pass. Diarization currently forces OpenAI direct because it changes the
main transcription response shape.

## Practical Recommendations

Use explicit backends when you care about predictable behavior:

| Use case | Recommended command shape | Notes |
|---|---|---|
| Final/high-accuracy transcript | `ai-transcribe --backend openai --preset best URL` | Uses GPT Transcribe, the strongest available OpenAI direct candidate. |
| Everyday quality/speed | `ai-transcribe --backend openai --preset balanced URL` | Also uses GPT Transcribe when OpenAI is the selected provider. |
| Cheap bulk context | `ai-transcribe --backend openrouter --preset cheap URL` | Strong speed/cost tradeoff for rough LLM context. |
| OpenRouter-only quality baseline | `ai-transcribe --backend openrouter --preset best URL` | Useful when you want OpenRouter routing and explicit cost estimates. |
| Vocabulary, code-switching, or style guidance | `ai-transcribe --backend openai --preset best --prompt '…' --keyword TERM --language en --language fr URL` | GPT Transcribe receives documented context fields. |

Treat `fast` as a candidate to re-benchmark rather than a guaranteed best
throughput choice. In current benchmark runs, the cheap OpenRouter route
was slightly faster, cheaper, and cleaner than the fast route.

Be careful with `--backend auto` for benchmarking. It chooses the first
configured candidate, so provider account policy, routing availability, or
credential presence can change the effective model without changing the command.

## Timestamp and Formatting Notes

Plain OpenRouter transcription routes, including MAI-Transcribe, are used as
text-output models by this CLI. That is good for word accuracy, cost, and speed,
but it does not establish a provider-specific context, formatting, or timestamp
contract. The transcript
therefore uses chunk-level timestamp blocks for those routes. With the default
20-minute chunks, a 14-minute video can legitimately produce one block such as
`[00:00-13:59]`.

For more navigation points while staying on a text-output model, reduce
`--chunk-seconds`. For provider segment or word timestamps, use
`--timestamps segment` or `--timestamps word`, which currently adds an OpenAI
`whisper-1` timestamp pass. The timing pass intentionally receives no accuracy
prompt, keyword, or language context; the canonical transcript keeps the
accuracy-pass text and deterministically aligns it to the timestamp pass using
token matching. LLM cleanup is intentionally outside this command.

OpenAI `gpt-4o-transcribe` needs special care on longer chunks. Benchmark runs
showed successful responses with `output_tokens` exactly `2048`, accompanied by
visibly truncated transcript text. It is now only a fallback behind
`gpt-transcribe`; when selecting it explicitly, prefer `--chunk-seconds 300`
and inspect `usage.json` for any chunk that reports `"output_tokens": 2048`.
If you see that value, rerun with shorter chunks before using the transcript as
final context.

## OpenRouter ZDR and Data Policies

OpenRouter enforces workspace privacy settings (zero data retention, training
opt-outs) server-side: a request for a model whose only endpoint violates the
workspace policy fails with HTTP 404 `No endpoints available matching your
guardrail restrictions and data policy`. The CLI never overrides or loosens
those settings — for ZDR workspaces they are the reason to route through
OpenRouter at all. Instead, preset selection treats such a 404 as
model-unavailable and falls back to the next preset candidate, printing the
switch on stderr.

Per the OpenRouter ZDR endpoint list (`/api/v1/endpoints/zdr`) at this
snapshot, every preset OpenRouter route has a ZDR endpoint: both MAI models
(Azure), Voxtral Small (DeepInfra), Voxtral Mini Transcribe (Mistral's
`mistral/eu` endpoint, $3.30/1000 min rather than $3), Parakeet (Together), and
Whisper Large V3 Turbo (Groq). ZDR-enforcing workspaces therefore run every
preset unchanged. Among the catalog-only routes, `x-ai/grok-stt-1.0`,
`meta/muse-voice-transcribe-1.0`, and `google/gemini-3.5-transcribe` have no
ZDR endpoint. Both Fish Audio Transcribe 1 routes have ZDR endpoints. Explicit
`--model` requests do not fall back; the 404 is reported as-is.

## Speed-First Selection

`--sort speed` (or `AI_TRANSCRIBE_SORT=speed`) reorders the selected preset's
candidates by their benchmark speed factor, fastest first, before credential
filtering and fallback. With `balanced` that moves Voxtral Mini Transcribe
(~74x) ahead of Voxtral Small (~67x) behind MAI-Transcribe 2 (~342x). Note that
OpenRouter's transcription endpoint does not support `:nitro`/throughput
routing preferences, and every STT model in this snapshot has a single
provider, so candidate reordering is the whole mechanism; revisit if
OpenRouter grows multi-provider STT routing.

## Media Pipeline

yt-dlp downloads bestaudio in its native codec (`-x` without `--audio-format`).
ffmpeg prepares canonical chunks for the first accuracy route: OpenRouter can
retain Opus, Vorbis, MP3, or FLAC, while direct OpenAI copying is limited to
AAC and MP3. AAC sources are re-encoded to Opus/Ogg for OpenRouter because
MAI-Transcribe 2, the DeepInfra Voxtral routes, and Qwen3 ASR Flash reject M4A
there. Meta Muse and AssemblyAI accept only WAV through OpenRouter, so their
chunks are 16 kHz mono PCM. A later route that cannot accept a canonical chunk
gets its own cached adaptation—Opus/Ogg or WAV for OpenRouter, AAC/M4A for
OpenAI—without changing timestamp boundaries.

Because stream copy keeps the source bitrate, a 20-minute chunk of ~150 kbps
YouTube Opus can exceed an upstream provider's input limit. Canonical chunks use
the first accuracy route's policy: OpenRouter-first work keeps Opus/Ogg under the
conservative 10 MiB cap, while OpenAI-first work uses its documented 25 MiB
ceiling and AAC/M4A recovery format. The cap applies to the audio stream alone,
so a local video's picture track does not shrink its chunks, and it applies to
re-encoded chunks too: WAV fills 10 MiB in about five minutes, so a WAV route
chunks at that length whether it leads the run or is named with `--also`. Later
fallback and timestamp routes get cached adaptations of the canonical
boundaries. MAI-Transcribe 1.5's opaque media
failures are observed as HTTP 400 or 422, so either status triggers one bounded
Opus/Ogg retry for both MAI models, which share the Azure route; neither the cap
nor recovery format is presented as a published MAI contract.
`--chunk-seconds` remains the upper bound.

Incomplete runs retain downloaded source audio for URL inputs, canonical chunks,
a source/policy/chunk-inventory manifest, and route adaptations under the output
directory's hidden `.retry-media` cache. Inventory hashes reject missing or
truncated chunks. A successful bundle/render removes the cache unless
`--keep-temp-media` is set.

## Runtime Selection

When `--backend auto` is used, the CLI walks the selected preset's ordered
candidate list, skipping models whose provider key is missing, and starts with
the first remaining candidate. If a provider rejects the model for the account
(HTTP 404, including the ZDR/data-policy case above), the CLI retries the run
with the next candidate instead of failing. Other errors, such as auth failures
or rate limits, still fail immediately. It does not silently ignore broken
credential configuration, such as unreadable authinfo files or failing key
commands.

Examples:

```bash
ai-transcribe --preset best URL
ai-transcribe --preset cheap URL
ai-transcribe --preset fast URL
ai-transcribe --backend openai --preset balanced URL
ai-transcribe --backend openai --preset best URL
ai-transcribe --backend openrouter --preset best URL
```

## Bundle Output

The canonical programmatic artifact is `transcript.bundle.json`. It stores the
source metadata, selected config, transcription pass records, raw provider
responses, usage, and canonical transcript tracks. Human-readable files such as
`transcript.md` are deterministic renders and are not embedded in the bundle.

## Capability Table

`ai-transcribe --list-presets` renders the current AA-WER (v2 index), speed,
and price snapshot. This table records the independently verified request fields that
shape CLI routing; it does not turn provider behavior that is merely observed
into a capability guarantee.

| Model | Route | Verified CLI request features | Preset role |
|---|---|---|---|
| `microsoft/mai-transcribe-2` | OpenRouter | One generic language hint; no documented context-field passthrough | First choice for `balanced` and `best`, second for `fast`, third for `cheap` |
| `microsoft/mai-transcribe-1.5` | OpenRouter | One generic language hint; no documented context-field passthrough | Second for `best` |
| `mistralai/voxtral-small-24b-2507-stt` | OpenRouter | One generic language hint | Second for `balanced`, third for `best` |
| `gpt-transcribe` | OpenAI direct | Prompt, repeatable `keywords[]`, repeatable `languages[]`, prompt-guided formatting | Context-aware route; fourth for `balanced` and `best` |
| `mistralai/voxtral-mini-transcribe` | OpenRouter | One generic language hint | Voxtral fallback for `balanced` and `best` |
| `nvidia/parakeet-tdt-0.6b-v3` | OpenRouter | One generic language hint | First choice for `fast`, second for `cheap` |
| `openai/whisper-large-v3-turbo` | OpenRouter | One generic language hint | First choice for `cheap` |
| `gpt-4o-transcribe` | OpenAI direct | Prompt, one language hint, prompt-guided formatting | Fallback after GPT Transcribe for `best` |
| `gpt-4o-mini-transcribe-2025-12-15` | OpenAI direct | Prompt, one language hint, prompt-guided formatting | OpenAI fallback after GPT Transcribe for `balanced`, `cheap`, and `fast` |
| `whisper-1` | OpenAI direct | Prompt, one language hint, segment/word timestamps | Added by `--timestamps segment` and `--timestamps word` |
| `gpt-4o-transcribe-diarize` | OpenAI direct | Speaker diarization; no prompt | Forced by `--diarize` |

Voxtral Small's AA-WER and speed were measured on Mistral's own API; the
OpenRouter route serves the open weights through DeepInfra, so the benchmark is
a strong prior rather than a measurement of this exact route.

Catalog-only routes appear in `--list-presets` with price and ZDR status and
resolve by name for `--model` and `--also`. Gemini 3.5 Transcribe has a 2.6%
AA-WER and ~89x speed factor measured on Google's API. OpenRouter charges
$2/M input tokens and $12/M output tokens; its actual cost depends on token
usage, so the CLI does not estimate cost from audio duration when provider
usage lacks a total. Its OpenRouter endpoint is not ZDR-eligible.

Fish Audio Transcribe 1 Pro costs $6/1000 minutes, is ZDR-eligible, and is not
in the independent AA benchmark. It emits inline speaker and vocal-event
markers, which this CLI retains as transcript text rather than speaker-labelled
segments. The existing `fish-audio/transcribe-1` has the same listed price and
ZDR status, but no verified quality comparison establishes which is preferable.

Select either catalog route explicitly:

```bash
ai-transcribe --backend openrouter --model google/gemini-3.5-transcribe URL
ai-transcribe --backend openrouter --model fish-audio/transcribe-1-pro URL
```

The remaining catalog routes have no comparable AA-WER result:
`x-ai/grok-stt-1.0` and `deepgram/nova-3` fall outside the AA-WER top 20
(above 3.9%), while `meta/muse-voice-transcribe-1.0`,
`mistralai/voxtral-mini-3b-2507`, `qwen/qwen3-asr-1.7b`,
`qwen/qwen3-asr-0.6b`, and
`nvidia/nemotron-3.5-asr-streaming-multilingual-0.6b` are not benchmarked
there. Catalog routes carry only the one generic language hint every
OpenRouter route accepts; provider-advertised features such as timestamps or
diarization have no verified request contract in this CLI.

Evaluated and rejected: `qwen/qwen3-asr-flash` benchmarks at `13.5%` AA-WER on
the English-weighted index — unusable for these presets despite the price.
`google/chirp-3` is priced above Whisper Turbo without a benchmark advantage.

## Sources

- OpenRouter STT model discovery API:
  `https://openrouter.ai/api/v1/models?output_modalities=transcription`
- OpenRouter ZDR endpoint list:
  `https://openrouter.ai/api/v1/endpoints/zdr`
- OpenRouter STT docs:
  `https://openrouter.ai/docs/guides/overview/multimodal/stt`
- OpenRouter model pages:
  `https://openrouter.ai/google/gemini-3.5-transcribe`
  `https://openrouter.ai/fish-audio/transcribe-1-pro`
  `https://openrouter.ai/microsoft/mai-transcribe-2`
  `https://openrouter.ai/microsoft/mai-transcribe-1.5`
  `https://openrouter.ai/mistralai/voxtral-small-24b-2507-stt`
  `https://openrouter.ai/mistralai/voxtral-mini-transcribe`
  `https://openrouter.ai/nvidia/parakeet-tdt-0.6b-v3`
  `https://openrouter.ai/openai/whisper-large-v3-turbo`
  `https://openrouter.ai/openai/gpt-4o-transcribe`
  `https://openrouter.ai/openai/gpt-4o-mini-transcribe`
- Artificial Analysis speech-to-text leaderboard:
  `https://artificialanalysis.ai/speech-to-text/non-streaming`
- OpenAI file-transcription guide:
  `https://developers.openai.com/api/docs/guides/speech-to-text`
- OpenAI model pages:
  `https://developers.openai.com/api/docs/models/gpt-transcribe`
  `https://developers.openai.com/api/docs/models/gpt-4o-transcribe`
  `https://developers.openai.com/api/docs/models/gpt-4o-mini-transcribe`
  `https://developers.openai.com/api/docs/models/whisper-1`
- Artificial Analysis STT leaderboard:
  `https://artificialanalysis.ai/speech-to-text`
