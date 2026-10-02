# STT Presets Snapshot

Snapshot date: 2026-10-02

This document explains the built-in `ai-transcribe` preset choices as of this
date. Speech-to-text pricing, routing, and benchmark results change often; treat
this as a versioned implementation note, not a permanent buying guide.

For install commands, environment setup, local-file usage, timestamp examples,
and LLM-ingest recommendations, see [usage-examples.md](usage-examples.md).

## Presets

`balanced` is the default. It keeps ad hoc transcription costs lower while still
favoring better-than-baseline quality. Use `best` explicitly when the transcript
is important enough to pay for the strongest plain-text model.

MAI-Transcribe 2 leads both `balanced` and `best`: it has the lowest AA-WER of
any listed route, the second-highest speed factor among preset models, and at
$1.67/1000 minutes costs within $1.50 of the cheapest benchmarked route. There
is no cost/quality tradeoff left to make between the two presets at their first
candidate; they differ in their fallbacks.

`balanced` falls back to Voxtral Mini Transcribe 2 at $3/1000 minutes, then to
the OpenAI direct models, GPT Transcribe first.

`best` falls back by benchmark WER: MAI-Transcribe 1.5, OpenAI `gpt-transcribe`,
then the older `gpt-4o-transcribe`.

Neither preset holds a route that, in the route check below, answered with an
empty transcript or one in the wrong language, because a successful response
gives preset fallback nothing to act on. That keeps out Voxtral Small (2.77%), which would otherwise
follow MAI-Transcribe 1.5: without a language hint it returned French speech in
English. Gemini 3.5 Transcribe (2.6%) is held out for the same reason.

`cheap` optimizes cost while keeping general-purpose transcript quality in a
usable range. It prefers OpenRouter-hosted Whisper Large V3 Turbo, then
Parakeet, then MAI-Transcribe 2, whose price is only slightly above Parakeet's.
Whisper Turbo can insert phrases such as "Thank you" or "*clap*" into pauses and
music, a known Whisper failure; prefer `balanced` when that matters.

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
text-output models by this CLI. OpenRouter documents `verbose_json` segment and
word timestamps for some providers, and a `provider.options` passthrough for
provider-specific fields such as keywords and diarization, but this CLI uses
neither. The transcript therefore uses chunk-level timestamp blocks for those
routes. With the default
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
(Azure), Voxtral Mini Transcribe (Mistral's
`mistral/eu` endpoint, $3.30/1000 min rather than $3), Parakeet (Together), and
Whisper Large V3 Turbo (DeepInfra and Groq). ZDR-enforcing workspaces therefore
run every preset unchanged. Among the catalog-only routes, Gemini 3.5
Transcribe, Grok STT, Meta Muse, Qwen3 ASR Flash, and the four OpenRouter routes
of OpenAI models (`openai/gpt-transcribe`, `openai/gpt-4o-transcribe`,
`openai/gpt-4o-mini-transcribe`, `openai/whisper-1`) have no ZDR endpoint; every
other catalog route has one. Explicit `--model` requests do not fall back; the
404 is reported as-is.

## Speed-First Selection

`--sort speed` (or `AI_TRANSCRIBE_SORT=speed`) reorders the selected preset's
candidates by their benchmark speed factor, fastest first, before credential
filtering and fallback. With `balanced` that moves GPT-4o Mini Transcribe
(~50x) ahead of GPT Transcribe (~44x), behind MAI-Transcribe 2 (~374x) and
Voxtral Mini Transcribe (~81x). Note that
OpenRouter's transcription endpoint does not support `:nitro`/throughput
routing preferences, and most STT models have a single provider, so candidate
reordering is the whole mechanism. Whisper Large V3 and V3 Turbo are the
exceptions: OpenRouter balances them across providers by price, and served
every Turbo request at this snapshot from DeepInfra rather than the Groq
endpoint AA measured.

## Media Pipeline

yt-dlp downloads bestaudio in its native codec (`-x` without `--audio-format`).
ffmpeg prepares canonical chunks for the first accuracy route: OpenRouter can
retain Opus, Vorbis, MP3, or FLAC, while direct OpenAI copying is limited to
AAC and MP3. AAC sources are re-encoded to Opus/Ogg for OpenRouter because
MAI-Transcribe 2, the DeepInfra Voxtral routes, and Qwen3 ASR Flash reject M4A
there. Ogg chunks are remuxed after segmenting so they start at zero, because
DeepInfra's Voxtral routes reject segment-muxed Ogg/Opus, which starts at the
codec pre-skip. Meta Muse and AssemblyAI accept only WAV through OpenRouter, so
their chunks are 16 kHz mono PCM. A later route that cannot accept a canonical chunk
gets its own cached adaptation—Opus/Ogg or WAV for OpenRouter, AAC/M4A for
OpenAI—without changing timestamp boundaries.

Because stream copy keeps the source bitrate, a 20-minute chunk of ~150 kbps
YouTube Opus can exceed an upstream provider's input limit. Canonical chunks use
the first accuracy route's policy: OpenRouter-first work keeps Opus/Ogg under the
conservative 10 MiB cap, while OpenAI-first work uses its documented 25 MiB
ceiling and AAC/M4A recovery format. The cap applies to the audio stream alone,
so a local video's picture track does not shrink its chunks, and it applies to
re-encoded chunks too: WAV fills 10 MiB in about five minutes, and AssemblyAI's
smaller 3.5 MiB cap in under two, so a WAV route chunks at that length whether
it leads the run or is named with `--also`. A source too dense to copy within
the cap even at the shortest chunk length, such as 48 kHz stereo WAV for a WAV
route, is re-encoded to the route's safe format, and a route given a chunk it
could copy but that exceeds its cap gets an adaptation instead. Later fallback
and timestamp routes get cached adaptations of the canonical boundaries.
MAI-Transcribe 1.5's opaque media failures are observed as HTTP 400 or 422, so
either status triggers one bounded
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
| `microsoft/mai-transcribe-2` | OpenRouter | One generic language hint; no verified context-field passthrough | First choice for `balanced` and `best`, second for `fast`, third for `cheap` |
| `microsoft/mai-transcribe-1.5` | OpenRouter | One generic language hint; no verified context-field passthrough | Second for `best` |
| `gpt-transcribe` | OpenAI direct | Prompt, repeatable `keywords[]`, repeatable `languages[]`, prompt-guided formatting | Context-aware route; third for `balanced` and `best` |
| `mistralai/voxtral-mini-transcribe` | OpenRouter | One generic language hint | Second for `balanced`, fifth for `best` |
| `nvidia/parakeet-tdt-0.6b-v3` | OpenRouter | One generic language hint | First choice for `fast`, second for `cheap` |
| `openai/whisper-large-v3-turbo` | OpenRouter | One generic language hint | First choice for `cheap` |
| `gpt-4o-transcribe` | OpenAI direct | Prompt, one language hint, prompt-guided formatting | Fourth for `best`, fifth for `balanced` |
| `gpt-4o-mini-transcribe-2025-12-15` | OpenAI direct | Prompt, one language hint, prompt-guided formatting | OpenAI fallback after GPT Transcribe for `balanced`, `cheap`, and `fast` |
| `whisper-1` | OpenAI direct | Prompt, one language hint, segment/word timestamps | Added by `--timestamps segment` and `--timestamps word` |
| `gpt-4o-transcribe-diarize` | OpenAI direct | Speaker diarization; no prompt | Forced by `--diarize` |

Voxtral Mini Transcribe on OpenRouter is `voxtral-mini-transcribe-2602`, the
model AA lists as Voxtral Mini Transcribe 2.

Catalog-only routes appear in `--list-presets` with price and ZDR status and
resolve by name for `--model` and `--also`. Together with the preset routes they
cover every model in OpenRouter's transcription listing at this snapshot.

Gemini 3.5 Transcribe has a 2.6% AA-WER and ~89x speed factor measured on
Google's API. OpenRouter lists $2/M input and $12/M output tokens; at this
snapshot it billed exactly 25 input tokens per audio second and no output
tokens, about $3/1000 minutes, which is the rate the CLI uses when provider
usage lacks a cost. AA's $5/1000 minutes includes output tokens. Its OpenRouter
endpoint is not ZDR-eligible. It stays out of `best` despite its AA rank: in the
route check below it returned an empty transcript for a sung clip and swapped
two sentences in another, and a successful empty response gives preset fallback
nothing to act on.

AssemblyAI Universal-3.5 Pro has a 3.02% AA-WER measured on AssemblyAI's API
and no AA speed figure. At $7.50/1000 minutes it is the most expensive route
after Chirp 3. Through OpenRouter it accepts only WAV and answers 413 above about
3.75 MB, so its chunks are 16 kHz mono PCM capped near two minutes, and naming
it with `--also` caps every model's chunks there too.

OpenRouter serves Voxtral Small 24B and Voxtral Mini 3B as open weights on
DeepInfra. Voxtral Small's 2.77% AA-WER was measured on Mistral's own API;
Voxtral Mini 3B's 3.84% on DeepInfra itself, and at $1/1000 minutes it undercuts
Parakeet. Both stay out of the presets: without a language hint they returned a
French recording in English, which MAI-Transcribe 2 and Voxtral Mini Transcribe
2 transcribed in French. With `--language fr` both transcribed it correctly, so
they suit runs that name the language.

The OpenRouter routes of OpenAI models (`openai/gpt-transcribe`,
`openai/gpt-4o-transcribe`, `openai/gpt-4o-mini-transcribe`, `openai/whisper-1`)
are distinct from the OpenAI-direct entries of the same models: OpenRouter
ignores prompts and documents no keyword field, so they carry only one language
hint, and none is ZDR-eligible. Use them when only an OpenRouter key is
configured. The 4o pair is token-billed; observed cost was about $3 and $1.50
per 1000 minutes on short speech clips.

Fish Audio Transcribe 1 Pro costs $6/1000 minutes, is ZDR-eligible, and is not
in the independent AA benchmark. It emits inline speaker and vocal-event
markers, which this CLI retains as transcript text rather than speaker-labelled
segments. `fish-audio/transcribe-1` has the same listed price and ZDR status,
but no verified quality comparison establishes which is preferable.

AA measures several catalog routes on their own provider's API: Grok STT 1.0 as
Grok Voice Transcribe 1.0 (4.03%; version 2.0 is not on OpenRouter), Deepgram
Nova-3 (5.18%, the fastest listed route at ~570x), Chirp 3 (4.32% at
$16/1000 minutes), and Qwen3 ASR Flash (5.8%). Whisper Large V3 ranges from 4.07%
to 10.06% across the hosts AA measured, none of them OpenRouter's. Meta Muse,
both Fish Audio routes, the two small Qwen3 ASR models, and Nemotron 3.5 ASR
have no AA-WER. Catalog routes carry only the one generic language hint every
OpenRouter route accepts.

Select a catalog route explicitly:

```bash
ai-transcribe --backend openrouter --model assemblyai/universal-3-5-pro URL
ai-transcribe --backend openrouter --model fish-audio/transcribe-1-pro URL
```

## Route Check (2026-10-02)

Every OpenRouter transcription route ran through this CLI over the same eight
short-form social videos: about four minutes of audio, mostly English with one
Brazilian Portuguese clip, mixing speech, singing, and music. Without reference
transcripts this checks that each route works and how far it strays from the
others, not word error rate; the AA index remains the accuracy source.

- Media contracts. MAI-Transcribe 2, both DeepInfra Voxtral routes, and Qwen3
  ASR Flash reject M4A; Meta Muse and AssemblyAI accept only WAV; DeepInfra
  Voxtral rejects segment-muxed Ogg. The media pipeline above accounts for
  each, after which every route answered every clip successfully.
- Translation. Without a language hint, both DeepInfra Voxtral routes, Small
  and Mini 3B, answered a French recording in English; with `fr` as the hint
  they transcribed it in French, and both kept a Portuguese clip in
  Portuguese. Voxtral Small also timed out (HTTP 504 after 180 seconds) on a
  minute that runs from that French clip into English speech.
- Empty or truncated output. Chirp 3 returned empty text for seven of eight
  clips while OpenRouter billed zero seconds. Deepgram Nova-3 returned nothing
  for the Portuguese clip, Gemini 3.5 Transcribe nothing for a sung clip, and
  the OpenRouter route of GPT-4o Transcribe and Fish Audio Transcribe 1 each cut
  one clip to a sentence or two.
- Inserted text. Whisper Large V3 and V3 Turbo added "Thank you", "Bye", and
  sound labels in pauses and music.
- Agreement. MAI-Transcribe 1.5 and 2, GPT Transcribe, Voxtral Small, Grok STT,
  and AssemblyAI Universal-3.5 Pro stayed closest to the consensus of all
  routes; Fish Audio Transcribe 1, Nemotron 3.5 ASR, and Chirp 3 strayed
  furthest.
- Billing. Provider-reported costs closely matched the account's balance change.
  OpenRouter's `openai/gpt-transcribe` rounds each request up to whole
  seconds.

## Sources

- OpenRouter STT model discovery API:
  `https://openrouter.ai/api/v1/models?output_modalities=transcription`
- OpenRouter ZDR endpoint list:
  `https://openrouter.ai/api/v1/endpoints/zdr`
- OpenRouter STT docs:
  `https://openrouter.ai/docs/guides/overview/multimodal/stt`
- OpenRouter per-model endpoint lists, which name each provider's upstream model:
  `https://openrouter.ai/api/v1/models/<author>/<slug>/endpoints`
- OpenRouter model pages:
  `https://openrouter.ai/assemblyai/universal-3-5-pro`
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
