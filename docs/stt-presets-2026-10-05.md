# Cloud catalog snapshot

Snapshot date: 2026-10-05

The cloud catalog retains dated route contracts, prices and observations.
Provider jobs use verified local assets first unless a backend or exact model
restricts selection. Cloud membership does not authorize expenditure: every
dispatch requires an eligible route and verifiable price within the shared
job ceiling. Local qualification and cloud catalog observations are separate.

## Cloud preset order

| Preset | Candidate order |
|---|---|
| `balanced` | `openrouter:microsoft/mai-transcribe-2` → `openrouter:mistralai/voxtral-mini-transcribe` → `openai:gpt-transcribe` → `openai:gpt-4o-mini-transcribe-2025-12-15` → `openai:gpt-4o-transcribe` |
| `best` | `openrouter:microsoft/mai-transcribe-2` → `openrouter:microsoft/mai-transcribe-1.5` → `openai:gpt-transcribe` → `openai:gpt-4o-transcribe` → `openrouter:mistralai/voxtral-mini-transcribe` → `openai:gpt-4o-mini-transcribe-2025-12-15` |
| `cheap` | `openrouter:openai/whisper-large-v3-turbo` → `openrouter:nvidia/parakeet-tdt-0.6b-v3` → `openrouter:microsoft/mai-transcribe-2` → `openai:gpt-4o-mini-transcribe-2025-12-15` |
| `fast` | `openrouter:nvidia/parakeet-tdt-0.6b-v3` → `openrouter:microsoft/mai-transcribe-2` → `openai:gpt-4o-mini-transcribe-2025-12-15` |

`balanced` is the default cloud preset. `--backend` filters membership;
`--sort speed` reorders candidates while preserving local-first priority, and
`--for` selects one designated model as an explicit route. Capability
requirements filter presets. Explicit routes refuse unsupported options and have
no substitution. A successful empty result does not activate fallback.

## Route contracts and prices

Rates below are the catalog's comparable USD per 1000 audio minutes.
Token-priced routes use dated observed duration estimates where available.
An absent comparable rate produces `cost-unverifiable`. Timing is declared
native only where the adapter implements it; plain routes project chunk
intervals. These declarations do not certify transcription accuracy.

The 2026-10-05 OpenRouter roster supplies aggregator prices. MAI-Transcribe-2's
promotional $0.10/audio hour is about $1.666667/1000 minutes. Qwen3-ASR 0.6B,
Whisper Large V3 Turbo and Nemotron 3.5 cost $0.00000333/audio second, or
$0.1998/1000 minutes. OpenRouter AssemblyAI stays $7.50/1000 minutes;
AssemblyAI's direct $0.21/hour is a separate tariff. Gemini's $2/$12 per million
input/output tokens is distinct from its retained 2026-10-02 duration estimate.
Each candidate retains its price observation date and sources independently of
the catalog snapshot date. Promotions, provider choice and token usage can
change the charge; every request retains reported billing separately.

| Backend/model | USD/1000 min | Prompt | Keywords | Languages/request | Timing | Safe media |
|---|---:|---|---|---|---|---|
| `openai:gpt-4o-mini-transcribe-2025-12-15` | 3 | yes | no | 1 | chunk-only | m4a |
| `openai:gpt-4o-transcribe` | 6 | yes | no | 1 | chunk-only | m4a |
| `openai:gpt-4o-transcribe-diarize` | unverifiable | no | no | 0 | speaker segments | m4a |
| `openai:gpt-transcribe` | 4.5 | yes | yes | multiple | chunk-only | m4a |
| `openai:whisper-1` | 6 | yes | no | 1 | segment + word | m4a |
| `openrouter:assemblyai/universal-3-5-pro` | 7.5 | no | no | 1 | chunk-only | wav |
| `openrouter:deepgram/nova-3` | 4.3 | no | no | 1 | chunk-only | ogg |
| `openrouter:fish-audio/transcribe-1` | 6 | no | no | 1 | chunk-only | ogg |
| `openrouter:fish-audio/transcribe-1-pro` | 6 | no | no | 1 | chunk-only | ogg |
| `openrouter:google/chirp-3` | 16 | no | no | 1 | chunk-only | ogg |
| `openrouter:google/gemini-3.5-transcribe` | 3 | no | no | 1 | chunk-only | ogg |
| `openrouter:meta/muse-voice-transcribe-1.0` | 3 | no | no | 1 | chunk-only | wav |
| `openrouter:microsoft/mai-transcribe-1.5` | 6 | no | no | 1 | chunk-only | ogg |
| `openrouter:microsoft/mai-transcribe-2` | 1.666667 | no | no | 1 | qualified segment/word | ogg |
| `openrouter:mistralai/voxtral-mini-3b-2507` | 1 | no | no | 1 | chunk-only | ogg |
| `openrouter:mistralai/voxtral-mini-transcribe` | 3 | no | no | 1 | chunk-only | ogg |
| `openrouter:mistralai/voxtral-small-24b-2507-stt` | 3 | no | no | 1 | chunk-only | ogg |
| `openrouter:nvidia/nemotron-3.5-asr-streaming-multilingual-0.6b` | 0.1998 | no | no | 1 | chunk-only | ogg |
| `openrouter:nvidia/parakeet-tdt-0.6b-v3` | 1.5 | no | no | 1 | chunk-only | ogg |
| `openrouter:openai/gpt-4o-mini-transcribe` | 1.5 | no | no | 1 | chunk-only | ogg |
| `openrouter:openai/gpt-4o-transcribe` | 3 | no | no | 1 | chunk-only | ogg |
| `openrouter:openai/gpt-transcribe` | 4.5 | no | no | 1 | chunk-only | ogg |
| `openrouter:openai/whisper-1` | 6 | no | no | 1 | chunk-only | ogg |
| `openrouter:openai/whisper-large-v3` | 0.45 | no | no | 1 | chunk-only | ogg |
| `openrouter:openai/whisper-large-v3-turbo` | 0.1998 | no | no | 1 | chunk-only | ogg |
| `openrouter:qwen/qwen3-asr-0.6b` | 0.1998 | no | no | 1 | chunk-only | ogg |
| `openrouter:qwen/qwen3-asr-1.7b` | 0.45 | no | no | 1 | chunk-only | ogg |
| `openrouter:qwen/qwen3-asr-flash-2026-02-10` | 2.1 | no | no | 1 | chunk-only | ogg |
| `openrouter:x-ai/grok-stt-1.0` | 1.666667 | no | no | 1 | chunk-only | ogg |

OpenRouter payloads use `input_audio`, temperature zero and at most one
language hint. Provider-specific prompt, keyword and diarization fields are
not declared by these routes except MAI-Transcribe-2's Azure diarization option.
Direct OpenAI GPT Transcribe uses `languages[]`
and `keywords[]`; other direct routes accept only their declared fields.

OpenRouter `verbose_json` requests require an individual model/provider timing
qualification in the catalog, including observed identities, granularities,
date and sanitized fixture digest. MAI-Transcribe-2's qualification identifies
`microsoft/mai-transcribe-2-20260903` from Azure through the generation lookup.
Missing or invalid word timing retains independently
valid segment timing with a reason; invalid segment timing retains chunk-only
text. Unsolicited timing on an unqualified route stays chunk-only, with
provider span metadata for [regrouped speaker turns](cloud-text.md). [Cloud execution](evidence-provider.md#cloud-execution) defines
validation and projection rules.

## Timing qualification observations

MAI-Transcribe-2 has a 2026-10-05 qualification refusal: one 5.319875-second clip
generated locally with `espeak-ng` requested `verbose_json`, segment and word
granularities and intended provider `azure`. HTTP 429 returned no timing or
reported provider/model. The catalog references a sanitized response fixture
and its digest; that observation supplies no timing qualification. Estimated request cost was
$0.0001477743; billed cost was not reported. The refusal was not retried.

The 2026-10-06 observation returned HTTP 200 for an 8.31-second synthetic clip
generated locally with `espeak-ng -v en-us -s 150`, encoded as Ogg/Opus,
16 kHz mono. The request used `microsoft/mai-transcribe-2`, intended provider
`azure`, `verbose_json`, segment and word granularities, language `en`, temperature
zero and `provider.options.azure.diarization.enabled: true`. Its exact text,
one segment and 18 speaker-attributed words pass the production structured-timing
validators offline. The generation lookup reports model
`microsoft/mai-transcribe-2-20260903`, provider `Azure`, API type `stt` and total
cost $0.00025. The transcription body contains no provider/model identity.

The sanitized live response and the lookup's identity, API type and cost are in
[`mai-qualification-2026-10-06.json`](../tests/fixtures/cloud/mai-qualification-2026-10-06.json),
SHA-256 `46e40a632f98934a47722141b31a89433eb9f03def75267ae171d3af8af80a66`.
Account, request and generation identifiers are omitted. Other structured
adapter fixtures are synthetic offline examples, rather than live qualifications.

An offline replay of retained real-speech HTTP 200 responses uses the production
`normalize` validator with that qualification identity and each request's retained
chunk input bounds. Segment checks use the same production `_units` validator,
independent of words. Counts describe response payload validity, not accuracy or
the availability of runtime lookup identity:

| Retained evidence | Responses | Word pass / fail | Segment pass / fail | Failure reasons |
|---|---:|---:|---:|---|
| Short real-speech recording | 19 | 19 / 0 | 19 / 0 | none |
| Long real-speech recording | 50 | 48 / 2 | 50 / 0 | `nonmonotonic-words` in two responses |
| Total | 69 | 67 / 2 | 69 / 0 | both word failures retain valid segments |

The word pass rate is 97.1%; the segment pass rate is 100%. These observations
support both granularities with per-response validation. Both observed word-timing
failures step backwards by less than 0.3 seconds about 29.9 seconds into a chunk,
suggesting a likely provider-side seam. Validation catches structural errors; it
cannot detect plausible but shifted times. Eleven HTTP 429 attempts
in the first run and one in the second supply no timing and are excluded from
the payload denominator. Eighteen successful responses in the first run retain
matching generation-lookup identity; one has no confirmed identity. The second
run has no retained lookup identity. Payload replay cannot qualify those individual
executions retroactively. Production accepts timing only after a matching lookup;
missing lookup or a substituted dated model retains text and uses local alignment
for a word request. Word validation failures preserve valid segment timing and
also use alignment when words are requested.

OpenAI direct `whisper-1` supplies native word and segment timing. OpenAI
announced its API shutdown on 2026-08-26 for 2027-02-26. Whisper-1 roster entries
retain the announcement and source; listing and resolution include a warning.
OpenRouter availability follows its upstream providers, so an OpenAI service
announcement does not establish an aggregator shutdown date.

Segment timing requirements select routes with native segment timing. Word
timing requirements select routes with native word timing, including qualified
OpenRouter routes such as MAI-Transcribe-2, and also admit cloud routes without
it when verified Qwen3 assets can supply a separate alignment pass.
Diarization requires a declared speaker-capable route and a verifiable price.

## Media and evidence

Acquisition selects original audio, preferring native Opus. Preparation
retains that audio or an attributed Opus transcode, then decodes it to one
reference clock. A fixed full-duration map and padded base plan are shared
by every route in a job. Each cloud transport uses its declared safe codec
and upload cap, retaining encodings and recorded child intervals when
subdivision is necessary. Other passes keep the same base plan.

Requested and reported models, raw requests/responses, dated price evidence
and projections are retained in the evidence bundle. Markdown and segment
JSONL are recorded conversions. [Everyday usage](usage-examples.md) covers
credentials, cost controls, reuse and `--also`; the [provider contract](evidence-provider.md)
describes artifacts and recovery.

## Route Check (2026-10-02)

The cloud catalog includes observations from transcription routes over eight
short-form social videos: about four minutes of audio, mostly English with one
Brazilian Portuguese clip, mixing speech, singing, and music. Without reference
transcripts this checks that each route works and how far it strays from the
others, not word error rate; the AA index remains the accuracy source.

- Media contracts. MAI-Transcribe 2, both DeepInfra Voxtral routes, and Qwen3
  ASR Flash reject M4A; Meta Muse and AssemblyAI accept only WAV; DeepInfra
  Voxtral rejects segment-muxed Ogg. The declared per-route safe encodings account for these restrictions.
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

## Catalog sources

- [OpenRouter transcription listing](https://openrouter.ai/api/v1/models?output_modalities=transcription)
- [OpenRouter speech-to-text contracts](https://openrouter.ai/docs/guides/overview/multimodal/stt)
- [OpenRouter ZDR endpoints](https://openrouter.ai/api/v1/endpoints/zdr)
- [Artificial Analysis speech-to-text measurements](https://artificialanalysis.ai/speech-to-text)
- [OpenAI transcription contracts](https://developers.openai.com/api/docs/guides/speech-to-text)
- [OpenAI pricing](https://developers.openai.com/api/docs/pricing)
- [OpenAI Whisper pricing](https://developers.openai.com/api/docs/models/whisper-1)
- [OpenAI shutdown announcements](https://developers.openai.com/api/docs/deprecations)
- [Microsoft MAI-Transcribe-2 pricing](https://microsoft.ai/models/mai-transcribe-2/)
