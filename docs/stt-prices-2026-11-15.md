# Catalog prices

The public tariffs and OpenAI's published duration estimates were read on
2026-11-15. Three OpenRouter duration estimates use billing observations from
2026-10-02. The public OpenRouter transcription catalog lists the same 31 routes as the
[2026-11-10 roster](stt-roster-2026-11-10.md), in a byte-identical response.

## Standard rate and promotion

A row's price is its standard rate: the rate routes are ranked and listed by. A
promotion is a lower rate with a last day. A cost estimate and the cost ceiling
use the promotional rate through that day and the standard rate from the day
after; a promotion never changes where a route is listed.

MAI-Transcribe 2 is the one row with a promotion.

| Rate | USD per audio hour | USD/1,000 min | Applies |
|---|---:|---:|---|
| Standard | 0.36 | 6.00 | from 2027-01-01 |
| Introductory | 0.10 | 1.67 | through 2026-12-31 |

Microsoft's Foundry notebook states both rates per hour of audio, and its launch
post gives the promotion's last day. Both rates were observed on 2026-11-15. At the standard
rate MAI-Transcribe 2 costs the same as MAI-Transcribe 1.5, and one hour of
audio costs $0.36 against the default $0.20 job ceiling, where the introductory
rate costs $0.10.

## Rates that differ from the previous observation

| Route | USD/1,000 min before | USD/1,000 min | Reason |
|---|---:|---:|---|
| `openrouter:microsoft/mai-transcribe-2` | 1.67 | 6.00, 1.67 through 2026-12-31 | the introductory rate was recorded as the price |
| `openrouter:assemblyai/universal-3-5-pro` | 7.50 | 5.00 | the listed rate |
| `openrouter:openai/whisper-large-v3` | 0.45 | 1.85 | highest of DeepInfra 0.45, Together 1.50, Groq 1.85 |
| `openrouter:openai/whisper-large-v3-turbo` | 0.20 | 0.67 | highest of DeepInfra 0.20, Prime Intellect 0.67, Groq 0.67 |
| `openrouter:mistralai/voxtral-mini-transcribe` | 3.00 | 3.30 | highest of Mistral 3.00, Mistral EU 3.30 |

Where OpenRouter lists several endpoints for a model the catalog rate is the
highest, since a request is not pinned to an endpoint. Every other rate is
unchanged. OpenRouter lists most rates per audio second, rounded; the catalog
converts the listed figure to USD per 1,000 minutes and rounds upward to the
next micro-dollar when needed. For example, a listed $0.0000716666666667 per
audio second is held as $4.300001 per 1,000 minutes. Duration estimates are
rounded upward as needed for the cost ceiling.

## Rates per 1,000 minutes

| Route | Standard rate | Endpoints |
|---|---:|---|
| `openai:gpt-transcribe` | 4.50 | |
| `openai:gpt-4o-transcribe` | 6.00 | OpenAI's per-minute estimate; billed per token |
| `openai:gpt-4o-mini-transcribe-2025-12-15` | 3.00 | OpenAI's per-minute estimate; billed per token |
| `openai:whisper-1` | 6.00 | |
| `openrouter:nvidia/nemotron-3.5-asr-streaming-multilingual-0.6b` | 0.20 | DeepInfra |
| `openrouter:qwen/qwen3-asr-0.6b` | 0.20 | Prime Intellect, DeepInfra |
| `openrouter:qwen/qwen3-asr-1.7b` | 0.45 | Prime Intellect, DeepInfra |
| `openrouter:openai/whisper-large-v3-turbo` | 0.67 | DeepInfra 0.20; Prime Intellect, Groq 0.67 |
| `openrouter:mistralai/voxtral-mini-3b-2507` | 1.00 | DeepInfra |
| `openrouter:moondream/parakeet-ultra` | 1.00 | Prime Intellect |
| `openrouter:nvidia/parakeet-tdt-0.6b-v3` | 1.50 | Prime Intellect 1.00; Together 1.50 |
| `openrouter:openai/gpt-4o-mini-transcribe` | 1.50 | billed per token |
| `openrouter:x-ai/grok-stt-1.0` | 1.67 | xAI |
| `openrouter:x-ai/grok-stt-2.0` | 1.67 | xAI |
| `openrouter:openai/whisper-large-v3` | 1.85 | DeepInfra 0.45; Together 1.50; Groq 1.85 |
| `openrouter:nvidia/nemotron-3.5-transcribe` | 2.00 | Prime Intellect 1.00; DeepInfra 2.00 |
| `openrouter:google/gemini-3.5-transcribe` | 3.00 | billed per token |
| `openrouter:meta/muse-voice-transcribe-1.0` | 3.00 | Meta |
| `openrouter:mistralai/voxtral-small-24b-2507-stt` | 3.00 | DeepInfra |
| `openrouter:openai/gpt-4o-transcribe` | 3.00 | billed per token |
| `openrouter:mistralai/voxtral-mini-transcribe` | 3.30 | Mistral 3.00; Mistral EU 3.30 |
| `openrouter:elevenlabs/scribe-v2` | 3.67 | ElevenLabs |
| `openrouter:elevenlabs/scribe-v2-medical` | 3.67 | ElevenLabs |
| `openrouter:mistralai/voxtral-mini-transcribe-3-0` | 3.85 | Mistral 3.50; Mistral US, EU 3.85 |
| `openrouter:deepgram/nova-3` | 4.30 | Deepgram |
| `openrouter:mistralai/voxtral-small-transcribe-3-0` | 4.40 | Mistral 4.00; Mistral US, EU 4.40 |
| `openrouter:openai/gpt-transcribe` | 4.50 | OpenAI |
| `openrouter:assemblyai/universal-3-5-pro` | 5.00 | AssemblyAI |
| `openrouter:assemblyai/universal-3-6-pro` | 5.00 | AssemblyAI |
| `openrouter:fish-audio/transcribe-1` | 6.00 | Fish Audio |
| `openrouter:fish-audio/transcribe-1-pro` | 6.00 | Fish Audio |
| `openrouter:microsoft/mai-transcribe-1.5` | 6.00 | Azure |
| `openrouter:microsoft/mai-transcribe-2` | 6.00 | Azure; 1.67 through 2026-12-31 |
| `openrouter:openai/whisper-1` | 6.00 | OpenAI |
| `openrouter:google/chirp-3` | 16.00 | Google Vertex |

The three token-billed OpenRouter rows list $2/$12 (Gemini 3.5 Transcribe),
$2.50/$10 (GPT-4o Transcribe) and $1.25/$5 (GPT-4o Mini Transcribe) per million
input and output tokens on 2026-11-15. Their per-minute rates come from
requests billed on 2026-10-02 at those token rates. The age limit for those
estimates counts from 2026-10-02.

ZDR eligibility, benchmark figures and feature observations keep their earlier
dates; this observation covers prices alone.

## Age limit

A price is usable for 90 days after its observation unless
`--price-max-age-days` says otherwise. The prices read on this date are usable
through 2027-02-13, subject to the promotion ending on 2026-12-31.
The three billing-derived estimates are usable through 2026-12-31.
A route past its limit is refused as `cost-unverifiable` with the route and
its observation date.

Primary references:

- [OpenRouter transcription catalog](https://openrouter.ai/api/v1/models?output_modalities=transcription)
  and each model's endpoint listing, `https://openrouter.ai/api/v1/models/<id>/endpoints`
- [OpenAI API pricing](https://developers.openai.com/api/docs/pricing)
- MAI-Transcribe 2 [model page](https://microsoft.ai/models/mai-transcribe-2/),
  [launch post](https://techcommunity.microsoft.com/blog/azure-ai-foundry-blog/mai-transcribe-2-highest-quality-transcription-at-the-fastest-speed-and-lowest-c/4550972)
  and [Foundry notebook](https://github.com/microsoft-foundry/model-releases/blob/main/4-models/mai-transcribe-2/mai-transcribe-2.ipynb)
