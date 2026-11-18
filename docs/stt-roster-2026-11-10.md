# OpenRouter transcription roster

Observation date: 2026-11-10. The public transcription catalog contains 31
routes, three more than the [2026-10-21 roster](stt-roster-2026-10-21.md).
Explicit `--model` and `--also` selections include the following catalog-only
candidates; automatic presets and designated use cases have independent
membership.

| Model | USD/1,000 min by endpoint | Catalog budget rate | AA-WER | AA speed | ZDR endpoint |
|---|---:|---:|---:|---:|---|
| `x-ai/grok-stt-2.0` | 1.67 | 1.67 | 2.3% | 196.4x | no |
| `nvidia/nemotron-3.5-transcribe` | 1.00, 2.00 | 2.00 | 3.4% | 63.9x | yes |
| `moondream/parakeet-ultra` | 1.00 | 1.00 | unavailable | unavailable | yes |

Prices come from the [OpenRouter catalog](https://openrouter.ai/api/v1/models?output_modalities=transcription)
and each model's endpoint listing. Nemotron 3.5 Transcribe has two endpoints,
Prime Intellect at $1.00 and DeepInfra at $1.998; the comparable catalog rate
and budget estimate use the higher. Provider-reported charges remain separate
from estimates. A ZDR-listed endpoint does not pin a particular endpoint for an
individual request.

[Artificial Analysis](https://artificialanalysis.ai/speech-to-text/non-streaming)
figures are AA-WER v2 (AA-AgentTalk 50%, VoxPopuli-Cleaned-AA 25%,
Earnings22-Cleaned-AA 25%) and its median speed factor, measured on each
provider's own API: xAI for Grok STT 2.0, listed there as Grok Voice Transcribe
2.0, and DeepInfra for Nemotron 3.5 Transcribe. They are not measurements of
the OpenRouter path, and Prime Intellect's Nemotron endpoint is unmeasured.

Parakeet Ultra has no Artificial Analysis result. Its publisher reports a 5.80%
mean WER on the seven English Open ASR Leaderboard sets against 6.26% for
Parakeet TDT 0.6B v3, the model it post-trains, and 9.55% against 11.62% on
FLEURS in the 25 European languages both support. NVIDIA reports a 4.71% mean
WER for Nemotron 3.5 Transcribe on nine Open ASR Leaderboard sets. Both are
vendor figures on a different benchmark and do not rank against AA-WER.

Media acceptance, quality and native timing are unprobed for these routes in
ai-transcribe. All three use conservative mono WAV uploads, which is not a claim
about the providers' accepted formats or durations.

The Grok STT 2.0 model page advertises word timestamps and speaker diarization,
Nemotron 3.5 Transcribe speaker attribution and prompt-guided vocabulary and
style, and Parakeet Ultra segment and word timestamps. Feature discovery records
these as `documented`, unavailable to feature requests until the transport
mapping, exact response shape, supplier identity and tariff are qualified.
OpenRouter's endpoint metadata says `supports_diarization=false` for all three,
which a model listing cannot reconcile with the page descriptions. Plain
requests retain chunk timing; existing local alignment can supply a separate
timing contribution where eligible.

```bash
ai-transcribe --model openrouter:x-ai/grok-stt-2.0 /path/to/audio.wav
ai-transcribe --model openrouter:nvidia/nemotron-3.5-transcribe /path/to/audio.wav
ai-transcribe --model openrouter:moondream/parakeet-ultra /path/to/audio.wav
ai-transcribe features --model openrouter:x-ai/grok-stt-2.0
```

## Standing against MAI-Transcribe 2

The eight lowest AA-WER entries of the non-streaming index on this date:

| Artificial Analysis entry | AA-WER | Speed | USD/1,000 min | Route |
|---|---:|---:|---:|---|
| Fun-Realtime-ASR-preview | 1.7% | 21.1x | 2.82 | none; Alibaba Cloud only |
| MAI-Transcribe-2 | 2.0% | 309.6x | 1.67 | `openrouter:microsoft/mai-transcribe-2` |
| Voxtral Small Transcribe 3 | 2.1% | 66.0x | 4.00 | `openrouter:mistralai/voxtral-small-transcribe-3-0` |
| Scribe v2 | 2.2% | 75.6x | 3.67 | `openrouter:elevenlabs/scribe-v2` |
| Voxtral Mini Transcribe 3 | 2.2% | 77.6x | 3.50 | `openrouter:mistralai/voxtral-mini-transcribe-3-0` |
| Grok Voice Transcribe 2.0 | 2.3% | 196.4x | 1.67 | `openrouter:x-ai/grok-stt-2.0` |
| StepAudio 3 ASR | 2.5% | 64.0x | 6.67 | none |
| Gemini 3.5 Transcribe | 2.6% | 93.9x | 5.00 | `openrouter:google/gemini-3.5-transcribe` |

No route in the catalog has a lower AA-WER than MAI-Transcribe 2, and no route
under 3% is faster. The one entry ahead of it on accuracy, a preview model, has
no route here and runs at a fifteenth of its speed.

MAI-Transcribe 2's $0.10 per audio hour is an introductory price. Microsoft's
launch post holds it through 2026-12-31, and its Foundry release notes give the
standard price as $0.36 per hour, $6.00 per 1,000 minutes. At the introductory
price no route under 3% is cheaper and Grok STT 2.0 alone matches it. At the
standard price every other catalog route under 3% costs the same or less: Grok
STT 2.0 at $1.67, Voxtral Mini Transcribe 3 at $3.50, Scribe v2 at $3.67 and
Voxtral Small Transcribe 3 at $4.00 per 1,000 minutes among them.

ElevenLabs released Scribe v3 on its own API on this date, as `scribe_v3`. It
has no OpenRouter route and no Artificial Analysis result. ElevenLabs reports
27% fewer word errors than Scribe v2 on FLEURS across 102 languages (16.94% to
12.38%, averaged per language, which it says is not comparable with corpus-level
figures) and 23% fewer in English. That is a vendor claim on a different
benchmark; it places Scribe v3 neither above nor below MAI-Transcribe 2.

## Preset fit

Presets and `--for` designations keep their 2026-10-21 membership. A preset
admits a route only after a probe of each media container and of unhinted
non-English speech, and none of the three has been probed.

- **Grok STT 2.0** is the nearest route to MAI-Transcribe 2 on accuracy, speed
  and price together, which makes it the candidate fallback behind it in `cheap`
  and `fast`. It has no ZDR-listed endpoint.
- **Nemotron 3.5 Transcribe** sits behind the first three `best` members on
  AA-WER: MAI-Transcribe 2, Scribe v2 and GPT Transcribe (3.3%). Its
  prompt-guided vocabulary is the one advertised way to give hints to a route
  in this price range, and it is unqualified.
- **Parakeet Ultra** would replace Parakeet TDT 0.6B v3, first in `fast` and
  second in `cheap`, if its publisher's figures hold: the same architecture and
  languages at the lowest Parakeet TDT rate. One provider serves it and no
  independent measurement exists.

## Parakeet TDT 0.6B v3 on this date

Parakeet TDT 0.6B v3 has a Prime Intellect endpoint at $1.00/1,000 minutes
beside Together's $1.50; its budget estimate uses the higher rate. Artificial
Analysis measures it on Together at 4.5% AA-WER and 655.5x, the fastest
measured route in the catalog.

Primary references:

- [Grok STT 2.0](https://openrouter.ai/x-ai/grok-stt-2.0)
- [Nemotron 3.5 Transcribe](https://openrouter.ai/nvidia/nemotron-3.5-transcribe)
  and its [model card](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B)
- [Parakeet Ultra](https://openrouter.ai/moondream/parakeet-ultra)
  and its [model card](https://huggingface.co/moondream/parakeet-ultra)
- MAI-Transcribe 2 pricing: [model page](https://microsoft.ai/models/mai-transcribe-2/),
  [launch post](https://techcommunity.microsoft.com/blog/azure-ai-foundry-blog/mai-transcribe-2-highest-quality-transcription-at-the-fastest-speed-and-lowest-c/4550972)
  and [Foundry notebook](https://github.com/microsoft-foundry/model-releases/blob/main/4-models/mai-transcribe-2/mai-transcribe-2.ipynb)
- [Scribe v3 announcement](https://elevenlabs.io/blog/scribe-v3) and
  [model reference](https://elevenlabs.io/docs/overview/models)
