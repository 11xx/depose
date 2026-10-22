# OpenRouter transcription roster

Observation date: 2026-10-21. The public transcription catalog contains 28
routes. Explicit `--model` and `--also` selections include the following
catalog-only candidates; automatic presets and designated use cases have
independent membership.

| Model | Global USD/1,000 min | Catalog budget rate | AA-WER | AA speed |
|---|---:|---:|---:|---:|
| `mistralai/voxtral-mini-transcribe-3-0` | 3.50 | 3.85 | 2.2% | 72.4x |
| `mistralai/voxtral-small-transcribe-3-0` | 4.00 | 4.40 | 2.1% | 67.8x |
| `assemblyai/universal-3-6-pro` | 5.00 base | 5.00 | unavailable | unavailable |

Prices come from the [OpenRouter catalog](https://openrouter.ai/api/v1/models?output_modalities=transcription)
and each model's endpoint listing. Mistral's regional endpoints charge about 10%
more than its global endpoints; the comparable catalog rate and budget estimate
use the higher listed rate. Provider-reported charges remain separate from
estimates. AssemblyAI's prompted tariff is separate; this adapter does not
enable that setting. All three have ZDR-listed endpoints, which does not pin
a particular endpoint for an individual request.

[Artificial Analysis](https://artificialanalysis.ai/speech-to-text/non-streaming)
measures Mistral's direct API. Its accuracy and speed figures are not measurements
of the OpenRouter path. Media acceptance, quality and native timing are unprobed
for these routes in ai-transcribe. Mistral uses conservative mono WAV uploads;
AssemblyAI retains the conservative 3.5 MiB WAV policy. Those policies are not
claims about the providers' maximum accepted duration or format set.

The Mistral model pages advertise timestamps, speaker diarization and vocabulary
biasing. AssemblyAI advertises word timing, free-text prompting and keyterms.
Feature discovery records these as `documented`, unavailable to feature requests
until the transport mapping, exact response shape, supplier identity and tariff
are qualified. OpenRouter's Mistral endpoint metadata says
`supports_diarization=false` despite its model-page description. A successful
model listing cannot resolve that discrepancy or establish working speaker
output. Plain requests retain chunk timing; existing local alignment can supply
a separate timing contribution where eligible.

```bash
ai-transcribe --model openrouter:mistralai/voxtral-mini-transcribe-3-0 /path/to/audio.wav
ai-transcribe --model openrouter:mistralai/voxtral-small-transcribe-3-0 /path/to/audio.wav
ai-transcribe --model openrouter:assemblyai/universal-3-6-pro /path/to/audio.wav
ai-transcribe features --model openrouter:mistralai/voxtral-small-transcribe-3-0
```

Primary model references:

- [Voxtral Mini Transcribe 3](https://openrouter.ai/mistralai/voxtral-mini-transcribe-3-0)
- [Voxtral Small Transcribe 3](https://openrouter.ai/mistralai/voxtral-small-transcribe-3-0)
- [Universal-3.6 Pro](https://openrouter.ai/assemblyai/universal-3-6-pro)
