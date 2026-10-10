# Scribe route benchmarks and catalog observations

Observation date: 2026-10-10.

The [OpenRouter transcription catalog](https://openrouter.ai/api/v1/models?output_modalities=transcription)
contains 25 routes. Scribe v2 and Scribe v2 Medical are its two newest additions;
Gemini 3.5 Transcribe and Fish Transcribe 1 Pro are already catalogued.
Qwen3 ASR Flash `2026-02-10` is absent from the current listing and its
[endpoint response](https://openrouter.ai/api/v1/models/qwen/qwen3-asr-flash-2026-02-10/endpoints)
contains no endpoints. It is excluded from the active roster. The
[October 5 snapshot](stt-presets-2026-10-05.md) records historical membership.

## Independent accuracy, speed and normal price

| Route | AA-WER v2 | AA median speed | USD/1,000 audio minutes |
|---|---:|---:|---:|
| MAI-Transcribe-2 | 2.0% | 315.4x | 1.666667 |
| Scribe v2 | 2.2% | 67.3x | 3.666667 |
| Scribe v2 Medical | unavailable | unavailable | 3.666667 |
| Voxtral Mini Transcribe 2 | 3.6% | 91.8x | 3 |
| GPT Transcribe, OpenAI direct | 3.3% | 54.8x | 4.5 |

Accuracy and speed come from [Artificial Analysis](https://artificialanalysis.ai/speech-to-text/models/elevenlabs-scribe-v2).
AA measures provider APIs directly; Scribe's result is ElevenLabs, not an
OpenRouter speed measurement. Its [methodology](https://artificialanalysis.ai/methodology/speech-to-text)
combines about eight hours from AA-AgentTalk, English VoxPopuli and Earnings22
with weights 50/25/25. Speed includes networking and uses ten-minute audio;
the displayed value is a seven-day median. These figures do not establish
Portuguese, Mandarin, lyric or native timestamp accuracy.

Prices use catalog duration rates, with Scribe's undiscounted rate. The
[launch discount](https://openrouter.ai/blog/announcements/elevenlabs-on-openrouter/)
is approximately 1.833333 USD/1,000 minutes, or 0.11 USD/hour, until October 19
at 08:00 PT. Normal Scribe pricing is 0.22 USD/hour. Temporary savings do not
determine preset membership or budget estimates. MAI's 0.10 USD/hour is also a
dated promotional observation, with no verified expiry in this catalog.

## Medical benchmark evidence

[ElevenLabs' evaluations](https://elevenlabs.io/blog/scribe-v2-medical-generally-available)
report the following. These are vendor measurements, not independent AA-WER.

| Dataset and metric | Medical | Base Scribe |
|---|---:|---:|
| MedDictate overall WER, EN/FR/DE | 4.9% | 7.6% |
| MedTerm term-WER | 10.4% | 10.7% |
| Eka Medical ASR semantic WER | 6.50% | 7.35% |
| Eka Medical ASR keyword WER | 6.02% | 7.04% |
| Common Voice general speech WER, 6,000 samples | 5.3% | 5.3% |

The roughly 35% relative improvement concerns clinical dictation. It is not
an across-the-board reduction in errors. Medical's AA-WER stays unavailable;
the base model's score cannot be assigned to its fine-tune.

## Request and evidence contract

Short live English probes accepted WAV, Ogg, MP3, FLAC, M4A and WebM on both
models. Unhinted Portuguese remained Portuguese. Production uploads use the
common OpenRouter Ogg/Opus policy. Both have ZDR-listed ElevenLabs endpoints.

Sanitized synthetic fixtures qualify segment and word normalization with
`20260929` ElevenLabs generation identities. Requests disable audio-event tags
to keep sound annotations out of speech projections. Provider-native word
confidence is retained in raw evidence; it is not calibrated across models.
Short live smoke requests degraded to chunk-only because generation metadata
was unavailable within the bounded lookup attempts. Eventual lookup success
does not retroactively certify those original projections.

OpenRouter forwards `diarize`, `num_speakers`, `diarization_threshold`,
`tag_audio_events`, `no_verbatim` and `seed`. This adapter does not expose Scribe
speaker attribution or event tracks. Direct ElevenLabs entity detection and
keyterms are absent from OpenRouter's allowlist; unlisted keys are ignored.
See the [evidence contract](evidence-provider.md) for qualification and
degradation rules.
