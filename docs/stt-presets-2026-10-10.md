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

## Matched OpenRouter corpus comparison

The local comparison contains 17 recordings: three English speech clips,
three Brazilian Portuguese speech clips, four Mandarin speech clips, five
songs and two non-speech controls. Speech uses the first 300 seconds; songs
and controls use the full recording. Each route consumes the same reference
PCM and initial 60-second cores with one-second padding. There is one
repetition per route/recording and 78 HTTP requests per route, including
padding. All 68 route/recording runs completed with zero HTTP failures.

Whole-text scores below aggregate edit counts over reference units within
each language/category. English and Portuguese use WER; Mandarin uses CER
after traditional-to-simplified folding. References are subtitle-derived and
can omit speech or clean disfluencies. These figures measure agreement with
those references; they are not interchangeable with AA-WER or a clinical
evaluation. Higher insertion counts do not alone establish hallucination.

| Route | EN speech WER | PT speech WER | ZH speech CER | EN song WER | PT song WER | ZH song CER |
|---|---:|---:|---:|---:|---:|---:|
| Scribe v2 | 22.9% | 10.6% | 21.7% | 7.0% | 23.0% | 13.7% |
| Scribe v2 Medical | 20.5% | 10.3% | 21.1% | 8.1% | 25.8% | 19.1% |
| MAI-Transcribe-2 | 13.7% | 10.5% | 23.5% | 13.1% | 16.4% | 12.1% |
| Voxtral Mini Transcribe 2 | 12.6% | 8.3% | 20.9% | 27.8% | 52.8% | 25.8% |

The matched text matrix requests Scribe's default plain output, including sound
tags, and does not perform generation reconciliation. It cannot qualify timing
availability. HTTP speed is dispatched audio duration divided by POST response
latency, excluding encoding, lookup and scheduled waits. Job speed includes
adapter work and waits. Requests are short chunks, rather than AA's ten-minute
files; the provider path is OpenRouter rather than the direct API.

| Route | Median HTTP speed | Aggregate job speed | Normal USD/1,000 min |
|---|---:|---:|---:|
| Scribe v2 | 23.1x | 18.3x | 3.666667 |
| Scribe v2 Medical | 29.4x | 23.8x | 3.666667 |
| MAI-Transcribe-2 | 14.1x | 9.0x | 1.666667 |
| Voxtral Mini Transcribe 2 | 33.5x | 21.6x | 3 |

Medical's catalog speed factor uses this short-chunk measurement because no
independent speed figure is available. Base Scribe's factor uses AA. Their
catalog speed values have different measurement bases; the matched table is
the comparison between them.

Fourteen additional song/control runs use the production structured requests,
sound tags disabled, and generation reconciliation. English song WER is 4.9%
for base Scribe and 3.1% for Medical; Portuguese song WER is 21.1% and 25.8%;
Mandarin song CER is 10.8% and 12.1%. These runs combine different request
settings and timing-based overlap ownership, so they do not isolate one
option's effect. Both variants produce zero inserted speech characters on
silence and instrumental controls. Default tag-enabled output contributes 44
characters on the instrumental control; those are sound annotations, not
established speech hallucinations.

Structured timing is accepted for 34 of 56 requests in these production checks.
Twenty-one degrade because supplier identity is unavailable within the bounded
lookup; one degrades because a segment exceeds its input interval. This count
includes successful empty control outputs. There are no independently annotated
word boundaries, so no timestamp-error or speaker-attribution score is claimed.

## Preset placement and situational discount

Base Scribe is second in `best`, after MAI-Transcribe-2, and third in `balanced`,
after MAI-Transcribe-2 and Voxtral Mini. Independent accuracy, English lyric
results and qualified timing support its fallback role. It does not displace
MAI as the general default; the local speech scores do not justify that.
`cheap` and `fast` exclude it at normal pricing and independent speed.
Medical remains explicitly selectable: its clinical advantage is vendor-reported
and its general results do not dominate base Scribe across categories.

`--for evidence` selects base Scribe and `--for medical` selects Medical, each
the way an explicit `--model` does: outside any preset pool and ahead of kind
preference, with ordinary eligibility intact and no substitute when the model is
ineligible. `--for tech` aliases `--for technical`.

For English lyrics, the temporary 0.11 USD/hour rate is attractive alongside
the observed quality advantage; it is close to MAI's observed 0.10 USD/hour
and below Voxtral's 0.18 USD/hour. MAI remains the better Portuguese lyric
result here and cheaper even during Scribe's discount. For ordinary speech,
the discount supplies no general accuracy reason to switch away from MAI or
Voxtral. Clinical material is a separate reason to evaluate Medical at the same
Scribe price. Cost rankings and presets use the normal Scribe rate throughout.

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

The catalog exposes native feature observations through `ai-transcribe features`.
Qualified timing and confidence refer only to their retained response shapes;
documented speaker and event options require separate combination qualification.
MAI speaker labels are scoped to an upload chunk. No descriptor establishes a
recording-wide speaker identity or comparable confidence across producers.
