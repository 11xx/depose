# Transcription roster decisions, 2026-11-19

## Setup and preset routing

Cloud routing for `notes` and `dictation` tries MAI-Transcribe 2 followed by
OpenRouter Scribe v2 under ZDR enforcement. The loopback service uses the same
protected cloud order. The `cli` and `evidence` setups try MAI, Grok STT 2.0,
then OpenRouter Scribe v2. Local routing and explicit selections use their
configured rules. Direct ElevenLabs Scribe v3 requires an explicit model or
layer selector and remains live-unqualified. [Probe results](stt-probes-2026-11-19.md)

| Preset | Placement |
|---|---|
| `balanced` | MAI leads on independent evidence and retained technical results. Grok is the next option, with a lower standard price and matching results on the common short clip. Voxtral Mini Transcribe 2 retains its lower-cost ZDR fallback position ahead of Scribe v2. |
| `best` | MAI and Scribe v2 lead. Grok follows on independent WER and the synthetic tie. Existing OpenAI and Voxtral options preserve their provider and media coverage. |
| `cheap` | Whisper Turbo and older Parakeet lead on standard rates, followed by Grok. The OpenAI mini option offers an additional provider. MAI follows at its standard $6.00 per 1,000 minutes. |
| `fast` | Older Parakeet leads. MAI follows, then Grok for callers whose policy permits the xAI endpoint. |

The AA measurements compare particular suppliers and clip lengths. The short
synthetic timing trials include encoding and network time, and their unequal
completion counts limit latency comparisons. Parakeet Ultra costs about $1.00
per 1,000 minutes versus up to $1.50 for older Parakeet, and its publisher
reported 5.80% versus 6.26% English WER. The two short English clips instead
gave Ultra eight edits and older Parakeet seven. Ultra also omitted the
opening Portuguese phrase. Keep older Parakeet's preset positions and Ultra
as an explicit comparator. Nemotron retains its explicit low-cost position
with observed transport acceptance and vocabulary bias unresolved.
[November 10 roster and independent measurements](stt-roster-2026-11-10.md) |
[Dated standard rates and MAI promotion](stt-prices-2026-11-15.md)

## Use cases

| Selection | Designation and rationale |
|---|---|
| `--for technical` / `tech` | MAI-Transcribe 2. Retained long-form technical comparisons favor it, and MAI, Scribe and Grok tied on all 96 common synthetic tokens. |
| `--for verbatim` | MAI-Transcribe 2. The synthetic clips give no basis to change the existing speech designation. |
| `--for readable` | GPT Transcribe. The technical corpus scores normalized words and does not compare readability. |
| `--for evidence` | OpenRouter Scribe v2. Its default qualified shape supplies native words, segments and uncalibrated confidence with ElevenLabs generation identity. |
| `--for medical` | OpenRouter Scribe v2 Medical. Clinical evidence and the separately retained qualification govern this designation. The November corpus contains no medical comparison. |

Both MAI attempts on the second technical clip returned HTTP 429, leaving its
score empty on that clip. Separately, 17 of 27 short transport timing trials
returned 429. These are availability observations. Grok provides a fallback
after an eligible MAI route is unavailable when the caller permits non-ZDR
transcription and the current budget covers it. Scribe v2 is the protected
fallback. MAI charges its promotional rate of about $1.67 per 1,000 minutes
through 2026-12-31. [Synthetic and October technical comparisons](stt-probes-2026-11-19.md)

## Request qualifications

- Grok word timing belongs to xAI, Gemini word timing to Google AI Studio,
  and Voxtral Mini and Small Transcribe 3 segment timing to Mistral. Common
  diarization was rejected for these shapes. Voxtral word granularity was
  rejected. Changed or missing generation identity or unqualified controls
  leave chunk-level transcript coverage.
- The common top-level `diarize: true` form on MAI and Scribe v2 returned a
  single distinct word label on a two-voice clip. A segment can expose a
  chunk-local label when the assigned words agree. The existing MAI Azure
  supplier-option shape and Scribe speech-only timing shape retain their
  separate qualifications. These observations measure label presence.
- The Scribe v2 clean request sends `no_verbatim: true` and
  `tag_audio_events: false` inside the ElevenLabs options. The tagged
  request produced inline beep text. Timed events and deterministic seeding
  lack a qualified response contract.
- Scribe v2 sends `keyterms` at top level on the plain request. The 2026-11-19
  offer corroborates $0.0000611111111111 per second for the ElevenLabs endpoint
  and a $0.0000138888888889 per second add-on. The combined rate is
  **$0.000075 per second** ($4.50 per 1,000 minutes). Plan and dispatch count
  distinct effective terms and enforce the combined rate against the shared
  job ceiling. Missing or stale corroboration blocks the keyterm upload.
  Voxtral Mini and Small Transcribe 3 also spelled the example term with a
  separate top-level keyterms request and the observed standard tariff.
- Grok, Nemotron and Parakeet Ultra yielded text on six five-second transport
  formats and one unhinted Portuguese clip each. The compact transport policy
  uses the observed codecs and containers. A PCM codec alone does not
  identify WAV. Raw AAC in the shared MOV/MP4 demuxer family also requires
  the M4A major brand. Other family members use the staged path. The measured suppliers were xAI for Grok and PrimeIntellect
  for Nemotron and Parakeet Ultra. The Nemotron prompt request returned text.
  The samples do not establish broad accuracy or vocabulary bias.

[Retained synthetic responses](../tests/fixtures/cloud/2026-11-19) |
[Request schema](https://openrouter.ai/openapi.json) |
[Scribe v2 offers](https://openrouter.ai/elevenlabs/scribe-v2/providers)
