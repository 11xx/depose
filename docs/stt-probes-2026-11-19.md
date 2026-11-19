# Recorded-speech route observations, 2026-11-19

The five routes with a completed common technical clip produced three exact normalized transcripts. MAI-Transcribe-2, Grok STT 2.0 and Scribe v2 each reproduced all 96 reference tokens. MAI also returned HTTP 429 on 17 of 27 short-format timing attempts. Accuracy on completed audio and the probability of getting a result are separate observations.

## Technical speech

Two 60-second mono clips contain twelve synthetic English passages spoken by two synthesized voices. The text includes technical names, numbers, acronyms and negation. Scoring uses minimum token insertions, deletions and substitutions against the spoken script, after case, punctuation, number words and common acronym spellings are normalized. Technical recall counts aligned exact reference terms. Only the first clip completed on all five routes. Each score counts successful source clips once.

| Route | First clip, edits / 96 | First clip, technical terms / 20 | Both clips, edits / 192 | Both clips, technical terms / 38 |
|---|---:|---:|---:|---:|
| MAI-Transcribe-2 | 0 | 20 | — | — |
| Scribe v2 | 0 | 20 | 3 | 37 |
| Grok STT 2.0 | 0 | 20 | 3 | 37 |
| Parakeet Ultra | 1 | 20 | 8 | 34 |
| Parakeet TDT 0.6B v3 | 2 | 19 | 7 | 33 |

The October comparison used an 8,416-second podcast, platform captions and blind range judgments. Its recording has no established public-domain license in the comparison record. These synthetic scripts provide a known reference on different material. Direct Scribe v3 has no measured score. Both submissions of the five-second baseline returned HTTP 401. The first response named a missing Speech to Text permission. After that permission was enabled, the second reported that Free Tier access was disabled. Neither submission returned text. The vendor separately reports 6.5% WER for Scribe v3 and 7.5% for MAI-Transcribe-2 on its 60-language comparison. [October technical comparison](stt-technical-2026-10-22.md) · [ElevenLabs comparison](https://elevenlabs.io/speech-to-text-api)

## Media and capabilities

Grok STT 2.0, Nemotron 3.5 Transcribe and Parakeet Ultra each returned nonempty English text for the same five-second clip in WAV, Ogg/Opus, MP3, FLAC, M4A/AAC and WebM/Opus. All three returned Portuguese words for an unhinted Portuguese clip. Parakeet Ultra omitted the opening phrase. These results establish transport acceptance for the tested files. They provide a single example per format and language.

| OpenRouter route | Observed output and limits |
|---|---|
| Grok STT 2.0 | xAI returned 23 timed words in verbose JSON. The common diarization field was rejected. |
| Gemini 3.5 Transcribe | Google AI Studio returned 20 timed words. The common diarization field was rejected. |
| Voxtral Mini and Small Transcribe 3 | Mistral returned four timed segments for each. Word granularity and the common diarization field were rejected. Both accepted top-level keyterms and spelled the example name as requested. |
| Scribe v2 | ElevenLabs returned 25 timed words with confidence. A labelled run exposed one distinct speaker label on a two-voice clip. Event tagging included the synthetic beep, and clean mode removed the filler and the beep annotation. A seed was accepted; this run does not establish deterministic output. |
| MAI-Transcribe-2 | Azure returned 22 timed words with one distinct speaker label on the common diarization form. Supplier-specific phrase-list and combined timing/diarization trials hit rate limits. Effectiveness of the phrase-list control remains unmeasured. |
| Nemotron 3.5 Transcribe | PrimeIntellect returned text for a request carrying a prompt. The common keyterms and diarization fields were rejected. A successful prompt request alone does not establish vocabulary bias. |

Top-level Scribe v2 keyterms returned the intended spelling at USD 0.00076218 for 10.1624 s versus USD 0.00062104 without keyterms. The model offer lists separate base and keyterm audio-second prices. A client enabling the field must price the conditional charge. The two Voxtral routes returned the spelling with top-level keyterms at their observed standard charges. A returned speaker label establishes the presence of the field; this clip cannot establish diarization accuracy. [OpenRouter transcription schema](https://openrouter.ai/openapi.json) · [Scribe v2 endpoint](https://openrouter.ai/elevenlabs/scribe-v2/providers) · [Synthetic response fixtures](../tests/fixtures/cloud/2026-11-19)

## MAI dictation transport timing

The same synthetic 5-, 20- and 60-second PCM inputs were submitted via OpenRouter with ZDR required. The format order rotated across three rounds. WAV used the original file. FLAC and 24 kbit/s Ogg/Opus were encoded immediately before each request. HTTP time starts with dispatch through a reused client and ends when the response arrives. The combined column is the median of each successful trial’s encode plus HTTP times. Backoff is excluded. Supplier inference time was unavailable.

| Seconds | Format | Successful / 3 | Median request bytes | Median encode, s (all attempts) | Median HTTP, s (success) | Median encode + HTTP, s (success) |
|---:|---|---:|---:|---:|---:|---:|
| 5 | WAV | 1 | 213,495 | 0.000 | 1.152 | 1.152 |
| 5 | Ogg/Opus | 1 | 13,787 | 0.140 | 0.665 | 0.751 |
| 5 | FLAC | 0 | 91,432 | 0.047 | — | — |
| 20 | WAV | 2 | 853,495 | 0.000 | 1.291 | 1.291 |
| 20 | Ogg/Opus | 1 | 49,599 | 0.204 | 0.814 | 1.121 |
| 20 | FLAC | 0 | 294,272 | 0.050 | — | — |
| 60 | WAV | 0 | 2,560,163 | 0.000 | — | — |
| 60 | Ogg/Opus | 2 | 144,483 | 0.572 | 1.036 | 1.552 |
| 60 | FLAC | 3 | 834,572 | 0.060 | 1.149 | 1.207 |

Ten of the 27 timed attempts completed. All other attempts returned 429. The small number of completions and unequal refusal rates limit latency comparisons. At 60 seconds, Ogg/Opus used about 144 kB versus 835 kB for FLAC and 2.56 MB for WAV. In the successful trials, FLAC’s lower encoding overhead gave it the lower combined median.

## Billing and provenance

OpenRouter received 97 requests. Its 58 successful responses reported USD 0.03919975 in total. Read-only generation lookups verified supplier and model identity for all 58. The remaining 27 rate limits and 12 validation refusals did not report a charge. A conservative ledger retains reservations for those attempts. Neither direct ElevenLabs response included a credit charge. The tested clips contained only locally synthesized speech, with a synthesized tone in the feature fixture.
