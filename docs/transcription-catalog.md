# Transcription routes and prices

`depose model compare` shows the curated cloud routes, their standard
prices and any dated promotions. Presets use their configured route order and
each use case selects its designated model. Local faster-whisper, Parakeet and Cohere
transcription and the local alignment stage have their own runtime contracts.

| Route | Reason for inclusion |
|---|---|
| `openrouter:microsoft/mai-transcribe-2` | Leads balanced and best. Strong benchmark and technical-transcript evidence, qualified timing and Azure diarization, and a ZDR-listed endpoint. |
| `openrouter:mistralai/voxtral-mini-transcribe` | Established balanced fallback with a verified media path and ZDR-listed EU endpoint. |
| `openrouter:elevenlabs/scribe-v2` | Designated evidence route with qualified native timing and word confidence. A leading accuracy comparator. |
| `elevenlabs:scribe_v3` | Direct recorded-audio route with a documented wire contract. Explicit selection only, with live qualification open. |
| `openai:gpt-transcribe` | Designated readable route and established direct option for prompt, keyword and language hints. |
| `openai:gpt-4o-mini-transcribe-2025-12-15` | Lower-cost, faster direct fallback with prompt and language support. |
| `openai:gpt-4o-transcribe` | Higher-accuracy direct plain-transcription fallback in the same family. |
| `openrouter:openai/whisper-large-v3-turbo` | Established cheap preset leader. |
| `openrouter:nvidia/parakeet-tdt-0.6b-v3` | Established fast preset leader and comparison baseline for Parakeet Ultra. |
| `openai:whisper-1` | Direct native segment and word timing. Route warnings carry its announced shutdown date. |
| `openrouter:x-ai/grok-stt-2.0` | Non-ZDR fallback with qualified word timing and observed compact media. |
| `openrouter:nvidia/nemotron-3.5-transcribe` | Six observed formats and text on one prompted PrimeIntellect request. Vocabulary bias is unqualified. |
| `openrouter:moondream/parakeet-ultra` | Same-family comparator for the fast preset leader, with six observed formats and an unhinted Portuguese sample. |
| `openrouter:mistralai/voxtral-mini-transcribe-3-0` | Mistral native segments, with a separately observed plain keyterms request. |
| `openrouter:mistralai/voxtral-small-transcribe-3-0` | Mistral native segments, with a separately observed plain keyterms request. |
| `openrouter:assemblyai/universal-3-6-pro` | Distinct supplier and media contract with a constrained WAV upload policy. Prompted pricing and feature claims are unqualified. |
| `openrouter:elevenlabs/scribe-v2-medical` | Designated clinical route with qualified native timing and word confidence. |
| `openrouter:google/gemini-3.5-transcribe` | Qualified Google AI Studio word timing. Its price estimate comes from a dated token-billing observation. |

The dated pricing and roster reports preserve public observations. MAI 1.5,
Grok 1.0, earlier Voxtral and Universal releases, and Whisper Large are covered
by stronger or established variants in the same families. OpenRouter's
relays of OpenAI models duplicate the direct choices or add token tariffs
without a verified duration advantage. The dated comparisons do not establish
Nova 3, Chirp 3, Muse, Fish, Qwen ASR or streaming Nemotron as preset leaders
or as qualified routes for a distinct feature. Public descriptions and
vendor benchmark claims are grounds for comparison. Feature qualification
requires retained observations of the actual transport and response.

- [October preset comparisons](stt-presets-2026-10-05.md)
- [October roster observation](stt-roster-2026-10-21.md)
- [November roster observation](stt-roster-2026-11-10.md)
- [November price observation](stt-prices-2026-11-15.md)
- [November measured qualification and placement](stt-roster-2026-11-19.md)

## Published OpenRouter inventory

`depose model list --published` lists a 2026-12-14 snapshot of the 36
[public file models](https://openrouter.ai/api/v1/audio/transcriptions/models)
and the two transcript-only [Realtime alpha models](https://openrouter.ai/docs/guides/overview/multimodal/realtime).
Use `--json` for exact endpoint tags, [ZDR eligibility](https://openrouter.ai/api/v1/endpoints/zdr),
billing units, advertised parameters, supplier identities and source URLs.
`depose model compare` includes this inventory alongside the historical
selection observations. `depose model show ID` shows one entry.
`depose model list` evaluates file-route eligibility with local policy.
Discovery alone confers no eligibility. The snapshot excludes private and
BYOK-only routes absent from the public list. Account access is untested.

Rank is the order among matched models within each transport by the
[Artificial Analysis file index](https://artificialanalysis.ai/speech-to-text)
or [streaming final index](https://artificialanalysis.ai/speech-to-text/streaming).
Both weight AgentTalk at 50% and VoxPopuli and Earnings22 at 25% each.
File speed is the trailing seven-day median of audio seconds per processing
second. Streaming latency measures time **after speech ends**, including for
the first partial. It cannot predict the first visible word during a take.
Artificial Analysis can substitute partials under its endpointing rules.
Depose requires a committed transcript for delivery.

| Model on ElevenLabs | Final WER | First partial WER | Partial after speech | Final after speech | OpenRouter session hour |
|---|---:|---:|---:|---:|---:|
| [Scribe v3 Live](https://openrouter.ai/elevenlabs/scribe-v3-live) | 2.8619% | 2.8777% | 72.4 ms | 81.2 ms | $0.22 |
| [Scribe v2 Realtime](https://openrouter.ai/elevenlabs/scribe-v2-realtime) | 3.5946% | 3.5928% | 134.1 ms | 141.2 ms | $0.22 |

Each independent comparison identifies one supplier and model ID. Other
suppliers may differ. The MAI 2.5 comparison uses Microsoft's AA release
candidate. Routed WER and latency remain unknown. Unmatched measurements
stay unranked. [Cohere's seven-dataset English results](https://docs.cohere.com/v2/docs/transcribe)
are vendor observations on a separate corpus. Prices use the highest base
endpoint rate and the unit on the model page. Add-ons and promotions are
separate. Input and output token rates have no assumed duration conversion.

MAI-Transcribe 2.5, Azure LLM Speech, Cohere Transcribe 2 and Nano, and
Nemotron 3.5 ASR Streaming Multilingual 0.6B have explicit plain file routes
with conservative WAV chunking. Their listed feature controls and media
acceptance remain unprobed. The two Qwen Audio 3.1 ASR Flash entries have
token tariffs and remain discovery entries. A streaming model name in the
[file API](https://openrouter.ai/docs/guides/overview/multimodal/speech-to-text)
does not imply WebSocket availability.

[Live dictation setup](desktop-dictation.md#live-transcription) uses the
[native Scribe frames](https://elevenlabs.io/docs/api-reference/speech-to-text/v-1-speech-to-text-realtime).
OpenRouter refuses keyterms, transcript editing, token and logging options.
Updating keyterms during a session terminates it.

## Direct ElevenLabs Scribe v3

Select `--model elevenlabs:scribe_v3` or add it with `--also elevenlabs:scribe_v3`.
An exact layer pin can also select the direct route. Privacy and cost rules apply
to every explicit selection. Automatic selection uses the OpenRouter and other
eligible preset routes. Dictation and notes require ZDR. The evidence use case
designates the qualified Scribe v2 route through OpenRouter.

The 2026-11-19 [ElevenLabs API price table](https://elevenlabs.io/pricing/api)
lists $0.20 per audio hour and a $0.050 per hour keyterm add-on. The
[conversion reference](https://elevenlabs.io/docs/api-reference/speech-to-text/convert)
specifies a 20% add-on and a per-request 20-second billing minimum above 100
keyterms. Admission uses the higher total of $0.25 per hour with keyterms and
applies the minimum separately to each POST, including chunks and retries.
The tariff counts distinct explicit keywords and [personal dictionary
terms](personal-dictionary.md) authorized for the actual Scribe route.
Additional passes draw from the same job budget. The plan estimates one
upload for a single window. For fixed chunks it prices each padded input
window, with padding bounded by the source. When region selection or transport
subdivision changes the windows, dispatch checks the actual remaining uploads
against the shared ceiling before sending a request. Each retry uses the
current price and also leaves room for the remaining chunks.
Provider credit counts establish no USD charge.

The direct adapter handles the documented native word intervals. The plan reports segment timing
as `cloud-word-derived`, and segments with timed words take their bounds from
those words. The result preserves provider text within each window, including
whitespace across speaker turns. Verified speaker labels are chunk-local.
Audio events have separate observations with their own optional speaker IDs
and intervals.

The 2026-11-19 [ElevenLabs comparison](https://elevenlabs.io/speech-to-text-api)
reports 6.5% WER for Scribe v3 and 7.5% for MAI-Transcribe-2 over the vendor's
60-language cohort. The preset order uses separate independent evidence.

An explicitly pinned direct reading can supply native words, word-derived segments
and provider-labelled speakers. Its price ceiling includes each planned upload.

## Exact OpenRouter IDs

An exact `namespace/model` or `openrouter:namespace/model` can be used as the
primary `--model` or an additional `--also` pass. For IDs outside the curated
catalog, depose reads the exact model's OpenRouter endpoint listing and
model page. It requires matching audio-transcription metadata and a model page
whose exact-ID JSON-LD offer corroborates the starting price in USD per audio
second. It estimates using the highest
published endpoint rate, rounded upward, and records the quote and sources
with its plan and evidence. The same estimate governs dispatch and retries,
within the cost ceiling shared by all passes.

These IDs are explicit-only. They request plain text with mono WAV uploads
capped at 3.5 MiB per chunk and use chunk timing. An explicit request for hints, structured
features or ZDR needs a curated route with that support. Offline and
cloud-disabled requests make no public metadata lookup. Token tariffs,
discounts without a verifiable standard duration rate, and pages without a
matching audio-second quote refuse with a reason. Public metadata proves
neither media acceptance nor output quality.

## Refresh public prices

```sh
depose model refresh
```

The command reports updated prices, re-observed rates and the reason for
each route it could not refresh. Bare `depose model` prints help.
Refresh exits successfully when it verifies at least one usable price and
commits the observations, including when other routes could not be refreshed.
The refresh reads only public OpenRouter metadata over HTTPS and takes no
credentials. An atomic file under `$XDG_STATE_HOME/depose` (default
`~/.local/state/depose`) makes verified prices visible to later processes.
A failed lookup keeps the prior observation. If fetches overlap, the newer
observation wins per model and the other verified prices are preserved.

Refresh covers corroborated standard duration prices. Direct-provider rates
and rows with manually sourced promotions retain their sources and dates.
OpenRouter refresh quotes its standard duration tariff.
Public token prices cannot renew a duration estimate derived from billing.
Comparisons use standard rates. Planned and dispatched costs use the
documented promotional rate through its last day when applicable. Before each
curated upload attempt, the cost guard reads the current local catalog and
overlay, checks the job's cost ceiling, and records the price and catalog
digest used for that decision. Provider billing remains a separate observation.

`depose model list` displays the current routes and their eligibility.
`model list --json` emits an `ai-transcribe-provider/1` inventory with
`operation: "model list"`, route checks, estimates, policy and pagination.
The listing reads local observations without refreshing prices or running inference.

Stale public duration prices can be re-observed with `model refresh`. For
manually dated rates, consult the original pricing or billing source. The
request's `--price-max-age-days` controls the maximum permitted age, which
defaults to 90 days.

## Content preferences

A cloud or local catalog row can carry `content_preferences`, a list of measured route
preferences. Each entry records an `observed_on` date and a `source` for the comparison.
Match conditions can include a `language` code and a minimum `singing_share` or
`music_share` in `(0, 1]`. Every declared condition must match a verified observation
of the source. Matches affect supplier order within the same local or cloud preference.
The plan retains the matched entry and the evidence that supplied the observation.
