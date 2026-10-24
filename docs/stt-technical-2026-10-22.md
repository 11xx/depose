# Technical transcription comparison

Observation date: 2026-10-22. One English podcast about AI models and developer
tools, 8,416 seconds long, was transcribed with four routes from the same source
audio, each in 141 one-minute chunks:

- `openrouter:microsoft/mai-transcribe-2`
- `openrouter:elevenlabs/scribe-v2`
- `openai:gpt-transcribe`
- `local:faster-whisper:cuda:large-v3`

No request used a prompt, keywords or a language hint. The platform's
automatic captions served as a fifth, equally fallible ASR output. There was no
human reference transcript and no audio adjudication, so no WER is claimed.

## Methods

**Blind range judgments.** Twelve disjoint time ranges covered every minute.
In each range, a model judged the four transcripts under rotating anonymous
labels, weighting names, acronyms, numbers, negation and meaning above
backchannels and formatting. A four-minute check with reordered labels tested
whether the label order affected the judgments.

**Token consensus.** Each output was reduced to one token stream, after removing
formatting differences (currency and percent signs, number words, digit
separators, split or merged compounds) and fillers. Every pair of streams was
then aligned. A candidate is scored only against content that other outputs
agree on, so no single output serves as the reference:

- *unsupported*: a token no other output has at its aligned position;
- *confirmed miss*: a token that at least three other outputs share and the
  candidate deletes or substitutes.

The technical subset is numeric tokens, acronyms and consistently capitalized
names.

## Results

| Route | Range firsts (of 12) | Unsupported technical | Confirmed miss, technical | Confirmed miss, all words |
|---|---:|---:|---:|---:|
| MAI-Transcribe 2 | 8 | 1.3% | 1.6% | 0.5% |
| Scribe v2 | 3 | 4.2% | 2.0% | 1.6% |
| GPT Transcribe | 2 | 4.2% | 4.7% | 2.7% |
| faster-whisper large-v3 | 0 | 4.0% | 11.5% | 2.7% |

Lane 1 tied MAI-Transcribe 2 with Scribe v2 for first; both count it, so the
column sums to 13.

MAI-Transcribe 2 is never ranked below second in a range. It has the lowest
confirmed miss rate over all words in every 10-minute block. On technical
tokens it has the lowest rate in 8 of the 15 blocks and Scribe v2 in the other 7.
The four-minute reordered check put Scribe v2 first, so the top two are close.

The routes fail differently:

- **MAI-Transcribe 2**: errors are local, one word at a time ("Soul" for "Sol",
  "UltraPress" for "UltraFast", one negated clause).
- **Scribe v2**: has the widest conversational recall. It also merges or splits
  version numbers ("GLM 53", "Mimo 2 6") and flips negations ("didn't break" for
  "did break").
- **GPT Transcribe**: reads most fluently. It substitutes a plausible different
  model, company or tool ("OpenAI" for "Opus", "Sonnet" for "Sol", "Z3" for
  "T3") and drops short turns, deleting consensus words about thirteen times as
  often as MAI-Transcribe 2. These errors are hard for a reader to notice.
- **faster-whisper large-v3**: loses the most names ("cloud" for "Claude",
  "opening" for "OpenAI").

## Designation

`--for technical` designates MAI-Transcribe 2. Scribe v2 and GPT Transcribe keep
a lower technical leaning. MAI-Transcribe 2 declares diarization and
qualified word and segment timing, but no prompt or keyword support. A
`--for technical` request with `--prompt` or `--keyword` is therefore refused.
To get vocabulary hints, select `--model openai:gpt-transcribe` explicitly;
GPT Transcribe with keywords was not part of this comparison. The catalog
records only MAI-Transcribe 2's promotional price, so the choice rests on
quality, not cost.

Consensus is not acoustic truth. An error the routes share scores as correct,
and a token only one route got right scores as unsupported. The evidence comes
from one recording in one domain.
