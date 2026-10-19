# WAR Benchmark Workspace

This directory contains a reusable benchmark harness for comparing
`ai-transcribe` presets, backends, timestamp modes, and chunk settings.
Generated outputs and local input configs are ignored by git so benchmark
transcripts, source URLs, local paths, and provider logs stay out of published
history.

The benchmark runner is conservative by default:

- it performs a dry run unless `--run` is passed;
- it skips variants that already have a successful `result.json`;
- it isolates each variant in its own output directory;
- it de-duplicates equivalent variants before running;
- it caps planned new paid transcription passes unless you raise the limit.

## Quick Start

Copy the template and put real sources only in the local copy:

```bash
cp war/bench.toml war/bench.local.toml
```

Edit `war/bench.local.toml`, enable one short input, and keep the default
`balanced-best` profile for a small first pass.

Preview the commands:

```bash
python war/benchmark.py --config war/bench.local.toml
```

Run at most the configured paid-pass budget:

```bash
python war/benchmark.py --config war/bench.local.toml --run
```

Run a wider preset sweep:

```bash
python war/benchmark.py --config war/bench.local.toml --profile preset-sweep
```

Raise the cap only when the planned command list is intentionally small:

```bash
python war/benchmark.py --config war/bench.local.toml --run --max-new-passes 6
```

## Recommended Small Benchmark

For normal quality comparison, test:

- `balanced`
- `best`

Every timestamp mode is one transcription pass with a declared native timing
requirement for segment/word modes. Use an explicit backend to benchmark cloud
preset differences; otherwise verified local assets take priority.

## Direct-Use Recommendations

Use these as starting points when benchmarking `ai-transcribe` directly:

| Category | Suggested preset/settings | Why |
|---|---|---|
| Default use | `--preset balanced --timestamps chunk` | Local-first selection with cost-guarded cloud fallback. |
| Highest quality | `--backend openai --preset best --timestamps chunk --chunk-seconds 300` | Keeps chunks short enough to avoid long-output truncation on providers with small completion limits. |
| Low cost | `--preset cheap --timestamps chunk` | Useful for bulk drafts where minor cleanup is acceptable. |
| Timestamp citations | Chosen quality preset plus `--timestamps segment` | Requires a route with native segment timing. |

## Output Layout

The runner writes under:

```text
war/runs/<video-id>/<variant-id>/
```

Each variant directory contains:

- `command.json`: exact command and effective settings;
- `stdout.txt` and `stderr.txt`: process logs;
- `result.json`: elapsed time, exit status, transcript path, bundle path, usage;
- `output/`: the `ai-transcribe` output root for that variant.

The runner also writes:

```text
war/runs/benchmark-summary.md
```

Use that summary plus each variant's `transcript.md`, `segments.jsonl`, and
`usage.json` when asking an LLM to compare results. See `LLM-COMPARE.md`.

Keep real benchmark inputs and generated comparison notes in ignored paths such
as `war/bench.local.toml` and `war/runs/`. Commit only generic templates or
summaries that do not include private source links, local paths, transcript
contents, or provider-specific credentials.

## Cost Control Notes

The runner counts planned transcription passes, not exact provider uploads.
Long media can still split into multiple chunks. Keep benchmark inputs short
when comparing models.

Rough pass count:

- `--timestamps chunk`: one transcription pass;
- `--timestamps segment`: one pass with a native segment timing requirement;
- `--timestamps word`: one pass with a native word timing requirement.

Avoid `--force` during benchmarking unless you intentionally want to pay again.

## Local qualification benchmark

`local_benchmark.py` compares transcription routes and optional evidence passes
over private local recordings. It uses acquisition, preparation, fixed 60-second segmentation and
one-second padded planning from the media library. Every matrix entry for a
recording consumes the same prepared samples and initial speech map and plan.
Cloud arms dispatch through the production route resolver and cloud adapter;
local arms use installed assets. The harness never installs assets or downloads
models.

Faster-whisper admission receives the catalog model name and compute type,
so its memory requirement matches the production route's measured or estimated
allowance. Unclassified model names use the conservative catalog fallback.

The corpus manifest and recordings must live outside the repository. Results
must live outside the repository or under ignored `war/runs/`. A results
directory must not exist; runs retain private paths, transcripts, audio and
annotations. Keep those results private.

Preview without verifying assets, loading models or writing output:

```bash
uv run --offline python war/local_benchmark.py \
  --manifest /path/to/private-corpus/corpus.json \
  --output /path/to/private-results/qualification-001
```

Execute against installed runtimes and verified models:

```bash
uv run --offline python war/local_benchmark.py \
  --manifest /path/to/private-corpus/corpus.json \
  --output /path/to/private-results/qualification-001 --run
```

`war/local_bench.toml` defines arms: faster-whisper with friendly names
`large-v3` and `turbo`, CUDA `float16` and `int8_float16`, and Cohere transcription
with a Qwen3 alignment pass, each with three repetitions and batch size 1. Model selectors may also be pinned manifest digests. Names are
resolved and verified before execution; each report retains the resolved model
and runtime identity digests. `--config /path/to/local-config.toml` selects a
private configuration. Only batch size 1 is supported by this harness.

Decoding is fixed: beam 5, scalar temperature 0 without fallback, no previous
text conditioning, engine VAD off and word timestamps on. The language hint is
`en`, `pt` or `zh` from the manifest. There is no editorial prompt. Every
recording starts a fresh worker; its model stays loaded across that recording's
chunks. No local failure causes cloud fallback.

### Common recording slices

Slices select identical prepared samples and scoring annotations for every arm.
Configure them by recording ID; window bounds are seconds from the recording's
first sample. Named windows must be ordered and disjoint and produce separate
result recordings with the source clock preserved.

```toml
[settings.slices.example-speech]
first_seconds = 300

[settings.slices.example-song]
whole = true

[settings.slices.example-conversation]
windows = [{id = "opening", start = 0, end = 60}, {id = "middle", start = 120, end = 180}]
```

Whole transcript annotation windows are retained. At a cut, matching complete
word annotations determine the clipped transcript by word midpoint ownership;
empty control references are clipped directly. Partial transcript windows
without matching word annotations are excluded and listed in
`excluded_partial_references`. Word windows and owned word bounds are clipped to
the selected source interval. Accuracy and timing scores cover only the slice.

### Cloud arms and spend control

Cloud arms select catalog routes using the CLI route syntax. A cloud-only arm
has compute type `none`; adding `qwen3-align` selects the installed alignment
runtime's compute types and retains an independent evidence pass.

```toml
[settings]
profile = "cpu"
repeats = 1
region_policies = ["off"]

[[settings.arms]]
id = "cloud-text"
route = "openrouter:microsoft/mai-transcribe-2"
passes = []

[[settings.arms]]
id = "cloud-aligned"
route = "openai:gpt-transcribe"
passes = ["qwen3-align"]
```

With any cloud arm, speech defaults to the first 300 seconds and `music` and
`silence-control` recordings remain whole. This selection applies to local and
retained arms in the same matrix too. Explicit slices override these defaults.
Each repetition and compute variant performs its own cloud transcription;
include all variants when budgeting.

Preview prints padded audio seconds, per-arm catalog estimates and the ledger
total without constructing a transport, checking credentials, verifying assets
or writing results. Region preview estimates describe the initial full slice;
execution prepares every recording and region plan before checking the run's
reservation. Transport upload subdivisions consume disjoint cores within that
reservation. Stale or unavailable duration prices refuse execution.

```bash
uv run python war/local_benchmark.py \
  --manifest /srv/media/private-corpus/corpus.json \
  --config /srv/media/private-corpus/cloud.toml \
  --output /srv/media/private-results/cloud-001

uv run python war/local_benchmark.py \
  --manifest /srv/media/private-corpus/corpus.json \
  --config /srv/media/private-corpus/cloud.toml \
  --output /srv/media/private-results/cloud-001 \
  --run --budget-usd 3.50 \
  --spend-ledger /srv/media/private-results/spend.jsonl
```

`--run` with cloud arms requires a positive `--budget-usd` of at most $4.00.
The ceiling includes previous ledger spend and every arm, slice and repetition.
The default ledger is `spend.jsonl` beside the results directory; reuse one
ledger across probes. The ledger must be outside the fresh results directory.
Separate ledger paths have separate budgets; the $4.00 cap applies to one ledger,
not to cumulative spending across different ledgers.
Keep it private with the corpus and results.
Before the first request, catalog estimates from prepared plans plus previous
spend must fit. Each transport call checks the charge already recorded plus the
remaining reservation before dispatch. An unexpectedly large provider charge
can exceed its estimate; it is retained and stops further cloud dispatch when
the remaining run cannot fit. Local arms can still complete.

Each HTTP dispatch first appends a durable `dispatching` JSON line under the
ledger lock. Its estimate counts as spend until a `completed` row with the same
`attempt_id` supersedes it. Process death or a failed completion append leaves
the estimate charged. Legacy rows without a state each count independently.
Completed calls, including error responses, append rows with
run and request attempt IDs, route, recording and slice IDs, audio seconds,
catalog estimate, reported cost, latency, HTTP status, `Retry-After`, reported
provider/model and timing observations. Missing charges and indeterminate
transport failures consume their catalog estimate. Responses reporting
zero cost, including HTTP errors, also consume the estimate: a zero provider
charge does not establish that upstream billing was free. Completion rows retain
the reported zero cost.
Known setup and connection refusals do not consume spend. Budget checks and
appends share a ledger lock. Malformed ledgers refuse execution; the ledger is
the cumulative accounting source.
Each spend row carries `dispatched_at_utc` (UTC ISO 8601) and
`dispatch_job_offset_seconds` (monotonic offset within its cloud job). Completion
rows carry allowed response headers, including `X-Generation-ID`. Transport durations
exclude scheduled pacing and retry waits. Production request evidence records
the same clock origin and its waits separately; `job_attempt_id` joins to that
evidence, while `attempt_id` identifies each transport dispatch in the ledger.

OpenRouter arms run the production reconciliation pass after their last
dispatch. A generation lookup that confirms a `total_cost` appends a
`reconciled` row with the same `attempt_id`, its `generation_id` and the
confirmed cost. That cost replaces the completed row's charge, higher or lower,
and the dispatch and completion rows stay as recorded. A generation ID is
charged once per ledger: a later dispatch returning the same ID keeps its own
completed charge and reports `cost_unconfirmed_reason: generation-id-reused`.
Lookups themselves are not charged. The corrected total is checked against the
budget before the next arm or repetition dispatches, so a confirmed overrun
stops the run. A request whose lookup does not confirm a charge keeps its
completed row's charge.

Per-attempt cloud observations and the cloud summary expose reported and catalog
USD per dispatched audio minute, request latency, failures and eligible quality.
The raw response's carried timing structure is `none`, `segment` or `word`;
OpenRouter's accepted basis and degradation reason come from the production
structured-timing contract. Generation metadata is retrieved through the wrapped
transport and the production reconciliation pass before projecting or scoring
native timing. Per-attempt reports retain the resulting supplier identities,
timing observations and reconciled `provider_reported_cost_usd`, `cost_source`
and `cost_confirmation`. Arm and summary totals add `conservative_cost_usd`,
which charges a request without a confirmed charge its catalog estimate, as the
ledger does. Ledger completion rows preserve the dispatch-time billing observation.
Ledger timing observations have no generation-lookup identity. Qualified routes
therefore record degraded `missing-reported-provider` timing in those dispatch rows;
reconciled per-attempt reports can accept timing after confirming the supplier.
Unqualified timing fields remain observations, while
scoring uses the production projection. HTTP histories include each retry when
the production adapter retries. `Retry-After` is retained when the transport
exposes response headers. Cloud alignment failures retain the transcript and
its scores while making the full arm ineligible for qualification. An explicit
alignment arm scores local alignment timing even if the cloud response carries
native word timing.

Text accuracy has two views in each report and in the summaries:

- `scores.wer` and `scores.cer` compare chunk-only text within each disjoint
  core interval, excluding padded input context. Complete matching reference
  word annotations assign words by midpoint to half-open cores. With only
  segment annotations, normalized words are spaced uniformly within their
  segment and assigned by midpoint; Chinese uses folded characters instead.
  A segment crossing cores contributes each unit once. CER uses the characters
  of those same owned units. Missing chunk output still contributes deletions.
  Mixed projections use core text scoring for untimed spans and segment scoring
  for the remaining timed words.
- `scores.whole_recording.wer` and `.cer` align all retained hypothesis text
  against all reference segment text in source order, without timestamp
  matching. "Whole recording" means the selected slice, including all of a
  named window's output. This view counts output outside annotated windows as
  insertions; a quality comparison requires complete reference coverage of the
  selected slice. Chinese WER is unavailable in both views; CER is primary.

Word-timed projections use reference-segment midpoint matching for the main
WER/CER and word-boundary alignment for timing errors. Chunk-only and untimed
text never contributes timestamp matches. Both views use the same text
normalization and Levenshtein tie rules for local and cloud arms. Compare their
whole-recording text scores on identical slices and annotations for a common
accuracy measure independent of timing granularity. Core text scores expose
chunk-boundary effects; segment-only reference apportionment is an estimate,
so it can differ from whole text scores even for identical concatenated text.
Historical reports without whole text scores contribute to existing metrics
only; summary totals report `whole_recording_clips` separately.

Retained reports can be rescored without inference or a transport. Keep the
inputs read-only and write recomputed observations to a separate private
directory:

```bash
uv run --offline python war/rescore.py \
  --input /srv/media/private-results/qualification-001 \
  --output /srv/media/private-results/qualification-001-rescored
```

Rescored reports retain prior scores, source report hashes and attempt status.
Their evidence bundles stay in the recorded source directory. Failed attempts
remain excluded from eligible summary totals.

Add `--chunk-text-overlap` to apply the production chunk-only text ownership
rule using retained plans and chunk completion evidence. The source reports,
plans and native outputs remain read-only. Rescored reports retain boundary
decisions and baseline scores; `overlap-summary.json` records whole-text WER/CER
before and after per arm, pooling error counts over eligible recordings, plus
merged and declined boundary counts over all attempts. Chinese contributes CER
only. Reports already carrying the same ownership rule retain their projected
text. Timed words keep their existing core ownership. See
[chunk text ownership](../docs/cloud-resilience.md#chunk-text-ownership) for
the matching thresholds and limits.

Use `--compare /srv/media/private-results/qualification-001-rescored` to retain
an intermediate scoring view beside the original and current whole-text rates.
The comparison must reference the same source-report hashes and eligibility.
`overlap-summary.json` includes pooled comparison counts; `boundary-samples.md`
and `.json` contain ten merged and ten declined boundary examples when enough
eligible text boundaries exist. The deterministic selection first varies the
recording and decision reason, then fills from remaining boundaries.

### Corpus format

The UTF-8 JSON manifest has schema `ai-transcribe-benchmark-corpus/1` and a
nonempty `recordings` array. This example describes synthetic material:

```json
{
  "schema": "ai-transcribe-benchmark-corpus/1",
  "recordings": [
    {
      "id": "synthetic-conversation",
      "path": "synthetic.wav",
      "language": "pt-BR",
      "duration": 2.0,
      "tags": ["conversation"],
      "reference_segments": [
        {"start": 0.0, "end": 2.0, "text": "Olá mundo"}
      ],
      "word_boundaries": [
        {
          "start": 0.0,
          "end": 2.0,
          "words": [
            {"start": 0.2, "end": 0.6, "text": "Olá"},
            {"start": 0.8, "end": 1.2, "text": "mundo"}
          ]
        }
      ]
    }
  ]
}
```

Required recording fields are a unique safe `id`, local `path`, `language`
(`en`, `pt-BR`, `zh`) and positive finite `duration` in seconds. Relative paths
resolve beside the manifest. Prepared duration must agree within 0.1 seconds.
Optional `source_start` is the finite source presentation time of the first
sample (default 0), allowing positive or negative clock origins. It must agree
with the preparation clock within 0.1 seconds. Annotation bounds lie between
`source_start` and `source_start + duration`.
Optional `tags` are `technical`, `conversation`, `noisy`, `music` and
`silence-control`. Chinese is a qualification challenge; language results are
kept separate.

`reference_segments` contains optional independently transcribed windows.
`word_boundaries` contains optional continuous hand-annotated windows with all
words in each window; it is independent of the transcript windows. Spans and
words must be ordered, disjoint and inside the recording. All annotation times
are source audio presentation times, on the preparation stage's recorded
source clock. Use short windows for scoring; edit-distance work is quadratic
in each window's token counts. Unannotated speech is excluded from accuracy
scores, rather than counted as an insertion. Missing annotations yield null
scores. An explicitly empty transcript window scores insertions while its rate
is null because its denominator is zero.

### Scores and timing

Normalization
`nfkc-casefold-letter-number-mark-spaces-opencc-1.4.2-t2s/2` applies Unicode NFKC and casefold,
keeps letters, numbers and combining marks, replaces other characters with
spaces, then collapses whitespace. English and Brazilian Portuguese use
whitespace words for WER and non-space characters for CER. Accents are kept;
names and numbers receive no spelling or spoken-number expansion. Chinese
uses non-space characters for CER; WER is unavailable. Chinese reference and
hypothesis text fold to Simplified with the `t2s.json` dictionaries in
[OpenCC 1.4.2](https://pypi.org/project/OpenCC/1.4.2/) (Apache-2.0), pinned in
the dev dependency group and hash-locked in `uv.lock`. Folding also applies to
lexical timing matches; it does not translate regional vocabulary or segment
words. Every score retains this normalization version. Run `uv sync --group dev`
to install the scoring dependencies; engine runtimes remain separate.

Levenshtein distance gives substitutions, deletions (omissions) and insertions.
Equal-cost paths prefer diagonal, deletion, then insertion. Rates are
`(substitutions + deletions + insertions) / reference units`, represented as
fractions. The summary pools counts per language/arm/model/compute/repetition;
it does not average clip percentages. Complete worker runs with matching
observed device, compute type and model identity, and attributed gate
abstentions, enter those totals. Region policy options, normalization version
and the retained cloud supplier/model are part of group identity.

Edit scoring uses bit-parallel distance rows: Python's integer operations
evaluate many cells together. Traceback recomputes rows from recursive
checkpoints, targeting 1 MiB of computed rows per leaf block with at most 128
row transitions. Each block also retains its initial row.
Its auxiliary storage is linear in hypothesis length times logarithmic
reference depth, plus the leaf budget; it does not retain a full edit matrix.
Sparse token positions and a bounded pattern cache cover word tokens and CJK
characters alike. Counts and lexical timing alignment use the same canonical
path, including diagonal/deletion/insertion tie priority. There is no external
edit-distance dependency.

Word times are lifted from the actual `sample_start` offset through the
preparation sample-to-source clock. Words belong to the chunk whose core
contains their midpoint, excluding duplicate padding observations. Annotation
windows use source-time midpoints for timed words and `segment` observations.
Chunk-only text and null word intervals use core text scoring as described in
"Cloud arms and spend control". Only word timing supplies word-boundary errors.

Within each hand-marked window, lexical edit alignment matches normalized
reference and predicted units in sequence. Only exact lexical matches
contribute absolute start/end boundary errors. Chinese alignment uses
characters, so several characters in one timed word share its bounds. Reports
retain every error and matched/reference/unmatched unit counts. p50 and p95
use linear interpolation at `(n - 1) * percentile`; absent matches yield null.
Read timing errors alongside match counts: omissions and substitutions do not
become zero timing errors, and repeated text can make lexical matches ambiguous.

For clips tagged `music` or `silence-control`, a repetition loop is a maximal
adjacent run of a normalized phrase of 1–8 units repeated at least three times.
Scanning proceeds left to right, choosing the shortest qualifying phrase and
counting each disjoint run once. A silence hallucination is one control clip
with any normalized emitted text; empty success counts zero. Music alone does
not imply silence. These are review heuristics, not deletions or proof of an
engine error. Failed and partial attempts retain diagnostic scores but are
ineligible for qualification totals.

### Measurements and retained output

Each `<recording-id>/run-NNN/` contains
`report.json` (`ai-transcribe-local-benchmark/5`). Local worker attempts retain
`request.json` and raw `worker.jsonl`; cloud attempts retain their registered
jobs under `jobs/` and wire requests/responses in the recording's `media/`
bundle. The report retains annotations,
owned asset identities, observed engine versions/device/compute, effective
options, lifted words, scores, terminal status and timing. Missing, interrupted
or partial terminal output cannot qualify as a complete run. The recording's
`media/` evidence bundle retains input audio, reference PCM, preparation logs,
clock mapping, map and plan. `corpus.json` retains the exact manifest bytes and
`settings.json` the selected settings. `summary.md` is refreshed after each
attempt and includes per-clip rows and per-language totals. `summary.json`
retains structured accuracy, stratum metrics and optional cloud observations.

Wall times distinguish worker load, PCM decode and exhausted-generator
inference. Worker elapsed includes launcher preflight and process startup.
RTF divides wall time by the prepared recording duration, counting each core
once rather than double-counting padding. `rtf.worker` measures the fresh-worker
attempt; `rtf.inference` excludes load, decode and startup; `rtf.with_media_stages`
adds shared acquisition/preparation/map/plan/classification time to worker elapsed. The
shared stage cost is counted once for each hypothetical standalone attempt.
Inference RTF is not a measured warm end-to-end run or a warm reload benchmark.

Memory is sampled around worker execution, every 0.5 seconds by default.
RSS is the sum of the benchmark process and its descendants' resident bytes
from Linux `/proc`; it includes harness overhead and may double-count shared
pages. VRAM uses `nvidia-smi` total memory used per GPU, retaining baseline,
peak and capacity. The summary reports peak minus baseline as
`Peak VRAM above baseline MiB`. Concurrent application allocations or releases
can affect this delta; it is not an isolated worker allocation. Sampling can
miss short peaks. Absent tools, unsupported
metrics and query failures have explicit unavailable reasons and absent peaks,
never fabricated zeros. A failed query after successful samples retains the
observed peak with status `partial`; it does not claim a complete observation.
Queries are bounded to two seconds.

Set `settings.resident_context` to describe the operator-observed dictation
load. The harness records that assertion; it neither starts nor frees another
application. Repetitions retain separate evidence. Actual GPU qualification,
resident-load comparisons, bounded batching and warm reload experiments require
operator-run measurements. Reports support dated catalog observations; they
do not change defaults automatically. The cloud runner and `bench.toml` retain
their independent paid-pass controls.

### Route and pass arms

Each `[[settings.arms]]` table has a unique safe `id`, a transcription `route`
and an optional `passes = ["qwen3-align"]`. Supported routes are
`local:faster-whisper`, `local:cohere-transcribe` and `retained:cloud`.
Faster-whisper arms use `models` and `compute_types` lists and native timing;
they have no auxiliary passes. Cohere supports text alone (`passes = []`) or
serial Qwen alignment. CUDA transformer stages select BF16; CPU selects FP32.
The `models`/`compute_types` settings shorthand describes a native Whisper arm.
`routes` is rejected; a route ID never implies an alignment pass.

```toml
[settings]
profile = "cuda"
repeats = 1

[[settings.arms]]
id = "cohere-align"
route = "local:cohere-transcribe"
passes = ["qwen3-align"]

[[settings.arms]]
id = "retained-cloud-align"
route = "retained:cloud"
passes = ["qwen3-align"]
[settings.arms.bundles]
synthetic-conversation = "/srv/private-evidence/recording/evidence"
```

Retained bundle mappings belong in a private config outside the repository.
Each bundle must have a successful cloud transcription, verified artifact
closure and reference PCM and clock identical to the benchmark recording.
The harness copies that evidence into its private output and aligns the exact
retained window hypotheses. It never submits cloud transcription. Missing
recording mappings are skipped with a reason. A changed or mismatched source
refuses execution. The source bundle remains immutable. Retained arms also
support `passes = []` for scoring existing timing.

Cohere requires an already verified `cohere-transcribe` alias and its installed
runtime family; an alignment pass independently requires verified `qwen3-align`
assets. Setup is documented in
[local runtime management](../docs/local-runtime.md#composed-route-setup).
The adapter retains the capped child plan, raw stage requests, hypotheses,
alignment units, identities and projections in the recording's evidence bundle.
Reports attribute transcription and alignment separately. Truncated transcription
does not dispatch alignment. Failed passes preserve supplied text; null word
intervals remain null and share their containing utterance's core text scoring
window, never supplying word-boundary error. Partial attempts stay diagnostic
and do not qualify.

Each local stage reports its own sampled baseline and memory peak as well as
load/inference time and admission evidence. Total pipeline memory is sampled
separately. Peaks are total device usage, including resident applications;
per-stage deltas are peak minus that stage's baseline. The Cohere BF16 catalog
requirement is measured: 4,919 MiB above baseline on an RTX 3080 with batch-one
windows of at most 35 seconds. Admission adds its configured margin. Qwen3
memory remains a duration-scaled estimate until stage measurements qualify it.
No corpus or model weights belong in this workspace.

### Region policy arms and audits

Production family defaults are `observe`, including Cohere; provider
registration alone does not enable exclusion. The benchmark's gate arms supply
the consumer qualification evidence. Once the control-insertion, subtitle and
ungated Whisper audits pass on the corpus, the operator enables Cohere gating
with `mode = "gate"` and `requires_regions = true` in
`[regions.cohere-transcribe]` in the provider settings. Benchmark arms request
their modes explicitly and do not change those settings.

`settings.region_policies = ["off", "observe", "gate"]` expands each local arm
across the three policies. An arm can override this list. Each recording has
one `classify-regions` pass shared across engines, compute types and repetitions;
selection remains specific to each arm. Shared classification wall time and
sampled memory live in `preparation.regions`. `settings.region_provider` names the
registered provider (default `phonotope`). Optional `[settings.region_options]`
and `[settings.arms.region_options]` tables freeze `vocal_threshold`,
`min_skip_seconds`, `bridge_seconds` and `padding_seconds`. Their defaults are
vocal score 0.20, minimum skip 30 s, bridge 2 s and padding 1 s, inherited from
`RegionPolicy`. The qualification source is phonotope's `docs/qualification.md`
at revision `23345f3`. The consumer policy uses the maximum of speech and
singing on each native AED frame, strictly below the threshold. Both states
must fully contain the frame as present or absent, without overlap with an
uncovered span. It retains interior gaps of at most 2 s,
and measures the minimum before padding both candidate ends, including
recording edges. Detector-classified vocal presence remains selected as an
additional conservative veto; music does not participate in exclusion.
Fully non-vocal recordings dispatch the retained edges under these defaults.

Off uses the fixed plan. Observe records labels, a native-evidence reference and
hypothetical skips while selecting all samples. Observe projections and gate
arms use the same merged decision cells and selection policy. The detection
record references the digest-bound binary track; region maps store cells merged
by trusted-low, trusted-high or untrusted/vetoed decision, with frame ranges and
vocal minima/maxima. Plans reference their region maps instead of copying cells.
Observe uses the same executable cores, input padding and capped subdivisions
as off mode. Without skips, gate reproduces the off-mode executable plan.
With skips, contiguous selected spans supply cores; fixed boundaries inside
those spans do not create extra cores. The capped planner reserves at least
2 seconds per subdivision, merging short split remainders into neighbouring
cores within the input cap. Naturally shorter selected spans, including
recording edges and vocal islands, remain intact. Gate uses the policy padding
and selected inputs capped at 60 seconds for
faster-whisper or 35 seconds for Cohere. Empty selection records
`abstained`, attributed exclusions and zero dispatch; it loads no recognizer or
aligner. An unavailable or failed region pass, including an invalid provider
bundle, skips observe/gate arms and automatic auditors with its exact reason
and typed problem. These skipped attempts perform no ASR or model preflight;
the matrix continues with the remaining recordings.
Corrupted retained media fails bundle integrity validation.
Registering a compatible phonotope executable enables classification. Detector
crashes and timeouts retain execution-failure reasons; invalid bundles retain
integrity-failure reasons. Preview performs no detection.
Retained-cloud arms should use `region_policies = ["off"]`: frozen cloud text
cannot be redispatched under another policy without a transcription request.
Requested non-off retained arms are skipped with that reason.

A successful, ungated large-v3 result supplies the Whisper auditor for its
recording and repetition. FP16 is preferred over INT8_FLOAT16 when both exist.
If no large-v3 off arm is configured, the matrix appends a reserved
`whisper-auditor` arm (CUDA FP16 or CPU INT8) for each repetition. These auditors
run only with available region evidence and installed assets; missing assets
leave an explicit unavailable audit. There are no automatic downloads. CPU
Whisper arms accept INT8; the CUDA matrix accepts FP16 and INT8_FLOAT16.

Each report and `summary.md` includes:

- Selected core seconds from selected map intervals, counted once on the
  prepared reference clock before chunk subdivision and input context.
  Pure non-vocal controls report `untrusted_frame_floor_seconds`: selection
  with every trusted native vocal score zeroed while retaining untrusted cells,
  UNKNOWN classifications and UNKNOWN selections,
  minimum run duration, bridging, candidate-boundary padding and uncovered
  samples. Trusted detector-classified vocal-presence vetoes are disabled for
  this counterfactual so false alarms remain visible. The floor includes edge
  padding and the uncovered tail; it is not the raw duration of uncertain cells.
  `control_core_limit_seconds = untrusted_frame_floor_seconds` uses that
  floor as the complete tolerance. `false_positive_excess_seconds` is selected time
  minus the floor, clamped at zero. `control_core_passes` compares integer sample
  counts against the limit. Missing native evidence retains null measurements,
  rather than a zero floor or a pass. Recording rows show floor, excess, tail,
  limit and result; stratum totals retain floor/excess sums and availability.
- ASR seconds actually dispatched, from retained `chunk-start` sample bounds;
  this includes padding and counts only started windows. Retained cloud arms
  dispatch zero new ASR seconds. Alignment seconds are separate stage timings.
- Normalized inserted characters for `music`/`silence-control` recordings with
  explicitly empty reference windows, and repetition loops for music/silence
  controls. Lyrics-bearing songs do not assert empty reference text.
- A subtitle audit of normalized reference units whose complete display interval
  is contained in a skipped run, plus a conservative count of any overlap.
  Every unit in a subtitle segment inherits its display interval; the harness
  does not invent word timings. Reports retain the offending text, intervals
  and regions. English/Portuguese units are words; Chinese units are folded
  characters. Missing subtitle annotations yield an unavailable audit.
- The same subtitle audit for would-be-skipped runs, including off/observe arms,
  and an ungated large-v3 word audit over those runs. Null/non-word timing cannot
  supply the Whisper audit. Missing or failed auditors remain unavailable.

`summary.json` (`ai-transcribe-local-benchmark-summary/4`) retains language
accuracy totals and region metrics per stratum
(language × each category tag, or `untagged`). The Markdown summary presents
both recording and stratum rows. Policy options are part of group identity.
Recordings with multiple tags appear in each stratum. Eligible, observed and
attempted counts stay separate; partial worker output remains diagnostic.
Unavailable audits are never zero-word passes. Attributed abstentions can enter
policy evaluation and accuracy totals; they do not claim completed recognition.

These measurements supply controls and subtitle/Whisper audits for gate
qualification. On pure non-vocal controls, gate acceptance requires ASR
selected core time of at most the untrusted-frame floor per control, and at least 95% fewer inserted
characters versus ungated transcription. At 1 s padding, a fully trusted,
continuously non-vocal control has 2 s of floor and selected core, a 2 s control
limit, and 4 s of dispatched input. A 20 ms uncovered detector tail gives a
2.02 s floor, a 2.02 s limit and 4.02 s of input. Interior uncertainty can raise
the floor further through minimum-run, bridging and padding rules.
Input dispatch includes chunk context and
is reported alongside for information. Gate acceptance also requires
zero subtitle units in skipped runs and review of the Whisper findings.
Public vocal stems must independently show at
most 0.5% of vocal duration inside would-be-skipped runs. Subtitle windows are
creator display evidence, not verbatim transcripts; their coverage must be
checked before interpreting zero findings. Thresholds are starting values,
not calibration guarantees. The operator annotation remains separate evidence;
Whisper recall must be qualified before changing its default observe policy.

Retained control rows can be recomputed without acquisition, detection or ASR:

```bash
uv run python war/control_audit.py /srv/bench/runs/example \
  --output /srv/bench/runs/example-control-audit.json
```

The reader accepts benchmark reports `/3` and `/4`, verifies each retained media
bundle, follows the region pass and executable plan to their selection maps,
and uses the digest-bound native vocal evidence for the floor. The separate
`ai-transcribe-control-audit/1` report records input hashes, selection metrics,
insertion reduction against the matching off arm and criterion outcomes.
Insertion counts are recomputed from a unique verified projection matching
the plan and retained pass references. Each count names its projection and
manifest digest. Counts without a usable projection are explicitly
`report-sourced`, with a reason and report digest; hashing a report does not
bind its transcription to the media bundle. Historical phonotope v1 evidence
is reported separately from bundle integrity and remains usable for audits.
It preserves the original worker status and qualification eligibility;
diagnostic control passes do not certify failed workers or other gate audits.
Unavailable evidence stays explicit. The output path must not exist and source
reports are never overwritten.

Word-boundary annotations accept `reference` provenance per word or inherited from
the window: `confidence` (`provisional` or `hand-checked`), a `producer` object
with `engine`, `model`, `revision`, and a `text_source` object with `sha256`,
`kind`, `divergent: false`. Hand-checked boundaries also need `checked_by`.
Known divergent subtitle text cannot supply an alignment reference. Legacy labels
without provenance remain `unverified-reference-difference`.

Timing reports label provisional references as agreement with their producer.
Matching aligner self-comparisons and comparisons with an unattributed hypothesis
producer are excluded. Only hand-checked references support boundary-error claims.
Slicing retains provenance. Mixed quality appears as `mixed-reference-differences`
with separate comparison groups; it must not be presented as aggregate accuracy.
Per-language totals pool text accuracy across bases, while their timing keeps
one comparison group per basis; `summary.md` lists those groups side by side
in one row.

`retention_inventory.py --root PRIVATE_BENCH --references PROJECT_JOURNAL
--output PRIVATE_INVENTORY.json` creates an exclusive, read-only inventory of
recognized bundles, logical manifest identities, sizes and textual reference
sources. Links are retained and never followed. Cited bundles and bundles with
unproven ownership or reference closures are kept. The inventory explicitly
marks its reference scan incomplete and never authorizes deletion.

Pruning requires a closed series, excluded writers, complete qualification,
config, job, contribution and source-manifest references, and a frozen inventory
rechecked before deleting proven-unreferenced closures. Corpus, source notes,
configs, spend ledgers, summaries, audit JSON and qualification originals are
retained. Kept bundles use the archive API with logical-digest verification;
no bundle removed by a later pruning operation is described as replayable.
