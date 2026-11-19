# Evidence passes

Text, timing, language, region labels and speakers are independent evidence
layers. A pass has an attributed producer, an explicit kind, exact inputs,
effective options, outputs and an outcome. Auxiliary `pass-plan` records retain the selected
provider identity, input digests, options and sample clock before worker
dispatch. Alignment plans directly reference any consumed language passes.
A request authorizes its recorded
pass plan; missing capabilities never authorize an unrecorded model invocation.

## Passes and requests

| Kind | Inputs | Outputs |
| --- | --- | --- |
| `transcribe` | Reference PCM, segmentation, chunk plan, optional language evidence | Raw hypotheses, text, native timing and language when supplied by the engine |
| `align` | The same reference PCM and executed windows, exact retained hypotheses, language hints or observations | Raw alignment predictions, matched word intervals and unmatched units |
| `identify-language` | Reference PCM and executed windows | Per-window language code, probability and full language probability distribution |
| `classify-regions` | Reference PCM, sample clock, initial fixed map/plan, pinned executable | Attributed full-duration region map or an explicit unavailable/failed layer |
| `identify-speakers` | Reference PCM and windows | Attributed speaker observations; reserved for additional diarizers |

`--timestamps chunk` requests text with the available timing; finer timing is
deferred. `segment` and `word` request those timing layers explicitly. Native
timing satisfies the request directly. An untimed or chunk-only text route plans
an explicit Qwen3 `align` pass for a word request. A qualified cloud route keeps
native words for each window whose generation lookup confirms the qualified
identity. When any window lacks accepted native words, the `align` pass runs and
supplies timing only for those windows. Segment requests retain the
route's native eligibility contract. A supplied `--language` is a supplier hint,
not model identification. With no hint, Cohere plans an `identify-language` pass
using verified faster-whisper assets. No runtime installs or model downloads
occur during these operations. Missing assets are recorded as unavailable.

Each `transcription-passes` entry includes `kind`, route, inference reference,
executed and source plan IDs, inputs with artifact SHA-256 and byte lengths,
output references and status. References establish bundle closure; digests bind
the exact consumed bytes. Alignment consumes a transcription inference record
and its retained worker output, not a rendered Markdown transcript. Language
consumption binds the language pass record and the window ID. Workers execute
serially, with independent preflight and resource admission.

## Region classification and selection

`classify-regions` observes the exact prepared 16 kHz signed 16-bit mono PCM.
Its `pass-plan` binds the preparation, initial fixed map and plan, their input
closure digests, sample clock, executable path/hash/version, verification
observation and CPU execution options before adapter invocation. The
`evidence-pass` binds the returned detector map and any retained provider files.
One detection is shared by routes using that provider; each route applies its
own [region policy](evidence-provider.md#requests-jobs-and-bundles).
Language identification and recognition consume that route's selected windows.
The transcription summary's `regions` group names the classification passes,
their providers, statuses and retained pass-record references.

`ai_transcribe.region_pass.RegionAdapter.observe` receives the prepared audio,
verified executable, private work directory and execution options. It yields
publication requests for native artifacts and returns an attributed
`SpeechMap` with their acknowledged references and an optional path to the
observed vocal track. It verifies any provider echo of the PCM digest, rate,
sample count and clock before returning. The path is a scratch input for
region selection and benchmark frame audits. It is valid while the caller's
region work scope is open. The caller releases that scope after all consumers
finish, including on exceptional exits. The native artifacts and track
digests in the evidence bundle remain available to later readers.
The consumer validates map lineage, full coverage, sample-aligned boundaries
and unchanged PCM and executable bytes. Invalid maps or changed PCM refuse
inference; detector execution failures select audio with exact
`classification-unknown` coverage. Uncertain cells use `Selection.UNKNOWN` in
the detector map and remain selected without claiming detector failure.
Continuous-absence gating requires evaluated speech and singing interval
maxima declared by `options.score_aggregation = "maximum"`; averages cannot
justify exclusion. Raw evidence and consumer selections remain separate.

`PhonotopeRegionsAdapter` calls the registered executable's `detect` command
with the prepared WAV, complete-file SHA-256, sample count and literal clock,
then calls `verify`. Unsupported versions of phonotope's CLI or bundle contracts
make regions unavailable with executable-registration or policy-change recovery.
Executable ingestion uses the strict v1 reader, rejecting unknown or duplicate fields, invalid scores and
identity mismatches. Energy options, class hysteresis and segment hysteresis
require the closed `rule: "consecutive-on-hysteresis-v1"` identifier, including
energy evidence with no silence segments. Missing and unknown rules are refused
at ingestion. Retained historical v1 documents omit these rules; verified
intact bundles report historical compatibility without blocking conversion,
export or enrichment. Their native tracks remain readable for region audits.
Detector options accept optional `cpu_identity` with its architecture, sorted unique CPU models and sorted unique feature sets. The
original identity is retained in the detector map and provider evidence; its
absence does not establish CPU equivalence. A non-null CPU identity requires
resolved device `"cpu"`; a null identity has the same meaning as an absent
identity. The bundle's producer name and
release version must match the pinned executable's `--version`; a mismatch is
an integrity failure.
Clock comparison preserves binary64 values, including signed zero. Invalid
input or bundle integrity (`integrity`, exit 4) refuses recognition.
`metadata-limit` (exit 4) makes regions unavailable for that input without
retrying detection. Observe continues with fixed segmentation; gate continues
only when `requires_regions` is false. The problem retains the metadata-limit
cause separately from integrity failures.
`asset-integrity` (exit 9) means the executable's embedded assets are corrupt:
regions are unavailable, with recovery to register an intact executable.
It never becomes an input or evidence refusal and is not retried. Detector
crashes, timeouts and non-integrity execution errors leave region evidence unavailable and fail open
to fixed segmentation, retaining their typed cause. Each `detect` and `verify`
call has a timeout of `120 + 120 * duration_seconds / 3600` seconds. The per-hour
allowance is about 17 times the measured single-thread cost of 7 seconds per
audio hour, with a two-minute startup allowance. A timed-out process is killed
and reaped before fallback.
Detection explicitly requests CPU execution with one AED thread. The reader
requires the requested device and thread count to agree with that profile;
a successful learned pass must resolve to CPU. The resolved `device` member is
required and may be null only for a pass that did not succeed. Non-null device
names must be nonempty. Unavailable and unrequested passes may retain a resolved
device and CPU identity when the provider resolves; a resolved device does not
establish that a pass executed. The reader
retains each class's positive `smoothing_frames` with its
hysteresis. Native frames supply selection scores; verified smoothed states
and hysteresis determine active labels.

Detection always runs against the reference PCM; retained region bundles are
historical outputs and are not reused for detection. Bundle inspection accepts
the settled contract and the last pre-settled shape with rule-free options and
a non-nullable device. Historical compatibility validates CPU identity structure
but permits an empty device name and does not bind CPU identity to device `"cpu"`.
Settled documents and executable ingestion require both consistency checks.
Compatibility states apply only to evidence documents;
manifest and partition contracts are shared by both shapes. Incompatible
retained evidence reports the settled reader's contract mismatch. The
executable verification cache remains scoped to executable identity and bytes;
evidence contract compatibility does not invalidate its entries.

Every manifest, evidence document, partition and native track is retained by
digest in the consumer bundle. The detector map records the original member
names and their retained references so the flat phonotope bundle can be
reconstructed for verification. It also records per-pass outcomes, label states,
detector-native namespaced scores, fusion and disagreement evidence. Native
tracks supply AED speech/singing scores. The detection map's
`options.vocal_evidence` contains a compact retained-file reference, native
descriptor/digest, frame grid and fully trusted sample spans. Native rows stay
in the binary sidecar; selection streams and rechecks its complete digest.
Frame starts are `origin_samples + i * hop_samples`; ends are clipped to the
input sample count. A frame is trusted only when both vocal classes fully
contain it in a present or absent state and no uncovered span intersects it.
Uncertain and unevaluated states do not establish trust. Partition and region
maxima describe labels; partition segment maxima preserve hysteresis activity. Scores remain
uncalibrated. Energy-only output cannot establish vocal absence. Unsupported
or unevaluated vocal states produce selected unknown regions. Uncovered vocal
spans stay selected with unknown classification.
The [native-frame parity contract](frame-level-gating.md) documents exact
selection and golden vectors from phonotope's qualification policy.
Failed or unavailable subpasses keep their outcomes and any verified score
prefix; available region evidence carries a partial pass result. Exit 0
establishes durably synced publication, not successful AED execution.
`published-unsynced` (exit 8) retains a summary of a bundle verified in staging
and published, with unconfirmed parent-directory durability. The adapter reads
that summary and runs destination verification without redetecting; only a
matching verified summary authorizes use. The detector map's
`options.phonotope_execution` records the detect and verify statuses and exit
codes, including the publication sync error. Only a successful
vocal pass with native scores covering a span can establish absence there;
failed, unavailable and unrequested vocal passes keep audio selected,
including any retained prefix. `invalid-scores` is a typed failed-pass code.
An unavailable CUDA AED request can publish energy-only evidence with exit 0.
Default detection requests energy and FireRed AED. Both pass records remain
present when a pass is omitted; unrequested passes have no sidecar and do not
establish absence. AED supplies speech, singing and music; energy silence or
other sound cannot independently exclude audio.

Disagreements retain their `kind`, subject label and each observation's own
label. Observation identity is `(pass_id, label)`, so a silence/learned conflict
can retain both capability states from each pass. Detector maps associate
conflict indices with their sample cells. Consumer maps retain the full
disagreements. Projections attach `region-conflict` reviews to intersecting
utterances or coverage through the recorded source clock for presence conflicts
and silence/learned conflicts lasting at least one reference-audio second by
default. Short energy pauses within smoothed learned presence retain evidence
without a region review. Evaluated non-vocal text and empty vocal output have
separate reviews. [Projection review policy](evidence-provider.md#projection-review-policy)
defines the thresholds and measurement basis. Conflicts preserve all supplier
labels and states; a positive vocal observation stays selected.

Register a regular executable by absolute path:

```sh
ai-transcribe local runtime register phonotope /opt/phonotope/bin/phonotope
```

The opt-in integration test runs CPU detection and verifies synthetic bundles
against a real executable when `PHONOTOPE_BIN` is set:

```sh
PHONOTOPE_BIN=/opt/phonotope/bin/phonotope uv run pytest -q tests/publication/test_phonotope.py
```

With `regions.mode` `auto` and no provider registered,
route planning resolves the mode to `off`. No region pass is requested; the
regions layer is `not-requested` and transcription completeness is unaffected.
The request keeps `auto`; the route plan records
the mode it resolved to. A registered provider resolves `auto` to
`observe`. Registration errors and changed binaries retain that mode
and their typed verification errors.

`observe` or `gate` requests the
region pass even without registration: the layer is unavailable and fixed
segmentation applies. With `requires_regions`, the route refuses before ASR with
registration or explicit policy-change recovery. Detector failures also refuse
when regions are required, retaining retry or explicit policy-change recovery.
Requested unavailable or failed
regions make a successful transcription partial; their recorded cause remains
visible. `--regions off` requests the fixed pipeline without a region pass.

If policy selects no cores, transcription records an `abstained` pass with
result `none`; no ASR, language or alignment worker runs. The empty projection
contains attributed exclusion coverage. It does not assert that recognition
completed with empty text.

The `evidence-layers` record uses `ai-transcribe-evidence-layers/2`; bundles
written with `/1` keep it and still verify. Each layer records its requested
detail, state, reason and supplier references. States are `available`,
`not-requested`, `deferred`, `unavailable` and `failed`.
The speakers layer records the requested mode (`require`, `prefer`, `optional` or
false), `scope: chunk`, and per-chunk lists from each chunk's final successful
cloud request: `supplied`, `empty` (no nonempty text), `omitted` (labels missing
on nonempty text, reason `provider-omitted-requested-speakers`), `unconfirmed`
(supplier identity not confirmed, `unconfirmed-supplier-identity`) and
`unsupported` (the route did not apply speakers, `route-unsupported`). It is
`available` when supplied chunks leave none missing, `successful-empty` when
every chunk is empty, `partial` when some are supplied and others missing, and
otherwise `failed` for omissions or `unavailable`. Required speakers that are not
`available` or `successful-empty` make a successful transcription partial;
preferred and optional speakers never change completeness.
The word_confidence layer records the requested mode, `scope: word`, the
word-observation sidecar in `suppliers`, and per-chunk lists: `supplied`, `empty`
(no text), `omitted` (producer-timed words without a native value, reason
`producer-omitted-word-confidence`), `untimed` (text without producer-timed words,
such as degraded or aligned timing, `native-word-timing-unavailable`) and
`unsupported` (the producing route does not apply word confidence,
`route-unsupported`). Its state follows the speakers rules, and a required layer
that is not `available` or `successful-empty` makes a successful transcription
partial. Without a projection from any route it is `unavailable` with
`text-unavailable`.
`available_detail` records the richest timing actually present independently
of request state; a native pass can supply finer timing incidentally.
`not-requested` means an optional layer has no request; `deferred` means its
request is intentionally postponed (including finer timing with chunk output).
`unavailable` means a planned producer could not run; `failed` means it ran but
did not supply the requested evidence. Successful text survives a timing failure.
Partial recognition, truncation and unsupported identified languages retain
their own per-window outcomes and never become successful-empty text.

## Completion and partial evidence

An alignment pass succeeds when its worker completes without an execution
error and places at least one valid positive-duration interval for nonempty
supplied text. Intervals must be finite and inside their retained input window.
The rule applies across the pass; it has no minimum match percentage. All-empty
text inputs complete as successful-empty. Unmatched units and controlled
unsupported-language windows make the result `partial` while processing stays
`succeeded`. Every align entry retains `alignment.matched_units`,
`alignment.unmatched_units`, the full indexed unit observations, input-relative
timing basis and unavailable-window outcomes. Null intervals remain null and
produce attributed review flags. They never produce interpolated word times.

An aligner execution error, interrupted/incomplete execution, or nonempty text
with zero usable placements fails the pass (`cancelled` stays separate).
Preflight, resource and input-limit refusals are `unavailable`, with
`alignment-unavailable` recovery. `alignment-failed` names actual errors or
zero usable placement. Failed alignment preserves source text and successful
prior timing.

ASR generation-bound exhaustion and unsupported-language windows are controlled
partial outcomes. If every selected window has an observed outcome and at least
one completed, processing is `succeeded` with a `partial` result. If no window
completed, processing is `failed` and yielded hypotheses remain partial. Actual
execution errors remain failures. Truncated ASR never triggers alignment or a
replacement transcription pass; completed and truncated hypotheses retain their
own window outcomes and coverage.

Job aggregation uses the same pass statuses for transcription and enrichment:
cancellation takes precedence, then indeterminacy, then actual failure. A job
with a successful pass and unavailable companion layers succeeds with a partial
result. A job whose requested passes are all unavailable is unavailable. Any
partial pass or missing requested layer makes the result partial independently
of processing. Reference integrity and context currency retain separate axes.

## Selection and projection

Layer selection is independent: explicit supplier selection, then native,
aligned, derived and chunk evidence, in that order. A tie keeps the earlier
successful pass in the recorded pass order. Failed observations cannot replace
successful evidence; usable matched units from a partial alignment may contribute
while unmatched units retain their original text and timing. A language hint
has explicit precedence but remains identified as a hint. Selecting timing never
substitutes another recognizer's text.

`layer-selection` records use `ai-transcribe-layer-selection/1`. They map each
projected utterance and word index to the supplying text, timing and language
pass references, exact source utterance or window, and selection basis. Speaker
and region-label entries name their observed values and supplying references.
Utterance references and projection header references include the supplying
records. Header options name the selection record. Existing transcript wire
fields retain their meanings; language observations live in referenced evidence.
Region labels and speakers retain their existing attributed representation.

Converters use the selected projection's richest qualified timing. Alignment
word spans provide aligned utterance spans; unmatched words remain null rather
than interpolated. Markdown marks approximate chunk timing, VTT carries a NOTE,
and SRT records the chunk-only limitation in its conversion descriptor.
Segments JSONL retains timing origins and evidence references. Conversion
descriptors bind the merged projection and its containing manifest, preserving
the path to per-unit supplier evidence. The transcription-summary record's
options name the text, timing and language supplier records; its data retains
`ai-transcribe-transcription-summary/1` and its established fields.

## Contributions over retained evidence

`enrich` accepts a job handle or bundle directory, verifies its complete closure,
and submits a separately keyed provider job. Its request freezes the source
manifest digest, selected projection digest, pass options and selected runtime
and model identities. The same inputs and operation key replay the established
job; indeterminate attempts cannot redispatch. Default enrichment keys are
derived from the complete request identity. Local enrichment identity excludes
cloud price-observation dates; a calendar advance cannot redispatch the same
local pass. An explicit key with different
inputs receives `operation-key-conflict`.

A contribution uses `ai-transcribe-evidence/1` as its immutable containing
manifest. It preserves the source content job ID and inherited artifacts
as logical bytes, has a distinct bundle ID, and adds a record of kind
`contribution` with data schema `ai-transcribe-contribution/1`:

- `source`: original bundle ID, content job ID, manifest SHA-256, and a
  retained source-manifest artifact reference;
- `consumed`: exact source projection, preparation, segmentation, executed
  plan and inference artifacts, including path, SHA-256 and byte length;
- `operation_job_id` and `request_sha256`: the job and exact request that
  authorized this contribution;
- `passes`: contributed pass references and outcomes;
- `projection`: merged projection reference and ID;
- `summary`: an `enrichment-summary` record using the consumer summary data
  schema and explicit supplier options;
- `correction`, on a [transcript correction](transcript-corrections.md) only:
  the transformation record and the corrected projection artifact and ID.
  Its `projection` is the untransformed selected projection, `passes` is
  empty and `summary` is the source summary.

Inherited summaries describe their original projections. The contribution
record selects its merged projection and enrichment summary. Consumers verify
the source-manifest digest and every inherited artifact against that manifest,
then the contribution's ordinary closure and consumed digests before merging.
The source bundle directory need not remain accessible because its exact
closure is retained in the contribution. Cited media remains external to that
closure and must be resolved for passes that consume audio. Chained contributions preserve these bindings.
Primary bundles stay unchanged; consumers that ignore contributions continue
to read their existing summary and projection contract. Contribution ingestion
is a separate consumer operation and never overwrites source evidence.

Retained reference PCM is reused verbatim. If it is disposable, preparation
uses the [source resolver](evidence-storage.md#source-custody), reproduces
prepared audio with the recorded recipe and composes the recorded source offset.
`enrich --source-path /srv/media/recording.webm` supplies a candidate; Python
callers pass `source_path` to `enrich`. The enrichment request freezes that path
and its custody configuration. The request digest binds those locations and
settings because they authorize the exact source-discovery execution of a queued
job. Registered custody attachments are frozen by location and manifest digest,
verified and imported before audio preparation. Missing or failed optional
attachments at submission are reported as custody warnings; frozen attachments
must still match when execution begins. Changing these bindings requires
a distinct request, even when the source bytes match.
PCM digest, sample count, sample rate and source clock
must equal the original preparation before a pass runs. Clock equality alone
cannot authorize different samples. A mismatch is a typed refusal with no
inference. Qwen3 alignment admits inputs of at most 300 seconds, measured from
the worker's rounded reference-sample bounds. The
[pinned model card](https://huggingface.co/Qwen/Qwen3-ForcedAligner-0.6B-hf/blob/c07281df297b9905d24a508279258cccf987a064/README.md)
declares five minutes. Cohere's 35-second ASR limit is independent. Default
60-second cloud cores and their padding fit the aligner's limit. Windows
exceeding an aligner's input limit are explicit
unavailable outcomes; text is never divided by guessed character timestamps.

## Everyday workflows

MAI-Transcribe-2 supplies text and qualified native word timing; Qwen3 alignment
is a separate local timing layer:

```bash
ai-transcribe /srv/media/recording.webm \
  --model openrouter:microsoft/mai-transcribe-2 --language pt --timestamps word
ai-transcribe /srv/media/recording.webm \
  --model openrouter:microsoft/mai-transcribe-2 --timestamps chunk
ai-transcribe evidence enrich JOB_ID --align --language pt
ai-transcribe /srv/media/recording.webm --model local:cohere-transcribe
```

The first request keeps native MAI-Transcribe-2 words where the generation lookup
confirms the qualified identity and uses local alignment timing only for windows
without accepted native words; each pass retains its producer and exact inputs.
The second defers word timing. Enrichment aligns every window of the existing
cloud job's default plan, including windows with native words, and prints
contribution and selected projection handles for conversion. The source closure
remains immutable.
Cohere without a hint requires installed faster-whisper assets and records
per-window language probabilities before recognition. Unsupported identified
languages are typed window outcomes alongside any successful windows.

## Requested layers

`layer-plan` records the selected reading and region passes, the combined quote and
each layer's planned supplier or reason for omission. The route plans reference this
decision before transcription dispatch. `layer-observations` references the final
projections, inference and preparation. It records coverage outcomes and speaker
comparisons using half-open reference sample bounds. A provider speaker label is
scoped by its supplying projection and chunk. Word confidence retains its own
projection binding in the word-observations sidecar. A comparison never transfers
words or confidence.
A local reading lists its model when the worker loaded the verified assets.
