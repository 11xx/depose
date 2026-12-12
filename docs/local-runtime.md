# Verified local transcription assets

The local subsystem owns its Python environment, engine libraries, worker code
and owned model files or manifests for borrowed snapshots. Asset management is explicit; provider jobs and everyday transcription only
consume verified assets. Status, verification and preflight require no network
and do not import an engine or load a model.

## Install and update

```sh
depose model local
depose model local --profile cpu
depose model install fast --dry-run
depose model install fast
depose model install large-v3 --profile cpu
depose model update fast
```

`model local` lists the packaged releases and checks the installed model and
runtime separately. Sizes cover the whole model repository. Add `--json`
for revision and digest details. Ready means verified files for this profile.
Actual CUDA execution also needs a compatible driver and sufficient free VRAM.
The CUDA profile is the default. CPU availability depends on the engine.

Install verifies the named release, repairs missing or damaged files and
reuses matching assets. Public downloads check free space and report byte
progress on a terminal. Run the same command after an interruption. Partial
weight files are keyed by SHA-256 under the model cache in `.downloads`.
The server can resume a range or send a complete replacement. A checksum
failure discards the partial file. The next attempt starts it from scratch.

After upgrading Depose, use `model update NAME` to apply the packaged
revision and runtime lock. Preview with `--dry-run`. If a name already points
at a different verified model, only update can reassign it through these
commands. Previous files remain addressable by digest. `model refresh`
updates cloud prices independently. Neither transcription nor a readiness
check fetches anything.

## Parakeet on CUDA

`fast` selects `local:scriptrs:cuda:parakeet-v3`. The
[scriptrs runtime](https://github.com/avencera/scriptrs) loads the
[CUDA export](https://huggingface.co/avencera/parakeet-tdt-0.6b-v3-cuda)
of [NVIDIA Parakeet TDT 0.6B v3](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3)
from verified local files. NVIDIA's weights are exported to safetensors
under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The worker uses FP16. It accepts one language hint or lets the model choose.
The available codes are `bg hr cs da nl en et fi fr de el hu it lv lt mt pl pt ro ru sk sl es sv uk`.
An input hint is not a language observation. Token confidence is uncalibrated
and remains with the native tokens. Spaces group token spans into words for
timing and overlap ownership. The raw stream also retains native chunks.

Single calls use `depose --setup fast FILE`. The default setup for other
calls and the cloud preset named `fast` are independent. Batch execution
loads a single worker on demand and releases it at exit. Each request feeds
up to eight windows at once, each at most 30 seconds including padding.
A 28 second core leaves one second of context on each side. Long recordings
use a prepared WAV on disk. Worker PCM memory scales with the batch size.
The complete source's output and evidence metadata still need working memory.

A single fast reading decodes directly from the acquired source unless
prepared audio must be retained. The `native-source` preparation record
binds the reference clock and PCM digest to those bytes. Keep the source
available for later verification or use `--keep-source` with evidence.
An explicit prepared audio request keeps the Opus preparation contract.

Directory traversal uses recognized media extensions in sorted order.
Explicit file arguments may have any extension. Batch jobs reuse Depose's
per-source checkpoint when the input and request match. A failed file is
reported and the batch exits nonzero. A shared runtime or GPU refusal stops
the queue. A cancelled file stops the run with exit 130. Resume works at file
granularity. Receipt and no-retention calls return text without a checkpoint.

## Asset verification

`depose.provider.provider_list` uses those observations for local route
eligibility. CPU and CUDA runtime identities and model manifest digests are
reported separately from hardware readiness. Catalog names `large-v3` and
`turbo` refer to locally assigned friendly names; unnamed manifests can be
selected by digest. Listing verifies bytes but does not probe a GPU or start a
worker. Installation, verification and actual execution readiness remain
separate checks.

Successful inventory verification is retained under the data root in
`local/verification` for listing, status, preflight and workers across processes.
Each asset record binds its inventory digest to every entry's path, device,
inode, mode, size, `mtime_ns` and `ctime_ns`, including directories and metadata
files. Every reuse requires an exact match; replacements, edits, additions
and deletions invalidate it. Record identity uses the resolved asset root so
cache-directory aliases share verification. Runtime identity, packaged locks and
worker-source digests are checked on every observation. Borrowed snapshots bind each
resolved blob path and its device, inode, mode, size, modification and change
times. Snapshot symlink stat facts alone cannot detect edits to shared blobs.
Missing, unreadable or corrupt records require a full SHA-256 pass. Records
are checksummed and published atomically under a per-asset writer lock.
`local runtime status --verify` and `local model verify` discard the matching records and
rehash full inventories; a failed full hash leaves no reusable record.
Workers verify their models before engine import using the same records and
rehash whenever stat facts differ. Verification observations identify
`full-sha256` or `stat-matched-record`, retain the full pass's `hashed_at` and
`hash_method`, and date each check with `observed_at`. Inference evidence retains
both runtime and model observations. Cached observations do not establish
hardware readiness or authorize dispatch.

```bash
depose local runtime install faster-whisper --profile cuda
depose local runtime install faster-whisper --profile cpu
depose local runtime status
depose local runtime status --verify
depose local runtime prune
depose local runtime prune --yes
depose local model fetch --engine faster-whisper --repo example/whisper-model \
  --revision aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa --name example-model
depose local model import /path/to/converted-model --name example-model
depose local model verify example-model
depose local model verify
```

`local runtime install` explicitly downloads Python and wheels, using `uv` to install
only binary distributions with required hashes. Locks target Linux x86_64,
CPython 3.12.15, faster-whisper 1.2.1 and CTranslate2 4.8.2. The CUDA profile
includes pinned CUDA 12 runtime, cuBLAS and cuDNN 9 wheels; the host supplies
the NVIDIA driver. Installation checks observed distribution versions, copies
the worker package into the environment and writes the runtime identity last.
A repeated installation reuses a verified matching worker or rebuilds an
incomplete, corrupt or different worker installation. A failed rebuild retains
the previous directory. Installation refuses while a worker holds the runtime.

`local runtime install` prints a short JSON summary containing `engine`, `profile`,
`lock_digest`, `path` and `verified`. `local runtime install ... --json` prints the full
installed identity retained in `runtime.json`, including its file inventory.
`local runtime status` includes each runtime's `lock_digest` and `selected_by` list of
profiles whose packaged locks select that directory. Selection is independent
of verification; an invalid selected runtime remains selected. Superseded
runtimes have an empty `selected_by` list.

`local runtime prune` prints a JSON dry run listing runtime directories selected by
neither packaged CPU nor CUDA lock. `local runtime prune --yes` removes those directories;
its result sets `dry_run` to false and marks each removed runtime with
`removed: true`. Selected directories are retained even if verification fails.
Invalid packaged locks prevent pruning. Both modes refuse if any candidate is
in use, and check all candidates before removing any. Digest directories must
be real directories; symlinks are refused. Other entries are left alone.

The launcher holds a shared OS file lock on
`runtimes/faster-whisper/.<lock-digest>.use.lock` from preflight through worker
exit and passes the descriptor to the child. An exclusive lock protects
installation and pruning. The worker's inherited descriptor keeps its runtime
protected if the launcher dies. The OS releases locks when their last holder
exits; a leftover lock file does not indicate use. Sidecar lock files remain at
stable paths outside runtime inventories and are retained by pruning.

Runtime locations are
`$XDG_DATA_HOME/depose/local/runtimes/faster-whisper/<lock-digest>/`.
`env/bin/python` runs the worker; `interpreter/` contains the owned Python
distribution. `runtime.json` records installation identity. Each lock in
`src/depose/local/locks/` has an input `.in`, hashed requirements `.txt`
and a JSON descriptor pinning the Python build, archive hash, distribution
versions and requirements hash. The lock digest is SHA-256 over canonical JSON
(UTF-8, sorted keys, compact separators, no non-finite numbers).

Resolve requirements explicitly with:

```bash
uv pip compile --no-config --default-index https://pypi.org/simple \
  --python-version 3.12.15 --python-platform x86_64-unknown-linux-gnu \
  --only-binary :all: --generate-hashes --no-header --no-annotate \
  src/depose/local/locks/faster-whisper-cuda.in \
  -o src/depose/local/locks/faster-whisper-cuda.txt
```

Use the corresponding CPU filenames for that profile. Updating a lock also
requires updating its descriptor's requirements SHA-256 and distribution map.
The Python artifact's size and SHA-256 come from its immutable
[python-build-standalone release asset](https://github.com/astral-sh/python-build-standalone/releases/tag/20261003).
Locks and installed identities use `ai-transcribe-local-runtime/1` with `kind`
equal to `lock` or `installed`. Installed records contain the lock snapshot,
lock digest, worker source digest, Python executable and site-packages paths,
observed versions, a complete file inventory, and an identity digest over the
record excluding `identity_digest`. Inventory entries contain `path`, `size`
and `sha256`; contained runtime symlinks contain `path` and `target` instead.
Workers disable bytecode writes. Extra files, missing files, changed
hashes and symlinks escaping the runtime fail verification.
The recorded worker digest must match the packaged worker source. A mismatch
refuses status verification, provider eligibility and launch with
`engine-not-installed`; `local runtime install` rebuilds the runtime at the selected
lock identity without requiring manual deletion.

## Pinned executable providers

An external provider is registered explicitly by absolute executable path:

```bash
depose local runtime register phonotope /srv/tools/phonotope
depose local runtime status --verify
```

Registration pins the resolved regular file, SHA-256, reported `--version`
and identity digest. It performs no installation or download. Status lists
these identities under `executables`. Every invocation verifies the pinned
bytes before execution and checks them again after exit. A persistent full
hash is reused only while device, inode, mode, size, mtime and ctime match;
`--verify` forces hashing. Execution uses the credential-filtered offline
environment shared by local runtimes. A replaced binary, changed registration,
missing file or retargeted path produces `executable-changed`; recovery is
explicit re-registration followed by a fresh request.

The [region pass adapter](evidence-passes.md#region-classification-and-selection)
consumes these identities. A registered phonotope runs `detect` and `verify`
on the prepared PCM; its contract reader binds the evidence to the input digest,
sample count and clock. Normal transcription performs no runtime install,
model download or GPU admission for the CPU region pass.

## Models

The advanced `depose local model fetch` command downloads
the whole repository at an explicit 40-hex commit, checking repository identity,
remote sizes, LFS SHA-256 or Git blob identities, and the complete local file
inventory before publication. A failed or partial download publishes no model
or friendly name. Model files live at
`$XDG_CACHE_HOME/depose/models/<manifest-digest>/`; the digest is SHA-256
over the canonical manifest. Downloads and imports stage on the same filesystem
and publish without replacing an existing model.
Publication fsyncs every staged file and directory before rename, then fsyncs
the model-cache directory before publishing a friendly name. A valid identical
destination is reused. An invalid destination is preserved under a unique
`.quarantine-<digest>-<suffix>` name, allowing fetch or import to publish verified
bytes at the selected digest. Quarantine entries are excluded from the inventory
listing and require deliberate operator cleanup.

`local model import DIR` requires `DIR/model-manifest.json`. A supplier can create
it offline with `depose.local.models.build_manifest(directory, repo=...,
revision=...)` and `depose.local.assets.write_json`. This observes the
files and records supplier-asserted repository provenance; it does not verify
that an imported model originated at that remote revision. A supplied manifest
must match every file before anything is copied. Symlinks, path traversal,
unlisted files and digest mismatches are refused.

`model-acquisition.json` is installation metadata outside the manifest's content
digest. Its `ai-transcribe-model-acquisition/1` record identifies `hub-verified`
fetches or `supplier-asserted` imports. Import never trusts a supplied acquisition
record. A verified fetch can establish hub provenance for identical imported
bytes; importing identical bytes preserves an existing hub observation. Assets
without this metadata have unknown acquisition provenance (`null`). Inference
evidence retains an acquisition snapshot and the summary copies that fact.

`ai-transcribe-model-manifest/1` contains `engine`, `repo`, `revision`, `files`
and `licenses`. Every file has a relative `path`, byte `size` and `sha256`.
Licence entries contain their file `path` and full UTF-8 `text`. For faster-whisper, the required
assets are `model.bin`, `config.json`, `tokenizer.json`,
`preprocessor_config.json` and at least one of `vocabulary.json` or
`vocabulary.txt`. The tokenizer must be a nonempty JSON object and is checked
independently of the weights. Other model files are retained and hashed too.

Friendly names in `$XDG_CONFIG_HOME/depose/model-names.json` refer only
to manifest digests. They never name a moving remote branch or tag. Resolve
a friendly name when preparing a request and retain that digest throughout
execution. `verify_model()` verifies the entire manifest and returns its path
and digest; transcription preflight accepts only the retained digest.
`preflight(profile, model_digest)` verifies the runtime and model
without downloading, importing faster-whisper, or probing a GPU. Typed
`LocalError` instances expose `code`, `detail` and `recovery` (`engine-not-installed`
or `model-not-verified`, naming the appropriate installation or model command).
`local runtime status` reports verified and invalid installations; `local model verify`
returns nonzero if any selected manifest fails.

XDG defaults are `~/.local/share`, `~/.cache` and `~/.config`. The advanced `depose local` commands print JSON. No asset command dispatches a transcription request.

## GPU memory admission

Before CUDA worker startup, the parent queries `nvidia-smi` for the selected
GPU's index, UUID, free and total memory. The first `CUDA_VISIBLE_DEVICES`
selector is used when present; otherwise the selected physical index is 0.
A successful observation pins the worker's visible device to that UUID, so the
worker loads on the measured GPU. CPU attempts perform no GPU probe. Admission
imports no engine stack and allocates no GPU memory.

Memory values use MiB (the catalog fields use the `_mb` suffix). The catalog
retains requirements by model and compute type:

| Model | FLOAT16 peak | INT8_FLOAT16 peak | Basis |
| --- | ---: | ---: | --- |
| large-v3 | 4200 MiB | 2300 MiB | Approximate measured peaks on RTX 3080, rounded upward |
| turbo | 3000 MiB | 1800 MiB | Conservative estimate from large-v3 and fewer decoder layers |
| Unclassified manifest | 6000 MiB | 3500 MiB | Largest catalog model plus headroom, estimated |

The configured `local.gpu_memory_margin_mb` (512 by default) is added to the
model peak. `--gpu-memory-margin-mb` or `gpu_memory_margin_mb` overrides it for a
request. Admission is a point-in-time observation, not a reservation against
concurrent allocations. CUDA workers also measure free memory before each
chunk while the model is resident. They compare that observation with the
configured margin, without adding the resident model peak again. A reading
below the margin ends the worker with `local-resources-unavailable` at the
`between-chunks` stage and releases its GPU allocation when the process exits.
Completed chunks remain in the partial evidence bundle; later chunks are not
attempted. This yield ends the local attempt and requires a fresh job after
freeing memory or selecting CPU/cloud. Every local transcription engine
reports it as a `local-resources-unavailable` problem whose recovery names
those options. It does not automatically resubmit completed audio. CPU workers do not probe CUDA; an unavailable boundary probe
is retained as `unmeasured` and permits the chunk. A boundary observation cannot
interrupt a chunk already running or reserve memory against concurrent
allocations. The load-error mapping remains the startup backstop.

Insufficient free memory refuses before starting the worker with
`local-resources-unavailable`, naming the device, required and free memory.
Recovery offers the lower-memory compute type, `--profile cpu`
when verified CPU assets exist, freeing GPU memory, or cloud.
For example:

```bash
depose /srv/media/recording.webm --model faster-whisper:large-v3 \
  --profile cuda --compute-type int8_float16
depose /srv/media/recording.webm --model faster-whisper:large-v3 --profile cpu
```

The provider never silently changes device or precision after a resource
refusal. Remaining local candidates are bypassed; cloud execution remains
subject to preference, fallback and cost policy. Neither admission nor recovery
stops another application or changes its allocations.

A missing, failed, malformed or timed-out probe allows startup with admission
`unmeasured`. Each local inference record retains `gpu_admission`: status,
device selector/index/UUID, free/total memory, model peak, margin, combined
requirement, requirement provenance and observation time. CPU attempts retain
`not-applicable`; failures before asset preflight can have no admission record.
The launcher accepts `gpu_memory_margin_mb`, `model_name` and an optional
`admission_observer` callback. A standalone launch with an unclassified model
uses the conservative catalog requirement.

Faster-whisper dictation can lease a local worker across takes with
`warm_seconds` in the selected setup. CUDA leases pin the admitted GPU UUID.
Before a resident attempt the admission check subtracts the worker's measured
VRAM from the catalog peak and reserves the remaining headroom plus the
configured margin. If per-process memory is unavailable, admission reserves
the full peak plus margin. The regular chunk-boundary check also applies.

Each take verifies the selected runtime and model. A changed identity retires
the resident worker. Its lease directory and bounded private stderr file are
removed when it closes. Exit releases the GPU allocation and the runtime usage
lock so maintenance can continue.

## Faster-whisper worker requests and output

`depose.local.launch.launch_worker(request_path, output_path,
profile=..., model_digest=..., compute_type=...)` runs an attempt inside the
verified runtime. It validates the request, creates a fresh empty hub cache,
sets offline hub flags and launches the owned interpreter with `-I -B`.
The CUDA library search path contains only the owned NVIDIA wheel libraries.
The cache is removed when the subprocess exits. Output paths must not exist;
each attempt owns a separate JSONL file.
An optional `log_path` captures worker stdout and stderr in a fresh file. The
provider retains this log separately from native output and keeps command stdout
reserved for the result envelope or everyday transcript path.
The provider's explicit local selection accepts `--profile cuda|cpu` and
`--compute-type float16|int8_float16|int8`. CUDA uses FLOAT16 by default, with
INT8_FLOAT16 as a lower-memory recovery option; CPU uses INT8. Effective requests
retain these choices before execution. A load allocation failure is
`local-resources-unavailable`, preserving its native message and requested
settings. Recovery uses a fresh provider submission; it does not resend the
established job or modify verified assets. The CPU alternative is offered only
when its owned runtime and the same model are verified.

The runtime usage lease spans log setup, execution and interruption cleanup.
The worker inherits the lease fd.

Transcription requests contain these fields, with bounds in seconds of the prepared
audio:

```json
{
  "audio_path": "/path/to/prepared.wav",
  "language": "auto",
  "decoding": {
    "vad_filter": false,
    "temperature": 0.0,
    "beam_size": 5,
    "condition_on_previous_text": false,
    "word_timestamps": true
  },
  "chunks": [
    {
      "id": "chunk-1",
      "core_start": 0.0,
      "core_end": 60.0,
      "input_start": 0.0,
      "input_end": 61.0
    },
    {
      "id": "chunk-2",
      "core_start": 60.0,
      "core_end": 120.0,
      "input_start": 59.0,
      "input_end": 120.0
    }
  ]
}
```

`language` accepts an engine language code, `auto` or null. Chunk IDs are
unique; core intervals are ordered and do not overlap. Input intervals contain
their cores and may overlap. All bounds must be finite. The decoding object
must match the fixed options exactly. A scalar zero temperature gives
faster-whisper one decoding temperature, disabling its temperature fallback;
the engine's full effective options are also retained in its native chunk info.
There is no engine VAD, text conditioning across windows or suppression of
suspected hallucinations by this subsystem.

The worker verifies the model manifest and tokenizer before importing the
engine. `audio_path` must name an existing uncompressed WAV containing signed
16-bit little-endian mono PCM at the model's sampling rate (16000 Hz for the
packaged Whisper models). Preparation owns decoding, channel conversion and
resampling; compressed audio, stereo WAV and mismatched rates are refused by
the worker. It reads PCM once with the stdlib WAV reader, converts it to float32
samples and keeps one model instance across chunks, slicing padded intervals. Sample
bounds use `round(seconds * sample_rate)` and are recorded; intervals extending
past the prepared audio fail instead of being silently clipped. The converted
audio remains in host memory for the attempt. Segments and words retain their
native times relative to each padded input; a projector must lift times using
`sample_start / sample_rate` as the actual inference offset and decide overlap
ownership.

Every JSONL record carries `schema: ai-transcribe-worker-output/1` and a
`record` discriminator:

- `start`: engine, requested device and compute type, model manifest digest,
  fixed decoding, `temperature_fallback: false`,
  `representation: native-object-serialization`, `verbatim_response: false`.
- `request`: prepared audio path, effective language, chunk intervals and
  decoding options.
- `loaded`: observed CTranslate2 device and compute type, model manifest
  digest, model load wall time, faster-whisper and CTranslate2 versions,
  NVIDIA wheel versions and the CUDA runtime API version when available.
  Unavailable versions are null. `load-failed` retains load timing and error.
- `audio`: `reader: wav-pcm-s16le-mono`, sampling rate, sample count and
  `decode_wall_seconds` for reading and converting the prepared PCM.
- `gpu-memory`: CUDA chunk-boundary free/total memory, device identity, margin,
  observation time and admitted, unmeasured or yielded outcome.
- `chunk-start`: chunk ID/index, core and input bounds, sample bounds and
  `timing_origin: padded-input-relative`.
- `chunk-info`: the serialized native `TranscriptionInfo` in `native`.
- `segment`: chunk ID/index, segment index and the complete native segment
  in `native`, including words, tokens, avg log probability, no-speech
  probability, compression ratio and temperature.
- `chunk-end`: status (`complete`, `partial` or `interrupted`), segment count,
  result kind (`nonempty`, `successful-empty`, `partial` or `none`), inference
  wall time and error when present. Timing includes exhausting the generator.
- `terminal`: status, completed chunk count, failing/interrupted chunk
  ID/index or null, stage, error or null and total wall time.

Native dataclass and named-tuple fields retain their names, values and text
whitespace. JSON arrays represent native sequences; non-finite floats use
`{"native_type":"float","value":"-inf"}` (or `inf` / `nan`) to keep
standard JSON without dropping diagnostics. This is a serialization of engine
objects, not a verbatim provider response.

Each yielded segment is flushed immediately. A generator failure retains
already yielded segments, ends that chunk as partial and attempts no later
chunk. Successful silence produces a complete chunk with `successful-empty`.
SIGINT and SIGTERM produce `interrupted`; a forced kill or process crash can
leave no terminal record and must not be interpreted as success. The terminal
record is flushed and fsynced. Worker exit codes are 0 for complete, 3 for
partial and 130 for interruption. A caller-side interruption signals the
child, waits up to ten seconds, then kills an unresponsive child.

The standalone module accepts `--request`, `--output`, `--model`,
`--model-manifest-digest`, `--hub-cache`, `--device` and `--compute-type`.
The launcher supplies these arguments and the isolated environment. Its
records are self-contained engine evidence; the evidence writer can wrap
them without changing their format.

## Opt-in hardware smoke test

The default suite uses fake installers, fetchers and an engine module. An
explicit smoke test runs only against already installed and verified assets;
it performs no installation or model download. Use a short prepared audio
file in the worker's required PCM format with at least the requested number of seconds:

```bash
AI_TRANSCRIBE_LOCAL_SMOKE=1 \
AI_TRANSCRIBE_SMOKE_MODEL=<manifest-digest> \
AI_TRANSCRIBE_SMOKE_AUDIO=/path/to/prepared.wav \
AI_TRANSCRIBE_SMOKE_SECONDS=5 \
AI_TRANSCRIBE_SMOKE_PROFILE=cuda \
AI_TRANSCRIBE_SMOKE_COMPUTE_TYPE=float16 \
uv run --offline pytest -q tests/publication/test_local_worker.py::test_real_owned_worker_smoke
```

The profile defaults to CPU with INT8. CUDA defaults to FLOAT16 when its compute
type is omitted. `AI_TRANSCRIBE_SMOKE_LANGUAGE` defaults to `auto`. These are
smoke-test choices, not preset or benchmark defaults.

## Local qualification harness

`war/local_benchmark.py` executes a private corpus matrix through acquisition,
preparation, the fixed segmenter and planner, and `launch_worker`. It requires
already installed runtimes and verified models; preview mode loads no assets.
Each recording shares one prepared audio/map/plan across its attempts, with
fixed decoding and batch size 1. Worker JSONL and media evidence remain beside
JSON measurements and a Markdown summary. Scores, source-clock timestamp
errors, memory scopes and the external manifest format are documented in
[the benchmark workspace](../war/README.md#local-qualification-benchmark).
Benchmark observations require qualification before catalog defaults change.

## Borrowed Hugging Face snapshots and licence provenance

`local model borrow --engine cohere-transcribe|qwen3-align --repo OWNER/NAME
--revision COMMIT --name NAME` registers a complete pinned snapshot in the
standard Hugging Face hub cache. The approved root follows `HF_HUB_CACHE`,
`HUGGINGFACE_HUB_CACHE`, `HF_HOME`, then the XDG cache default. Only an owned
manifest is published in the model registry; weights remain in place. The
snapshot inventory binds every present file to its path, size, SHA-256 and
resolved repository blob identity. Required files, remote-code modules and
remote file identities are verified before registration. Directory symlinks,
cache escapes, missing files and changed or additional files are refused.
Listing, status, launch preflight and workers reuse persistent full verification
while complete snapshot and resolved-blob stat facts match.
Replacements, edits, relinking, inventory changes and a different approved root
invalidate reuse; changes during verification are refused. Each observation
retains its verification method, `hashed_at` for the full SHA-256 pass and its own
`observed_at`. `local model verify` and `local runtime status --verify` discard matching
records and rehash all borrowed bytes. The worker checks the same complete stat
facts before engine import and hashes the snapshot when they differ.
Shared cache contents are never mutated or pruned. Repair requires restoring
the pinned snapshot explicitly and registering it again.

Registration observes pinned hub metadata and retrieves only the model card
when it is absent locally. Explicit downloads use `huggingface_hub` token
resolution (`HF_TOKEN`, then the saved token). Tokens are excluded from workers,
manifests and evidence. Download failures retain an actionable, credential-free
message. Transcription performs no downloads or token lookup.

The optional manifest `licensing` field links a declared SPDX identifier to
observations from pinned `README.md` front matter and hub `cardData.license`.
Each observation retains its content, pinned coordinates, field and digest;
the model-card observation includes its repository-relative file path. Missing
model-card declarations remain `unknown`; conflicting declarations are refused.
A canonical Apache-2.0 text artifact is packaged once, independently hashed,
and shared across manifests declaring that identifier. Its descriptor records
source URL, retrieval date and `shipped_by_model_repository: false`. The
repository's own licence files remain in `licenses`. Fetches and newly built
manifests use this shape, including faster-whisper; manifests without the
optional field retain their existing verification contract.

## Transformer runtime families

`local runtime install cohere-transcribe --profile cuda|cpu` selects an isolated,
hash-locked legacy remote-code runtime: Transformers 4.57.6, PyTorch 2.10.0,
CUDA 12.8 for the CUDA wheel, and CPython 3.12.15. Runtime installation,
inventory verification, usage leases and `local runtime prune --engine ENGINE` apply
independently to each family. CUDA requires BF16; CPU requires FP32. FP16 and
unqualified quantizations are refused. Cohere's model identity pins its legacy
repository revision and all processor/tokenizer/remote-code hashes. Native
conversion snapshots require a distinct identity and runtime contract.

The transformer worker consumes prepared 16000 Hz signed 16-bit mono PCM WAV,
seeks each retained input window, and allocates only that window's float samples.
Every window is capped at 35 seconds; the shared planner supplies core ownership
and padding. Batch size is one, compilation and pipelined detokenization are off,
greedy decoding is fixed, and no hypothesis is discarded before alignment.
The worker passes `max_new_tokens=min(1000, ceil(input_seconds * 25) + 1)` to
Cohere's `generate()` with the processor's decoder prompt and mask. Duration
uses the actual input PCM, including padding; one token is reserved for EOS.
The pinned `transcribe()` convenience API
hardcodes 256 tokens, accepts no bound override and returns only text.
`generation_config.json` supplies token identities; the `config.json` decoding
beam fields do not control this generation call. The nine-token prompt plus
the 1000-token bound fits the decoder's fixed 1024-position table; an oversized
prompt is refused before generation.

Cohere uses a 16384-piece SentencePiece BPE tokenizer with byte fallback.
A 35-second window has about 438 encoder frames: a 10 ms feature stride and
eightfold subsampling yield 12.5 frames/second. A conservative planning budget
of two text tokens per encoder frame is 875 tokens, or 25 tokens/second
(600 words/minute averaging 2.5 BPE tokens/word). The duration allowance rounds
upward and reserves EOS, giving 26 tokens for one second, 251 for ten seconds
and 876 for 35 seconds, within the 1000-token outer limit. This engineering
ceiling accommodates fast speech rather than estimating a typical transcript
length. Encoder frames do not constrain
autoregressive output length; unusual byte-fallback text or repeated output
can still exhaust a finite bound.

Mandarin reference rates measured offline with the pinned tokenizer cover five
recordings and 296 subtitle intervals. Counts use the original reference text,
SentencePiece text tokens without prompt or EOS, and each subtitle's display
duration. The cached `tokenizer.model` and `tokenizer.json` agree on every
interval's count. Whole-recording rates include gaps; annotated rates divide
by the sum of subtitle durations.

| Reference type | Recording tokens/s | Annotated tokens/s | Maximum interval tokens/s |
| --- | ---: | ---: | ---: |
| Monologue | 5.10 | 5.19 | 6.83 |
| Conversation | 7.47 | 7.83 | 9.73 |
| Fast speech | 7.69 | 8.35 | 12.22 |
| Long conversation | 5.30 | 5.36 | 7.29 |
| Song | 2.12 | 2.72 | 3.57 |

The measured maximum is 12.2211 tokens/s over a 10.31-second subtitle interval.
The 25 tokens/s budget retains 12.7789 tokens/s of headroom: 104.6% above that
maximum, or 2.05 times the observed rate. The budget is 25 tokens/s. Subtitle
interval averages do not establish an instantaneous bound within an interval
or a guarantee for other transcripts, languages or byte-fallback distributions.

`war/token_rate_audit.py` reproduces this calculation with local files and the
Cohere runtime's Python, which includes SentencePiece. It loads only the
tokenizer, uses no GPU, makes no network requests and emits aggregate counts
rather than reference text:

```bash
"$COHERE_PYTHON" war/token_rate_audit.py /srv/media/corpus.json /srv/media/tokenizer.model
```

The duration bound limits the generation cost of a loop; the repetition flag
makes it visible. Token and character counts are different, so the bound is not
a hard character limit.

Every Cohere hypothesis is checked for contiguous repetition after generation.
A typed `repetition-loop` observation records the normalized phrase, unit,
start, width and repetition count. Detection requires at least three repeats
of one to eight case-folded words, ignoring punctuation, or two to 32 contiguous
CJK characters. Word starts index normalized words; character starts index the
case-folded hypothesis. Repetition adds an attributed review flag, including
after alignment, while retaining the full hypothesis and its text. It does not
trim text, stop generation or change an EOS-complete window's outcome.
Repetitive lyrics and chants remain supplied content.

The adapter reading joins separate worker utterances at their segment boundaries.
It supplies a language when the window records agree and each window supplying
text carries a language annotation. Transformer hypothesis and alignment records
describe the language used for that window. The retained language source
distinguishes a language identified in an earlier pass from a supplied hint.

Every hypothesis retains the full generated sequence, generated-token count
excluding the prompt but including EOS, the bound, `limit_reached`,
`eos_reached` and `stop_reason`. A bound hit without EOS emits a typed
`generation-truncated` observation and a partial chunk outcome. Other windows
are attempted; yielded text is projected with failed coverage for truncated
windows, and alignment is skipped. The raw worker remains partial. Provider
processing succeeds with a partial result when another window completed and
all outcomes are observed; no completed windows or an execution error means
failed processing. EOS at the bound is a complete hypothesis with `limit_reached: true`. A fresh job with shorter
input windows is the explicit recovery; truncation never triggers another pass.

Cohere consumes one supported language per window; regional hints retain their
original value and select the corresponding base-language code. Without a hint,
an explicit faster-whisper identification pass supplies per-window codes and
probabilities. Unsupported observations produce `language-unsupported` window
outcomes while other windows are attempted. Cohere has no language
identification and supplies no timing. Raw hypotheses retain actual sample
start/end offsets, language and decoding options. Empty output and failures have
separate outcomes. The worker verifies borrowed bytes again before importing
engine packages, executes with local files and offline flags, and uses an owned
module cache. The launcher removes that cache after worker exit.

Runtime locks are qualification candidates. Cohere BF16 admission uses a measured
4,919 MiB peak above resident baseline on an RTX 3080 for batch-one inputs up to
35 seconds; Qwen admission is measured up to 35 seconds and estimated beyond, as
described under [Qwen forced alignment](#qwen-forced-alignment).
Package imports establish dependency compatibility; GPU loading, bilingual
recognition, timing, resource peaks and accuracy require separate qualification.

## Qwen forced alignment

Qwen3's [pinned model card](https://huggingface.co/Qwen/Qwen3-ForcedAligner-0.6B-hf/blob/c07281df297b9905d24a508279258cccf987a064/README.md)
declares inputs up to five minutes. The worker accepts at most 4,800,000
reference samples at 16000 Hz, independently of Cohere's 35-second ASR cap.
Windows exceeding that bound are refused before model loading. Cloud text from
MAI-Transcribe-2 can consume its original default 60-second plan for alignment.

CUDA BF16 admission requires a measured 2,560 MiB for padded inputs of at most
35 seconds. On 2026-10-13 two batch-one, eager-attention stages at 35 seconds on
an RTX 3080 each peaked at 2,394 MiB of device memory above the stage-start
baseline, sampled every 0.2 seconds across worker load and inference; the bound
rounds that up. Two samples at that resolution bound what was observed, not
every possible transient peak.

Longer inputs use an estimate anchored to the measured bound: a fixed allowance
of 1,536 MiB plus a variable allowance of
`ceil(1024 * max(1, seconds / 35)^2)` MiB for the longest actual padded input.
The quadratic growth is an eager-attention planning estimate, not a measured
long-window peak; runtime resource failures remain the backstop. The configured
margin is added once. The admission record retains input duration, fixed and
variable allowances, reference duration, scaling method, peak requirement with
its provenance and basis, margin and observed memory.
CPU records retain input duration with GPU admission marked not applicable.


`local runtime install qwen3-align --profile cuda|cpu` selects its own PyTorch 2.10.0
and Transformers 5.18.0 lock. It consumes the native
`Qwen/Qwen3-ForcedAligner-0.6B-hf` format at its immutable catalog revision;
legacy Qwen package checkpoints are a different format. Explicit
`local model fetch --engine qwen3-align` or `local model borrow --engine qwen3-align`
registers its complete tokenizer, processor, template and weight identity.
CUDA uses BF16 and CPU uses FP32, with eager attention and compilation off.

An alignment request includes `transcripts`, keyed by every retained chunk ID,
containing the exact ASR text for that window, plus the same PCM and sample
bounds. The worker retains the supplied text, processor word/character lists,
predicted timestamp class IDs, timestamp grid, decoded boundaries and units.
Missing, null, nonfinite, reversed, out-of-window and mismatched units have null
intervals and an explicit reason; raw predictions remain available. A completed
pass with any valid placements succeeds and records a partial result when units
remain unmatched. Match and unmatched counts and every indexed unit are retained
in the pass record. Zero placements for nonempty text or an execution error
produces `alignment-failed`; admission refusals produce `alignment-unavailable`.
The processor's normalization and decoder identity are recorded in the settings.
The projector lifts matched intervals through the reference sample clock,
labels them `aligned`, applies midpoint core ownership, and retains unmatched
units as `untimed` with review flags. Alignment failures carry
`alignment-failed`; they cannot turn ASR text into successful-empty output.
ASR and alignment workers run as separate processes, serially.

## Transcription and alignment setup

Install both runtime families explicitly and register the two pinned models:

```bash
depose local runtime install cohere-transcribe --profile cuda
depose local runtime install qwen3-align --profile cuda
depose local model borrow --engine cohere-transcribe \
  --repo CohereLabs/cohere-transcribe-03-2026 \
  --revision b1eacc2686a3d08ceaae5f24a88b1d519620bc09 --name cohere-transcribe
depose local model fetch --engine qwen3-align \
  --repo Qwen/Qwen3-ForcedAligner-0.6B-hf \
  --revision c07281df297b9905d24a508279258cccf987a064 --name qwen3-align
```

Borrowing checks the complete available snapshot without copying its weights;
fetching publishes owned files. Neither operation runs inference. A separately
retained model card supplies licence evidence when the cache has no card.
Cohere gate acceptance is an explicit access condition; standard Hugging Face
authentication is used only during management downloads. Use CPU runtime profiles
and `float32` to choose CPU deliberately; resource refusals never change device
or precision silently. Cohere and Qwen have no qualified INT8 recovery route.

The local benchmark expresses each `[[settings.arms]]` entry as a transcription
route plus optional passes. A `local:cohere-transcribe` arm with
`passes = ["qwen3-align"]` records separate stage identities, timings and memory
peaks against the shared source plan. Retained cloud arms align existing evidence
without cloud dispatch. See the [benchmark format](../war/README.md#route-and-pass-arms). Package import verification is separate from opt-in hardware qualification;
preview and the default tests perform no model loading.

Worker environments remove standard and legacy Hugging Face token variables
and other inherited API-token variables. Numba, Torch and remote-module caches
are directed into the attempt's temporary owned cache, preventing inference
from modifying verified runtime inventories or the shared model cache. Cache
cleanup occurs after process exit, including interrupted attempts. Named
transformer manifests use their pinned family memory requirement regardless of
alias; resource recovery offers verified CPU assets, freeing memory or cloud
rather than an unsupported precision.

Transformer lock resolution uses the official PyTorch wheel index in addition
to PyPI. For a CUDA lock:

```bash
uv pip compile --no-config --default-index https://pypi.org/simple \
  --extra-index-url https://download.pytorch.org/whl/cu128 \
  --index-strategy unsafe-best-match --emit-index-url \
  --python-version 3.12.15 --python-platform x86_64-unknown-linux-gnu \
  --only-binary :all: --generate-hashes --no-header --no-annotate \
  src/depose/local/locks/cohere-transcribe-cuda.in \
  -o src/depose/local/locks/cohere-transcribe-cuda.txt
```

CPU uses the `/whl/cpu` index and CPU filenames. The Qwen family uses
`qwen3-align` filenames. Each descriptor binds the resulting requirements hash,
complete distribution-version map and immutable Python artifact. Installations
require hashes and binary wheels for the entire closure.

## Language identification

A faster-whisper worker request with `mode: identify-language` uses the pinned
[`WhisperModel.detect_language` API](https://github.com/SYSTRAN/faster-whisper/blob/v1.2.1/faster_whisper/transcribe.py).
Its fixed options are `vad_filter: false`, `language_detection_segments: 1` and
`language_detection_threshold: 0.5`. It performs no transcript decoding. Each
window retains its language, probability, complete probability distribution and
the actual sample interval observed (at most the first 30 seconds). Provider
records bind those observations to the original window and model/runtime
identities. Silence still has a model observation; the probability is not a
guarantee that speech exists or that the language is correct.

Transformer requests can carry `window_languages`, keyed by every chunk ID,
with a code, probability and source-pass reference. Supplied hints and detected
codes remain distinct evidence. Missing or unsupported observations have typed
per-window outcomes and never trigger a guessed language or hidden recognizer.
