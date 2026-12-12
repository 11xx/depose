# Sustained local batch benchmark

[The benchmark](../war/sustained_local.py) times one installed `depose batch`
process with eight synthetic WAVs. Each runs for 15 minutes plus the end of
its last sentence. A fixed seed shuffles twelve eSpeak NG sentences in
successive groups. Each recording has its own order.

## Run offline

Use Linux with a prepared project Python environment, an installed
`depose` on PATH, the [fast CUDA setup](local-runtime.md#parakeet-on-cuda),
GNU cp, eSpeak NG and nvidia-smi. Run one benchmark at a time from the
repository root. Allow 4 GiB of free cache space for inputs and a private
copy of the pinned model.

```sh
unshare --map-current-user --net .venv/bin/python -B war/sustained_local.py --timeout 600
```

The script lowers its scheduling priority and sets single-thread limits for
common numerical libraries. It requires 7,936 MiB free on the selected GPU
before launching Depose, including a 3,328 MiB margin. Depose checks that
margin between groups of windows. If the device is busy, leave other
workers alone and try later.

The batch gets a private home, XDG directories, temporary storage, an empty
configuration and only the fast model pin. The installed runtime keeps its
shared usage lock. Each run prints a fresh directory under the Depose cache.
It keeps the prompt orders, CLI output, evidence bundles and sampled metrics.
The script discards generated WAVs and the model copy on exit.

## Interpret the result

Wall time includes process startup, asset verification, model loading,
inference, publication, export and shutdown. Synthesis, asset copying and
scoring are outside the clock. Speed is recorded audio time divided by
wall time. The real-time factor is its reciprocal.

A report requires a successful batch, one fresh result per source in order,
distinct verified bundles, matching durations and complete nonempty worker
windows. The scorer aligns normalized English words to the generated script.
At least 70% of each prompt's words must match in order, with at most 5%
word error rate per file. This catches a missing sentence even when the
aggregate error rate is small. Individual word errors can pass.

The worker emits a loader timing for every request, including cache hits.
The report infers model loads from admissions without a resident worker.
Check the timings, resident allocations and sampled GPU process count
together. One-second sampling can miss short peaks. Device totals include
other applications. Process-tree RSS can count shared pages more than once.

## Example measurement

On an RTX 3080 with Parakeet v3 FP16 and scriptrs 0.5.1, eight files
totaling 2.007 audio hours finished in 130.97 seconds (55.16× real time).
All 264 windows returned speech. One sampled GPU worker loaded the model
in 15.87 seconds and retained 1,938 MiB across seven subsequent admissions.
Sampled peaks were 3,026 MiB for the worker on CUDA and 2,792 MiB for
process-tree RSS.

The synthetic reference had 20,862 words and 187 edits (0.90% word error
rate). Of 166 insertions, 146 repeated an adjacent word. The other 21 edits
were substitutions. One synthetic English voice repeating a small vocabulary
tests sustained processing under this workload. Natural speech accuracy,
long-form repetition and performance on a single uninterrupted recording
need separate measurements.
