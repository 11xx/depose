# Retained evidence storage

Everyday outputs live beneath `--output-dir` (default:
`$XDG_DATA_HOME/depose/transcripts`, falling back to
`~/.local/share/depose/transcripts`). Each source directory holds readable
exports and `runs/run-<id>/evidence/`. Provider calls use their explicit
`--bundle-dir`. An evidence directory contains:

- `manifest.json`: bundle identity, status and logical artifact inventory.
- `records/<id>.json`: plans, clocks, encoding parameters, requests and outcomes.
- `projections/<id>.jsonl`: attributed transcript records.
- `files/sha256-<digest>.<ext>`: retained media, HTTP response bodies, request recipes and detector artifacts.

SHA-256 names, manifest lengths and references describe logical bytes. After
manifest publication and closure verification, text and detector artifacts use
independent, checksummed zstd level-11 frames when storage saves at least 5%.
Compressed members retain their logical filenames. Their storage prefix is a
zstd skippable frame containing `ai-transcribe-zstd/1`, followed by one zstd
frame; ordinary unmarked bytes remain literal. Files with these exact extensions
stay literal: `.aac`, `.aiff`, `.alac`, `.caf`, `.flac`, `.m4a`, `.mka`, `.mkv`,
`.mov`, `.mp3`, `.mp4`, `.oga`, `.ogg`, `.opus`, `.wav`, `.webm`. Other extensions,
including detector `.track` files, are eligible for compression.
Each replacement is staged outside the closure, synchronized, atomically
renamed and followed by directory synchronization. An interruption leaves a
valid mixture of literal and compressed members; compression can be retried.
Compression errors after publication leave verified jobs successful. A warning
records the failure, and a writable parent receives `<bundle-name>.compression.json`
beside the bundle. The diagnostic identifies the logical manifest and describes
that compression attempt; it is outside bundle closure. A successful
`compress_bundle` retry removes the diagnostic after verifying the compressed
closure. Invalid logical bytes still fail verification. Manifest reads accept at
most 64 MiB of logical bytes, including frames whose decompressed length is
omitted from their header.

Browse either representation without inference or credentials:

```sh
depose evidence cat /srv/media/job/evidence manifest.json
depose evidence cat /srv/media/job/evidence records/plan-<id>.json
depose evidence verify /srv/media/job/evidence
```

`cat` writes logical bytes to stdout after bundle verification and accepts only
an inventoried member or `manifest.json`. For a compressed member, the standard
`zstd -dc /srv/media/job/evidence/manifest.json` also emits logical bytes.
Python callers use `depose.evidence.read_bytes(path)`.
Conversion, enrichment, reconciliation and benchmark consumers use this read
path; literal historical bundles require no migration. Versions without the zstd
storage reader treat compressed bundles as corrupt. Versions without store-version
2 support refuse a compacted store. Use a compatible version for either format.

Upload audio is temporary job data. Transport adaptations retain its digest,
length, sample interval, codec parameters and encoder identity. The preparation
record describes decoding prepared media and its reference PCM digest and
clock. Media is retained by explicit source, PCM or full request retention policy.
Byte reproduction requires the same encoder version and bitexact flags.
HTTP responses retain their logical bytes. With `--request-retention digest`
(Python `request_retention="digest"`, the default), requests retain audio-free skeletons,
wire templates, payload digests and transport-plan recipes. Reconstruction resolves the source when needed and checks
the reference PCM, upload audio and final payload digests. Retained or locally
resolved sources require no network access.
`--request-retention full` (Python `request_retention="full"`) retains each exact
HTTP body, including its upload audio, as an inventoried `http-request-body`
artifact. Retries reference the same artifact. The job store keeps artifact
references and digests rather than another embedded payload copy. The job
submission, bundle's `request-retention` record and each cloud request record
carry the selected policy. Full bodies can be reconstructed without source media
or an encoder. Their paths, logical lengths and digests in the manifest account
for the retained copies when removing a bundle. Copies made outside the bundle
require separate accounting. A change of policy starts a separate
job rather than reusing evidence retained under another policy.
Historical full request bodies are byte-preserving reconstruction sources. Historical bundles with separate upload audio remain valid.

The binding is `zstandard==0.25.0`, locked in `uv.lock`, under BSD-3-Clause.
It supports Python 3.12 independently of standard-library zstd availability.

## Source custody

A bundle's closure contains evidence records and optional retained media.
Cited source media is outside closure: verification, conversion, evidence `cat`
and re-projection from retained hypotheses do not acquire audio. Later alignment,
language passes and request-payload regeneration use a common source resolver.
The acquisition record binds SHA-256, size, container, streams, local path or
URL, extractor format, info JSON digest and `custody_subject`. Preparation binds
prepared-media bytes, reference PCM bytes, sample count, sample rate and clock.
`--keep-source` (`custody.retain_source = true`)
keeps the acquired source in the configured mediahold archive when available.
Without an available hold it retains the acquired source and prepared Opus in
bundle closure. With a hold, derived prepared Opus remains in the bundle to
preserve byte reproduction across toolchain changes; native audio-only Opus
is resolved directly from custody.
`--keep-source-in-hold` (`custody.hold_only = true`) keeps the acquired
source only in the hold and refuses before acquisition when it is unavailable;
it decides when both fields are true.
It does not retain prepared Opus. `--no-keep-source` unsets a keep the settings
file or a setup asks for. Without a keep request, the source is cited.
`--keep-temp-media` independently retains reference PCM; it does not request
source custody. `--keep-prepared-audio` (`evidence.retained_audio = true`)
independently retains the prepared Opus `retained-audio` member in bundle
closure—verbatim for audio-only native Opus, remuxed Matroska Opus for muxed
Opus inputs, or transcoded Opus for non-Opus inputs—without copying raw source
media into `acquired-media` or requesting `mediahold` custody. The job request
freezes the keep policy and hold configuration.

A `source-custody` evidence record states `held`, `retained-locally`, `cited`
or `not-kept` for a refused keep operation.
A local fallback includes its reason. The job's outcome handles include this
record, and `job result` reports it as `data.source_custody`. The everyday CLI
reports the disposition and receipt-declared shared byte count.
Jobs whose submission snapshot omits `retain_source` retain prepared Opus,
matching their submission contract, while citing the acquired source.

Resolution uses a verified bundle copy first, then a caller-supplied path,
recorded custody locator, configured custodian, recorded local path and finally
re-acquisition from the recorded URL with the exact format ID. Every candidate
requires the recorded SHA-256 and size. Custody locators are root-relative;
a matching configured archive UUID permits using a relocated root. Failed
candidates allow the next location to be tried; if none match, the refusal
includes the recorded identity and attempted locations and observations.
A changed URL rendition cannot replace the recorded source.
Prepared Opus reproduction checks its own digest before decoding; PCM digest,
sample count and clock must match before any later pass. A non-identical
re-encode refuses with the recorded encoder identity. Use `--keep-prepared-audio`
(`evidence.retained_audio = true`) or `--keep-source` for non-Opus or muxed
sources whose encoding toolchain may change: the prepared Opus is retained with
the evidence.

```sh
depose /srv/media/recording.webm --keep-source
depose /srv/media/recording.webm --keep-source-in-hold
depose /srv/media/recording.m4a --keep-prepared-audio
depose --hold /srv/media/archive youtube/videos/example0001 --offline
depose evidence enrich JOB_ID --align --language en --source-path /srv/media/recording.webm
```

`--hold ROOT SUBJECT` reads a `mediahold` subject offline through
`mediahold resolve --request - --json`, verifies archive UUID, managed locator
containment, byte length, and streaming SHA-256, prefers an unambiguous
audio-only `media` rendition (falling back to offline extraction from a held
playable video rendition), synthesizes verified supplier metadata from
`mediahold.selection/1` when present, and cites the held media by default
without re-depositing or copying raw media into `acquired-media`. Combining
`--hold` with `--keep-prepared-audio` (`evidence.retained_audio = true`) retains
the prepared Opus `retained-audio` member in the bundle while keeping the raw
held source cited without re-depositing or duplicating it into `acquired-media`.
When `--keep-source` targets the same configured archive UUID, custody records
the verified holding without re-depositing.

Python `reconstruct_request` and `reconstruct_snapshot` accept `source_path` and
an optional `custody` configuration dictionary; otherwise they use the `custody`
fields the settings file resolves to. Both retained historical bundles and cited bundles use these readers.

The `custody` [request](request.md) fields, as the settings file holds them:

```toml
[custody]
retain_source = false
custodian = "mediahold"
root = "/srv/media/archive"
archive_id = "00000000-0000-0000-0000-000000000001"
```

Omit `custodian`, `root` and `archive_id` together to disable custodian lookup.
Depose requires no mediahold installation when it is unconfigured.
A configured lookup calls `mediahold resolve --root ROOT --request - --json`,
with `mediahold.request/1`, the expected archive UUID, null profile and `media`
requirement. Read-only source lookup by digest checks both
`depose/sources/<sha256>` (preferred) and `ai-transcribe/sources/<sha256>`,
verifying archive UUID, subject and managed locator prefixes, `O_NOFOLLOW`
containment, byte length and streaming SHA-256. It accepts `mediahold.result/1`
containing `mediahold.resolve/1` captures and refuses corrupted or wrong-prefix
holdings rather than masking tampering. Resolve does not establish availability.
An absent executable or unavailable holding allows local/URL fallback during
source discovery.

### Explicit mediahold deposit

Only keep requests and `custody deposit` request a deposit. Neither a cited
transcription, rendering, enrichment nor request reconstruction deposits media.
When a source is already held and verified in the target archive under either
`depose/sources/<sha256>` or `ai-transcribe/sources/<sha256>`, keep and
`custody deposit` cite that verified holding directly without re-depositing.
Otherwise, before invoking `mediahold deposit --request -`, depose durably
persists the write identity `(caller_id, operation_key, subject)` for
`(archive_id, acquisition_id)` in the job store (or state directory when run
without a job store) and records a `custody-write-intent` evidence record in
the bundle so indeterminate, interrupted or historical deposits replay
verbatim under the exact original `(caller_id, operation_key)` identity.
Fresh source deposits use `caller_id: "depose"` and
`depose/sources/<sha256>`. Persisted or historical `ai-transcribe` write
intents replay verbatim with `caller_id: "ai-transcribe"` and
`ai-transcribe/sources/<sha256>`, and verified holdings already stored under
`ai-transcribe/sources/<sha256>` are cited without re-depositing. Mediahold owns content deduplication; the consumer
copies sources into a temporary staging file and does not link hold files.
Availability admission validates the configured archive UUID and schema and
calls the read-only resolve interface before acquisition. Every deposit failure
permits local fallback for `--keep-source`, including
refusals, invalid receipts, failed verification, staging failures and transport
errors. The fallback reason is recorded. A failed operation after invoking
deposit records `hold_state: "indeterminate"`: it may have committed, but its
custody is not relied on. Failure before invoking deposit records
`hold_state: "not-deposited"`. A hold-only request never falls back to bundle retention, including when storage fails after
admission. Its custody failure is recorded as `not-kept`. URL downloads for keep
requests live outside disposable stage scratch. On a hold-only failure the
download remains in `source-recovery/JOB_ID/` beside the bundle, and its path
is reported as `recovery_source`; the outcome also reports
`source_recovery_directory`. Failed downloads remain available for an explicit
retry or operator cleanup. A successful keep job removes recovery scratch only
after its evidence bundle has been published. If bundle storage itself fails,
the recovery directory remains intact.

The `mediahold.request/1` deposit has a null profile and one `media` artifact
with declared size, SHA-256, format, container and normalized probed streams.
Stream durations are finite non-negative numbers or null for unknown values,
including ffprobe `N/A`. Portable extensions contain at most 12 characters.
URL acquisitions supply their canonical URL and `origin: "web"` with `fetched`
time authority. Local sources supply `canonical_url: null`, `origin: "local"`
and `import` time authority, using depose's recorded acquisition clock.
Local deposits require mediahold's local-origin capture contract. A local
supplier's info JSON does not turn its acquisition into a web fetch.

Receipts are matched to the archive, caller, operation key, request digest,
declared `(platform, kind)` namespace (`ai-transcribe/sources`, `depose/sources`,
or `depose/transcripts`), subject and every declared artifact field. Managed
locators must match the subject's segregated rendition or capture path and stay
symlink-free under the archive root; wrong-prefix receipts and locators are
refused. Fresh `mediahold verify` results must name the receipt's holding as
present with the expected identity; failures of unrelated holdings under the
same subject do not reject the deposited source. The consumer verifies archive
UUID, byte length and streaming SHA-256 directly on an `O_NOFOLLOW`-opened file
descriptor before relying on custody. Receipt `shared_with` is retained as
historical evidence and reported with the artifact's size, not inferred by the
consumer. Source files remain untouched.

The `deposit:2` request policy and acquisition ID bind a replay-safe operation
key. Capture time, producer, metadata and staging path remain identical across repetitions for the same
acquisition and archive, including after relocating the bundle. Consumer staging
lives under `$XDG_CACHE_HOME/depose/custody/ACQUISITION_ID/` (default
`~/.cache`); its location does not depend on the bundle directory. Staging bytes
are removed after each attempt; empty staging directories preserve the per-acquisition concurrency lock location.
Repeating a deposit returns its historical receipt and requires fresh custody
verification before success is reported.

For an existing bundle:

```sh
depose evidence custody deposit /srv/media/evidence --source-path /srv/media/recording.webm
depose evidence custody deposit /srv/media/evidence --bundle-dir /srv/media/held-evidence --json
```

The command uses digest-checked source discovery and publishes a thin evidence
bundle, reported as `data.bundle_dir`, under a sibling `custody/` directory by
default. It contains the original manifest as a digest-bound citation and one
custody record with the acquisition ID, receipt, verification and locator.
It contains no copy of the original media, records or projections. A failure
publishes its reason, uncertain hold state and recovery path instead.

The job store registers the thin bundle's location and manifest digest against
the original job and source manifest. Submissions, attempts and original evidence
remain immutable. `job result` reports the latest custody record and registered
`custody_evidence` locations. `enrich JOB_ID` freezes those bindings in its request,
verifies them before execution and imports the custody evidence for source
discovery. Discovery skips missing, invalid or failed optional attachments and
reports them as `custody_warnings`. Transcript status and integrity continue to
come from the original bundle. A queued enrichment request refuses changes to
an attachment it already froze. Explicit bundle paths can also discover
registrations through the default job store.

Remove an attachment from discovery with:

```sh
depose evidence custody unregister JOB_ID /srv/media/held-evidence --confirm --json
```

Unregistering removes only the job-store registration. Evidence bundles, held
media and the original job remain intact. An attachment with an intact registered
manifest and source binding and a successful `held` or `retained-locally` disposition
requires `--confirm`. Missing, invalid or failed attachments can be unregistered
without confirmation. Path matching resolves symlinks and `..` in both the
requested path and registered paths. A path that cannot resolve, such as a
symlink loop, matches only a registration with the same spelling and leaves
matching of every other registration unaffected; such an attachment is
unavailable, so removing it needs no confirmation. Repeating the command
reports zero removed registrations. The original transcript remains reusable
without `--force` when optional custody evidence is unavailable.

Everyday reuse excludes custody settings, source retention and PCM retention
from the transcription signature. Changing these choices reuses the original
job without another transcription request. Explicit keep choices perform only
custody work and register its evidence. A registered attachment that satisfies
the requested keep choices is reused after verification; the CLI reports
`Source custody already satisfied`. A general keep request can reuse a verified
local fallback while the hold is unavailable. When a custodian client is
available, a keep request deposits the retained source and verifies its holding
before recording a held disposition. The local attachment remains registered
and its bytes remain retained evidence, including after a deposit or verification
refusal. Hold-only requires the configured archive and fresh verification
of the receipt's holding and bytes. PCM choices require an artifact matching
the recorded reference identity. Reuse publishes no additional thin bundle and
copies no source. An explicit different `--bundle-dir` requests a separate
publication. Source retention falls back locally in
an attachment; PCM retention preserves the reference PCM independently.
`pcm_retention` records `retained`, `failed` with a reason, or `not-attempted`
when source custody failed. A PCM refusal leaves the source disposition,
hold state, receipt, verification and retained-source references intact. The
custody operation succeeds when its source was held or retained; the CLI reports
PCM refusal separately. When PCM retention is the only requested keep, a refusal
fails the custody operation and the CLI exits nonzero. The original transcript
and job outcome remain intact and reusable. Derived
prepared audio is retained when its recorded bytes can be reproduced; a refused
reproduction records its reason. Historical signatures with retention fields
remain recognizable. A changed source digest or inference choice still requires
a distinct job. `--force` explicitly starts one.
A prepared rendition cannot stand in for the acquired source. Historical bundles
use their recorded provider acquisition time when the acquisition record omits
capture time; without recorded acquisition time the deposit refuses.

### Opt-in transcript export deposit

To deposit deterministic transcript exports from a verified evidence bundle into
an explicit `mediahold` archive root:

```sh
depose evidence custody deposit-transcripts /srv/media/evidence --hold /srv/media/archive --json
depose evidence custody deposit-transcripts /srv/media/evidence --hold /srv/media/archive --archive-id 00000000-0000-0000-0000-000000000001 --formats vtt,srt,md,jsonl --json
```

Transcript export deposits are opt-in and independent of global `[custody]`
source-custody configuration so isolated per-case holds can receive exports
without modifying shared settings. The command verifies the input bundle closure
and requires a succeeded primary (or explicitly selected `--projection`) reading
before staging exports.

All artifacts are deposited in one structured `mediahold deposit --request -`
capture using `caller_id: "depose"` under subject
`depose/transcripts/<consumed-input-sha256>`, where `<consumed-input-sha256>` is
the verified SHA-256 of the bundle's acquired input bytes:

- `.vtt` and `.srt` exports use `role: "subtitle"` (`container: "vtt"` /
  `"srt"`).
- `.md` and `.jsonl` exports use `role: "sidecar"` (`container: "md"` /
  `"jsonl"`).
- An `ai-transcribe-conversion/1` JSON descriptor (`conversion.json`) uses
  `role: "sidecar"` (`container: "json"`) and records the exported artifact
  digests and losses, bundle and reading identities, consumed-input audio facts,
  clock basis, and parent held-media archive/subject/acquisition/artifact and
  stream/clock facts when transcribed from a held media parent.
- Transcript deposits never use `role: "media"` or `role: "derivative"`, never
  deposit onto source video subjects such as `youtube/videos/<id>`, and never
  use bare top-level `transcripts/` subjects.
- Every artifact sets `derived_from` to `[<consumed-input-sha256>]` (plus any
  distinct parent held-media SHA-256) and carries `provenance` (`attribution`
  and observed `language`). Request `requirements` map directly from the
  deposited roles (`["subtitles"]` when `.vtt` or `.srt` is present, else `[]`).

Before invoking `mediahold deposit`, `depose` persists the transcript write
identity `(caller_id, operation_key, subject, archive_id)` keyed by the bundle,
manifest digest, reading ID and canonical format set so interrupted or repeated
calls replay idempotently verbatim. Receipts, managed locators and held bytes
are verified strictly inside `depose/transcripts/<consumed-input-sha256>` before
reporting success.

## Codec measurements

`uv run python war/retention_measure.py COPY_A COPY_B` reads disposable bundle
copies and emits aggregate and individual per-file measurements. It compares
record packing and trains 8 KiB dictionaries on alternating records before
measuring the held-out records, including a separate subset of JSON records
at most 16 KiB. Tables report decimal MB and median in-memory throughput from
three repetitions; filesystem I/O, fsync and dictionary training are excluded
from throughput. Packed records include four-byte length delimiters but exclude
the path index a production archive would require. Dictionary sizes include the
dictionary itself. These measurements represent a 50-minute podcast and a
4.5-minute job.

| Job | Level | Logical MB | Stored MB | Ratio | Compress MB/s | Decompress MB/s |
|---|---:|---:|---:|---:|---:|---:|
| Podcast | 3 | 31.468 | 18.400 | 1.71 | 490.2 | 1132.0 |
| Podcast | 9 | 31.468 | 18.108 | 1.74 | 89.2 | 735.0 |
| Podcast | 19 | 31.468 | 17.916 | 1.76 | 7.1 | 1055.7 |
| Short | 3 | 2.288 | 1.660 | 1.38 | 781.0 | 1080.0 |
| Short | 9 | 2.288 | 1.658 | 1.38 | 302.2 | 1078.9 |
| Short | 19 | 2.288 | 1.656 | 1.38 | 14.4 | 971.5 |

The podcast's retained text (approximately 14 MB), compressed per member:

| Level | Stored MB | Compression seconds per bundle |
|---:|---:|---:|
| 3 | 6.28 | 0.38 |
| 9 | 6.00 | 0.50 |
| 11 | 5.99 | 0.64 |
| 19 | 5.84 | 3.67 |

Decompression speed is independent of the compression level. Level 11 balances
long-term storage and the one-time compression cost. Level-3 frames use the
same storage marker and remain readable without migration or recompression.

Record comparisons:

| Job | Mode | Level | Stored MB | Ratio | Compress MB/s | Decompress MB/s |
|---|---|---:|---:|---:|---:|---:|
| Podcast | Independent records | 3 | 1.935 | 1.57 | 624.0 | 1065.1 |
| Podcast | Independent records | 9 | 1.921 | 1.58 | 139.3 | 953.9 |
| Podcast | Independent records | 19 | 1.911 | 1.59 | 9.5 | 976.8 |
| Podcast | Packed records | 3 | 1.781 | 1.71 | 1031.8 | 1328.2 |
| Podcast | Packed records | 9 | 1.771 | 1.72 | 224.2 | 1246.6 |
| Podcast | Packed records | 19 | 1.766 | 1.72 | 11.9 | 1124.9 |
| Podcast | Held-out independent | 3 | 0.159 | 2.77 | 445.9 | 1096.5 |
| Podcast | Held-out independent | 9 | 0.157 | 2.82 | 95.2 | 1083.9 |
| Podcast | Held-out independent | 19 | 0.153 | 2.88 | 4.7 | 937.8 |
| Podcast | Held-out dictionary | 3 | 0.129 | 3.41 | 491.0 | 1591.2 |
| Podcast | Held-out dictionary | 9 | 0.126 | 3.49 | 55.6 | 1481.7 |
| Podcast | Held-out dictionary | 19 | 0.124 | 3.56 | 8.3 | 1325.4 |
| Podcast | Small JSON held-out | 3 | 0.057 | 2.32 | 240.4 | 601.4 |
| Podcast | Small JSON held-out | 9 | 0.056 | 2.37 | 68.3 | 622.8 |
| Podcast | Small JSON held-out | 19 | 0.055 | 2.41 | 7.6 | 534.5 |
| Podcast | Small JSON dictionary | 3 | 0.047 | 2.85 | 348.9 | 989.0 |
| Podcast | Small JSON dictionary | 9 | 0.044 | 3.01 | 67.0 | 628.6 |
| Podcast | Small JSON dictionary | 19 | 0.044 | 3.04 | 10.6 | 655.6 |
| Short | Independent records | 3 | 0.028 | 2.63 | 263.3 | 685.4 |
| Short | Independent records | 9 | 0.027 | 2.71 | 72.7 | 767.7 |
| Short | Independent records | 19 | 0.027 | 2.74 | 4.8 | 572.2 |
| Short | Packed records | 3 | 0.009 | 8.36 | 899.2 | 2570.1 |
| Short | Packed records | 9 | 0.008 | 8.82 | 194.8 | 2400.8 |
| Short | Packed records | 19 | 0.008 | 9.26 | 2.9 | 1162.9 |
| Short | Held-out independent | 3 | 0.011 | 2.13 | 218.2 | 536.6 |
| Short | Held-out independent | 9 | 0.010 | 2.18 | 75.2 | 624.2 |
| Short | Held-out independent | 19 | 0.010 | 2.19 | 8.1 | 453.9 |
| Short | Held-out dictionary | 3 | 0.015 | 1.49 | 327.7 | 850.8 |
| Short | Held-out dictionary | 9 | 0.015 | 1.52 | 69.2 | 609.8 |
| Short | Held-out dictionary | 19 | 0.015 | 1.53 | 7.9 | 692.9 |
| Short | Small JSON held-out | 3 | 0.011 | 2.13 | 220.9 | 530.4 |
| Short | Small JSON held-out | 9 | 0.010 | 2.18 | 74.9 | 615.7 |
| Short | Small JSON held-out | 19 | 0.010 | 2.19 | 7.8 | 428.2 |
| Short | Small JSON dictionary | 3 | 0.015 | 1.49 | 338.6 | 872.1 |
| Short | Small JSON dictionary | 9 | 0.015 | 1.52 | 72.0 | 784.0 |
| Short | Small JSON dictionary | 19 | 0.015 | 1.53 | 7.8 | 640.6 |

Dictionary training took 78.5 ms for the podcast and
10.7 ms for the short job. The small-record subsets contain
118 and 27 records; their dictionary training took
14.3 and 4.6 ms.

Packing saves about 0.154/0.019 MB
of records at level 3. Dictionaries improve the podcast holdout slightly,
while their storage overhead outweighs savings for the short job. Independent
frames keep member access and crash recovery simple without an index or a
dictionary dependency.

Whole-bundle storage, measured on disposable copies with upload-audio inventory
and references removed and closure verification passing before and after
compression:

| Job | Original bytes | Without separate upload audio | Compressed bytes | Reduction |
|---|---:|---:|---:|---:|
| Podcast | 87,217,671 | 75,259,529 | 62,238,853 | 28.6% |
| Short | 17,754,152 | 15,511,484 | 14,890,020 | 16.1% |

The copies retain historical encoder metadata and exact HTTP payloads. Record
serialization and reference pruning account for the small difference between
removed file bytes (11,913,041 / 2,235,698) and the intermediate size reduction.
The compressor stored 239 podcast members and 48 short-job members as frames.


## Job-store compaction

Runtime state lives under `$XDG_STATE_HOME/depose/jobs/jobs.sqlite3`,
falling back to `~/.local/state/depose/jobs/jobs.sqlite3`. Cloud snapshots
contain payload digests, sizes and bundle recipe references. Opening the store,
reading job status, resuming work and reconciling costs do not compact rows or
redispatch indeterminate attempts.

Explicit maintenance removes embedded `payload_base64` from historical rows:

```sh
depose evidence custody compact --json
depose evidence custody compact --store-dir /srv/media/job-state --json
depose evidence custody compact --store-dir /srv/media/job-state --vacuum --json
```

The command opens an existing store and refuses missing paths or uninitialized
databases without creating directories, files or metadata. It validates original
attempt and payload digests before making a transactional update. A row-level
error names the offending attempt ID and rolls back all row updates. It preserves job submissions, receipts, outcomes,
attempt IDs, ordering, parent relationships, grants and `request_sha256`.
That digest identifies the originally authorized request. A compacted record's
`request_storage_sha256` validates its audio-free representation separately.
Compacted legacy snapshots carry a wire skeleton and a transport-plan recipe;
dispatch snapshots reference the bundle's request recipe. Store version 2 accepts
compacted records; version 1 stores are readable without compaction.

The report distinguishes record bytes reclaimed, free SQLite page bytes and
physical database bytes reclaimed. Without `--vacuum`, free pages are reusable
inside the database and its file size usually stays constant. `--vacuum` returns
that space to the filesystem. It is a separate SQLite operation after the
compaction transaction; a failed vacuum leaves compacted records valid and can
be retried with the same command.

`depose.request_payload.reconstruct_snapshot(bundle, snapshot)` reads a
verified historical full body when available or regenerates from the source
and recipe, checking the payload digest. Ogg recipes preserve the stream serial
and restore page checksums for historical encodings with random serials.
Missing source evidence or a digest mismatch refuses reconstruction; it does
not authorize dispatch.

## Request-payload retention measurements

A 50-minute historical podcast contains 50 full-body request artifacts totaling
15,896,112 logical bytes. A disposable copy with standalone chunk audio omitted
and archival compression enabled occupies 62,238,853 bytes. Replacing those
bodies with request recipes and updating contained references produces a
verified 50,329,816-byte bundle: 11,909,037 fewer bytes (19.1%). A historical
322,408-byte request regenerated from its retained source and recipe matches
its original payload digest, including its recorded Ogg serial. Against the
87,217,671-byte verbatim archive, the combined policy saves 42.3%.

A consistent SQLite backup contains 29 jobs and 276 attempts. Explicit
compaction transforms 247 embedded-payload snapshots. All job rows, attempt
identities, ordering, grants, original request digests and outcomes compare
unchanged; every job remains readable and SQLite integrity checks pass.

| Store measurement | Bytes |
|---|---:|
| Database before compaction | 103,559,168 |
| Attempt-record bytes reclaimed | 102,055,290 |
| Database after compaction without vacuum | 103,559,168 |
| Free pages available for reuse | 102,309,888 |
| Database after vacuum | 1,232,896 |
| Filesystem bytes reclaimed by vacuum | 102,326,272 |

These measurements use copies. Existing full-body bundles require no migration,
and runtime-store compaction occurs only through explicit maintenance.


## Cited-source bundle measurements

Historical archives include separate upload audio and full-body HTTP requests.
The archival representations below omit chunk audio and replace upload request
bodies with digest-checked recipes. The cited-source representations also omit
acquired and prepared media, preserving their identities, provenance and clocks.
Measurements use disposable copies; every representation passes logical closure
verification, without inference or provider requests.

| Job | Original bytes | Retained source, level 3 | Cited source, level 3 | Cited source, level 11 | Reduction from original |
|---|---:|---:|---:|---:|---:|
| 50-minute podcast | 87,217,671 | 50,329,798 | 6,492,929 | 6,191,574 | 92.9% |
| 19-minute talk | 35,964,664 | 21,321,809 | 2,530,152 | 2,467,379 | 93.1% |

The source-media members occupy 43,836,509 and 18,791,294 bytes respectively.
Record serialization, reference pruning and compression account for the
remaining size differences. Source citation plus level 11 saves 87.7% and
88.4% against the retained-source level-3 archives. The disposable copies are
removed after measurement; the original bundles remain untouched.
